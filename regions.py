"""Regional layout and optional sequential Turbo detail passes."""
import json
import math
from pathlib import Path
from contextlib import ExitStack


def options(raw):
    data = json.loads(raw) if raw.strip().startswith("{") else {"layout": raw}
    if data.get("layout") not in ("hug","split","left40","left60","boxes"):
        raise ValueError("Choose a Krea region layout.")
    for key, default, limit in (("boost",0,3),("face",0,1),("body",0,1),("scale",.7,2)):
        data[key] = float(data.get(key,default))
        if not 0 <= data[key] <= limit:
            raise ValueError("Invalid regional " + key)
    if data["layout"] == "boxes":
        boxes = data["boxes"]
        if len(boxes)!=2 or data.get("priority",0) not in (0,1):
            raise ValueError("Select two Krea regions and one overlap priority.")
        for x,y,r,b in boxes:
            if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                raise ValueError("Draw both regions inside the canvas.")
    return data


def box_masks(h,w,opts,device):
    import torch
    x = (torch.arange(w,device=device)+.5)/w
    y = (torch.arange(h,device=device)[:,None]+.5)/h
    distances = [torch.minimum(torch.minimum(x-l,r-x),torch.minimum(y-t,b-y))
                 for l,t,r,b in opts["boxes"]]
    winner = opts.get("priority",0)
    distances[1-winner] = torch.minimum(distances[1-winner],-distances[winner])
    return [(d/.04).clamp(0,1).reshape(-1,1).bfloat16() for d in distances]


def faces(image, masks):
    import cv2
    import numpy as np
    weights = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")
    if weights.is_file() and hasattr(cv2, "FaceDetectorYN_create"):
        detector = cv2.FaceDetectorYN_create(str(weights), "", image.size, 0.85)
        _, detections = detector.detect(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
        found = [] if detections is None else detections[:, :4].round().astype(int)
    elif hasattr(cv2, "CascadeClassifier"):
        detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
        if detector.empty():
            raise RuntimeError("OpenCV frontal face cascade is missing.")
        found = detector.detectMultiScale(np.asarray(image.convert("L")),1.1,6,minSize=(40,40))
    else:
        raise RuntimeError("This OpenCV build needs face_detection_yunet_2023mar.onnx beside plugin.py.")
    matches = [[],[]]
    for x,y,w,h in found:
        x,y,r,b = max(0,x),max(0,y),min(image.width,x+w),min(image.height,y+h)
        w,h = r-x,b-y
        if min(w,h)<40:
            continue
        scores = [float(m[y:y+h,x:x+w].mean() + m[y+h//2,x+w//2]) for m in masks]
        if max(scores) >= .35 and abs(scores[0]-scores[1]) > .25:
            matches[int(scores[1]>scores[0])].append((int(x),int(y),int(w),int(h)))
    return [items[0] if len(items)==1 else None for items in matches]


def detail(result, model, generate, p, parts, route, layers, modules, names):
    opts = route.opts
    if not (opts["face"] or opts["body"] or opts.get("preview")):
        return result
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageFilter
    if result.shape[1] != 1:
        print("[Krea Regions] Detail passes require batch size 1.")
        return result
    try:
        image = Image.fromarray(result[:,0].permute(1,2,0).cpu().numpy())
        w,h = image.size
        masks = [np.asarray(Image.fromarray(m[-route.h*route.w:].reshape(route.h,route.w).float().cpu().numpy())
                            .resize((w,h),Image.Resampling.BILINEAR)) for m in route.weights]
        for i in range(2):
            masks[i] = np.where(masks[i] > masks[1-i],masks[i],0)
        if opts.get("preview"):
            for color,m in zip(("#007aff","#ff832b"),masks):
                image.paste(color,(0,0,w,h),Image.fromarray((m*135).astype("uint8")))
        else:
            for kind in ("body","face"):
                if not opts[kind]:
                    continue
                boxes = [None,None]
                if kind == "face":
                    try:
                        boxes = faces(image,masks)
                    except Exception as exc:
                        print(f"[Krea Regions] Skipping face detection. {exc}",flush=True)
                        continue
                for i,m in enumerate(masks):
                    if model.pipeline._interrupt:
                        return None
                    if names[i] in (None,"Off","") or not m.any():
                        continue
                    import psutil
                    if psutil.virtual_memory().available < 1.5 * 2**30:
                        print("[Krea Regions] Less than 1.5 GiB RAM available. Skipping detail and keeping original.")
                        return result
                    if kind=="face":
                        if boxes[i] is None:
                            print(f"[Krea Regions] No unique face for character {i+1}.")
                            continue
                        x,y,a,b = boxes[i]
                        region = Image.new("L",image.size)
                        ImageDraw.Draw(region).ellipse((x,y,x+a,y+b),fill=255)
                        region = region.filter(ImageFilter.GaussianBlur(max(2,a*.07)))
                        region = Image.fromarray((np.asarray(region)*(m>0)).astype("uint8"))
                        pad = max(a,b)//2
                    else:
                        region = Image.fromarray((m/m.max()*255).astype("uint8"))
                        pad = 32
                    if not region.getbbox():
                        continue
                    l,t,r,b = region.getbbox()
                    rect = max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,b+pad)
                    crop = image.crop(rect)
                    alpha = region.crop(rect)
                    unit = model.pipeline.compression*model.transformer.config.patch
                    ratio = min(3, 768/math.sqrt(crop.width*crop.height), 1280/max(crop.size))
                    size = tuple(int(d*ratio)//unit*unit for d in crop.size)
                    if min(size)<128:
                        continue
                    def hook(a,b,strength):
                        def apply(module,inputs,output):
                            x = inputs[0]
                            output.add_(F.linear(F.linear(x,a.to(x)),b.to(x)),alpha=strength*opts["scale"])
                        return apply
                    print(f"[Krea Regions] {kind} pass for character {i+1} at {size}",flush=True)
                    with ExitStack() as stack:
                        for target,branches in layers.items():
                            for side,pair in branches:
                                if side==i:
                                    stack.callback(modules[target].register_forward_hook(hook(*pair)).remove)
                        out = generate(model,seed=p["seed"],input_prompt=parts[0]+" "+parts[i+1] if parts else p["input_prompt"],
                                       width=size[0],height=size[1],sampling_steps=p["sampling_steps"],
                                       input_frames=crop.resize(size,Image.Resampling.LANCZOS),
                                       input_masks=alpha.resize(size).point(lambda v: 255 if v else 0),
                                       denoising_strength=opts[kind],loras_slists=p["loras_slists"],
                                       VAE_tile_size=p["VAE_tile_size"])
                    if out is None or model.pipeline._interrupt:
                        return None
                    patch = Image.fromarray(out[:,0].permute(1,2,0).cpu().numpy())
                    image.paste(patch.resize(crop.size,Image.Resampling.LANCZOS),rect,alpha)
                    del out,patch
        return torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(1).contiguous().to(result)
    except Exception as exc:
        if model.pipeline._interrupt:
            return None
        print(f"[Krea Regions] Keeping original image. Detail error: {exc}",flush=True)
        return result
