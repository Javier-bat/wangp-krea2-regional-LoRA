"""Regional layout and optional Turbo detail passes."""
import json
import math
from pathlib import Path
from contextlib import ExitStack


def options(raw):
    data = json.loads(raw) if raw.strip().startswith("{") else {"layout": raw}
    if data.get("layout") not in ("hug","split","left40","left60","boxes"):
        raise ValueError("Choose a Krea region layout.")
    if data.get("trio") and data["layout"] not in ("split","boxes"):
        raise ValueError("Choose Side by side or Custom boxes for three characters.")
    for key, default, limit in (("boost",0,3),("face",0,1),("body",0,1),("scale",.7,2),
                                ("shift",.04,.17),("adapt",.5,1),("smooth",.065,.2),("skirt",0,.5),
                                ("centerScale",1,2),("leftScale",1,2),("rightScale",1,2),
                                ("firstConfidence",.65,1),("retryConfidence",.75,1)):
        data[key] = float(data.get(key,default))
        if not 0 <= data[key] <= limit:
            raise ValueError("Invalid regional " + key)
    if data.get("batchFaces",0) not in (0,1):
        raise ValueError("Batch faces must be on or off.")
    if data["layout"] == "boxes":
        boxes = data["boxes"]
        if len(boxes)!=(3 if data.get("trio") else 2) or data.get("priority",0) not in range(len(boxes)):
            raise ValueError("Select one box per character and one overlap priority.")
        for x,y,r,b in boxes:
            if not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                raise ValueError("Draw all regions inside the canvas.")
    return data


def box_masks(h,w,opts,device):
    import torch
    x = (torch.arange(w,device=device)+.5)/w
    y = (torch.arange(h,device=device)[:,None]+.5)/h
    distances = [torch.minimum(torch.minimum(x-l,r-x),torch.minimum(y-t,b-y))
                 for l,t,r,b in opts["boxes"]]
    winner = opts.get("priority",0)
    if opts["skirt"]:
        # Euclidean distance to the closest rectangle, measured in image pixels.
        gaps, weights = [], []
        for l,t,r,b in opts["boxes"]:
            dx = torch.maximum(l-x,x-r)
            dy = torch.maximum(t-y,y-b)
            gap = torch.hypot(dx.clamp_min(0)*w,dy.clamp_min(0)*h)
            short = min((r-l)*w,(b-t)*h)
            border = short*opts["skirt"]
            inside = torch.minimum(-dx*w,-dy*h).clamp_min(0)
            gaps.append(gap)
            weights.append(((inside+border-gap)/max(.01,border+min(short*.3,opts["smooth"]*min(w,h)))).clamp(0,1))
        if len(gaps)==3:
            order=sorted(range(3),key=lambda i:i!=winner)
            owner=torch.stack([gaps[i] for i in order]).argmin(0)
            return [(value*(owner==order.index(i))).reshape(-1,1).bfloat16() for i,value in enumerate(weights)]
        owner = gaps[0] <= gaps[1] if winner==0 else gaps[0] < gaps[1]
        return [(value*valid).reshape(-1,1).bfloat16() for value,valid in zip(weights,(owner,~owner))]
    if len(distances)==3:
        claimed=distances[winner]
        for i in range(3):
            if i!=winner:
                distances[i]=torch.minimum(distances[i],-claimed)
                claimed=torch.maximum(claimed,distances[i])
        return [(d/.04).clamp(0,1).reshape(-1,1).bfloat16() for d in distances]
    distances[1-winner] = torch.minimum(distances[1-winner],-distances[winner])
    return [(d/.04).clamp(0,1).reshape(-1,1).bfloat16() for d in distances]


def duplicate(a,b):
    x,y,w,h=a[:4]
    l,t,u,v=b[:4]
    overlap=max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return overlap > .6*min(w*h,u*v)


def faces(image, masks, opts, report, threshold=None):
    import cv2
    import numpy as np
    weights = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")
    found = None
    confidence = None
    if opts.get("detector")=="yolo":
        try:
            path = Path(__file__).with_name("face_yolov8m.pt")
            if not path.is_file():
                raise FileNotFoundError(path.name)
            from ultralytics import YOLO
            result = YOLO(str(path)).predict(image,device="cpu",verbose=False,conf=.55 if threshold is None else threshold)[0]
            found = result.boxes.xyxy.cpu().numpy().round().astype(int)
            found[:,2:] -= found[:,:2]
            confidence = result.boxes.conf.cpu().tolist()
            report["detector"]="YOLOv8"
        except Exception as exc:
            report["fallback"]=type(exc).__name__
            print(f"[Krea Regions] YOLO unavailable ({exc}), using OpenCV.")
    if found is not None:
        pass
    elif weights.is_file() and hasattr(cv2, "FaceDetectorYN_create"):
        report["detector"]="YuNet"
        detector = cv2.FaceDetectorYN_create(str(weights), "", image.size, .85 if threshold is None else threshold)
        _, detections = detector.detect(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
        found = [] if detections is None else detections[:, :4].round().astype(int)
        confidence = [] if detections is None else detections[:,-1].tolist()
    elif hasattr(cv2, "CascadeClassifier"):
        report["detector"]="Haar"
        detector = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
        if detector.empty():
            raise RuntimeError("OpenCV frontal face cascade is missing.")
        found = detector.detectMultiScale(np.asarray(image.convert("L")),1.1,6,minSize=(40,40))
    else:
        raise RuntimeError("This OpenCV build needs face_detection_yunet_2023mar.onnx beside plugin.py.")
    candidates = []
    intermediate = threshold is not None
    report["threshold"] = (None if report["detector"]=="Haar" else threshold if intermediate
                           else .55 if report["detector"]=="YOLOv8" else .85)
    if intermediate:
        report["raw_confidence"] = confidence
        report["rejected"] = []
    anchors = []
    for m in masks:
        ys,xs = np.nonzero(m[::8,::8]>.1)
        anchors.append((xs.mean()*8,ys.mean()*8) if len(xs) else None)
    for idx,(x,y,w,h) in enumerate(found):
        x,y,r,b = max(0,x),max(0,y),min(image.width,x+w),min(image.height,y+h)
        w,h = r-x,b-y
        if intermediate and (min(w,h)<32 or w*h>.45*image.width*image.height or not .48*h<=w<=1.55*h):
            report["rejected"].append({"index":idx,"reason":"size or aspect"})
            continue
        if not intermediate and min(w,h)<40:
            continue
        scores = []
        for m,anchor in zip(masks,anchors):
            dist = math.hypot((x+w/2-anchor[0])/image.width,(y+h/2-anchor[1])/image.height) if anchor else 2
            scores.append(float(.65*m[y:y+h,x:x+w].mean()+.35*m[y+h//2,x+w//2]+.2*max(0,1-dist)))
        candidates.append((int(x),int(y),int(w),int(h),scores,confidence[idx] if confidence else None))
    custom = opts.get("layout") == "boxes"
    if intermediate or custom:
        report.setdefault("rejected", [])
        kept=[]
        for candidate in sorted(candidates,key=lambda c:c[5] or 0,reverse=True):
            if any(duplicate(candidate,other) for other in kept):
                report["rejected"].append({"confidence":candidate[5],"reason":"duplicate"})
            else:
                kept.append(candidate)
        candidates=kept
    # Count distinct faces before filtering by region or choosing a pair.
    report["valid_face_count"]=len(candidates)
    report["ambiguous"]=len(candidates)>len(masks)
    if intermediate:
        for candidate in candidates:
            if max(candidate[4])<.35:
                report["rejected"].append({"box":candidate[:4],"reason":"weak region match"})
        candidates=[c for c in candidates if max(c[4])>=.35]
    candidates.sort(key=lambda c:c[0]+c[2]/2)
    report["detections"]=candidates
    labels=("left","center","right") if len(masks)==3 else ("left","right")
    result=[None]*len(masks)
    for side in range(len(masks)):
        choice=opts.get(labels[side]+"Face","auto")
        if choice=="skip":
            continue
        if choice in ("first","second","third"):
            index=("first","second","third").index(choice)
            if index<len(candidates) and (not intermediate or candidates[index][4][side]>.28):
                result[side]=candidates[index][:4]
            continue
        eligible=[c for c in candidates if c[4][side]>.28 and c[4][side]-max(v for j,v in enumerate(c[4]) if j!=side)>.10]
        if len(eligible)>1:
            report["ambiguous"]=True
        if len(eligible)==1:
            result[side]=eligible[0][:4]
    if any(box and result.count(box)>1 for box in result):
        result=[None]*len(masks)
        report["conflict"]=True
    report["assigned"]=result
    return result


def face_masks(boxes,w,h):
    import numpy as np
    y,x=np.ogrid[:h,:w]
    distances=[((x-l-a/2)/(.61*a))**2+((y-t-b/2)/(.61*b))**2
               if box else np.full((h,w),2,dtype=np.float32)
               for box in boxes for l,t,a,b in [box or (0,0,1,1)]]
    return [np.where(d<np.minimum.reduce([v for j,v in enumerate(distances) if j!=i]),np.clip((1-d)*3,0,1),0).astype("float32")
            for i,d in enumerate(distances)]


def silhouettes(image,masks,report):
    import numpy as np
    from PIL import Image, ImageFilter
    path=Path(__file__).with_name("yolov8n-seg.pt")
    if not path.is_file():
        import cv2
        report["segmentation"]="GrabCut"
        small=image.copy()
        small.thumbnail((512,512))
        pixels=np.array(small)
        result=[]
        for mask in masks:
            prior=np.asarray(Image.fromarray(mask).resize(small.size))
            labels=np.where(prior>.08,cv2.GC_PR_FGD,cv2.GC_BGD).astype(np.uint8)
            labels[[0,-1],:]=labels[:,[0,-1]]=cv2.GC_BGD
            if np.any(labels):
                cv2.grabCut(pixels,labels,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
            matte=Image.fromarray((labels%2)*255).resize(image.size).filter(ImageFilter.GaussianBlur(4))
            result.append(mask*np.asarray(matte)/255)
        return result
    report["segmentation"]="YOLOv8"
    from ultralytics import YOLO
    prediction=YOLO(str(path)).predict(image,classes=[0],device="cpu",verbose=False,retina_masks=True)[0]
    selected=[[] for _ in masks]
    if prediction.masks is not None:
        for person in prediction.masks.data.cpu().numpy():
            scores=[float((person*m).sum()/max(1,person.sum())) for m in masks]
            if max(scores)>.12 and max(scores)-sorted(scores)[-2]>.04:
                selected[scores.index(max(scores))].append(person)
    report["silhouettes"]=[len(items) for items in selected]
    return [m*np.asarray(Image.fromarray((items[0]*255).astype("uint8")).filter(ImageFilter.GaussianBlur(4)))/255
            if len(items)==1 else np.zeros_like(m) for m,items in zip(masks,selected)]


def crop_budget(status):
    import gc
    import psutil
    free = psutil.virtual_memory().available / 2**30
    if free < 1.5:
        status("Low RAM. Collecting unused objects and checking again.")
        gc.collect()
        free = psutil.virtual_memory().available / 2**30
    return (768 if free >= 1.5 else 512 if free >= 1 else 384 if free >= .75 else 0), free


def _face_batch(model, jobs, layers, modules, p, strength):
    """Run independent Turbo crops as batch rows, with VAE work serialized."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from types import SimpleNamespace
    from .plugin import bind, mlp

    pipe = model.pipeline
    count = len(jobs)
    width = height = 640
    from PIL import ImageOps
    crops, masks = [], []
    for job in jobs:
        fitted = ImageOps.contain(job["crop"], (width,height), Image.Resampling.LANCZOS)
        x,y = (width-fitted.width)//2,(height-fitted.height)//2
        job["content"] = (x,y,x+fitted.width,y+fitted.height)
        canvas = Image.new("RGB",(width,height))
        canvas.paste(fitted,(x,y))
        crops.append(canvas)
        mask = Image.new("L",(width,height))
        mask.paste(job["alpha"].resize(fitted.size).point(lambda v: 255 if v else 0),(x,y))
        masks.append(mask)

    class Batch:
        def __getattr__(self, name):
            return getattr(pipe, name)

        def _encode_image_to_latents(self, image, *args, **kwargs):
            return torch.cat([pipe._encode_image_to_latents(c,*args,**kwargs) for c in crops])

        def _build_inpaint_mask(self, image, *args):
            pairs = [pipe._build_inpaint_mask(m,*args) for m in masks]
            return tuple(torch.cat(t) for t in zip(*pairs))

        def _image_to_cpu_uint8(self, image, *args):
            return torch.cat([pipe._image_to_cpu_uint8(c,*args) for c in crops])

        def _decode_latents_to_cpu_uint8(self, latents):
            return torch.cat([pipe._decode_latents_to_cpu_uint8(t) for t in latents.split(1)])

    def projection(row, pair, multiplier):
        a,b,weight = pair
        def apply(module, inputs, output):
            x = inputs[0]
            if x.ndim < 3 or not x.shape[0] or x.shape[0] % count:
                raise ValueError("Unsupported face batch projection")
            # Layerwise text fusion folds the token axis into the batch.
            step = x.shape[0] // count
            span = slice(row*step,(row+1)*step)
            output[span].add_(F.linear(F.linear(x[span],a.to(x)),b.to(x)),alpha=weight*multiplier)
        return apply

    with ExitStack() as stack:
        # Preserve batch boundaries even when native FFN kernels flatten rows.
        def feed_forward(self,*args,**kwargs):
            proxy=SimpleNamespace(_routing=(SimpleNamespace(),0),gate=self.gate,up=self.up,down=self.down)
            return mlp(proxy,*args,**kwargs)
        patched=set()
        for target,branches in layers.items():
            for side,pair,enabled in branches:
                if not enabled:
                    continue
                for row,job in enumerate(jobs):
                    if side!=job["side"]:
                        continue
                    if ".mlp." in target:
                        parent=modules[target.rsplit(".",1)[0]]
                        if parent not in patched:
                            bind(stack,parent,feed_forward)
                            patched.add(parent)
                    hook=projection(row,pair,job["multiplier"])
                    stack.callback(modules[target].register_forward_hook(hook).remove)
        return type(pipe).__call__(Batch(),[j["prompt"] for j in jobs],width=width,height=height,
            steps=p["sampling_steps"],guidance=0,mu=1.15,seed=p["seed"],loras_slists=p["loras_slists"],
            source_image=crops[0],image_mask=masks[0],denoising_strength=strength)


def detail(result, model, generate, p, parts, route, layers, modules, names):
    opts = route.opts
    report = route.report
    def status(message):
        print("[Krea Regions]",message,flush=True)
        notify = p.get("set_progress_status")
        if callable(notify):
            notify("Krea Regions · "+message)
    report["detail"] = passes = {}
    face_sides = {branch[0] for branches in layers.values() for branch in branches
                  if len(branch) == 2 or branch[2]}
    labels=("left","center","right") if len(names)==3 else ("left","right")
    colors=("#007aff","#10ac86","#ff832b") if len(names)==3 else ("#007aff","#ff832b")
    for kind in ("body","face"):
        for i,side in enumerate(labels):
            passes[kind+"_"+side] = "disabled" if not opts[kind] else (
                "inactive adapter" if names[i] in (None,"Off","") else "not run")
    if not (opts["face"] or opts["body"] or opts.get("preview") or opts.get("debug")):
        return result
    import numpy as np
    import time
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageChops
    if result.shape[1] != 1:
        report["skip"] = "batch size"
        status("Detail skipped. Use batch size 1.")
        return result
    try:
        image = Image.fromarray(result[:,0].permute(1,2,0).cpu().numpy())
        debug=None
        if opts.get("debug"):
            from tempfile import mkdtemp
            root=Path(__file__).resolve().parents[2]/"krea_regions_debug"
            root.mkdir(exist_ok=True)
            debug=Path(mkdtemp(dir=root,prefix="run-"))
            status(f"Local diagnostics: {debug}")
            image.save(debug/"original.png")
        w,h = image.size
        masks = [np.asarray(Image.fromarray(m[-route.h*route.w:].reshape(route.h,route.w).float().cpu().numpy())
                            .resize((w,h),Image.Resampling.BILINEAR)) for m in route.weights]
        if len(masks)==2:
            for i in range(2):
                masks[i] = np.where(masks[i] > masks[1-i],masks[i],0)
        body_masks=masks
        if opts.get("silhouette") and (opts["body"] or opts.get("preview")):
            try:
                body_masks=silhouettes(image,masks,report)
            except Exception as exc:
                status(f"Body segmentation unavailable: {exc}. Skipping body.")
                report["segmentation_error"]=type(exc).__name__
                body_masks=[np.zeros_like(m) for m in masks]
        if debug:
            for i,m in enumerate(masks):
                Image.fromarray((m*255).astype("uint8")).save(debug/f"region-{i+1}.png")
        if opts.get("preview"):
            report["overlay"] = True
            status("Mask preview only. Detail passes skipped.")
            try:
                boxes=faces(image,masks,opts,report)
            except Exception as exc:
                status(f"Face preview unavailable: {exc}")
                boxes=[None]*len(masks)
            for color,m in zip(colors,body_masks):
                image.paste(color,(0,0,w,h),Image.fromarray((m*135).astype("uint8")))
            draw=ImageDraw.Draw(image)
            for index,(x,y,a,b,_,confidence) in enumerate(report.get("detections",[]),1):
                rect=(x,y,a,b)
                side=boxes.index(rect) if rect in boxes else len(labels)
                color=(*colors,"#777777")[side]
                draw.rectangle((x,y,x+a,y+b),outline=color,width=4)
                text=f"{index} · "+(*labels,"skip")[side].title()
                if confidence is not None:
                    text+=f" {confidence:.0%}"
                draw.text((x+5,y+5),text,fill="white",stroke_width=2,stroke_fill="black",font_size=20)
        else:
            for kind in ("body","face"):
                if not opts[kind]:
                    continue
                boxes = [None]*len(masks)
                if kind == "face":
                    try:
                        status("Detecting faces")
                        boxes = faces(image,masks,opts,report)
                        protected=face_masks(boxes,w,h)
                        report["assigned_faces"] = sum(box is not None for box in boxes)
                        status(f"Assigned {report['assigned_faces']} faces")
                    except Exception as exc:
                        report["detector_error"] = type(exc).__name__
                        status(f"Skipping face detection. {exc}")
                        continue
                batch = (kind=="face" and opts.get("batchFaces") and not debug
                         and not opts["body"] and len(face_sides)>1 and p.get("seed") is not None and p["seed"]>=0)
                jobs = []
                for i,m in enumerate(body_masks if kind=="body" else masks):
                    started=time.perf_counter()
                    key = kind+"_"+labels[i]
                    if model.pipeline._interrupt:
                        return None
                    if names[i] in (None,"Off",""):
                        continue
                    if kind=="face" and i not in face_sides:
                        passes[key] = "no face adapters enabled"
                        continue
                    if kind=="body" and not m.any():
                        passes[key] = "empty mask"
                        continue
                    if kind=="face":
                        if boxes[i] is None:
                            passes[key] = "no unique face"
                            status(f"No unique face for character {i+1}.")
                            continue
                        x,y,a,b = boxes[i]
                        region = Image.fromarray((protected[i]*255).astype("uint8"))
                        pad = max(a,b)//2
                    else:
                        region = Image.fromarray((m/m.max()*255).astype("uint8"))
                        pad = 32
                    if not region.getbbox():
                        passes[key] = "empty mask"
                        continue
                    l,t,r,b = region.getbbox()
                    rect = max(0,l-pad),max(0,t-pad),min(w,r+pad),min(h,b+pad)
                    budget,free = crop_budget(status)
                    report.setdefault("ram_free_gib",{})[key] = round(free,2)
                    if not budget:
                        passes[key] = "low RAM"
                        status(f"{key} skipped · {free:.2f} GiB RAM free")
                        continue
                    crop = image.crop(rect)
                    alpha = region.crop(rect)
                    unit = model.pipeline.compression*model.transformer.config.patch
                    ratio = min(3, budget/math.sqrt(crop.width*crop.height), 1280/max(crop.size))
                    size = tuple(int(d*ratio)//unit*unit for d in crop.size)
                    if min(size)<128:
                        passes[key] = "crop too narrow"
                        del crop,alpha
                        continue
                    multiplier=opts["scale"]*(opts[labels[i]+"Scale"] if kind=="face" else 1)
                    if not multiplier:
                        passes[key]="zero multiplier"
                        del crop,alpha
                        continue
                    prompt = parts[0]+" "+parts[i+1] if parts else p["input_prompt"]
                    if kind=="face" and opts.get("_faceWords"):
                        prompt = opts["_faceWords"][i]+", one person, natural facial detail, matching the original expression and lighting"
                    if batch:
                        jobs.append(dict(side=i,key=key,prompt=prompt,crop=crop,alpha=alpha,rect=rect,
                                         multiplier=multiplier,free=free))
                        continue
                    def hook(a,b,strength):
                        def apply(module,inputs,output):
                            x = inputs[0]
                            output.add_(F.linear(F.linear(x,a.to(x)),b.to(x)),alpha=strength*multiplier)
                        return apply
                    status(f"{key} · {size[0]}×{size[1]} · {free:.2f} GiB RAM free")
                    with ExitStack() as stack:
                        for target,branches in layers.items():
                            for branch in branches:
                                side,pair,*flags=branch
                                face_enabled=flags[0] if flags else True
                                if side==i and (kind!="face" or face_enabled):
                                    stack.callback(modules[target].register_forward_hook(hook(*pair)).remove)
                        out = generate(model,seed=p["seed"],input_prompt=prompt,
                                       width=size[0],height=size[1],sampling_steps=p["sampling_steps"],
                                       input_frames=crop.resize(size,Image.Resampling.LANCZOS),
                                       input_masks=alpha.resize(size).point(lambda v: 255 if v else 0),
                                       denoising_strength=opts[kind],loras_slists=p["loras_slists"],
                                       VAE_tile_size=p["VAE_tile_size"])
                    if out is None or model.pipeline._interrupt:
                        return None
                    patch = Image.fromarray(out[:,0].permute(1,2,0).cpu().numpy())
                    image.paste(patch.resize(crop.size,Image.Resampling.LANCZOS),rect,alpha)
                    after=image.crop(rect)
                    diff=ImageChops.difference(crop,after)
                    changed=int(np.any(np.asarray(diff),axis=2).sum())
                    passes[key] = {"status":"applied" if changed else "unchanged","size":size,"denoise":opts[kind],
                                   "changed_pixels":changed,"multiplier":multiplier,"seconds":round(time.perf_counter()-started,2)}
                    if debug:
                        for suffix,value in (("before",crop),("after",after),("mask",alpha),("diff",diff)):
                            value.save(debug/f"{key}-{suffix}.png")
                    del after,diff
                    del out,patch,crop,alpha,region
                if jobs:
                    if len(jobs)<2 or min(j["free"] for j in jobs)<3:
                        report["batch_fallback"]="insufficient faces or RAM"
                    else:
                        try:
                            status(f"Refining {len(jobs)} faces together")
                            start=time.perf_counter()
                            output=_face_batch(model,jobs,layers,modules,p,opts["face"])
                            if output is None or model.pipeline._interrupt:
                                return None
                            if tuple(output.shape)!=(len(jobs),3,640,640):
                                raise ValueError("Unexpected decoded batch shape")
                            elapsed=round(time.perf_counter()-start,2)
                            for job,tensor in zip(jobs,output):
                                patch=Image.fromarray(tensor.permute(1,2,0).cpu().numpy()).crop(job["content"])
                                crop=job["crop"]
                                image.paste(patch.resize(crop.size,Image.Resampling.LANCZOS),job["rect"],job["alpha"])
                                diff=ImageChops.difference(crop,image.crop(job["rect"]))
                                changed=int(np.any(np.asarray(diff),axis=2).sum())
                                passes[job["key"]]=dict(status="applied" if changed else "unchanged",
                                    size=(640,640),denoise=opts["face"],changed_pixels=changed,multiplier=job["multiplier"])
                            report["face_batch_seconds"]=elapsed
                        except Exception as exc:
                            if model.pipeline._interrupt:
                                return None
                            status(f"Face batch unavailable: {exc}")
                            report["batch_fallback"]=type(exc).__name__
                    if "batch_fallback" in report:
                        from copy import copy
                        retry=copy(route)
                        retry.opts=dict(opts,batchFaces=False)
                        return detail(result,model,generate,p,parts,retry,layers,modules,names)
            status(" · ".join(k+" "+(v if isinstance(v,str) else str(v["changed_pixels"])+" px") for k,v in passes.items() if v!="disabled") or "Masks saved")
        if debug:
            image.save(debug/"output.png")
            (debug/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        return torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(1).contiguous().to(result)
    except Exception as exc:
        if model.pipeline._interrupt:
            return None
        report["detail_error"] = type(exc).__name__
        for key,value in passes.items():
            if isinstance(value,dict):
                passes[key] = "discarded after error"
        status(f"Keeping original image. Detail error: {exc}")
        return result
