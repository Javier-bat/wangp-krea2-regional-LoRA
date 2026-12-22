from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter
import json
import math
import re

from shared.utils.plugins import WAN2GPPlugin
from .characters import EXTRA_LIMIT, read_profile
from .regions import options, box_masks, detail, faces, face_masks, duplicate

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["krea2_raw", "krea2_turbo"]
LAYOUTS = {"hug": .5, "split": .5, "left40": .4, "left60": .6}
MAX_ADAPTERS_PER_SIDE = 4


def folder():
    config = json.loads((ROOT / "wgp_config.json").read_text(encoding="utf-8-sig"))
    return (ROOT / config.get("loras_root", "loras") / "krea2").resolve()


def controls(turbo=True):
    # Each pair occupies one WanGP row. Keep the same column for each person.
    for side in ("left", "right"):
        label = side.title() + " character LoRA"
        yield dict(id="k2_"+side, label=label, name=label, type="text", default="Off")
    for side in ("left", "right"):
        label = side.title() + " strength"
        yield dict(id="k2_"+side+"_strength", name=label, label=label,
                   type="float", min=0, max=2, inc=.05, default=1.0)
    yield dict(id="k2_layout", name="Regional layout", label="Krea regions · "+("Turbo" if turbo else "Raw"),
               type="text", default=json.dumps(dict(layout="hug",method="unified",face=.45,scale=1.,fusion=1.3,
                                                       adapters={"left":[],"right":[]})) if turbo else "hug")


def sides(opts):
    return ("left","center","right") if opts.get("trio") else ("left","right")


def combined(parts):
    markers = "LCR" if len(parts)==4 else "LR"
    return parts[0]+"".join(f" [{tag}] {text}" for tag,text in zip(markers,parts[1:]))


def adapter_specs(cfg, opts=None):
    """Return active regional adapters, preserving the legacy one-per-side fields."""
    opts = opts if opts is not None else options(cfg.get("k2_layout") or "hug")
    stacks = opts.get("adapters", {})
    if not isinstance(stacks, dict):
        raise ValueError("Regional adapters must be stored as a left/right list.")
    result = {}
    for side in sides(opts):
        extra = stacks.get(side.title(), stacks.get(side, []))
        if not isinstance(extra, list) or len(extra) > MAX_ADAPTERS_PER_SIDE:
            raise ValueError(f"Use at most {MAX_ADAPTERS_PER_SIDE} extra LoRA slots per character.")
        primary = opts if side=="center" else cfg
        raw = [{"name": primary.get("k2_"+side, "Off"),
                "strength": primary.get("k2_"+side+"_strength", 1.0), "face": True}]
        raw.extend(extra)
        active, seen = [], set()
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid {side} LoRA entry.")
            name = item.get("name", "Off")
            if name in (None, "", "Off"):
                continue
            if not isinstance(name, str) or len(name) > 1024:
                raise ValueError(f"Invalid {side} LoRA path.")
            low, high = (-EXTRA_LIMIT, EXTRA_LIMIT) if index else (0, 2)
            raw_strength = item.get("strength", 1.0)
            try:
                strength = float(raw_strength)
            except (TypeError, ValueError, OverflowError):
                strength = math.nan
            if isinstance(raw_strength, bool) or not low <= strength <= high:
                raise ValueError(f"{side.title()} LoRA #{index+1} strength must be between {low} and {high}.")
            if strength == 0:
                continue
            if "face" in item and not isinstance(item["face"], bool):
                raise ValueError(f"{side.title()} face refinement setting must be on or off.")
            key = name.replace("\\", "/").casefold()
            if key in seen:
                raise ValueError(f"Remove the duplicate LoRA from the {side} character.")
            seen.add(key)
            active.append({"name": name, "strength": strength, "primary": index == 0,
                           "face": item.get("face", False)})
        if len(active) > MAX_ADAPTERS_PER_SIDE:
            raise ValueError(f"Use at most {MAX_ADAPTERS_PER_SIDE} active LoRAs per character.")
        result[side] = active
    return result


def masks(h, w, layout, device, dtype):
    import torch
    x = (torch.arange(w, device=device) + .5) / w
    y = (torch.arange(h, device=device)[:, None] + .5) / h
    scale = 1 - .75 * ((y - .43) / .27).clamp(0, 1) if layout == "hug" else torch.ones_like(y)
    distance = (LAYOUTS[layout] - x) / .065
    return [(scale * (distance * sign).clamp(0, 1)).reshape(-1, 1).to(dtype) for sign in (1, -1)]


def load_pairs(root, name, strength, modules, transformer, model_type):
    from mmgp.safetensors2 import torch_load_file
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".safetensors":
        raise ValueError("Select a local Krea 2 safetensors file.")
    if not math.isfinite(strength) or not -EXTRA_LIMIT <= strength <= EXTRA_LIMIT:
        raise ValueError("Regional strength must be between -10 and 10.")
    sd = torch_load_file(str(path), device="cpu", writable_tensors=False)
    convert = getattr(transformer, "preprocess_loras", None)
    if not callable(convert):
        raise ValueError("Update Wan2GP to a build with Krea 2 LoRA preprocessing.")
    sd = convert(model_type, sd)
    if any(key.endswith(".dora_scale") for key in sd):
        raise ValueError("Regional DoRA scaling is unsupported. Select a standard LoRA.")
    pairs = {}
    skipped = 0
    for key, a in sd.items():
        suffix = next((s for s in (".lora_A.weight", ".lora_down.weight") if key.endswith(s)), None)
        if not suffix:
            continue
        prefix = key[:-len(suffix)]
        target = prefix.removeprefix("base_model.model.").removeprefix("model.").removeprefix("diffusion_model.").removeprefix("transformer.")
        if not target.startswith(("blocks.", "txtfusion.")):
            skipped += 1
            continue
        b = sd.get(prefix + (".lora_B.weight" if "lora_A" in suffix else ".lora_up.weight"))
        if b is None:
            raise ValueError("Missing LoRA output matrix for " + target)
        module = modules.get(target)
        if module is None or a.ndim != 2 or b.shape != (module.out_features, a.shape[0]) or a.shape[1] != module.in_features:
            raise ValueError("Incompatible Krea 2 layer: " + target)
        alpha = float(sd.get(prefix + ".alpha", a.shape[0]))
        pairs[target] = (a, b, strength * alpha / a.shape[0])
    if not pairs:
        raise ValueError("No supported Krea 2 blocks in " + name)
    print(f"[Krea Regions] {name}: {len(pairs)} regional pairs, {skipped} global pairs skipped", flush=True)
    return pairs


def split_prompt(prompt, cfg):
    if cfg.get("trio"):
        fields = [cfg.get("k2_"+side+"_prompt") or "" for side in sides(cfg)]
        if any(tag in prompt for tag in ("[L]","[C]","[R]")):
            if re.findall(r"\[([LCR])\]",prompt)!=list("LCR"):
                raise ValueError("Use [L] then [C] then [R] once per request.")
            prompt,*fields=re.split(r"\[[LCR]\]",prompt)
        elif not any(fields):
            return None
        parts=[t.strip() for t in (prompt,*fields)]
        if not all(parts):
            raise ValueError("Fill the shared scene and all three character prompts.")
        return parts
    if "[C]" in prompt:
        raise ValueError("Add a center character before using [C].")
    fields = [(cfg.get("k2_"+side+"_prompt") or "").strip() for side in ("left", "right")]
    if "[L]" in prompt or "[R]" in prompt:
        if prompt.count("[L]") != 1 or prompt.count("[R]") != 1 or prompt.index("[L]") > prompt.index("[R]"):
            raise ValueError("Use one [L] followed by one [R] in the main prompt.")
        prompt, rest = prompt.split("[L]")
        fields = rest.split("[R]")
    elif not any(fields):
        return None
    if not all(t.strip() for t in [prompt, *fields]):
        raise ValueError("Fill the shared scene and both character prompts.")
    return [prompt.strip(), *[t.strip() for t in fields]]


def route_prompts(parts, opts, cfg, report, enhance=None):
    mode = opts.get("smartRouting")
    smart = mode is True or mode in ("smart", "ai")
    if not parts or not (smart or opts.get("soloFace")):
        return parts
    common = parts[0].strip()
    words, descriptions = [], []
    for side, text in zip(sides(opts), parts[1:]):
        name = (opts if side=="center" else cfg).get("k2_"+side, "Off")
        entry = opts.get(side+"Trigger") or {}
        word = ""
        if isinstance(entry, dict) and entry.get("name")==name:
            word = entry.get("word")
        elif name and name != "Off":
            root = folder()
            path = (root/name).resolve()
            if path.is_relative_to(root) and path.suffix.lower()==".safetensors" and path.is_file():
                word = read_profile(path).get("trigger")
        word = word.strip() if isinstance(word,str) else ""
        pattern = rf"(?:(?:on|in) the {side},?\s+)?({re.escape(word)})(?:[.,:;]?\s+(.*)|[.,:;]?)"
        match = re.fullmatch(pattern,text.strip(),re.I|re.S) if word else None
        if not match:
            marker = "["+side[0].upper()+"]"
            reason = (f'{marker} must start with {word!r}' if word else
                      f'Set the {side} trigger in the character panel')
            report["prompt_routing"] = "unchanged: "+reason
            print("[Krea Regions]",report["prompt_routing"])
            return parts
        words.append(match.group(1))
        desc = re.sub(rf"^(?:on|in) the {side}\b[, ]*", "", (match.group(2) or "").strip(), flags=re.I)
        if desc:
            descriptions.append(f"Person in the center: {desc}" if side=="center" else f"Person on the {side}: {desc}")
    if opts.get("soloFace"):
        opts["_faceWords"] = words
        report["individual_face_prompt"] = True
    if smart:
        for desc in descriptions:
            common += (" " if common.endswith((".", "!", "?")) else ". ")+desc
        report["prompt_routing"] = "shared descriptions" if descriptions else "already split"
        if mode == "ai":
            from .routing_ai import rewrite
            common, report["prompt_routing"] = rewrite(common, words, enhance)
        return [common,*words]
    return parts


def processed_parts(prompt, opts, cfg, report, enhance=None):
    if opts.get("trio"):
        cfg={**cfg,**opts}
    parts = route_prompts(split_prompt(prompt,cfg),opts,cfg,report,enhance)
    if parts and opts["layout"]=="boxes" and opts.get("framing"):
        parts=list(parts)
        for i,(l,t,r,b) in enumerate(opts["boxes"]):
            horizontal="left" if l+r<.8 else "right" if l+r>1.2 else "center"
            framing="distant full figure" if b-t<.45 else "medium distance" if b-t<.76 else "foreground"
            parts[i+1]+=f" Positioned at the {horizontal}, {framing}."
        report["framing"]=True
    if parts and opts.get("smartRouting") in (True,"smart","ai"):
        report["processed_prompt"] = dict(zip(("shared",*sides(opts)),parts))
        report["processed_prompt"]["combined"] = combined(parts)
    return parts


def unified_edges(encoder, parts):
    ids = [encoder.tokenizer(encoder.prompt_template_encode_prefix+" ".join(parts[:i]))["input_ids"]
           for i in range(1,len(parts)+1)]
    if any(ids[-1][:len(x)] != x for x in ids):
        raise ValueError("Separate the scene and character descriptions with punctuation.")
    edges = [len(x)-encoder.prompt_template_encode_start_idx for x in ids]
    if edges[-1]+encoder.prompt_template_encode_suffix_start_idx > encoder.max_length:
        raise ValueError("Shorten the combined scene and character prompts.")
    return edges


def fusion_hook(target, branches, edges, fusion):
    import torch.nn.functional as F
    layerwise = ".layerwise_blocks." in target
    # The projector sees [batch, tokens, hidden, text_layers] before squeeze.
    expected_ndim = 4 if target == "txtfusion.projector" else 3
    def project(module, inputs, output):
        x = inputs[0]
        if x.ndim != expected_ndim or x.shape[0 if layerwise else 1] < edges[-1]:
            raise ValueError(f"Unexpected Krea 2 text shape for Unified Regional at {target}: "
                             f"got {tuple(x.shape)}, expected {expected_ndim} dimensions "
                             f"and at least {edges[-1]} tokens.")
        for side,(a,b,w),divisor,_face in branches:
            tokens = slice(edges[side], edges[side+1])
            # Layerwise blocks flatten batch and token dimensions.
            region = tokens if layerwise else (slice(None),tokens)
            output[region].add_(F.linear(F.linear(x[region],a.to(x)),b.to(x)),
                                alpha=w*fusion/divisor)
    return project


class BiasUnavailable(Exception):
    pass


def grouped_attention(q, k, v, groups, boost=0, biases=None):
    """Each query reads only the permitted K/V rows. No square attention mask."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import sdpa_kernel, SDPBackend
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    repeat = q.size(1) // k.size(1)
    for group_id, (qi, ki) in enumerate(groups):
        if not qi.numel():
            continue
        bias = None
        if boost and biases[group_id] is not None:
            # A broadcast row, padded for efficient SDPA alignment.
            bias = q.new_zeros(1,1,1,((len(ki)+7)//8)*8)[...,:len(ki)]
            bias.copy_(biases[group_id]).mul_(boost)
        # Explicit GQA expansion lets Windows use memory-efficient SDPA.
        # Bound the working set for large canvases.
        stride = max(1, min(k.size(1), 32_000_000 // (repeat*k.size(2)*k.size(3))))
        for j in range(0, k.size(1), stride):
            heads = slice(j*repeat, (j+stride)*repeat)
            def select(t):
                part = t[:, j:j+stride].index_select(2, ki)
                return part.repeat_interleave(repeat, 1) if repeat > 1 else part
            query = q[:, heads].index_select(2, qi)
            keys, values = select(k), select(v)
            if q.is_cuda:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                    try:
                        y = scaled_dot_product_attention(query, keys, values, attn_mask=bias)
                    except RuntimeError as exc:
                        if bias is None or not any(s in str(exc).lower() for s in
                                                   ("no available kernel", "no viable backend", "not supported")):
                            raise
                        raise BiasUnavailable from exc
            else:
                y = scaled_dot_product_attention(query, keys, values, attn_mask=bias)
            out[:, heads].index_copy_(2, qi, y)
            del keys, values, query, y
    return out.transpose(1, 2).flatten(2)


class Routing:
    def __init__(self, h, w, cfg, device, steps):
        import torch
        self.h, self.w = h, w
        self.opts = options(cfg.get("k2_layout") or "hug")
        layout = self.opts["layout"]
        self.base = (box_masks(h,w,self.opts,device) if layout == "boxes"
                     else masks(h,w,layout,device,torch.bfloat16))
        if self.opts.get("trio") and layout=="split":
            x=(torch.arange(w,device=device)+.5)/w
            self.base=[((1/6-(x-(i+.5)/3).abs())/.045).clamp(0,1).repeat(h).reshape(-1,1).bfloat16()
                       for i in range(3)]
        self.mode = cfg.get("k2_mode", "adaptive")
        self.steps = steps
        self.step = 0
        self.lengths = None
        self.score = None
        self.offset = 0
        self.weights = self.base
        self.text_side = 0
        self.individual = None
        self.report = {"version":"0.7.1", "adaptive":False, "boost":False, "finish":False}
        self.split = LAYOUTS.get(layout)

    def configure(self, lengths, suffix=0):
        import torch
        self.lengths = lengths
        device = self.base[0].device
        self.text = torch.repeat_interleave(torch.arange(3, device=device),
                                            torch.tensor(lengths, device=device), output_size=sum(lengths))
        if suffix:
            self.text = torch.nn.functional.pad(self.text,(0,suffix))
        self.update(self.base)

    def update(self, spatial):
        import torch
        self.weights = [torch.cat(((self.text == i+1)[:, None].to(m), m)) for i,m in enumerate(spatial)]
        self.strong = [m[:,0] > .65 for m in self.weights]
        side = torch.where(self.weights[0][:,0] > 0, 1, torch.where(self.weights[1][:,0] > 0, 2, 0))
        self.groups = {}
        self.biases = {}
        for early in (True, False):
            groups = []
            biases = []
            for i in range(3):
                own = side == i
                allowed = torch.ones_like(own)
                if i:
                    allowed[:len(self.text)] = self.text != 3-i
                for hard in ([False, True] if early and i else [False]):
                    rows = own
                    keys = allowed
                    if early and i:
                        rows = own & (self.strong[i-1] == hard)
                        if hard:
                            keys = allowed & ~self.strong[2-i]
                    parts = [rows]
                    if i and self.opts["boost"]:
                        image = rows.clone()
                        image[:len(self.text)] = False
                        parts = [rows & ~image, image]
                    for part_index, part in enumerate(parts):
                        if part.any():
                            groups.append((part.nonzero().flatten(), keys.nonzero().flatten()))
                            bias = None
                            if part_index == 1:
                                bias = torch.zeros_like(keys)
                                bias[:len(self.text)] = self.text == i
                                bias = bias[keys]
                            biases.append(bias)
            self.groups[early] = groups
            self.biases[early] = biases

    def observe(self, q, key):
        # Estimate prompt affinity from a few heads. Keep the split as a prior
        # so an ambiguous token cannot swap the two subjects.
        import torch
        import torch.nn.functional as F
        n = len(self.text)
        a, b, c = self.lengths
        ratio = q.shape[1] // key.shape[1]
        query = q[0, ::ratio, n:]
        left = key[0,:,a:a+b].mean(1)
        right = key[0,:,a+b:a+b+c].mean(1)
        diff = (query * (left-right)[:,None,:]).float().mean((0,2))
        self.score = diff if self.score is None else self.score + diff

    def adapt(self):
        import torch
        import torch.nn.functional as F
        if self.score is None:
            return
        s = F.avg_pool2d(self.score.view(1,1,self.h,self.w), 3, 1, 1, count_include_pad=False).flatten()
        s = ((s-s.mean()) / s.std(unbiased=False).clamp_min(1e-6)).clamp(-2,2)
        x = (torch.arange(self.w, device=s.device)+.5)/self.w
        shift = .085*s
        feather = .065
        if self.mode in ("safe","protected"):
            shift = (shift*self.opts["adapt"]).clamp(-self.opts["shift"],self.opts["shift"])
            feather = max(.001,self.opts["smooth"])
        distance = (self.split-x).repeat(self.h) + shift
        self.report["max_shift_pct"] = round(float(shift.abs().max())*100,2)
        scale = torch.maximum(*self.base).view(self.h,self.w).amax(1,keepdim=True)
        self.update([(scale * (sign*distance.view(self.h,self.w)/feather).clamp(0,1)).reshape(-1,1).to(self.base[0])
                     for sign in (1,-1)])
        self.score = None
        self.report["adaptive"] = True
        print("[Krea Regions] Adapted boundary from spatial attention.")

    def hook(self, branches, text_layer):
        import torch.nn.functional as F
        def apply(module, inputs, output):
            x = inputs[0]
            for side, (a,b,weight) in branches:
                if text_layer and self.text_side != side+1:
                    continue
                if not weight or (self.individual is not None and side != self.individual):
                    continue
                a,b = a.to(x),b.to(x)
                if text_layer:
                    output.add_(F.linear(F.linear(x,a),b), alpha=weight)
                else:
                    mask = self.weights[side]
                    start = self.offset + len(mask) - self.sequence
                    for pos in range(max(0,-start), x.shape[1], 2048):
                        chunk = x[:,pos:pos+2048]
                        delta = F.linear(F.linear(chunk,a),b)
                        output[:,pos:pos+2048].addcmul_(delta, mask[start+pos:start+pos+chunk.shape[1]], value=weight)
                        del delta
            return output
        return apply


def attention(self, qkv, freqs=None, mask=None, txt_len=None, NAG=None, **kwargs):
    from models.krea2 import krea2_mmdit as k
    if NAG is not None:
        raise ValueError("Disable NAG for regional Krea 2.")
    x = qkv.pop() if isinstance(qkv, list) else qkv
    route, index = self._routing
    route.sequence, route.offset = x.shape[1], 0
    q, key, v = self.qknorm([proj(x).unflatten(-1, (-1, self.headdim)).transpose(1, 2)
                              for proj in (self.wq, self.wk, self.wv)])
    if freqs is not None:
        q, key = k.ropeapply(q, key, freqs)
    if index >= 0 and route.lengths:
        if index == 0 and route.individual is None:
            route.step += 1
            if route.step == 3:
                route.adapt()
        if route.split is not None and route.individual is None and route.mode != "fixed" and route.step <= 2 and index in (6, 12, 18):
            route.observe(q,key)
        early = 1 < route.step <= route.steps//2 or (route.mode == "finish" and route.step > route.steps-2)
        if route.individual is None:
            boost = route.opts["boost"] * max(0, 1 - 2*(route.step-1)/route.steps)
            try:
                out = grouped_attention(q,key,v,route.groups[early],boost,route.biases[early])
                if boost:
                    route.report["boost"] = True
            except BiasUnavailable:
                route.opts["boost"] = 0
                route.report["boost_fallback"] = True
                print("[Krea Regions] SDPA bias unavailable. Continuing without attention boost.")
            if boost and not route.opts["boost"]:
                out = grouped_attention(q,key,v,route.groups[early])
        else:
            out = grouped_attention(q,key,v,route.solo_groups[route.individual])
    else:
        out = k.attention([q, key, v], mask=mask, gqa=self.gqa, txt_len=txt_len)
    del q, key, v
    return self.wo(out.mul_(self.gate(x).sigmoid_()))


def mlp(self, x_list, residual=None, gate=None):
    import torch.nn.functional as F
    x = x_list.pop()
    route, index = self._routing
    route.sequence = x.shape[1]
    target = residual if residual is not None else x
    for i in range(0,x.shape[1],1024):
        route.offset = i
        part = x[:,i:i+1024]
        out = self.down(F.silu(self.gate(part), inplace=True).mul_(self.up(part)))
        chunk = target[:,i:i+1024]
        if residual is None:
            chunk.copy_(out)
        elif gate is None:
            chunk.add_(out)
        else:
            chunk.addcmul_(out,gate)
    route.offset = 0
    return target


def bind(stack, module, method, name="forward"):
    if name in vars(module):
        stack.callback(setattr, module, name, getattr(module,name))
    else:
        stack.callback(delattr, module, name)
    setattr(module, name, method.__get__(module))


def separate_context(stack, model, parts, route):
    import torch
    encode = model.pipeline._encode_prompts
    prepare = model.transformer.prepare_context

    def encode_parts(self, prompts, device, dtype, images=None):
        # Qwen is causal. Reuse the shared prefix once, then retain only the
        # local continuation of each independent encode and one assistant suffix.
        encoder = self.encoder
        prefix = encoder.prompt_template_encode_prefix
        suffix = encoder.prompt_template_encode_suffix_start_idx
        common = parts[0].rstrip()
        size = len(encoder.tokenizer(prefix+common)["input_ids"]) - encoder.prompt_template_encode_start_idx
        # Wan2GP now groups prompt batches. Older pipelines pass a flat list.
        batched = bool(prompts) and isinstance(prompts[0], (list, tuple))
        batches = prompts if batched else [prompts]
        messages = []
        for part in parts[1:]:
            message = common+" "+part
            if len(encoder.tokenizer(prefix+message)["input_ids"]) > encoder.max_length+encoder.prompt_template_encode_start_idx-suffix:
                raise ValueError("Shorten the shared or character prompt.")
            messages.append(message)
        if batched:
            encoded = encode([[message] for message in messages], device, dtype)
            if encoded is None:
                return None
        else:
            encoded = (encode([message], device, dtype) for message in messages)
        pieces = []
        for data, valid in encoded:
            if data is None:
                return None if batched else (None, None)
            packed = data[:,valid[0]]
            if not pieces:
                pieces.append(packed[:,:size])
            pieces.append(packed[:,size:-suffix])
            del data
        route.configure([x.size(1) for x in pieces],suffix)
        context = torch.cat([*pieces,packed[:,-suffix:]],1)
        results = [(context.expand(len(batch),-1,-1,-1), None) for batch in batches]
        return results if batched else results[0]

    def prepare_parts(self, context, mask=None, output_len=None):
        data = context.pop() if isinstance(context,list) else context
        results = []
        try:
            for i,part in enumerate(data[:,:sum(route.lengths)].split(route.lengths,1)):
                route.text_side = i
                local = torch.cat([data[:,:route.lengths[0]],part,data[:,sum(route.lengths):]],1) if i else torch.cat([part,data[:,sum(route.lengths):]],1)
                value = prepare([local],None)
                if value is None:
                    return None
                if i == 0:
                    tail = value[:,route.lengths[0]:]
                start = route.lengths[0] if i else 0
                results.append(value[:,start:start+part.size(1)])
            return torch.cat([*results,tail],1)
        finally:
            route.text_side = 0
    bind(stack, model.pipeline, encode_parts, "_encode_prompts")
    bind(stack, model.transformer, prepare_parts, "prepare_context")


def individual_finish(stack, transformer, route):
    """Blend two isolated predictions into the final shared latent update."""
    import torch
    forward = transformer.forward

    def refine(self, *args, **kwargs):
        result = forward(*args, **kwargs)
        if result is None or route.step != route.steps:
            return result
        print("[Krea Regions] Refining each character separately.")
        n = len(route.text)
        tokens = torch.arange(n+route.h*route.w,device=result.device)
        route.solo_groups = []
        for side in (0,1):
            keep = torch.ones_like(tokens,dtype=torch.bool)
            keep[:n] = route.text != 2-side
            route.solo_groups.append([(tokens,tokens[keep])])
        try:
            for side in (0,1):
                if getattr(self,"_interrupt",False):
                    return None
                route.individual = side
                prediction = forward(*args, **kwargs)
                if prediction is None:
                    return None
                result.lerp_(prediction, route.weights[side][n:].to(result)*.75)
                del prediction
            route.report["finish"] = True
        finally:
            route.individual = None
        return result
    bind(stack,transformer,refine)


def protected_callback(model,route,callback,names,stack):
    import torch
    import numpy as np
    from PIL import Image
    first=max(3,route.steps//2)
    retry=max(first+1,3*route.steps//4)
    pending={i for i,side in enumerate(sides(route.opts))
             if names[i] not in (None,"","Off") and route.opts.get(side+"Face")!="skip"}
    protected=[None]*len(names)
    attempted=set()
    from models.krea2.krea2_main import _timesteps
    from einops import rearrange
    times=_timesteps(route.h*route.w,route.steps,0,1,"cpu",mu=1.15)
    clean=None
    def estimate(module,inputs,kwargs,velocity):
        nonlocal clean
        if not route.lengths:
            route.step+=1
        if pending and route.step in (first,retry) and velocity is not None and "img" in kwargs:
            tokens=kwargs["img"][:,-velocity.shape[1]:]
            patch=model.transformer.config.patch
            clean=rearrange(tokens-times[route.step-1]*velocity,
                            "b (h w) (c p q) -> b c (h p) (w q)",h=route.h,w=route.w,p=patch,q=patch)
    stack.callback(model.transformer.register_forward_hook(estimate,with_kwargs=True).remove)
    def run(step,latent,*args,**kwargs):
        nonlocal clean
        if (latent is not None and pending and route.step in (first,retry)
                and route.step not in attempted and route.step<route.steps and not model.pipeline._interrupt):
            attempted.add(route.step)
            threshold=route.opts["firstConfidence" if route.step==first else "retryConfidence"]
            summary=route.report.setdefault("protection",{"attempts":[]})
            info={"step":route.step,"requested_threshold":threshold}
            summary["attempts"].append(info)
            try:
                sample=clean if clean is not None else latent[:,:1].transpose(0,1)
                info["source"]="x0" if clean is not None else "latent"
                clean=None
                pixels=model.pipeline._decode_latents_to_cpu_uint8(sample)
                image=Image.fromarray(pixels[0].permute(1,2,0).cpu().numpy())
                priors=[np.asarray(Image.fromarray(m.view(route.h,route.w).float().cpu().numpy()).resize(image.size))
                        for m in route.base]
                detected=faces(image,priors,route.opts,info,threshold)
                if route.report.get("autoComposition") and (info["valid_face_count"] != len(names) or
                        info["ambiguous"] or info.get("conflict") or not all(detected[i] for i in pending)):
                    info["skipped"]=f"Need {len(names)} uniquely assigned faces"
                    detected=[None]*len(names)
                boxes=protected.copy()
                for i in pending:
                    if detected[i] and not any(other and duplicate(detected[i],other) for other in protected):
                        boxes[i]=detected[i]
                if boxes!=protected:
                    masks=[torch.as_tensor(np.array(Image.fromarray(m).resize((route.w,route.h))),
                                           device=sample.device).reshape(-1,1).clamp(0,1)
                           for m in face_masks(boxes,*image.size)]
                    weights=[m[-route.h*route.w:] for m in route.weights]
                    def others(values,i):
                        rest=[v for j,v in enumerate(values) if i!=j]
                        return rest[0] if len(rest)==1 else torch.maximum(*rest)
                    corrected=[torch.maximum(m*(1-others(masks,i)),masks[i]) for i,m in enumerate(weights)]
                    spatial=[torch.where(m>others(corrected,i),m,0).to(weights[i]) for i,m in enumerate(corrected)]
                    if route.lengths:
                        route.update(spatial)
                    else:
                        route.weights=spatial
                    protected[:]=boxes
                    pending.difference_update(i for i,box in enumerate(boxes) if box)
                    info["applied_at_step"]=route.step
                    summary["applied_at_step"]=route.step
                summary["assigned"]=protected.copy()
                info["protected"]=protected.copy()
                print(f"[Krea Regions] Face Protected step {route.step}: {sum(map(bool,protected))} protected, threshold {info['threshold']}",flush=True)
            except Exception as exc:
                info["error"]=type(exc).__name__
                print(f"[Krea Regions] Intermediate face protection skipped: {exc}")
        if callback:
            return callback(step,latent,*args,**kwargs)
    return run


def staging_budget(free_bytes, adapter_bytes):
    # Keep 5 GiB for the native pipeline. Only grow if the whole stack fits.
    room = max(0, free_bytes - 5 * 2**30)
    cap = 768 if adapter_bytes <= min(room, 768 * 2**20) else 512
    return min(room, cap * 2**20)


def install():
    from models.krea2.krea2_main import model_factory
    original = model_factory.generate
    if getattr(original, "_regional", False):
        return

    @wraps(original)
    def generate(self, *args, **kwargs):
        cfg = kwargs.get("custom_settings") or {}
        if self.base_model_type not in MODELS:
            return original(self, *args, **kwargs)
        started = perf_counter()
        adapter_options = options(cfg.get("k2_layout") or "hug")
        adapters = adapter_specs(cfg, adapter_options)
        names = [entries[0]["name"] if entries else "Off"
                 for entries in adapters.values()]
        if not any(adapters.values()):
            return original(self, *args, **kwargs)
        import inspect
        import torch
        params = inspect.signature(original).bind(self, *args, **kwargs)
        params.apply_defaults()
        p = params.arguments
        if float(p["NAG_scale"]) > 1:
            raise ValueError("Disable NAG for regional Krea 2.")
        align = self.pipeline.compression * self.transformer.config.patch
        h, w = (int(p[k]) // align for k in ("height", "width"))
        if self.base_model_type == "krea2_turbo":
            # Older queued tasks and API clients may still supply separate keys.
            packed = adapter_options
            cfg = dict(cfg)
            for key in ("k2_left_prompt","k2_right_prompt","k2_mode"):
                if key in packed:
                    cfg[key] = packed[key]
        if self.base_model_type != "krea2_turbo" and split_prompt(p["input_prompt"], cfg):
            raise ValueError("Independent character prompts require Krea 2 Turbo.")
        route = Routing(h,w,cfg,self.pipeline.runtime_device,p["sampling_steps"])
        route.opts.pop("_faceWords",None)
        parts = processed_parts(p["input_prompt"],route.opts,cfg,route.report)
        unified = self.base_model_type=="krea2_turbo" and route.opts.get("method")=="unified"
        if route.opts.get("trio"):
            route.report["characters"]=3
            if self.base_model_type=="krea2_turbo" and (not unified or not parts):
                raise ValueError("Three characters require Unified Regional with three prompts or [L] [C] [R].")
        if unified:
            if not parts:
                raise ValueError("Unified Regional needs both character prompts or [L] and [R]. Use Classic for spatial-only LoRAs.")
            if int(p["batch_size"])!=1:
                raise ValueError("Unified Regional requires batch size 1. Queue multiple prompts instead.")
            edges = unified_edges(self.pipeline.encoder,parts)
            fusion = float(route.opts.get("fusion",1.3))
            if not 0 <= fusion <= 3:
                raise ValueError("Text Fusion Strength must be between 0 and 3.")
            p["input_prompt"]=" ".join(parts)
            route.opts["boost"]=0
        route.report["method"]="unified" if unified else "classic"
        if unified:
            route.report.update(fusion=fusion,token_edges=edges)
        modules = dict(self.transformer.named_modules())
        with ExitStack() as stack:
            hooks = stack.enter_context(ExitStack())
            auto = unified and route.opts.get("autoComposition") and route.steps >= 4 and p.get("input_frames") is None
            if auto:
                route.report["autoComposition"]=True
            if auto or (parts and not unified and route.mode=="protected" and route.steps>=4 and int(p["batch_size"])==1):
                p["callback"]=protected_callback(self,route,p["callback"],names,hooks)
            if parts and not unified:
                separate_context(hooks,self,parts,route)
                if route.mode == "finish":
                    individual_finish(hooks,self.transformer,route)
            layers = {}
            root = folder()
            loading = perf_counter()
            shared = {}
            for i,side in enumerate(adapters):
                count = 0
                for spec in adapters[side]:
                    # Preserve 0.5.2 identity fusion. Extras keep their signed spatial scale.
                    divisor = spec["strength"] if spec["primary"] else 1.0
                    before = count
                    key = (root/spec["name"]).resolve()
                    if key not in shared:
                        shared[key] = load_pairs(root,spec["name"],1.0,modules,
                                                 self.transformer,self.base_model_type)
                    for target,(a,b,scale) in shared[key].items():
                        pair = (a,b,scale*spec["strength"])
                        if target.startswith("txtfusion.") and not parts:
                            continue
                        layers.setdefault(target, []).append((i,pair,divisor,spec["face"]))
                        count += 1
                    if count == before:
                        raise ValueError("No active regional projections for " + spec["name"])
                if not count:
                    continue
                print(f"[Krea Regions] {side}: {count} active projections.")
                route.report[side+"_projections"] = count
                route.report[side+"_adapters"] = len(adapters[side])
                route.report[side+"_strengths"] = [a["strength"] for a in adapters[side]]
            # Stage once if there is headroom. In particular, do not upload
            # both MLP adapters again for every chunk of the same projection.
            device = self.pipeline.runtime_device
            staging = perf_counter()
            unique = {(id(a),id(b)):(a.numel()+b.numel())*2 for pairs in layers.values()
                      for _,(a,b,_),_,_ in pairs}
            size = sum(unique.values())
            route.report["unique_adapters"] = len(shared)
            staged = {}
            if size and device.type=="cuda":
                budget=staging_budget(torch.cuda.mem_get_info(device)[0],size)
                route.report["budget_mib"]=round(budget/2**20,1)
                used=0
                for target in sorted(layers,key=lambda t: ("mlp" not in t,t)):
                    if size>budget and target.startswith("txtfusion."):
                        continue
                    for k,(side,(a,b,weight),divisor,face) in enumerate(layers[target]):
                        key = (id(a),id(b))
                        if key not in staged:
                            cost = unique[key]
                            if cost+used>budget:
                                continue
                            staged[key] = a.to(device,torch.bfloat16),b.to(device,torch.bfloat16)
                            used += cost
                        layers[target][k]=(side,(*staged[key],weight),divisor,face)
                route.report["staged_mib"]=round(used/2**20,1)
                route.report["adapter_mib"]=round(size/2**20,1)
                print(f"[Krea Regions] Staged {used/2**20:.0f} of {size/2**20:.0f} MiB on GPU.",flush=True)
            shared.clear()
            staged.clear()
            setup = perf_counter()
            for target,branches in layers.items():
                text_layer=target.startswith("txtfusion.")
                if unified and text_layer:
                    fn=fusion_hook(target,branches,edges,fusion)
                else:
                    fn=route.hook([(side,pair) for side,pair,_,_ in branches],text_layer)
                handle = modules[target].register_forward_hook(fn)
                hooks.callback(handle.remove)
            blocks = list(enumerate(self.transformer.blocks))
            if parts:
                blocks.extend((-1,b) for b in self.transformer.txtfusion.layerwise_blocks)
                blocks.extend((-1,b) for b in self.transformer.txtfusion.refiner_blocks)
            active_mode="Unified Regional" if unified else route.mode if parts else "spatial only"
            print(f"[Krea Regions] {len(layers)} projections active, mode {active_mode}", flush=True)
            for index,block in blocks:
                for module,method in ((block.attn,attention),(block.mlp,mlp)):
                    module._routing = route,index
                    lifetime=stack if unified and index<0 else hooks
                    lifetime.callback(delattr,module,"_routing")
                    bind(lifetime,module,method)
            sampling = perf_counter()
            result = original(*params.args,**params.kwargs)
            finishing = perf_counter()
            hooks.close()
            if result is None:
                return None
            # Keep the spatial weights for crops, release only per-step routing data.
            for attr in ("groups","biases","solo_groups","strong","score","text","base"):
                vars(route).pop(attr,None)
            if self.base_model_type == "krea2_turbo":
                detail_layers={target:[(side,pair,face) for side,pair,_,face in branches]
                               for target,branches in layers.items()}
                result = detail(result,self,original,p,parts,route,detail_layers,modules,names)
                if result is not None and cfg.get("_k2_ticket"):
                    from .composition import publish
                    publish(kwargs["custom_settings"].pop("_k2_ticket"),result,route.opts)
                    route.report["fastPreview"]=True
            if result is None:
                return None
            end = perf_counter()
            marks = (started,loading,staging,setup,sampling,finishing,end)
            phases = ("prepare","load_adapters","stage","hooks","base_pipeline","finish")
            route.report["seconds"] = {phase:round(b-a,3) for phase,a,b in zip(phases,marks,marks[1:])}
            route.report["seconds"]["total"] = round(end-started,3)
            from .composition import record_performance
            record_performance(route.report,p["width"],p["height"],p["sampling_steps"])
            print("[Krea Regions] Summary",json.dumps({k:v for k,v in route.report.items() if k!="processed_prompt"}),flush=True)
            if callable(p.get("set_progress_status")):
                return {"x":result,"overridden_inputs":{"k2_execution":route.report}}
            return result
    generate._regional = True
    model_factory.generate = generate


class Regional(WAN2GPPlugin):
    def post_ui_setup(self, components):
        from .composition import bind_preview
        if not getattr(self,"preview_bound",False) and components.get("tab_id")=="generate":
            self.preview_bound=True
            bind_preview(self,components)

    def setup_ui(self):
        from .characters import character_app
        from .composition import preview_app, COMPONENTS
        for key in COMPONENTS:
            self.request_component(key)
        self.request_global("get_state_model_type")
        self.register_web_app("/krea_regions", lambda: preview_app(character_app(folder)))
        js = Path(__file__).with_name("editor.js").read_text(encoding="utf-8")
        manager = Path(__file__).with_name("characters.js").read_text(encoding="utf-8")
        self.add_custom_js(js.replace("/* CHARACTER_MANAGER */", manager))
        self.register_custom_settings("krea2_raw", list(controls(False)))
        self.register_custom_settings("krea2_turbo", list(controls()))
        install()

