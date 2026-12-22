"""Queue one native Turbo draft and hand its canvas back to the requesting editor."""
import base64
import inspect
import io
import json
import secrets
import threading
import time
import weakref

from .regions import faces, options

COMPONENTS = ("tab_id", "gen_inputs", "seed", "model_choice", "prompt_enhancer_row",
              "wizard_prompt_activated_var", "wizard_variables_var", "wizard_prompt", "prompt_vars")
_results = {}
_queued = {}
_latest = {}
_lock = threading.Lock()


def _expire():
    for key, (expires, _) in list(_results.items()):
        if expires <= time.monotonic():
            del _results[key]
            _queued.pop(key,None)


def record_performance(report, width, height, steps):
    values = dict(width=int(width), height=int(height), steps=int(steps),
                  characters=report.get("characters", 2), seconds=dict(report["seconds"]))
    for key in ("unique_adapters", "budget_mib", "staged_mib", "adapter_mib"):
        if key in report:
            values[key] = report[key]
    with _lock:
        _latest.clear()
        _latest.update(values)


def preview_app(app):
    from fastapi.responses import JSONResponse

    @app.get("/performance")
    def performance():
        with _lock:
            return JSONResponse(dict(_latest), headers={"Cache-Control": "no-store"})

    @app.get("/draft/{ticket}")
    def draft(ticket: str):
        with _lock:
            _expire()
            entry = _results.get(ticket)
            if entry and not entry[1] and ticket in _queued:
                service,task_id=_queued[ticket]
                host=service()
                if host and not any(t.get("id")==task_id for t in host._state["gen"]["queue"]):
                    entry=(0,{"error":"Preview stopped or failed. Check the WanGP log."})
            if entry and entry[1]:
                del _results[ticket]
                _queued.pop(ticket,None)
        return JSONResponse((entry[1] or {"waiting": True}) if entry else {"error":"Preview expired."},
                            headers={"Cache-Control":"no-store"})

    return app


def analyze(image, opts):
    import numpy as np
    w,h=image.size
    report={}
    # The user may be correcting a bad layout. Count faces without those priors.
    full=np.ones((h,w),dtype=np.float32)
    faces(image,[full,full],opts,report,opts["firstConfidence"])
    rects=[[x/w,y/h,a/w,b/h] for x,y,a,b,*_ in report["detections"]]
    return dict(faces=rects,width=w,height=h)


def publish(ticket, result, opts):
    if not isinstance(ticket,str):
        return
    with _lock:
        _expire()
        if ticket not in _results:
            return
    try:
        from PIL import Image
        image=Image.fromarray(result[:,0].permute(1,2,0).cpu().numpy())
        try:
            data=analyze(image,opts)
        except Exception as exc:
            print("[Krea Regions] Draft detection unavailable:",exc)
            data=dict(faces=[],width=image.width,height=image.height,manual=True)
        image.thumbnail((1024,1024))
        buf=io.BytesIO()
        image.save(buf,format="JPEG",quality=90)
        data["image"]=base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        print("[Krea Regions] Canvas unavailable:",exc)
        data={"error":"Canvas unavailable. Check the gallery and console."}
    with _lock:
        if ticket in _results:
            _results[ticket]=(time.monotonic()+180,data)


def preview_steps(custom):
    steps=options((custom or {}).get("k2_layout") or "hug").get("previewSteps",4)
    if type(steps) is not int or not 1<=steps<=4:
        raise ValueError("Choose 1 to 4 preview steps.")
    return steps


def queue_preview(wgp, model, wizard, variables, text, args, values):
    from .plugin import split_prompt, adapter_specs
    inputs=dict(inspect.signature(wgp["save_inputs"]).bind("state",*values).arguments)
    inputs.pop("target")
    inputs.pop("image_mask_guide",None)
    state=inputs["state"]
    service=wgp["service_for"](state)
    if not service or state.get("active_form","add")!="add":
        raise ValueError("Use the main generation form in WanGP with shared queue support.")
    if model!=wgp["get_state_model_type"](state) or wgp["get_base_model_type"](model)!="krea2_turbo":
        raise ValueError("Select Krea 2 Turbo and wait for the form to finish loading.")
    if wizard=="on":
        inputs["prompt"],err=wgp["extract_prompt_from_wizard"](state,variables,inputs["prompt"],text,False,*args)
        if err:
            raise ValueError(err)
    inputs=wgp["prepare_inputs_dict"]("state",inputs)
    for key in ("lset_name","lset_filter","lset_picks"):
        inputs.pop(key,None)
    seed=int(inputs["seed"])
    if seed<0:
        seed=secrets.randbelow(1000000000)
    steps=preview_steps(inputs.get("custom_settings"))
    inputs.update(state=state,model_type=model,mode="",num_inference_steps=steps,
                  seed=seed,batch_size=1,repeat_generation=1,
                  output_filename="PREVIEW_Krea2_{date}_{resolution}_steps{num_inference_steps}_seed{seed}")
    inputs,prompts,start,end,error=wgp["validate_settings"](state,model,False,inputs,silent=True)
    if inputs is None or not prompts:
        raise ValueError(error or "Check the generation settings.")
    if start or end or inputs.get("num_inference_steps")!=steps:
        raise ValueError("Use a text prompt and the standard Turbo schedule.")
    inputs.update(prompt=prompts[0],image_start=None,image_end=None)
    custom=dict(inputs.get("custom_settings") or {})
    opts=options(custom.get("k2_layout","hug"))
    if opts["layout"]!="boxes":
        raise ValueError("Select Custom boxes.")
    if not any(adapter_specs(custom,opts).values()):
        raise ValueError("Enable at least one character LoRA.")
    if not split_prompt(prompts[0],opts) and opts.get("method")=="unified":
        raise ValueError("Fill all character prompts or use ordered markers for each position.")
    opts.update(face=0,body=0,debug=False,preview=False,autoComposition=False,k2_mode="fixed")
    ticket=secrets.token_hex(20)
    custom.update(k2_layout=json.dumps(opts),_k2_ticket=ticket)
    inputs["custom_settings"]=custom
    with _lock:
        _expire()
        if len(_results)>=16:
            raise ValueError("Too many pending previews. Try again later.")
        _results[ticket]=(time.monotonic()+1800,None)
    gen=wgp["get_gen_info"](state)
    try:
        wgp["add_video_task"](**inputs)
    except Exception:
        with _lock:
            _results.pop(ticket,None)
        raise
    if hasattr(service,"_state"):
        with _lock:
            for task in gen["queue"].copy():
                if (task["params"].get("custom_settings") or {}).get("_k2_ticket")==ticket:
                    _queued[ticket]=(weakref.ref(service),task["id"])
                    break
    gen["prompts_max"]=gen.get("prompts_max",0)+1
    wgp["update_global_queue_ref"](gen["queue"])
    service.start_generation()
    return seed,json.dumps(dict(ticket=ticket,seed=seed,steps=steps))


def bind_preview(plugin,c):
    import gradio as gr
    if not all(key in c for key in COMPONENTS) or not getattr(plugin,"get_state_model_type",None):
        return
    wgp=plugin.get_state_model_type.__globals__
    if "service_for" not in wgp:
        return

    def submit(model,wizard,variables,text,*values):
        n=len(c["prompt_vars"])
        try:
            return queue_preview(wgp,model,wizard,variables,text,values[:n],values[n:])
        except Exception as exc:
            return gr.skip(),json.dumps(dict(error=str(exc),id=secrets.token_hex(5)))

    def process(model,wizard,variables,text,*values):
        from .plugin import processed_parts
        try:
            n=len(c["prompt_vars"])
            inputs=dict(inspect.signature(wgp["save_inputs"]).bind("state",*values[n:]).arguments)
            inputs.pop("target")
            inputs.pop("image_mask_guide",None)
            state=inputs["state"]
            if model!=wgp["get_state_model_type"](state) or wgp["get_base_model_type"](model)!="krea2_turbo":
                raise ValueError("Select Krea 2 Turbo.")
            if wizard=="on":
                inputs["prompt"],err=wgp["extract_prompt_from_wizard"](state,variables,inputs["prompt"],text,False,*values[:n])
                if err:
                    raise ValueError(err)
            inputs=wgp["prepare_inputs_dict"]("state",inputs)
            cfg=inputs.get("custom_settings") or {}
            opts=options(cfg.get("k2_layout") or "hug")
            prompts=wgp["prompt_parser"].split_prompt_units(inputs["prompt"],inputs["multi_prompts_gen_type"])
            def enhance(texts,instructions,limit,seed):
                # The UI does not own the GPU. Use the manual Enhance Prompt lock.
                out=wgp["exec_prompt_enhancer_engine"](state,model,
                    dict(text_prompt_enhancer_instructions=instructions,text_prompt_enhancer_max_tokens=limit),
                    "T",texts,[None],None,True,False,seed,lambda *a,**k:None,-1)
                return out[0] if out and isinstance(out[0],list) else out
            rows=[]
            for i,prompt in enumerate(prompts,1):
                report={}
                parts=processed_parts(prompt,opts,{**cfg,**opts},report,enhance)
                if not parts:
                    raise ValueError("Fill all character prompts or use ordered markers for each position.")
                from .plugin import combined
                rows.append(dict(status=report.get("prompt_routing","Off"),prompt=combined(parts)))
            if not rows:
                raise ValueError("Enter a prompt first.")
            return json.dumps(dict(rows=rows,id=secrets.token_hex(5)))
        except Exception as exc:
            return json.dumps(dict(error=str(exc),id=secrets.token_hex(5)))

    def bridge():
        with gr.Column(elem_id="kr-draft-bridge") as panel:
            button=gr.Button("Queue Krea draft",elem_id="kr-draft-button")
            result=gr.Textbox(elem_id="kr-draft-result",interactive=False)
            route=gr.Button("Process regional prompts",elem_id="kr-route-button")
            routed=gr.Textbox(elem_id="kr-route-result",interactive=False)
        route.click(process,[c["model_choice"],c["wizard_prompt_activated_var"],c["wizard_variables_var"],
                             c["wizard_prompt"],*c["prompt_vars"],*c["gen_inputs"]],
                    [routed],show_progress="hidden",api_name=False)
        button.click(submit,[c["model_choice"],c["wizard_prompt_activated_var"],c["wizard_variables_var"],
                             c["wizard_prompt"],*c["prompt_vars"],*c["gen_inputs"]],
                     [c["seed"],result],show_progress="hidden",api_name=False)
        return panel
    plugin.insert_after("prompt_enhancer_row",bridge)
