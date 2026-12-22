;(() => {
  if (window.kreaRegions03) return;
  window.kreaRegions03 = true;
  const css=document.createElement("style");
  css.textContent="#kr-draft-bridge{display:none!important}";
  (document.querySelector("gradio-app")?.shadowRoot||document.head).append(css);

  /* CHARACTER_MANAGER */
  const defaultBoxes=three=>three?[[0,0,1/3,1],[1/3,0,2/3,1],[2/3,0,1,1]]:[[0,0,.5,1],[.5,0,1,1]];
  function suggestBoxes({faces},prevent){
    if(faces.length!==2&&faces.length!==3)return null;
    if(faces.length===3)faces=[...faces].sort((a,b)=>a[0]+a[2]/2-b[0]-b[2]/2);
    const centers=faces.map(([x,y,w,h])=>[x+w/2,y+h/2]);
    const boxes=faces.map(([x,y,w,h])=>[x-.42*w,y-.42*h,x+1.42*w,y+2.35*h]
      .map(v=>Math.min(1,Math.max(0,v))));
    if(prevent&&faces.length===3){
      for(let i=0;i<2;i++){
        const mid=(centers[i][0]+centers[i+1][0])/2;
        boxes[i][2]=Math.min(boxes[i][2],mid);
        boxes[i+1][0]=Math.max(boxes[i+1][0],mid);
      }
    }else if(prevent){
      const separation=i=>Math.abs(centers[0][i]-centers[1][i])/(faces[0][2+i]+faces[1][2+i]);
      const axis=separation(1)>separation(0)?1:0;
      const first=Number(centers[0][axis]>centers[1][axis]);
      const mid=(centers[0][axis]+centers[1][axis])/2;
      boxes[first][axis+2]=Math.min(boxes[first][axis+2],mid);
      boxes[1-first][axis]=Math.max(boxes[1-first][axis],mid);
    }
    return boxes.map(box=>box.map(v=>+v.toFixed(4)));
  }
  function draftEditor(field,canvas,buttons,get,save,draw){
    const root=field.getRootNode(), bar=document.createElement("div");
    bar.style.cssText="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:8px 0";
    bar.innerHTML='<button type="button">Generate Fast Preview</button><button type="button">Clear preview</button><button type="button">Suggest boxes</button><button type="button">Reset boxes</button><button type="button" role="switch">Prevent face overlap</button><button type="button" role="switch">Show detected faces</button><small role="status" style="width:100%"></small>';
    canvas.before(bar);
    const [make,remove,suggest,reset,prevent,show]=bar.querySelectorAll("button");
    const note=bar.querySelector("small");
    const label=document.createElement("label"),steps=document.createElement("select");
    label.textContent="Preview steps ";
    for(const [n,title] of [[1,"Outline"],[2,"Layout"],[3,"More detail"],[4,"Face detection"]])
      steps.add(new Option(n+" · "+title,String(n)));
    steps.style.cssText="padding:6px;border:1px solid var(--border-color-primary,#aaa);border-radius:6px;color:inherit;background:var(--background-fill-secondary)";
    steps.onchange=()=>{get().previewSteps=Number(steps.value);save()};
    label.append(steps);
    bar.prepend(label);
    for(const b of bar.querySelectorAll("button")){
      b.style.cssText="padding:6px 9px;cursor:pointer;border-radius:6px;border:1px solid var(--border-color-primary,#aaa);color:inherit";
      if(b.getAttribute("role")==="switch"){
        const name=b.textContent;
        b.setAttribute("aria-label",name);
        b.onclick=()=>{
          const on=b.getAttribute("aria-checked")!=="true";
          b.setAttribute("aria-checked",String(on));
          b.textContent=name+(on?" ✓ ON":" OFF");
          if(get())draw();
        };
        b.click();
      }
    }
    let data,image,signature,seed,busy=false,serial=0;
    const seedValue=()=>[...root.querySelectorAll("label")].find(el=>
      el.textContent.trim()==="Seed (-1 for random)")?.closest(".block")?.querySelector("input[type=range]")?.value;
    function fingerprint(){
      const s=get();
      const prompt=[...root.querySelectorAll("#wangp-prompt-advanced textarea,#wangp-prompt-wizard textarea")].find(t=>t.getClientRects().length);
      return JSON.stringify([prompt?.value,root.querySelector("#wangp-resolution input")?.value,
        buttons.map(b=>b.dataset.adapter),s.adapters,s.trio,s.k2_center,s.k2_center_strength,s.k2_center_prompt,s.centerTrigger,s.method,s.fusion,s.k2_left_prompt,s.k2_right_prompt,s.framing,s.smartRouting,s.leftTrigger,s.rightTrigger]);
    }
    const stale=()=>signature!==fingerprint()||(seedValue()!=null&&Number(seedValue())!==seed);
    function status(){
      if(!get())return;
      const valid=image&&!stale();
      make.disabled=busy;
      steps.disabled=busy;
      steps.value=String(get().previewSteps??4);
      suggest.disabled=!valid||data.faces.length!==get().boxes.length;
      remove.disabled=!image&&!busy;
      for(const b of [make,suggest,remove])b.style.opacity=b.disabled?".5":"1";
      if(busy)return;
      if(!image)return;
      if(!valid){note.textContent="Settings changed. Generate a new preview to update the canvas.";return}
      if(data.manual){note.textContent="Seed "+seed+" · Detector unavailable. Draw boxes manually.";return}
      const s=get(), warnings=[];
      const owners=new Set();
      for(const [x,y,w,h] of data.faces){
        const u=x+w/2,v=y+h/2;
        const hits=s.boxes.map(([l,t,r,b])=>u>l&&u<r&&v>t&&v<b);
        if(hits.filter(Boolean).length>1)warnings.push("Shared face center. Check overlap priority.");
        if(!hits.some(Boolean))warnings.push("Face outside all boxes.");
        if(hits.some(Boolean)){
          const owner=hits[s.priority]?s.priority:hits.indexOf(true);
          owners.add(owner);
          const [l,t,r,b]=s.boxes[owner];
          if(Math.min(u-l,r-u)<w*.2||Math.min(v-t,b-v)<h*.2)warnings.push("Face close to a boundary.");
        }
      }
      if(data.faces.length!==get().boxes.length)warnings.push("Draw boxes manually. Suggestions need one detected face per character.");
      else if(owners.size!==s.boxes.length)
        warnings.push("A box has no face center.");
      note.textContent="Seed "+seed+" · "+data.steps+(data.steps===1?" step":" steps")+" · "+data.faces.length+" faces · "+(warnings.join(" ")||"One face center per box.");
    }
    function clear(){
      serial++;busy=false;data=image=null;
      note.textContent="First request only · saved in the gallery. Draw manually at 1–2 steps or try 4 for face detection.";
      if(get()){status();draw()}
    }
    clear();
    remove.onclick=clear;
    reset.onclick=()=>{get().boxes=defaultBoxes(get().trio);save()};
    suggest.onclick=()=>{
      if(!image||stale()||data.faces.length!==get().boxes.length)return;
      get().boxes=suggestBoxes(data,prevent.getAttribute("aria-checked")==="true");
      save();
    };
    make.onclick=async()=>{
      const submit=root.querySelector("button#kr-draft-button,#kr-draft-button button");
      const result=root.querySelector("#kr-draft-result textarea,#kr-draft-result input");
      if(!submit||!result){note.textContent="Preview unavailable. Use the main form on a recent WanGP version.";return}
      clear();
      const id=serial,previous=result.value;
      signature=fingerprint();busy=true;status();
      note.textContent="Submitting preview…";
      submit.click();
      try{
        const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
        for(let n=0;n<240&&id===serial&&(!result.value||result.value===previous);n++)await wait(250);
        if(id!==serial)return;
        if(!result.value||result.value===previous)throw Error("Check the WanGP queue and form.");
        const job=JSON.parse(result.value);
        if(job.error)throw Error(job.error);
        seed=job.seed;
        note.textContent="Queued · "+job.steps+(job.steps===1?" step":" steps")+" · seed "+seed+". Clear detaches the preview without cancelling the task.";
        for(let n=0;n<1800&&id===serial;n++){
          await wait(1000);
          if(id!==serial)return;
          const response=await fetch(new URL("krea_regions/draft/"+job.ticket,document.baseURI),{cache:"no-store"});
          if(!response.ok)throw Error("Preview unavailable. Check the gallery.");
          const item=await response.json();
          if(item.waiting)continue;
          if(item.error)throw Error(item.error);
          const bitmap=new Image();
          bitmap.src="data:image/jpeg;base64,"+item.image;
          await bitmap.decode();
          if(id!==serial)return;
          image=bitmap;data={...item,steps:job.steps??4};
          return;
        }
        throw Error("Preview expired.");
      }catch(e){if(id===serial)note.textContent=e.message}
      finally{if(id===serial){busy=false;status();draw()}}
    };
    let visible=false;
    return {clear,loaded:()=>!!image&&visible,tick(){
      if(!get()||get().layout!=="boxes")return;
      status();
      if(visible!==Boolean(image&&!stale()))draw();
    },paint(ctx,w,h){
      status();
      visible=Boolean(image&&!stale());
      if(!visible)return;
      ctx.drawImage(image,0,0,w,h);
      if(show.getAttribute("aria-checked")==="true"){
        ctx.save();ctx.strokeStyle="#52ffba";ctx.lineWidth=2;ctx.setLineDash([5,3]);
        for(const [x,y,a,b] of data.faces)ctx.strokeRect(x*w,y*h,a*w,b*h);
        ctx.restore();
      }
    }};
  }
  let expanded=false;
  function accordion(field,turbo){
    // Keep Gradio's rows in place so its bindings survive model changes.
    const title=document.createElement("button");
    title.type="button";
    title.style.cssText="display:flex;align-items:center;justify-content:space-between;gap:10px;width:100%;padding:12px 14px;border:1px solid var(--border-color-primary,#aaa);border-radius:8px;background:var(--background-fill-secondary);color:var(--body-text-color);font-size:14px;font-weight:600;cursor:pointer";
    const caption=document.createElement("span"),arrow=document.createElement("span");
    caption.textContent="Krea 2 Regional LoRA · "+(turbo?"Turbo":"Raw");
    arrow.setAttribute("aria-hidden","true");
    title.append(caption,arrow);
    const style=document.createElement("style");
    style.textContent=".kr-regions-folded{display:none!important}";
    title.append(style);
    let rows=[];
    function render(){
      title.setAttribute("aria-expanded",String(expanded));
      arrow.textContent=expanded?"▾":"▸";
      for(const row of rows)row.classList.toggle("kr-regions-folded",!expanded);
    }
    title.onclick=()=>{expanded=!expanded;render()};
    function clear(){
      for(const row of rows)row.classList.remove("kr-regions-folded");
      rows=[];
      title.remove();
    }
    function update(){
      const last=field.closest(".gradio-row,.row");
      if(!last){clear();return}
      const siblings=[...last.parentElement.children];
      const end=siblings.indexOf(last);
      const candidates=siblings.slice(0,end+1).filter(el=>el.matches(".gradio-row,.row"));
      const names=["Left character LoRA","Right character LoRA","Left strength","Right strength"];
      const controls=names.map(name=>candidates.findLast(el=>el.textContent.includes(name)));
      if(controls.some(el=>!el)){clear();return}
      const next=candidates.filter(el=>controls.includes(el)||el===last);
      if(next.length===rows.length&&next.every((el,i)=>el===rows[i])&&title.isConnected){
        for(const row of rows)row.classList.toggle("kr-regions-folded",!expanded);
        return;
      }
      clear();
      rows=next;
      rows[0].before(title);
      render();
    }
    return {update,clear};
  }
  function mount(field, turbo) {
    const panel = document.createElement("div");
    panel.className = "kr-editor";
    panel.style.cssText = "display:grid;gap:9px;width:100%;color:var(--body-text-color);font-size:14px";
    panel.innerHTML = '<select aria-label="Layout"><option value="hug">Hug · softer lower half</option><option value="split">Side by side</option><option value="left40">Left 40%</option><option value="left60">Right 40%</option><option value="boxes">Custom boxes</option></select>'+
      '<div class="boxes"><div style="display:flex;gap:6px;flex-wrap:wrap"><button type="button">1 · Left</button><button type="button">2 · Right</button></div><canvas style="display:block;touch-action:none;margin:8px auto;max-width:100%;cursor:crosshair"></canvas>Drag inside to move, drag corners to resize or draw outside to replace. Custom boxes stay fixed.<br><label>Overlap priority <select><option value="0">1 · Left</option><option value="1">2 · Right</option></select></label></div>';
    const [layout, priority] = panel.querySelectorAll("select");
    const layoutTitle=document.createElement("label");
    layoutTitle.textContent="Regional layout";
    layout.before(layoutTitle);
    layoutTitle.append(layout);
    layout.style.width="100%";
    const canvas = panel.querySelector("canvas"), ctx = canvas.getContext("2d");
    const buttons = [...panel.querySelectorAll("button")];
    let state, last, selected = 0, drag, aspect, draft;
    function save() {
      last = JSON.stringify(state);
      field.value = last;
      field.dispatchEvent(new Event("input",{bubbles:true}));
      draw();
    }
    layout.onchange = () => {state.layout=layout.value; save()};
    priority.onchange = () => {state.priority=Number(priority.value); save()};
    const sync = [];
    const prompts=document.createElement("div");
    if (turbo) {

      prompts.style.cssText="display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr))";
      for(const side of ["left","right","center"]){
        const key="k2_"+side+"_prompt";
        const label=document.createElement("label");
        label.style.minWidth="0";
        label.dataset.prompt=side;label.hidden=side==="center";
        label.textContent=side[0].toUpperCase()+side.slice(1)+" prompt";
        const input=document.createElement("textarea");
        input.rows=2;
        input.placeholder="Identity trigger";
        input.style.cssText="display:block;width:100%;box-sizing:border-box;resize:vertical;padding:9px;margin-top:5px;border:1px solid var(--border-color-primary,#888);border-radius:6px;color:inherit;background:var(--background-fill-secondary)";
        input.oninput=()=>{state[key]=input.value;save()};
        sync.push(()=>{input.value=state[key]??""});
        label.append(input);
        prompts.append(label);
      }
      const routing=document.createElement("label");
      routing.textContent="Identity separation";
      const mode=document.createElement("select");
      mode.style.width="100%";
      for(const [id,title] of [["fixed","Fixed"],["adaptive","Adaptive"],["safe","Adaptive Safe"],["protected","Face Protected · extra decode"],["finish","Adaptive + refine each person"]]){
        mode.add(new Option(title,id));
      }
      mode.onchange=()=>{state.k2_mode=mode.value;save()};
      sync.push(()=>{mode.value=state.k2_mode??"adaptive"});
      routing.append(mode);
      const hint=document.createElement("small");
      hint.textContent="Keep the scene in the main prompt. Fill both character prompts or leave both blank for spatial LoRAs only.";
      hint.className="kr-hint"; panel.prepend(hint,routing);
      const method=document.createElement("select");
      method.style.cssText="display:block;width:100%;margin-top:5px";
      method.add(new Option("Unified Regional (Recommended)","unified"));
      method.add(new Option("Classic Regional (Legacy)","classic"));
      const title=document.createElement("label");
      title.textContent="Generation method";
      title.append(method);
      const restore=document.createElement("button");
      restore.type="button";
      restore.textContent="Restore recommended settings";
      restore.style.cssText="justify-self:start;color:inherit;border:1px solid var(--border-color-primary,#aaa);border-radius:6px;padding:6px 10px;cursor:pointer";
      hint.after(restore);
      panel.prepend(title);
      const classicHint=hint.textContent;
      const methodHelp=document.createElement("small");
      title.after(methodHelp);
      methodHelp.textContent="Batch size 1. Individual face refinement improves likeness and takes about 2× as long.";
      const auto=document.createElement("button");
      auto.type="button";
      auto.setAttribute("role","switch");
      auto.setAttribute("aria-label","Auto Composition");
      auto.style.cssText="color:inherit;border:1px solid var(--border-color-primary,#aaa);border-radius:7px;padding:9px;cursor:pointer;text-align:left";
      const autoHelp=document.createElement("small");
      autoHelp.textContent="Check all faces halfway through sampling and protect their regions. Retry at 75% if needed. No separate draft required.";
      methodHelp.after(auto,autoHelp);
      const tools=document.createElement("details");
      tools.innerHTML='<summary style="cursor:pointer">Prompt routing</summary>';
      {
      {
      const routing=document.createElement("div");
      routing.style.cssText="display:grid;gap:7px;margin:9px 0;min-width:0";
      routing.innerHTML='<label>Smart Prompt Routing<select style="width:100%;margin-top:5px"><option value="off">Off</option><option value="smart">Smart</option><option value="ai">Smart + AI</option></select></label><small></small><button type="button">Preview processed prompt</button><small role="status"></small><textarea readonly aria-label="Processed prompts" rows="5" hidden></textarea><button type="button" hidden>Copy processed prompts</button>';
      const [mode,help,preview,status,output,copy]=[routing.querySelector("select"),...Array.from(routing.children).slice(1)];
      for(const el of [preview,copy,output])el.style.cssText="padding:8px;border-radius:6px;background:var(--background-fill-secondary);color:inherit;border:1px solid var(--border-color-primary);width:100%";
      mode.setAttribute("aria-label","Smart Prompt Routing");
      mode.onchange=()=>{state.smartRouting=mode.value==="ai"?"ai":mode.value==="smart";sync.forEach(fn=>fn());save()};
      sync.push(()=>{
        mode.value=state.smartRouting==="ai"?"ai":state.smartRouting===true||state.smartRouting==="smart"?"smart":"off";
        help.textContent=mode.value==="off"?"Use prompts as written.":(mode.value==="ai"?"Uses WanGP Enhance Prompt, including its remote provider if configured. Falls back to Smart if unavailable. Disable automatic Enhance Prompt to avoid a second rewrite. ":"Move descriptions to the shared scene by side. ")+"Start each character prompt with its exact trigger.";
        output.hidden=copy.hidden=true;
        status.textContent="";
      });
      preview.onclick=async()=>{
        const root=field.getRootNode(),btn=root.querySelector("button#kr-route-button,#kr-route-button button"),result=root.querySelector("textarea#kr-route-result,#kr-route-result textarea,#kr-route-result input");
        if(!btn||!result){status.textContent="Preview requires the main WanGP generation form.";return}
        const before=result.value;
        preview.disabled=true;output.hidden=copy.hidden=true;status.textContent="Processing…";
        try{
          btn.click();
          for(let i=0;i<1200&&(!result.value||before===result.value);i++)await new Promise(r=>setTimeout(r,250));
          if(!result.value||before===result.value)throw Error("Preview timed out. Check WanGP.");
          const data=JSON.parse(result.value);
          if(data.error)throw Error(data.error);
          output.value=data.rows.map(r=>r.prompt).join("\n\n");
          status.textContent=data.rows.map((r,i)=>(i+1)+". "+r.status).join(" · ");
          output.hidden=copy.hidden=false;
        }catch(e){status.textContent=e.message}finally{preview.disabled=false}
      };
      copy.onclick=async()=>{try{await navigator.clipboard.writeText(output.value);status.textContent="Copied."}catch{output.focus();output.select();status.textContent="Press Ctrl+C to copy."}};
      tools.append(routing);
      }
      }
      for(const [key,label,help] of [
        ["soloFace","Individual face prompt (experimental)","Use a single-person prompt for each face crop. All triggers must match. Keep face denoise at 0.50 or lower."]
      ]){
        const button=auto.cloneNode(false),note=document.createElement("small");
        button.setAttribute("aria-label",label);
        button.style.cssText+=";display:block;width:100%;margin:8px 0 3px";
        button.onclick=()=>{state[key]=!state[key];sync.forEach(fn=>fn());save()};
        sync.push(()=>{
          button.textContent=label+(state[key]?" · ✓ ON":" · OFF");
          button.setAttribute("aria-checked",String(!!state[key]));
        });
        note.textContent=help;
        tools.append(button,note);
      }
      autoHelp.after(tools);
      auto.onclick=()=>{state.autoComposition=!state.autoComposition;sync.forEach(fn=>fn());save()};
      function recommend(){
        Object.assign(state,{method:"unified",face:.45,scale:1,fusion:1.3,body:0,boost:0,
          leftScale:1,rightScale:1,leftFace:"auto",rightFace:"auto"});
        sync.forEach(fn=>fn());save();
      }
      restore.onclick=recommend;
      method.onchange=()=>{
        if(method.value==="unified")return recommend();
        state.method="classic";
        sync.forEach(fn=>fn());save();
      };
      sync.push(()=>{
        const unified=state.method==="unified";
        method.value=unified?"unified":"classic";
        routing.hidden=unified;
        auto.hidden=autoHelp.hidden=!unified;
        method.disabled=!!state.trio;
        restore.hidden=!!state.trio;
        methodHelp.textContent=state.trio?"Three characters use Unified Regional. Face refinement adds a separate pass per detected face.":"Batch size 1. Individual face refinement improves likeness and takes about twice as long.";
        auto.textContent="Auto Composition · "+(state.autoComposition?"✓ ON":"OFF");
        auto.setAttribute("aria-checked",String(!!state.autoComposition));
        restore.hidden=!unified||!!state.trio;
        methodHelp.hidden=!unified;
        hint.dataset.promptHelp=state.trio?"Describe the scene from left to right. Use [L] triggerA [C] triggerB [R] triggerC or fill all three character prompts.":unified?"Describe clothing and actions by side in the scene. Use [L] triggerA [R] triggerB or the two character fields.":classicHint;
        hint.textContent=hint.dataset.promptHelp;
      });
      for (const [key,title,value,max] of [["boost","Early attention boost",0.5,3],["body","Body denoise",0.3,1],["face","Face denoise",0.4,1],["scale","Detail LoRA multiplier",0.7,2],["preview","Output mask overlay",0,0]]) {
        const row = document.createElement("div");
        const toggle = key !== "scale";
        const header = document.createElement(toggle ? "button" : "div");
        header.style.cssText="display:flex;align-items:center;gap:8px;width:100%;padding:7px 4px;text-align:left;color:inherit;background:transparent;border:0";
        const status = document.createElement("span");
        const label = document.createElement("span");
        label.textContent=title;
        label.style.flex="1";
        const output = document.createElement("output");
        output.style.fontVariantNumeric="tabular-nums";
        if(toggle){
          header.type="button";
          header.setAttribute("role","switch");
          header.setAttribute("aria-label",title);
          header.style.cursor="pointer";
          status.setAttribute("aria-hidden","true");
          header.onclick=()=>{
            const active=!state[key];
            state[key]=max ? (active ? Number(slider.value) : 0) : active;
            sync.forEach(fn=>fn()); save();
          };
        }
        header.append(label,output);
        if(toggle) header.append(status);
        row.append(header);
        const slider = document.createElement("input");
        if(max){
          Object.assign(slider,{type:"range",min:"0.05",step:"0.05",max:String(max)});
          slider.setAttribute("aria-label",title+" value");
          slider.style.width="100%";
          slider.oninput=()=>{state[key]=Number(slider.value);sync.forEach(fn=>fn());save()};
        }
        function refresh(){
          const unified=state.method==="unified";
          row.hidden=unified && key==="boost";
          if(key==="face"){
            label.textContent=unified?"Refine faces individually":"Face denoise";
            header.setAttribute("aria-label",label.textContent);
            slider.setAttribute("aria-label","Face denoise");
          }
          slider.disabled=key==="scale" ? !state.face&&!state.body : !state[key];
          const v=state[key] ?? (key==="scale"?value:0);
          if(toggle){
            header.setAttribute("aria-checked",String(!!v));
            status.textContent=v?"✓ ON":"OFF";
            status.style.cssText="min-width:54px;padding:3px 6px;text-align:center;border-radius:14px;font-size:12px;font-weight:700;border:1px solid "+(v?"#0965bb;background:#0965bb;color:white":"#8996a6;background:transparent;color:inherit");
          }
          if(max){
            if(v || !slider.dataset.ready) slider.value=v||value;
            slider.dataset.ready="1";
            if(v && !slider.parentNode) row.append(slider);
            if(!v) slider.remove();
            output.textContent=v ? (key==="face"&&unified?"Denoise ":"")+Number(v).toFixed(2) : "";
          }
        }
        sync.push(refresh);
        panel.append(row);
      }
    }
    function group(title, hint) {
      const section=document.createElement("details");
      section.style.cssText="border-top:1px solid var(--border-color-primary);padding:8px 0";
      const summary=document.createElement("summary");
      summary.textContent=title;
      summary.style.cssText="cursor:pointer;font-weight:600";
      const help=document.createElement("p");
      help.textContent=hint;
      help.style.cssText="font-size:12px;margin:6px 0";
      section.append(summary,help);
      panel.append(section);
      return (key,name,initial,choices,min,step)=>{
        const row=document.createElement("label");
        row.style.cssText="display:flex;align-items:center;justify-content:space-between;gap:6px;margin:6px 0";
        const el=document.createElement(choices instanceof Array?"select":"input");
        if(choices instanceof Array){
          for(const [v,label] of choices) el.add(new Option(label,v));
        } else {
          Object.assign(el,{type:"number",max:choices,min,step});
          el.style.cssText="width:84px;border:1px solid var(--border-color-primary);border-radius:5px;padding:5px;background:var(--background-fill-secondary);color:inherit";
        }
        el.onchange=()=>{
          if(!el.checkValidity()||el.value===""){el.value=state[key]??initial;return}
          state[key]=typeof initial==="number"?Number(el.value):el.value;
          save();
        };
        sync.push(()=>{el.value=state[key]??initial});
        row.append(name,el);
        section.append(row);
        sync.push(()=>{
          if(key==="batchFaces"){
            el.disabled=!state.face||!!state.body||!!state.debug||!!state.preview;
            row.title="Enable face denoise only. Uses 640 px crops and a separate seed per face.";
          }
          if(key==="fusion")section.hidden=state.method!=="unified";
          if(["firstConfidence","retryConfidence","adapt","shift"].includes(key))
            row.style.display=state.method==="unified"&&!(key.endsWith("Confidence")&&state.autoComposition)?"none":"flex";
          if(key.startsWith("center"))row.hidden=!state.trio;
          if(key.endsWith("Face")&&el.querySelector('option[value=third]'))
            el.querySelector('option[value=third]').hidden=!state.trio;
          if(["leftScale","centerScale","rightScale","leftFace","centerFace","rightFace","detector"].includes(key))
            el.disabled=!state.face&&!state.preview&&!state.autoComposition&&state.method==="unified";
        });
      };
    }
    const onOff=[[0,"Off"],[1,"On"]];
    if(turbo){
      const advanced=group("Advanced settings","Text fusion affects each character’s description independently of spatial LoRA strength. Recommended: 1.3.");
      advanced("fusion","Text Fusion Strength",1.3,3,0,.05);
    }
    const spatial=group("Region boundaries","Extension applies to custom boxes. Shift and strength apply to Adaptive Safe and Face Protected presets. 0.04 = 4% of image width.");
    spatial("skirt","Voronoi extension",0,.5,0,.01);
    spatial("smooth","Edge softness",.065,.2,0,.005);
    if(turbo){
      spatial("adapt","Adaptive strength",.5,1,0,.05);
      spatial("shift","Maximum shift",.04,.17,0,.01);
      spatial("framing","Box framing hints",0,onOff);
      const face=group("Face assignment","Use Output mask overlay to check face numbers from left to right. Multipliers stack with Detail LoRA multiplier.");
      face("batchFaces","Batch faces (experimental)",0,onOff);
      face("detector","Detector","auto",[["auto","OpenCV"],["yolo","YOLOv8 → OpenCV"]]);
      face("firstConfidence","First confidence",.65,1,.05,.01);
      face("retryConfidence","Retry confidence",.75,1,.05,.01);
      for(const side of ["left","center","right"]){
        const label=side[0].toUpperCase()+side.slice(1);
        face(side+"Face",label+" face","auto",[["auto","Auto"],["first","Face 1"],["second","Face 2"],["third","Face 3"],["skip","Skip"]]);
        face(side+"Scale",label+" face multiplier",1,2,0,.05);
      }
      const extra=group("Body & diagnostics","Silhouettes use local YOLO segmentation or GrabCut. Debug saves unmasked originals, crops and differences locally in krea_regions_debug.");
      extra("silhouette","Person silhouettes",0,onOff);
      extra("debug","Save debug files",0,onOff);
    }
    for(const el of panel.querySelectorAll(".boxes button,select")) el.style.cssText+=";padding:6px;border:1px solid var(--border-color-primary);border-radius:6px;background:var(--background-fill-secondary);color:inherit";
    function draw(){
      panel.querySelector(".boxes").hidden=state.layout!=="boxes";
      if(state.layout!=="boxes")return;
      const W=canvas.width,H=canvas.height;
      ctx.fillStyle="#192232";ctx.fillRect(0,0,W,H);
      draft?.paint(ctx,W,H);
      const colors=state.trio?["#287fe5","#119779","#df7024"]:["#287fe5","#df7024"];
      for(const i of [...state.boxes.keys()].sort((a,b)=>(a===selected)-(b===selected))){
        const [x,y,r,b]=state.boxes[i].map((v,j)=>v*(j%2?H:W));
        buttons[i].style.borderColor=colors[i];
        buttons[i].style.fontWeight=i===selected?"bold":"normal";
        ctx.fillStyle=colors[i]+(draft?.loaded()?"22":"55");ctx.fillRect(x,y,r-x,b-y);
        ctx.strokeStyle=colors[i];ctx.lineWidth=i===selected?4:2;ctx.strokeRect(x,y,r-x,b-y);
        ctx.fillStyle="white";ctx.font="bold 18px sans-serif";ctx.fillText(i+1,x+8,y+23);
        if(i===selected)for(const a of [x,r])for(const c of [y,b])ctx.fillRect(a-5,c-5,10,10);
      }
    }
    const third=document.createElement("button");
    third.type="button";third.style.cssText=buttons[0].style.cssText;
    buttons[1].after(third);buttons.push(third);
    buttons.forEach((b,i)=>b.onclick=()=>{selected=i;draw()});
    const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x));
    function point(e){
      const r=canvas.getBoundingClientRect();
      return [clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)];
    }
    canvas.onpointerdown=e=>{
      const [x,y]=point(e), box=state.boxes[selected], [l,t,r,b]=box;
      const nearX=Math.min(Math.abs(x-l),Math.abs(x-r))*canvas.clientWidth<14;
      const nearY=Math.min(Math.abs(y-t),Math.abs(y-b))*canvas.clientHeight<14;
      const corner=nearX&&nearY;
      drag={box,x,y,move:!corner&&x>=l&&x<=r&&y>=t&&y<=b,
        a:corner?(x<(l+r)/2?r:l):x,c:corner?(y<(t+b)/2?b:t):y};
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointermove=e=>{
      if(!drag)return;
      const [x,y]=point(e),{box:[l,t,r,b],a,c}=drag;
      const dx=clamp(x-drag.x,-l,1-r),dy=clamp(y-drag.y,-t,1-b);
      if(!drag.move&&(Math.abs(x-a)<.05||Math.abs(y-c)<.05))return;
      state.boxes[selected]=(drag.move?[l+dx,t+dy,r+dx,b+dy]:[Math.min(x,a),Math.min(y,c),Math.max(x,a),Math.max(y,c)]).map(v=>+v.toFixed(4));
      draw();
    };
    canvas.onpointerup=canvas.onpointercancel=()=>{drag=null;save()};
    field.closest("label").after(panel);
    const previous=field.style.display;
    field.style.display="none";
    const manager=characterManager(field,panel,turbo,prompts,(side,word)=>{

      const key="k2_"+side+"_prompt", previous=state[key]||"";
      if(!hasTrigger(previous,word)){
        state[key]=previous?word+", "+previous:word;
        sync.forEach(fn=>fn());
        save();
      }
    },(first,second,a,b)=>{
      state.adapters={...state.adapters,[a]:first,[b]:second};
      for(const side of [a,b])delete state.adapters[side[0].toUpperCase()+side.slice(1)];
      for(const key of [s=>s+"Trigger",s=>"k2_"+s+"_prompt",s=>s+"Scale"]){
        [state[key(a)],state[key(b)]]=[state[key(b)],state[key(a)]];
      }
      sync.forEach(fn=>fn());
      save();
    },()=>state,save);
    if(turbo)draft=draftEditor(field,canvas,buttons,()=>state,save,draw);
    const presets=document.createElement("details");
    presets.style.cssText="padding:8px 0;border-top:1px solid var(--border-color-primary)";
    presets.innerHTML='<summary style="cursor:pointer;font-weight:600">Composition presets</summary><div style="display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:6px;margin-top:8px"><select aria-label="Saved composition"></select><button type="button">Load</button><button type="button">Delete</button><input maxlength="60" placeholder="New preset name" aria-label="Composition name" style="grid-column:span 2"><button type="button">Save</button></div><small role="status">Stored in this browser. Characters and resolution stay unchanged.</small>';
    const picker=presets.querySelector("select"),name=presets.querySelector("input"),note=presets.querySelector("small");
    const [load,remove,store]=presets.querySelectorAll("button");
    for(const el of presets.querySelectorAll("input,button,select"))el.style.cssText+=";min-width:0;padding:7px;border-radius:6px;border:1px solid var(--border-color-primary,#aaa);background:var(--background-fill-secondary);color:inherit";
    const storageKey=()=>"krea-regions.compositions.v1."+(turbo?"turbo":"raw")+(state.trio?".trio":"");
    const keys=["layout","boxes","priority","skirt","smooth",...(turbo?["k2_mode","adapt","shift","framing","autoComposition","previewSteps"]:[])];
    function handle(fn){
      return ()=>{
        try{
          const items=new Map(JSON.parse(localStorage.getItem(storageKey())||"[]"));
          const selected=fn(items)||picker.value;
          picker.replaceChildren();
          for(const [key,item] of items)picker.add(new Option(key+" · "+item.ratio,key));
          if(items.has(selected))picker.value=selected;
          load.disabled=remove.disabled=!items.size;
        }catch(e){note.textContent="Preset unavailable. "+e.message}
      };
    }
    const list=handle(()=>{});
    presets.ontoggle=list;
    store.onclick=handle(items=>{
      const key=name.value.trim();
      if(!key)throw Error("Enter a preset name.");
      if(items.has(key)&&!confirm("Replace this composition?"))return;
      const data=Object.fromEntries(keys.map(k=>[k,state[k]]));
      items.set(key,{data,ratio:(aspect||1).toFixed(3)});
      localStorage.setItem(storageKey(),JSON.stringify([...items]));
      name.value="";
      note.textContent="Saved in this browser.";
      return key;
    });
    load.onclick=handle(items=>{
      const item=items.get(picker.value);
      if(!item)throw Error("Select a preset.");
      for(const key of keys)state[key]=item.data[key];
      layout.value=state.layout;
      priority.value=state.priority;
      sync.forEach(fn=>fn());
      save();
      note.textContent=Math.abs(Number(item.ratio)-aspect)>.01?"Loaded. Output aspect ratio differs. Check the boxes.":"Composition loaded.";
    });
    remove.onclick=handle(items=>{
      if(!confirm("Delete this composition?"))return;
      items.delete(picker.value);
      localStorage.setItem(storageKey(),JSON.stringify([...items]));
      note.textContent="Deleted.";
    });
    const perf=document.createElement("details");
    perf.style.cssText=presets.style.cssText;
    perf.innerHTML='<summary style="cursor:pointer;font-weight:600">Performance</summary><small>Last completed regional request on this server. Excludes queue, initial model load and saving.</small><div role="status"></div><button type="button" style="padding:5px 0;text-decoration:underline">Refresh timings</button>';
    const stats=perf.querySelector("div"),refresh=perf.querySelector("button");
    refresh.onclick=async()=>{
      if(refresh.disabled)return;
      refresh.disabled=true;
      try{
        const res=await fetch(new URL("krea_regions/performance",document.baseURI),{cache:"no-store"});
        if(!res.ok)throw Error();
        const data=await res.json(),s=data.seconds;
        if(!s){stats.textContent="No regional generation yet.";return}
        stats.textContent=data.width+" x "+data.height+" / "+data.steps+" steps / "+data.characters+" slots";
        for(const [title,value] of [["Setup",s.prepare+s.hooks],["Load adapters",s.load_adapters],["Transfer to GPU",s.stage],["Base pipeline",s.base_pipeline],["Finishing",s.finish],["Total",s.total]]){
          const row=document.createElement("div");
          row.style.cssText="display:flex;justify-content:space-between;gap:6px;font-variant-numeric:tabular-nums";
          row.textContent=title;
          const time=document.createElement("strong");
          time.textContent=value.toFixed(2)+" s";
          row.append(time);stats.append(row);
        }
        if(data.adapter_mib!=null)stats.append("GPU: "+data.staged_mib+" / "+data.adapter_mib+" MiB across "+data.unique_adapters+" LoRAs");
      }catch{stats.textContent="Timing data unavailable."}
      finally{refresh.disabled=false}
    };
    perf.ontoggle=()=>{if(perf.open)refresh.click()};
    layoutTitle.before(presets,perf);
    const count=document.createElement("select");
    count.setAttribute("aria-label","Character count");
    count.add(new Option("2 characters","2"));
    count.add(new Option("3 characters","3"));
    count.style.cssText="padding:6px;border-radius:6px;background:var(--background-fill-secondary);color:inherit;border:1px solid var(--border-color-primary,#aaa)";
    panel.querySelector(".kr-bar").prepend(count);
    const compositionKeys=["layout","boxes","priority","face","body","method","autoComposition","k2_mode","leftFace","rightFace","centerFace"];
    count.onchange=()=>{
      const three=count.value==="3";
      const snapshot=Object.fromEntries(compositionKeys.map(k=>[k,state[k]??null]));
      const saved=state[three?"threeSettings":"twoSettings"];
      state[three?"twoSettings":"threeSettings"]=snapshot;
      state.trio=three;
      const next=saved||{layout:"split",boxes:defaultBoxes(three),priority:0,method:"unified",face:0,body:0,k2_mode:"fixed",autoComposition:false};
      for(const k of compositionKeys){
        if(next[k]==null)delete state[k];else state[k]=next[k];
      }
      if(three)state.method="unified";
      selected=0;drag=null;
      sync.forEach(fn=>fn());manager.update();save();
    };
    sync.push(()=>{
      const three=!!state.trio;
      count.value=three?"3":"2";
      const labels=three?["Left","Center","Right"]:["Left","Right"];
      if(selected>=labels.length)selected=0;
      third.hidden=!three;
      for(const item of layout.options)item.disabled=three&&!["split","boxes"].includes(item.value);
      layout.value=state.layout;
      priority.replaceChildren(...labels.map((name,i)=>new Option((i+1)+" / "+name,String(i))));
      priority.value=String(state.priority??0);
      for(const el of panel.querySelectorAll('[data-prompt=center]'))el.hidden=!three;
      if(presets.open&&presets.dataset.key!==storageKey())list();
      presets.dataset.key=storageKey();
    });
    const fold=accordion(field,turbo);
    return {field,panel,turbo,remove(){draft?.clear();manager.remove();fold.clear();panel.remove();field.style.display=previous},update(){
      fold.update();
      const root=field.getRootNode();
      const res=root.querySelector("#wangp-resolution input")?.value?.match(/(\d{2,5})\s*[x×]\s*(\d{2,5})/i);
      const labels=[...root.querySelectorAll("label")];
      buttons.forEach((btn,i)=>{
        const side=(state?.trio?["Left","Center","Right"]:["Left","Right"])[i];
        if(!side)return;
        const find=key=>labels.find(l=>l.textContent.includes(side+" "+key));
        const name=side==="Center"?state.k2_center?.split("/").pop():find("character LoRA")?.querySelector("textarea")?.value?.split("/").pop();
        const strength=side==="Center"?(state.k2_center_strength??1):find("strength")?.closest(".block")?.querySelector("input[type=range]")?.value;
        const extras=state?.adapters?.[side]??state?.adapters?.[side.toLowerCase()]??[];
        const active=extras.filter(x=>x.name&&x.name!=="Off"&&Number(x.strength)!==0);
        const main=name&&name!=="Off"&&Number(strength)!==0;
        const first=main?name:active[0]?.name.split("/").pop();
        const count=active.length+Number(!!main);
        const title=(i+1)+" · "+side+" · "+(first?first+" × "+(main?strength:active[0].strength):"Off")+
          (count>1?" + "+(count-1):"");
        const caption=state?.trio?(i+1)+" / "+side:title;
        if(btn.textContent!==caption)btn.textContent=caption;
        btn.dataset.adapter=title;btn.title=title;
        btn.style.overflowWrap="anywhere";
      });
      const ratio=res?+res[1]/+res[2]:1;
      draft?.tick();
      if(last===field.value && aspect===ratio){manager.update();return}
      aspect=ratio;
      canvas.width=Math.round(540*Math.min(1,ratio));canvas.height=Math.round(540*Math.min(1,1/ratio));
      last=field.value;
      state={boxes:[[0,0,.5,1],[.5,0,1,1]],priority:0,...(last.startsWith("{")?JSON.parse(last):{layout:last||"hug"})};
      if(state.trio&&state.boxes?.length!==3)state.boxes=defaultBoxes(true);
      manager.update();
      layout.value=state.layout;priority.value=state.priority;
      sync.forEach(fn=>fn());draw();
    }};
  }
  let editor;
  setInterval(()=>{
    const root=document.querySelector("gradio-app")?.shadowRoot||document;
    const field=[...root.querySelectorAll("textarea")].find(el=>el.closest("label")?.textContent.includes("Krea regions ·"));
    const turbo=field?.closest("label").textContent.includes("Turbo");
    if(editor && (editor.field!==field||editor.turbo!==turbo||!editor.panel.isConnected)){editor.remove();editor=null}
    if(!field)return;
    try {editor??=mount(field,turbo);editor.update()}
    catch(err){editor?.remove();editor=null;console.warn("Krea regions editor",err)}
  },500);
})();
