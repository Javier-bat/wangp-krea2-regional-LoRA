// Mirror the native text slots so refreshed choices work without a server restart.
function hasTrigger(text,word){
  const escaped=word.replace(/[.*+?^$()|[\]\\]/g,"\\$&");
  return new RegExp("(^|[^\\p{L}\\p{N}_])"+escaped+"(?![\\p{L}\\p{N}_])","iu").test(text);
}
// Track positions in the original text so comments, blank lines and CRLF survive.
function promptUnits(text,kind){
  const units=[];
  let current=null;
  for(const match of text.matchAll(/[^\r\n]*(?:\r\n?|\n|$)/g)){
    const line=match[0].replace(/[\r\n]+$/,"");
    if(line.trimStart().startsWith("#"))continue;
    if(!line.trim()){
      if(kind==="PG")current=null;
      continue;
    }
    if(!current||kind==="G"){
      current={tags:[],end:0};
      units.push(current);
    }
    current.end=match.index+line.length;
    for(const tag of line.matchAll(/\[[LR]\]/g)){
      current.tags.push({name:tag[0],pos:match.index+tag.index});
    }
  }
  const marked=units.some(u=>u.tags.length);
  const invalid=units.findIndex(u=>u.tags.length&&u.tags.map(t=>t.name).join("")!=="[L][R]");
  const bad=invalid<0?"":"Request "+(invalid+1)+": use one [L] followed by one [R]. Check the queue mode.";
  return {units,marked,bad};
}

function applyToUnits(text,units,side,word){
  let result=text;
  for(const {tags,end} of [...units].reverse()){
    if(!tags.length)continue;
    const left=side==="Left";
    const start=tags[left?0:1].pos+3;
    const part=text.slice(start,left?tags[1].pos:end)
      .split(/\r\n?|\n/).filter(line=>!line.trimStart().startsWith("#")).join("\n");
    if(hasTrigger(part,word))continue;
    const suffix=part.trim()?",":"";
    result=result.slice(0,start)+" "+word+suffix+(/^\s/.test(part)?"":" ")+result.slice(start);
  }
  return result;
}

function swapSections(text,units){
  // Work backwards so offsets in previous requests remain valid.
  for(const {tags,end} of [...units].reverse()){
    if(!tags.length)continue;
    const a=tags[0].pos+3,b=tags[1].pos;
    const left=text.slice(a,b),right=text.slice(b+3,end);
    const l=left.trim(),r=right.trim();
    if(!l||!r)throw Error("Fill both marked sections before swapping.");
    text=text.slice(0,a)+left.replace(l,()=>r)+"[R]"+right.replace(r,()=>l)+text.slice(end);
  }
  return text;
}

function characterManager(field, panel, turbo, prompts, insertTrigger, swapFields) {
  const root=field.getRootNode(), cards=[];
  let files=[], active=true;
  const bar=document.createElement("div"), status=document.createElement("small");
  const refresh=document.createElement("button");
  refresh.type="button";
  refresh.textContent="↻ Refresh LoRAs";
  refresh.style.cssText="cursor:pointer;font-weight:600;padding:6px";
  status.setAttribute("role","status");
  bar.append(refresh,status);
  const scope=field.closest(".row,.gradio-row").parentElement;
  const grid=document.createElement("div"),style=document.createElement("style");
  grid.className="kr-grid";bar.className="kr-bar";
  style.textContent=`
.kr-native{display:none!important}
.kr-editor{container-type:inline-size;line-height:1.4;min-width:0}
.kr-bar{display:flex;justify-content:space-between;align-items:center}
.kr-bar button,.kr-card button{font:600 13px system-ui!important;cursor:pointer}
.kr-bar button{color:var(--link-text-color,#387bcc)}
.kr-grid{display:grid;gap:10px;grid-template-columns:minmax(0,1fr)}
@container (min-width:610px){.kr-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.kr-card{border:1px solid var(--border-color-primary,#8996a6);border-radius:10px;padding:12px!important;gap:9px!important;grid-template-columns:minmax(0,1fr)}
.kr-card strong{display:flex;align-items:center;gap:7px;font-weight:650}
.kr-card strong:before{content:"";border-radius:50%;width:9px;height:9px;background:#287fe5}
.kr-card:nth-child(2) strong:before{background:#df7024}
.kr-editor label{display:block;font-weight:550;font-size:13px}
.kr-editor select,.kr-editor textarea,.kr-card input{font:400 14px/1.4 system-ui!important;min-width:0;max-width:100%;margin-top:3px}
.kr-editor select{appearance:auto!important}
.kr-card input{display:block}
.kr-card button{flex:1}
.kr-card button:first-child{background:#1768b6!important;color:white!important;border-color:#1768b6!important}
.kr-card button:hover{filter:brightness(1.1)}
.kr-editor small{font-size:12px;opacity:.84;line-height:1.45}
.kr-card small:empty,.kr-off>div,.kr-marked .kr-card>label{display:none!important}
.kr-hint{padding:7px 10px;border-left:3px solid #4785c7;background:var(--background-fill-secondary)}
.kr-editor summary{font-size:14px}
`;
  panel.prepend(style,bar,grid);
  const hint=panel.querySelector(".kr-hint");
  function mode(){
    const input=[...root.querySelectorAll("#wangp-prompt-advanced textarea,#wangp-prompt-wizard textarea")].find(t=>t.getClientRects().length);
    const text=input?.value||"";
    const choices=[...root.querySelectorAll("input")].filter(el=>
      /^(Each new (line|paragraph)|All the lines are part)/i.test(el.value)
      && el.closest(".block")?.textContent.includes("How to Process each Line"));
    const selector=choices.find(el=>el.getClientRects().length)||choices.find(el=>
      el.closest('[role="tabpanel"]')===input?.closest('[role="tabpanel"]'));
    const choice=selector?.value||"";
    if(!choice&&promptUnits(text,"PG").bad&&!promptUnits(text,"G").bad)
      return {input,text,...promptUnits(text,"G")};
    const kind=/^All the lines/i.test(choice)?"FG":/^Each new line/i.test(choice)?"G":"PG";
    return {input,text,...promptUnits(text,kind)};
  }
  const swap=document.createElement("button");
  swap.type="button";
  swap.textContent="⇄ Swap characters";
  swap.title="Swap adapters, strengths and character descriptions. Keep boxes in place.";
  swap.style.cursor="pointer";
  bar.append(swap);
  const feedback=document.createElement("small");
  feedback.setAttribute("role","status");
  bar.after(feedback);
  feedback.hidden=true;
  function sliderFor(side){
    const label=[...scope.querySelectorAll("label")].find(l=>l.textContent.trim()===side+" strength");
    return label?.closest(".block")?.querySelector("input[type=range]");
  }
  swap.onclick=()=>{
    feedback.hidden=false;
    try{
      const {input,text,marked,bad,units}=mode();
      if(turbo&&!input)throw Error("Main prompt unavailable.");
      if(turbo&&bad)throw Error(bad);
      const updated=turbo&&marked?swapSections(text,units):text;
      const pair=["Left","Right"].map(side=>cards.find(c=>c.side===side));
      const values=pair.map(c=>{
        if(!c||!sliderFor(c.side))throw Error("Character controls unavailable.");
        return c.snapshot();
      });
      pair.forEach((card,i)=>card.restore(values[1-i]));
      if(updated!==text){
        input.value=updated;
        input.dispatchEvent(new Event("input",{bubbles:true}));
      }
      swapFields();
      feedback.textContent=turbo?"Swapped characters · "+units.filter(u=>u.tags.length).length+" marked requests. Boxes unchanged.":"Swapped adapters and strengths. Check triggers in the Raw prompt.";
    }catch(e){feedback.textContent=e.message}
  };
  function applyWord(side,word){
    const {input,text,marked,bad,units}=mode();
    if(!input)return "Main prompt unavailable.";
    if(bad)return bad;
    if(!marked){insertTrigger(side.toLowerCase(),word);return ""}
    const updated=applyToUnits(text,units,side,word);
    if(updated!==text){
      input.value=updated;
      input.dispatchEvent(new Event("input",{bubbles:true}));
    }
    return "";
  }
  async function api(url,body) {
    const response=await fetch(new URL("krea_regions/"+url,document.baseURI),{
      cache:"no-store", ...(body?{method:"POST",headers:{"Content-Type":"application/json","X-Krea-Regions":"save"},body:JSON.stringify(body)}:{})
    });
    const data=await response.json();
    if(!response.ok)throw Error(data.detail||"Character request failed");
    return data;
  }
  function fill(card){
    const name=card.slot.value||"Off";
    card.select.replaceChildren(new Option("Off","Off"));
    for(const file of files)card.select.add(new Option(file.replace(/\.safetensors$/i,""),file));
    if(name!=="Off"&&!files.includes(name))card.select.add(new Option("Missing · "+name,name));
    card.select.value=name;
  }
  refresh.onclick=async()=>{
    refresh.disabled=true;
    status.textContent="Scanning…";
    try{
      files=await api("list");
      status.textContent=files.length+" LoRAs";
      cards.forEach(card=>{fill(card);card.load()});
    }catch(e){
      status.textContent="Refresh failed. Enter a relative LoRA path or Off. "+e.message;
      for(const card of cards)card.slot.closest(".row,.gradio-row").classList.remove("kr-native");
    }
    finally{refresh.disabled=false}
  };
  function attach(slot,side){
    const box=document.createElement("div");
    box.style.cssText="display:grid;gap:6px;min-width:0;padding:6px";
    box.innerHTML='<select style="width:100%;min-width:0"></select><div style="display:grid;grid-template-columns:3fr 2fr;gap:6px"><label>Trigger<input placeholder="Unknown" maxlength="256"></label><label>Strength<input placeholder="1.2 or 1–1.4"></label></div><small role="status"></small><div style="display:flex;gap:8px;flex-wrap:wrap"><button type="button">Apply</button><button type="button">Save defaults</button></div>';
    const select=box.querySelector("select"),[trigger,power]=box.querySelectorAll("input");
    select.setAttribute("aria-label",side+" character LoRA");
    const [apply,save]=box.querySelectorAll("button"), info=box.querySelector("small");
    for(const el of [trigger,power,select,apply,save])el.style.cssText+=";box-sizing:border-box;padding:6px;border:1px solid var(--border-color-primary,#888);border-radius:6px;color:inherit;background:var(--background-fill-secondary)";
    trigger.style.width=power.style.width="100%";
    apply.style.cursor=save.style.cursor="pointer";
    const old=slot.style.display;
    slot.style.display="none";
    const row=slot.closest(".row,.gradio-row");
    row.classList.add("kr-native");
    box.className="kr-card";
    const head=document.createElement("strong");
    head.textContent=side+" character";
    box.prepend(head);
    const prompt=prompts.firstElementChild;
    if(turbo&&prompt)box.append(prompt);
    grid.append(box);
    let serial=0,dirty=false;
    const card={slot,select,box,remove(){serial++;row.classList.remove("kr-native");if(prompt)prompts.append(prompt);box.remove();slot.style.display=old}};
    card.side=side;
    card.snapshot=()=>({name:slot.value||"Off",strength:sliderFor(side).value,
      word:trigger.value,power:power.value,source:info.textContent,dirty,
      pending:trigger.disabled&&slot.value!=="Off"});
    card.restore=value=>{
      serial++;
      card.name=slot.value=value.name;
      slot.dispatchEvent(new Event("input",{bubbles:true}));
      fill(card);
      const slider=sliderFor(side);
      slider.value=value.strength;
      for(const type of ["input","change"])slider.dispatchEvent(new Event(type,{bubbles:true}));
      trigger.value=value.word;
      power.value=value.power;
      info.textContent=value.source;
      dirty=value.dirty;
      box.classList.toggle("kr-off",value.name==="Off");
      lock(value.name==="Off");
      if(value.pending)card.load();
    };
    function display(data){
      trigger.value=data.trigger||"";
      power.value=data.strength||"";
      info.textContent="Trigger · "+(data.trigger_source||"unknown")+" / Strength · "+(data.strength_source||"unknown")+" "+(data.warning||"");
      dirty=false;
    }
    function lock(value){for(const el of [apply,save,trigger,power])el.disabled=value}
    trigger.oninput=power.oninput=()=>{dirty=true};
    card.load=async(body)=>{
      const name=slot.value||"Off";
      if(!body&&card.name===name&&dirty)return;
      card.name=name;
      const id=++serial;
      lock(true);
      if(!body)display({});
      box.classList.toggle("kr-off",name==="Off");
      if(name==="Off"){info.textContent="";return}
      info.textContent=body?"Saving…":"Reading…";
      try{
        const data=await api("profile?name="+encodeURIComponent(name),body);
        if(id===serial){display(data);lock(false);if(body)info.textContent="Saved. "+info.textContent}
      }catch(e){if(id===serial){info.textContent=e.message;lock(false)}}
    };
    select.onchange=()=>{
      slot.value=select.value;
      slot.dispatchEvent(new Event("input",{bubbles:true}));
      card.load();
    };
    save.onclick=()=>card.load({trigger:trigger.value.trim(),strength:power.value.trim()});
    apply.onclick=()=>{
      const raw=power.value.trim().replace(",",".");
      if(raw&&(!/^\d*\.?\d+$/.test(raw)||Number(raw)>2)){
        info.textContent="Choose one strength from the range (0–2), then apply.";
        return;
      }
      if(turbo&&trigger.value.trim()){
        const error=applyWord(side,trigger.value.trim());
        if(error){info.textContent=error;return}
      }
      if(raw){
        const label=[...scope.querySelectorAll("label")].find(l=>l.textContent.includes(side+" strength"));
        const slider=label?.closest(".block")?.querySelector("input[type=range]")||label?.querySelector("input[type=range]");
        if(!slider){info.textContent="Set the strength manually.";return}
        slider.value=raw;
        for(const type of ["input","change"])slider.dispatchEvent(new Event(type,{bubbles:true}));
      }

      info.textContent=turbo?"Applied to current settings.":"Raw uses the main prompt. Add the trigger there.";
    };
    cards.push(card);
    fill(card);card.load();
  }
  function update(){
    if(!active)return;
    if(turbo){
      const {marked,bad}=mode();
      grid.classList.toggle("kr-marked",!!(marked||bad));
      const note=bad?bad:marked?"Main prompt · Apply updates each marked request. Separate prompts are paused.":hint.dataset.promptHelp;
      if(hint.textContent!==note)hint.textContent=note;
    }
    for(const card of [...cards]){
      if(!card.box.isConnected||!card.slot.closest("label")?.textContent.includes("character LoRA")){
        card.remove();cards.splice(cards.indexOf(card),1);
      }else if(card.name!==(card.slot.value||"Off")){fill(card);card.load()}
    }
    if(cards.length<2){
      for(const side of ["Left","Right"]){
        const slot=[...scope.querySelectorAll("textarea")].find(t=>t.closest("label")?.textContent.includes(side+" character LoRA"));
        if(slot&&!cards.some(c=>c.slot===slot))attach(slot,side);
      }
    }
  }
  refresh.click();
  return {update,remove(){active=false;cards.forEach(c=>c.remove());cards.length=0}};
}
