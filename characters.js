// Mirror the native text slots so refreshed choices work without a server restart.
function hasTrigger(text,word){
  const escaped=word.replace(/[.*+?^$()|[\]\\]/g,"\\$&");
  return new RegExp("(^|[^\\p{L}\\p{N}_])"+escaped+"(?![\\p{L}\\p{N}_])","iu").test(text);
}
// Track positions in the original text so comments, blank lines and CRLF survive.
function promptUnits(text,kind,trio=false){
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
    for(const tag of line.matchAll(/\[[LCR]\]/g)){
      current.tags.push({name:tag[0],pos:match.index+tag.index});
    }
  }
  const marked=units.some(u=>u.tags.length);
  const invalid=units.findIndex(u=>u.tags.length&&u.tags.map(t=>t.name).join("")!==(trio?"[L][C][R]":"[L][R]"));
  const bad=invalid<0?"":"Request "+(invalid+1)+(trio?": use [L] [C] [R]. Check the queue mode.":": use one [L] followed by one [R]. Check the queue mode.");
  return {units,marked,bad};
}

function applyToUnits(text,units,side,word){
  let result=text;
  for(const {tags,end} of [...units].reverse()){
    if(!tags.length)continue;
    const index=tags.findIndex(t=>t.name==="["+side[0]+"]");
    if(index<0)continue;
    const start=tags[index].pos+3;
    const part=text.slice(start,tags[index+1]?.pos??end)
      .split(/\r\n?|\n/).filter(line=>!line.trimStart().startsWith("#")).join("\n");
    if(hasTrigger(part,word))continue;
    const suffix=part.trim()?",":"";
    result=result.slice(0,start)+" "+word+suffix+(/^\s/.test(part)?"":" ")+result.slice(start);
  }
  return result;
}

function swapSections(text,units,first="Left",second="Right"){
  // Work backwards so offsets in previous requests remain valid.
  for(const {tags,end} of [...units].reverse()){
    if(!tags.length)continue;
    const [i,j]=[first,second].map(side=>tags.findIndex(t=>t.name==="["+side[0]+"]")).sort((a,b)=>a-b);
    if(i<0||i===j)throw Error("Check character markers before swapping.");
    const a=tags[i].pos+3,b=tags[j].pos+3,stop=tags[j+1]?.pos??end;
    const left=text.slice(a,tags[i+1].pos),right=text.slice(b,stop);
    const l=left.trim(),r=right.trim();
    if(!l||!r)throw Error("Fill both marked sections before swapping.");
    text=text.slice(0,a)+left.replace(l,()=>r)+text.slice(tags[i+1].pos,b)+right.replace(r,()=>l)+text.slice(stop);
  }
  return text;
}

function characterManager(field, panel, turbo, prompts, insertTrigger, swapFields, getState, commit) {
  const root=field.getRootNode(), cards=[];
  const maxAdapters=4;
  let files=[], active=true;
  function readExtras(side){
    const stacks=getState()?.adapters;
    const value=stacks?.[side]??stacks?.[side.toLowerCase()];
    return Array.isArray(value)?value.map(item=>({...item})):[];
  }
  function writeExtras(side,entries){
    const state=getState();
    state.adapters={...state.adapters,[side.toLowerCase()]:entries};
    delete state.adapters[side];
    commit();
  }
  const enabled=item=>item.name&&item.name!=="Off"&&Number(item.strength)!==0;
  const extraLimit=card=>maxAdapters-Number(!!card.slot.value&&card.slot.value!=="Off");
  function newId(){return globalThis.crypto?.randomUUID?.()||("stack-"+Date.now()+"-"+Math.random().toString(36).slice(2))}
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
.kr-strength-hidden,.kr-native{display:none!important}
.kr-editor{container-type:inline-size;line-height:1.4;min-width:0}
.kr-editor [hidden]{display:none!important}
.kr-bar{flex-wrap:wrap;gap:6px;display:flex;justify-content:space-between;align-items:center}
.kr-bar button,.kr-card button{font:600 13px system-ui!important;cursor:pointer}
.kr-bar button{color:var(--link-text-color,#387bcc)}
.kr-grid{display:grid;align-items:start;gap:10px;grid-template-columns:minmax(0,1fr)}
@container (min-width:610px){.kr-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.kr-card{align-content:start;border:1px solid var(--border-color-primary,#8996a6);border-radius:10px;padding:12px!important;gap:9px!important;grid-template-columns:minmax(0,1fr)}
.kr-card strong{display:flex;align-items:center;gap:7px;font-weight:650}
.kr-card strong:before{content:"";border-radius:50%;width:9px;height:9px;background:#287fe5}
.kr-card[data-side=Right] strong:before{background:#df7024}
.kr-card[data-side=Center] strong:before{background:#119779}
.kr-grid.trio{grid-template-columns:minmax(0,1fr)}
.kr-grid.trio .kr-card:not(.current){display:none!important}
.kr-tabs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
.kr-tabs button{min-width:0;text-align:left;cursor:pointer;padding:8px;border:1px solid var(--border-color-primary,#8996a6);border-radius:8px;color:inherit}
.kr-tabs button[aria-pressed=true]{background:var(--background-fill-secondary);box-shadow:inset 0 -3px var(--side);border-color:var(--side)}
.kr-tabs small{display:block;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.kr-card .kr-active-strength input[type=number]{width:100%;box-sizing:border-box;background:var(--background-fill-secondary);color:inherit;border-radius:6px;padding:6px;border:1px solid var(--border-color-primary,#888)}
.kr-editor label{display:block;font-weight:550;font-size:13px}
.kr-editor select,.kr-editor textarea,.kr-card input{font:400 14px/1.4 system-ui!important;min-width:0;max-width:100%;margin-top:3px}
.kr-editor select{appearance:auto!important}
.kr-card input{display:block}
.kr-card button{flex:1}
.kr-card button:first-child{background:#1768b6!important;color:white!important;border-color:#1768b6!important}
.kr-card button:hover{filter:brightness(1.1)}
.kr-stack{display:grid;gap:7px;border-top:1px solid var(--border-color-primary,#8996a6);padding-top:9px}
.kr-stack-title{display:flex;align-items:center;justify-content:space-between;gap:8px;font-weight:650}
.kr-stack-item{display:grid;grid-template-columns:minmax(0,1fr) 76px 28px;gap:5px;align-items:center}
.kr-stack-item input,.kr-stack-item select{box-sizing:border-box;width:100%;height:34px;padding:4px 6px;margin:0!important;border:1px solid var(--border-color-primary,#888);border-radius:6px;color:inherit;background:var(--background-fill-secondary)}
.kr-stack-item select{text-overflow:ellipsis}
.kr-stack-item input{text-align:center;font-variant-numeric:tabular-nums!important}
.kr-stack-item.kr-turbo{grid-template-columns:minmax(0,1fr) 70px 30px 26px}
.kr-stack-item .kr-face{display:grid;place-items:center;height:30px;padding:0;border:1px solid var(--border-color-primary,#8996a6);border-radius:6px;background:var(--background-fill-secondary);color:var(--body-text-color-subdued,#808998)}
.kr-stack-item .kr-face[aria-pressed=true]{background:#1768b6;color:white;border-color:#1768b6}
.kr-stack-item .kr-face:disabled{cursor:default;opacity:.45}
.kr-stack-item small{grid-column:1/-1}
.kr-stack-item .kr-remove{height:30px;border-radius:6px;color:inherit;font-size:19px!important}
.kr-stack-item .kr-remove:hover{background:var(--background-fill-secondary);color:var(--error-text-color,#ce4242)}
.kr-stack-add{flex:0 0 auto!important;color:var(--link-text-color,#387bcc);padding:4px}
.kr-stack-add:disabled{opacity:.55;cursor:default}
.kr-editor small{font-size:12px;opacity:.84;line-height:1.45}
.kr-card small:empty,.kr-off>div,.kr-marked .kr-card>[data-prompt]{display:none!important}
.kr-hint{padding:7px 10px;border-left:3px solid #4785c7;background:var(--background-fill-secondary)}
.kr-editor summary{font-size:14px}
`;
  panel.prepend(style,bar,grid);
  const tabs=document.createElement("div");
  tabs.className="kr-tabs";
  grid.before(tabs);
  let current="Left";
  const tabSides=["Left","Center","Right"];
  for(const [i,side] of tabSides.entries()){
    const btn=document.createElement("button");
    btn.type="button";
    btn.style.setProperty("--side",["#287fe5","#119779","#df7024"][i]);
    btn.textContent=side;
    btn.append(document.createElement("small"));
    btn.onclick=()=>{current=side;renderTabs()};
    tabs.append(btn);
  }
  const hiddenRows=new Set();
  function restoreRows(){
    hiddenRows.forEach(row=>row.classList.remove("kr-strength-hidden"));
    hiddenRows.clear();
  }
  function renderTabs(){
    const three=!!getState()?.trio;
    if(!three)restoreRows();
    else for(const side of ["Left","Right"]){
      const row=sliderFor(side)?.closest(".row,.gradio-row");
      if(row&&!row.contains(panel)&&!hiddenRows.has(row)){
        row.classList.add("kr-strength-hidden");
        hiddenRows.add(row);
      }
    }
    tabs.hidden=!three;
    grid.classList.toggle("trio",three);
    swapPair.hidden=!three;
    const swapLabel=three?"Swap":"Swap characters";
    if(swap.textContent!==swapLabel)swap.textContent=swapLabel;
    for(const [i,side] of tabSides.entries()){
      const card=cards.find(c=>c.side===side),btn=tabs.children[i];
      btn.setAttribute("aria-pressed",String(side===current));
      if(!card)continue;
      card.box.hidden=side==="Center"&&!three;
      card.box.classList.toggle("current",side===current);
      const value=(card.slot.value||"Off").split("/").pop().replace(/\.safetensors$/i,"");
      if(btn.lastChild.textContent!==value)btn.lastChild.textContent=btn.title=value;
    }
  }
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
    if(!choice&&promptUnits(text,"PG",getState()?.trio).bad&&!promptUnits(text,"G",getState()?.trio).bad)
      return {input,text,...promptUnits(text,"G",getState()?.trio)};
    const kind=/^All the lines/i.test(choice)?"FG":/^Each new line/i.test(choice)?"G":"PG";
    return {input,text,...promptUnits(text,kind,getState()?.trio)};
  }
  const swap=document.createElement("button");
  swap.type="button";
  swap.textContent="⇄ Swap characters";
  swap.title="Swap adapters, strengths and character descriptions. Keep boxes in place.";
  swap.style.cursor="pointer";
  const swapPair=document.createElement("select");
  swapPair.setAttribute("aria-label","Characters to swap");
  swapPair.hidden=true;
  for(const pair of ["Left / Right","Left / Center","Center / Right"])swapPair.add(new Option(pair,pair));
  bar.append(swapPair,swap);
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
      const sides=getState().trio?swapPair.value.split(" / "):["Left","Right"];
      const updated=turbo&&marked?swapSections(text,units,...sides):text;
      const pair=sides.map(side=>cards.find(c=>c.side===side));
      const values=pair.map(c=>{
        if(!c||(c.side!=="Center"&&!sliderFor(c.side)))throw Error("Character controls unavailable.");
        return c.snapshot();
      });
      pair.forEach((card,i)=>card.restore(values[1-i]));
      if(updated!==text){
        input.value=updated;
        input.dispatchEvent(new Event("input",{bubbles:true}));
      }
      swapFields(values[1].adapters,values[0].adapters,...sides.map(s=>s.toLowerCase()));
      pair.forEach(card=>renderExtras(card,true));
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
  function renderExtras(card,force=false){
    if(!card.extraRows)return;
    const extras=readExtras(card.side),signature=JSON.stringify(extras);
    if(!force&&signature===card.extraSignature)return;
    card.extraSignature=signature;
    fill(card);
    card.extraRows.replaceChildren();
    const primary=card.slot.value||"Off";
    extras.forEach((entry,index)=>{
      const row=document.createElement("div");
      row.className="kr-stack-item";
      const label=card.side+" additional LoRA "+(index+1);
      const remove=document.createElement("button");
      remove.type="button";remove.className="kr-remove";remove.textContent="×";
      remove.title="Remove "+label;
      remove.setAttribute("aria-label",remove.title);
      const select=document.createElement("select");
      select.setAttribute("aria-label",label);
      select.add(new Option("Off","Off"));
      const used=new Set([primary,...extras.filter((_,i)=>i!==index).map(x=>x.name)].filter(x=>x&&x!=="Off"));
      for(const file of files){
        const option=new Option(file.replace(/\.safetensors$/i,""),file);
        option.disabled=used.has(file);
        select.add(option);
      }
      if(entry.name!=="Off"&&!files.includes(entry.name))select.add(new Option("Missing · "+entry.name,entry.name));
      select.value=entry.name;
      select.title=entry.name;
      const strength=document.createElement("input");
      Object.assign(strength,{type:"number",min:"-10",max:"10",step:"0.05",value:entry.strength??1,
        title:"Strength · −10 to 10 · 0 disables this LoRA"});
      strength.setAttribute("aria-label",label+" strength");
      const info=document.createElement("small");
      info.setAttribute("role","status");
      function rangeHint(){
        const bounds=strength.dataset.range?.split(",").map(Number);
        info.textContent=bounds&&entry.strength!==0&&(entry.strength<bounds[0]||entry.strength>bounds[1])
          ?"Outside the published range ("+bounds.join(" to ")+")":"";
      }
      if(entry.name&&entry.name!=="Off"){
        strength.profile=api("profile?name="+encodeURIComponent(entry.name));
        strength.profile.then(data=>{
          if(!strength.isConnected||!data.slider_range)return;
          strength.dataset.range=data.slider_range.join(",");
          strength.title+=" · Published range "+data.slider_range.join(" to ");
          rangeHint();
        }).catch(()=>{});
      }
      row.append(select,strength);
      if(turbo){
        row.classList.add("kr-turbo");
        const face=document.createElement("button");
        face.type="button";
        face.className="kr-face";
        face.disabled=!entry.name||entry.name==="Off";
        face.setAttribute("aria-label",label+" · Use during face refinement");
        face.innerHTML='<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="7" r="4"/><path d="M4 21v-2a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v2"/></svg>';
        function showFace(){
          const on=entry.face===true;
          face.setAttribute("aria-pressed",String(on));
          face.title="Face refinement "+(on?"ON":"OFF")+" · Include this LoRA when Refine faces individually is enabled.";
        }
        face.onclick=()=>{entry.face=!entry.face;showFace();persist()};
        showFace();
        row.append(face);
      }
      row.append(remove,info);
      card.extraRows.append(row);
      function persist(){
        card.extraSignature=JSON.stringify(extras);
        writeExtras(card.side,extras);
      }
      strength.onchange=()=>{
        const value=strength.valueAsNumber;
        const others=extras.filter((x,i)=>i!==index&&enabled(x)).length;
        if(!Number.isFinite(value)||Math.abs(value)>10){
          info.textContent="Enter a strength from −10 to 10.";
        }else if(value!==0&&entry.name!=="Off"&&others>=extraLimit(card)){
          info.textContent="Disable another LoRA first.";
        }else{
          entry.strength=value;
          rangeHint();
          persist();
        }
        strength.value=entry.strength??1;
      };
      remove.onclick=()=>{extras.splice(index,1);writeExtras(card.side,extras);renderExtras(card,true)};
      select.onchange=()=>{
        const selected=select.value;
        const full=extras.filter((x,i)=>i!==index&&enabled(x)).length>=extraLimit(card);
        extras[index]={id:newId(),name:selected,strength:full?0:1,face:false};
        writeExtras(card.side,extras);
        renderExtras(card,true);
        if(selected==="Off"||full)return;
        const number=card.extraRows.children[index].querySelector("input");
        let touched=false;
        number.addEventListener("input",()=>{touched=true},{once:true});
        number.profile.then(data=>{
          if(!number.isConnected||!active||touched||number===root.activeElement)return;
          const value=Number(data.strength);
          if(data.strength&&Number.isFinite(value)&&Math.abs(value)<=10){
            number.value=value;
            number.onchange();
          }
        }).catch(()=>{}); // Manual strength remains available without metadata.
      };
    });
    card.addExtra.disabled=extras.length>=extraLimit(card);
    card.addExtra.title=card.addExtra.disabled?"All slots in use.":"Add another independently weighted LoRA.";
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
    const stacked=new Set(readExtras(card.side).filter(x=>x.name!=="Off").map(x=>x.name));
    for(const file of files){
      const option=new Option(file.replace(/\.safetensors$/i,""),file);
      option.disabled=stacked.has(file)&&file!==name;
      card.select.add(option);
    }
    if(name!=="Off"&&!files.includes(name))card.select.add(new Option("Missing · "+name,name));
    card.select.value=name;
  }
  refresh.onclick=async()=>{
    refresh.disabled=true;
    status.textContent="Scanning…";
    try{
      files=await api("list");
      status.textContent=files.length+" LoRAs";
      cards.forEach(card=>{fill(card);card.load();renderExtras(card,true)});
    }catch(e){
      status.textContent="Refresh failed. Enter a relative LoRA path or Off. "+e.message;
      for(const card of cards)card.slot.closest(".row,.gradio-row")?.classList.remove("kr-native");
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
    const center=side==="Center";
    const old=slot.style.display;
    slot.style.display="none";
    const row=slot.closest(".row,.gradio-row");
    if(!center)row.classList.add("kr-native");
    box.dataset.side=side;
    power.parentElement.firstChild.textContent="Saved strength";
    box.className="kr-card";
    const head=document.createElement("strong");
    head.textContent=side+" character";
    box.prepend(head);
    const prompt=prompts.querySelector('[data-prompt="'+side.toLowerCase()+'"]');
    {
      const label=document.createElement("label");
      label.className="kr-active-strength";
      label.hidden=!center&&!getState().trio;
      label.textContent="Active strength";
      const input=document.createElement("input");
      input.type="number";input.min=0;input.max=2;input.step=.05;
      input.value=center?(getState().k2_center_strength??1):(sliderFor(side)?.value??1);
      input.onchange=()=>{
        const n=input.valueAsNumber;
        if(Number.isFinite(n)&&n>=0&&n<=2){
          if(center){getState().k2_center_strength=n;commit()}
          else{
            const slider=sliderFor(side);
            if(slider){slider.value=n;for(const type of ["input","change"])slider.dispatchEvent(new Event(type,{bubbles:true}))}
          }
        }
        input.value=center?(getState().k2_center_strength??1):(sliderFor(side)?.value??1);
      };
      label.append(input);box.append(label);
      slot.strength=input;
      if(center)slot.oninput=()=>{getState().k2_center=slot.value;commit()};
    }
    if(turbo&&prompt){prompt.hidden=false;box.append(prompt)}
    const stack=document.createElement("section");stack.className="kr-stack";
    const stackTitle=document.createElement("div");stackTitle.className="kr-stack-title";
    const stackLabel=document.createElement("span");stackLabel.textContent="Additional LoRAs";
    const addExtra=document.createElement("button");addExtra.type="button";addExtra.className="kr-stack-add";addExtra.textContent="+ Add LoRA";
    stackTitle.append(stackLabel,addExtra);
    const extraRows=document.createElement("div");extraRows.style.cssText="display:grid;gap:7px";
    stack.append(stackTitle,extraRows);box.append(stack);
    grid.append(box);
    let serial=0,dirty=false;
    const card={slot,select,box,extraRows,addExtra,remove(){serial++;row?.classList.remove("kr-native");if(prompt)prompts.append(prompt);box.remove();slot.style.display=old}};
    card.side=side;
    card.snapshot=()=>({name:slot.value||"Off",strength:center?(getState().k2_center_strength??1):sliderFor(side).value,adapters:readExtras(side),
      word:trigger.value,power:power.value,source:info.textContent,dirty,
      pending:trigger.disabled&&slot.value!=="Off"});
    card.restore=value=>{
      serial++;
      card.name=slot.value=value.name;
      slot.dispatchEvent(new Event("input",{bubbles:true}));
      fill(card);
      if(center){
        getState().k2_center=value.name;
        getState().k2_center_strength=Number(value.strength);
      }else{
        const slider=sliderFor(side);
        slider.value=value.strength;
        for(const type of ["input","change"])slider.dispatchEvent(new Event(type,{bubbles:true}));
      }
      trigger.value=value.word;
      power.value=value.power;
      info.textContent=value.source;
      dirty=value.dirty;
      renderExtras(card,true);
      lock(value.name==="Off");
      card.refreshOff();
      if(value.pending)card.load();
    };
    card.refreshOff=()=>box.classList.toggle("kr-off",(slot.value||"Off")==="Off"&&
      !readExtras(side).some(enabled));
    card.refreshExtras=force=>renderExtras(card,force);
    addExtra.onclick=()=>{
      const extras=readExtras(side);
      if(extras.length>=extraLimit(card)){info.textContent="Remove an extra LoRA before adding another.";return}
      extras.push({id:newId(),name:"Off",strength:1,face:false});
      writeExtras(side,extras);renderExtras(card,true);
    };
    function display(data){
      trigger.value=data.trigger||"";
      power.value=data.strength||"";
      info.textContent="Trigger · "+(data.trigger_source||"unknown")+" / Strength · "+(data.strength_source||"unknown")+" "+(data.warning||"");
      dirty=false;
    }
    function lock(value){for(const el of [apply,save,trigger,power])el.disabled=value}
    const triggerKey=side.toLowerCase()+"Trigger";
    card.triggerState=()=>JSON.stringify(getState()?.[triggerKey]);
    trigger.oninput=()=>{
      dirty=true;
      if(turbo){
        getState()[triggerKey]={name:slot.value,word:trigger.value.trim()};
        card.lastTrigger=card.triggerState();
        commit();
      }
    };
    power.oninput=()=>{dirty=true};
    card.load=async(body)=>{
      const name=slot.value||"Off";
      if(!body&&card.name===name&&dirty&&card.lastTrigger===card.triggerState())return;
      card.name=name;
      card.lastTrigger=card.triggerState();
      const id=++serial;
      lock(true);
      if(!body)display({});
      card.refreshOff();
      if(name==="Off"){info.textContent="";renderExtras(card);return}
      info.textContent=body?"Saving…":"Reading…";
      try{
        const data=await api("profile?name="+encodeURIComponent(name),body);
        if(id===serial){
          display(data);lock(false);
          const manual=getState()?.[triggerKey];
          if(turbo&&!body&&manual?.name===name){
            trigger.value=manual.word;
            info.textContent="Trigger · manual / Strength · "+(data.strength_source||"unknown");
          }
          if(body){
            if(turbo){delete getState()[triggerKey];card.lastTrigger=card.triggerState();commit()}
            info.textContent="Saved. "+info.textContent;
          }
        }
      }catch(e){if(id===serial){info.textContent=e.message;lock(false)}}
    };
    select.onchange=()=>{
      if(select.value!=="Off"&&readExtras(side).filter(enabled).length>=maxAdapters){
        info.textContent="Disable one extra first.";select.value=slot.value||"Off";return;
      }
      if(select.value!=="Off"&&readExtras(side).some(x=>x.name===select.value)){
        info.textContent="Already selected in Additional LoRAs.";select.value=slot.value||"Off";return;
      }
      slot.value=select.value;
      slot.dispatchEvent(new Event("input",{bubbles:true}));
      card.load();
      renderExtras(card,true);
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
      if(raw&&center){slot.strength.value=raw;slot.strength.onchange()}
      else if(raw){
        const label=[...scope.querySelectorAll("label")].find(l=>l.textContent.includes(side+" strength"));
        const slider=label?.closest(".block")?.querySelector("input[type=range]")||label?.querySelector("input[type=range]");
        if(!slider){info.textContent="Set the strength manually.";return}
        slider.value=raw;
        for(const type of ["input","change"])slider.dispatchEvent(new Event(type,{bubbles:true}));
      }

      info.textContent=turbo?"Applied to current settings.":"Raw uses the main prompt. Add the trigger there.";
    };
    cards.push(card);
    fill(card);card.load();renderExtras(card,true);card.refreshOff();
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
      if(card.side!=="Center"){
        card.slot.strength.parentElement.hidden=!getState().trio;
        const slider=sliderFor(card.side);
        if(slider&&root.activeElement!==card.slot.strength)card.slot.strength.value=slider.value;
      }
      if(card.side==="Center"){
        card.slot.value=getState().k2_center||"Off";
        if(root.activeElement!==card.slot.strength)card.slot.strength.value=getState().k2_center_strength??1;
      }
      if(!card.box.isConnected||card.side!=="Center"&&!card.slot.closest("label")?.textContent.includes("character LoRA")){
        card.remove();cards.splice(cards.indexOf(card),1);
        continue;
      }
      if(card.name!==(card.slot.value||"Off")||card.lastTrigger!==card.triggerState()){
        fill(card);card.load();renderExtras(card,true)
      }
      card.refreshExtras();card.refreshOff();
    }
    if(cards.filter(c=>c.side!=="Center").length<2){
      for(const side of ["Left","Right"]){
        const slot=[...scope.querySelectorAll("textarea")].find(t=>t.closest("label")?.textContent.includes(side+" character LoRA"));
        if(slot&&!cards.some(c=>c.slot===slot))attach(slot,side);
      }
    }
    if(getState()?.trio&&!cards.some(c=>c.side==="Center")){
      const slot=document.createElement("input");
      slot.value=getState().k2_center||"Off";
      attach(slot,"Center");
      current="Center";
    }
    renderTabs();
  }
  refresh.click();
  return {update,remove(){restoreRows();active=false;cards.forEach(c=>c.remove());cards.length=0}};
}
