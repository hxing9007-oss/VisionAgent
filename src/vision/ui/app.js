"use strict";
const $=id=>document.getElementById(id);
const token=new URLSearchParams(location.hash.slice(1)).get("key");
history.replaceState(null,"","/");
const state={id:null,chat:null,page:"assistant",files:[],window:null,busy:false,seq:null,selectSerial:0,showDebug:new Set()};
const active=new Set(["planning","awaiting","queued","running","paused"]);
const names={planning:"正在生成计划",awaiting:"等待确认",queued:"等待执行",running:"正在执行",paused:"已暂停",
  completed:"任务完成",failed:"任务失败",cancelled:"已停止",interrupted:"上次运行中断"};
const icons={new:"M12 5v14M5 12h14",sidebar:"M4 5h16v14H4zM9 5v14",skills:"M12 3l9 9-9 9-9-9zM9 12h6M12 9v6",settings:"M5 6h14M5 12h14M5 18h14M9 4v4M15 10v4M10 16v4",more:"M5 12h.1M12 12h.1M19 12h.1",attach:"M12 5v14M5 12h14",done:"M5 12l4 4 10-10",failed:"M7 7l10 10M17 7L7 17",running:"M12 3a9 9 0 1 1-9 9",pending:"M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18M12 7v5l3 2"};
Object.assign(icons,{knowledge:"M12 6Q7 3 3 5v14q4-2 9 1 5-3 9-1V5q-4-2-9 1v14",
  evaluation:"M4 4v16h16M8 15v-3M13 15V6M18 15V9",security:"M12 3l8 3v5q0 6-8 10-8-4-8-10V6l8-3M9 11l2 2 4-4"});
function icon(name){
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg"), path=document.createElementNS(ns,"path");
  svg.setAttribute("viewBox","0 0 24 24");svg.setAttribute("aria-hidden","true");svg.classList.add("icon");
  path.setAttribute("d",icons[name]);svg.append(path);return svg;
}
for(const [selector,name] of [["#newChat","new"],["#collapse","sidebar"],["#chatMenu","more"],["#attachMenu summary","attach"]])
  document.querySelector(selector).prepend(icon(name));
const toolLabels={read_document:"正在读取文件",export_report:"正在生成报告",move_file:"正在移动文件",
  search_knowledge:"正在检索知识库",call_mcp:"正在核对并调用 MCP 工具",
  write_word:"正在创建 Word 文档",describe_images:"正在分析多张图片",list_desktop_apps:"正在读取应用名称",
  copy_file:"正在复制文件",find_duplicates:"正在比对文件",list_files:"正在查找文件",
  fill_form:"正在填写窗口",control_window:"正在操作窗口",observe_window:"正在识别窗口",describe_image:"正在分析图片"};
const node=(tag,text,cls)=>{
  const el=document.createElement(tag);
  if(text!==undefined)el.textContent=text;
  if(cls)el.className=cls;
  return el;
};
function action(text,fn,cls){
  const el=node("button",text,cls);
  el.type="button";el.onclick=()=>perform(fn);
  return el;
}
function notice(message="",error=false){
  $("notice").textContent=message;
  $("notice").hidden=!message;
  $("notice").dataset.error=String(error);
}
async function perform(fn){
  try{notice();await fn();}
  catch(error){notice(error.name==="AbortError"?"操作已停止":error.message,true);}
}
async function request(path,{method="GET",data,raw=false,signal}={}){
  const headers={Authorization:"Bearer "+(token||"")};
  if(method!=="GET" && method!=="DELETE"){
    headers["Content-Type"]="application/json";
    data=JSON.stringify(data??{});
  }
  const response=await fetch(path,{method,headers,body:data,cache:"no-store",signal});
  if(!response.ok){
    const result=await response.json().catch(()=>({}));
    throw new Error(typeof result.detail==="string"?result.detail:"操作失败，请核对输入后重试");
  }
  return raw?response:response.json();
}
const post=(path,data)=>request(path,{method:"POST",data});
const update=(path,data,method="PUT")=>request(path,{method,data});
function table(headers,rows){
  if(!rows.length)return node("p","暂无记录","muted");
  const table=node("table");
  const head=table.createTHead().insertRow();
  headers.forEach(label=>head.append(node("th",label)));
  const body=table.createTBody();
  for(const row of rows){const tr=body.insertRow();row.forEach(value=>tr.append(node("td",value)));}
  return table;
}
function dialog(title,text="",options=[],input=null,content=null){
  return new Promise(resolve=>{
    const dialog=$("dialog"), field=$("dialogInput");
    if(dialog.open){resolve(["cancel",""]);return;}
    $("dialogTitle").textContent=title;
    $("dialogText").textContent=text;
    $("dialogPreview").replaceChildren(...(content?[content]:[]));
    field.hidden=input===null;
    field.value=input||"";
    const finish=id=>{
      const value=field.value;
      dialog.close(id);
      resolve([id,value]);
    };
    dialog.oncancel=event=>{event.preventDefault();finish("cancel");};
    dialog.querySelector("form").onsubmit=event=>{
      event.preventDefault();
      if(input!==null)finish(options[0]?.[1]||"cancel");
    };
    $("dialogActions").replaceChildren(...options.map(([label,id])=>{
      const button=node("button",label,id==="confirm"?"primary":"");
      button.type="button";button.value=id;
      button.onclick=()=>finish(id);
      return button;
    }));
    dialog.returnValue="cancel";
    dialog.querySelector('button[value="cancel"]').onclick=event=>{event.preventDefault();finish("cancel");};
    dialog.showModal();
    if(input!==null)field.focus();
  });
}
$("collapse").onclick=()=>{
  const compact=document.body.classList.toggle("compact");
  localStorage.setItem("visionagent-collapsed",String(compact));
};
document.body.classList.toggle("compact",localStorage.getItem("visionagent-collapsed")==="true");
const initialTheme=localStorage.getItem("visionagent-theme")||localStorage.getItem("theme")||"light";
document.documentElement.dataset.theme=initialTheme;
function theme(){
  const theme=document.documentElement.dataset.theme==="dark"?"light":"dark";
  document.documentElement.dataset.theme=theme;
  localStorage.setItem("visionagent-theme",theme);
}
function show(page){
  state.page=page;
  for(const section of document.querySelectorAll("main > .page"))section.hidden=section.id!==page;
  $("back").hidden=page==="assistant";
  $("chatMenu").hidden=page!=="assistant"||!state.id;
  $("title").hidden=page!=="assistant";
  $("title").textContent=page==="assistant"?state.chat?.title||"智能助手":"";
  for(const link of document.querySelectorAll("[data-page]"))link.setAttribute("aria-current",link.dataset.page===page?"page":"false");
  if(page==="skills")perform(()=>Promise.all([loadSkills(),loadTools(),views.connections()]));
  if(page==="settings")perform(settings);
  if(page==="knowledge")perform(views.library);
  if(page==="evaluation")perform(views.evaluation);
  if(page==="security")perform(views.security);
}
$("back").onclick=()=>show("assistant");
for(const el of document.querySelectorAll("[data-page]")){
  el.title=el.textContent;el.setAttribute("aria-label",el.title);el.prepend(icon(el.dataset.page));
  el.onclick=()=>show(el.dataset.page);
}
async function historyList(){
  const input=$("search").value.trim();
  const {chats}=await request("/api/chats?q="+encodeURIComponent(input));
  if($("search").value.trim()!==input)return;
  const items=[];
  let group="";
  const yesterday=new Date();yesterday.setDate(yesterday.getDate()-1);
  for(const chat of chats){
    const day=new Date(chat.updated*1000).toDateString();
    const section=day===new Date().toDateString()?"今天":day===yesterday.toDateString()?"昨天":"更早";
    if(section!==group){items.push(node("h2",section,"history-label"));group=section;}
    const row=node("div",undefined,"history-row"+(chat.id===state.id?" active":""));
    const button=action(chat.title,()=>openChat(chat.id));
    button.title=chat.title;
    if(chat.id===state.id)button.setAttribute("aria-current","true");
    const more=action("",()=>chatActions(chat),"quiet history-menu");
    more.append(icon("more"));more.setAttribute("aria-label",chat.title+" 的会话操作");
    row.append(button,more);items.push(row);
  }
  $("history").replaceChildren(...items);
}
let searchTimer;
$("search").oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>perform(historyList),180);};
async function openChat(id){
  const serial=++state.selectSerial;
  const chat=await request("/api/chats/"+id);
  if(serial!==state.selectSerial)return;
  if(id!==state.id){
    if(state.id)state.importController?.abort();
    clearAttachments();state.window=null;$("prompt").value="";
  }
  state.id=id;state.chat=chat;
  subscribe(id);
  localStorage.setItem("visionagent-current-chat",id);
  show("assistant");render(true);await historyList();
}
async function newChat(){
  const chat=await post("/api/chats");
  $("search").value="";
  await openChat(chat.id);$("prompt").focus();
  return chat.id;
}
$("newChat").onclick=()=>perform(newChat);
async function ensureChat(){return state.id||await newChat();}
async function refresh(scroll=false){
  if(!state.id)return;
  const id=state.id;
  const serial=state.refreshSerial=(state.refreshSerial||0)+1;
  const chat=await request("/api/chats/"+id);
  if(state.id!==id||serial!==state.refreshSerial)return;
  state.chat=chat;render(scroll);
}
async function chatActions(chat,themeOption=false){
  const options=[["重命名","rename"],["删除会话","delete"]];
  if(themeOption)options.push(["切换主题","theme"]);
  const [choice]=await dialog(chat.title,"",options);
  if(choice==="theme")theme();
  if(choice==="rename"){
    const [confirmed,title]=await dialog("重命名会话","",[["保存","confirm"]],chat.title);
    if(confirmed==="confirm"){
      await update("/api/chats/"+chat.id,{title},"PATCH");
      if(state.id===chat.id)await refresh();
      await historyList();
    }
  }
  if(choice==="delete"){
    const [confirmed]=await dialog("删除会话？","这会删除本机对话内容，已生成文件和撤销记录会保留。",[["删除","confirm"]]);
    if(confirmed!=="confirm")return;
    await request("/api/chats/"+chat.id,{method:"DELETE"});
    if(state.id===chat.id){
      state.id=state.chat=state.window=null;subscribe(null);clearAttachments();
      localStorage.removeItem("visionagent-current-chat");
      show("assistant");render();
    }
    await historyList();
  }
}
$("chatMenu").onclick=()=>perform(()=>state.chat&&chatActions(state.chat,true));
async function setScope(value){
  if(state.importController)throw Error("请先完成或停止附件导入");
  const id=await ensureChat();
  const next=await update("/api/chats/"+id,{scope:value},"PATCH");
  if(state.id===id){state.chat=next;clearAttachments();await refresh();renderAttachments();}
}
async function folder(){
  let selected;
  if(window.pywebview?.api?.directory){
    selected=await window.pywebview.api.directory();
  }else{
    const [choice,path]=await dialog("授权本机文件夹","输入本机文件夹的绝对路径。",[["授权","confirm"]],state.chat?.scope||"");
    selected=choice==="confirm"?path.trim():null;
  }
  if(selected) await setScope(selected);
  return selected;
}
$("settingsFolder").onclick=()=>perform(folder);
$("folder").onclick=()=>{$("attachMenu").open=false;perform(folder);};
$("clearHistory").onclick=()=>perform(async()=>{
  const [choice]=await dialog("清空所有会话？","本机对话内容会删除，文件和撤销记录会保留。",[["清空","confirm"]]);
  if(choice!=="confirm")return;
  const result=await request("/api/chats",{method:"DELETE"});
  state.id=state.chat=state.window=null;subscribe(null);clearAttachments();localStorage.removeItem("visionagent-current-chat");
  render();await historyList();notice("已删除 "+result.removed+" 个会话");
});
$("clearScope").onclick=()=>perform(async()=>{if(state.chat?.scope)await setScope("");else notice("当前会话未授权文件夹");});
async function windowGrant(){
  const id=await ensureChat();
  const options=state.window?[["切换到窗口","focus"],["撤销窗口授权","close"]]:[["授权本地测试窗口","open"]];
  const [choice]=await dialog("选择软件窗口","当前支持 VisionAgent 的本地测试窗口。只有批准后的任务可写入表单。",options);
  if(state.id!==id)return;
  if(choice==="open"){state.window=await post("/api/window/open");}
  if(choice==="focus"){const r=await post("/api/window/focus");if(!r.focused)notice("窗口未切到前台，请在任务栏选择测试窗口。");}
  if(choice==="close"){await post("/api/window/close");state.window=null;}
  renderAttachments();
}
$("settingsWindow").onclick=()=>perform(windowGrant);
$("window").onclick=()=>{$("attachMenu").open=false;perform(windowGrant);};
const attachmentUrl=(cid,name,view="meta")=>"/api/chats/"+cid+"/attachment?"+new URLSearchParams({name,view});
const sourceCache=new Map(), attachmentData=new Map();
function sizeLabel(bytes){
  if(bytes>=1048576)return (bytes/1048576).toFixed(1)+" MiB";
  if(bytes>=1024)return (bytes/1024).toFixed(1)+" KiB";
  return bytes+" B";
}
function removeAttachment(name){
  state.files=state.files.filter(file=>file!==name);
  const meta=attachmentData.get(name);
  if(meta?.thumb)URL.revokeObjectURL(meta.thumb);
  attachmentData.delete(name);
  renderAttachments();
}
function clearAttachments(){
  for(const meta of attachmentData.values())if(meta.thumb)URL.revokeObjectURL(meta.thumb);
  attachmentData.clear();state.files=[];
}
async function maybeMeta(cid,name){
  const response=await fetch(attachmentUrl(cid,name),{headers:{Authorization:"Bearer "+token}});
  return response.ok?response.json():null;
}
async function previewAttachment(cid,name){
  const meta=await request(attachmentUrl(cid,name));
  const content=node("div",undefined,"attachment-preview");
  let url;
  if(meta.image){
    const response=await request(attachmentUrl(cid,name,"preview"),{raw:true});
    url=URL.createObjectURL(await response.blob());
    const pic=node("img");pic.src=url;pic.alt=name;content.append(pic);
  }else if(/\.(txt|md|csv|tsv|json|log)$/i.test(name)){
    const sample=await request(attachmentUrl(cid,name,"preview"));
    content.append(node("pre",sample.preview || ""));
    if(sample.truncated)content.append(node("p","预览仅显示文件开头","muted"));
  }
  try{await dialog(name,sizeLabel(meta.bytes)+" · "+(meta.extension.slice(1).toUpperCase()||"文件"),[],null,content);}
  finally{if(url)URL.revokeObjectURL(url);}
}
async function attachRecord(cid,record){
  if(state.id!==cid||state.files.includes(record.name))return;
  const meta=record;
  state.files.push(meta.name);attachmentData.set(meta.name,meta);
  renderAttachments();
  if(!meta.image)return;
  try{
    const response=await request(attachmentUrl(cid,meta.name,"thumb"),{raw:true});
    const blob=await response.blob();
    if(state.id===cid&&attachmentData.get(meta.name)===meta){
      meta.thumb=URL.createObjectURL(blob);
      renderAttachments();
    }
  }catch(error){
    if(state.id===cid&&attachmentData.get(meta.name)===meta){
      meta.previewError=error.message;renderAttachments();
    }
  }
}
function insideScope(absolute,scope){
  if(!absolute)return "";
  const path=absolute.replaceAll("\\","/"), prefix=scope.replaceAll("\\","/").replace(/\/$/,"")+"/";
  return path.toLowerCase().startsWith(prefix.toLowerCase())?path.slice(prefix.length):"";
}
async function attachFiles(entries,mode){
  if(!entries.length)return;
  if(isActive()||state.busy){notice("请先完成或停止当前任务再添加附件",true);return;}
  if(state.importController){notice("当前附件正在导入，请稍候");return;}
  if(state.files.length+entries.length>50)throw Error("每条消息最多添加 50 个文件");
  const controller=new AbortController();
  state.importController=controller;render();
  let cid=null;
  const issues=[];
  try{
    cid=await ensureChat();
    const chat=await post("/api/chats/"+cid+"/attachment-scope");
    if(state.id!==cid)return;
    state.chat.scope=chat.scope;
    const folderId=crypto.randomUUID().slice(0,12);
    for(const entry of entries){
      if(state.id!==cid||controller.signal.aborted)break;
      const {file,relative,source}=entry;
      try{
        const local=insideScope(source,chat.scope);
        const key=source?JSON.stringify([cid,chat.scope,source.toLowerCase(),file.size,file.lastModified]):"";
        let record=local?await maybeMeta(cid,local):null;
        if(record?.bytes!==file.size)record=null;
        if(!record&&key&&sourceCache.has(key)){
          const previous=sourceCache.get(key), saved=await maybeMeta(cid,previous.name);
          if(saved?.version===previous.version)record=saved;
        }
        let target=relative;
        if(!record){
          const existing=await maybeMeta(cid,target);
          if(existing&&mode==="picker"&&existing.bytes===file.size){
            const [choice]=await dialog("添加同名附件","工作区已有同名文件。",[["引用工作区文件","reuse"],["导入为新附件","import"]]);
            if(choice==="reuse")record=existing;
            if(choice==="cancel")continue;
          }
          if(!record&&(existing||relative.includes("/")))target="附件/"+folderId+"/"+relative;
        }
        if(!record){
          notice("正在导入 "+file.name);
          const response=await fetch("/api/workspace/import?"+new URLSearchParams({cid,filename:target,relative:String(target.includes("/"))}),{
            method:"POST",headers:{Authorization:"Bearer "+token,"Content-Type":"application/octet-stream"},
            body:file,signal:controller.signal
          });
          const saved=await response.json();
          if(!response.ok)throw Error(saved.detail||"附件导入失败");
          record=await request(attachmentUrl(cid,saved.name));
          if(key){
            if(sourceCache.size>=150)sourceCache.delete(sourceCache.keys().next().value);
            sourceCache.set(key,{name:record.name,version:record.version});
          }
        }
        await attachRecord(cid,record);
      }catch(error){
        if(error.name==="AbortError")throw error;
        issues.push(file.name+"："+error.message);
      }
    }
    if(!controller.signal.aborted)notice(issues.length?issues.slice(0,3).join("；"):"",issues.length>0);
  }finally{
    if(state.importController===controller)state.importController=null;
    render();
  }
}
$("upload").onchange=()=>{
  const files=Array.from($("upload").files, file=>({file,relative:file.name}));
  $("upload").value="";$("attachMenu").open=false;
  perform(()=>attachFiles(files,"picker"));
};
function collectDrop(transfer){
  const entries=Array.from(transfer.items||[]).filter(item=>item.kind==="file").map(item=>{
    const entry=item.webkitGetAsEntry?.();return {entry,file:entry?null:item.getAsFile()};
  });
  const provided=Array.from(transfer.files);
  return async(native)=>{
    const out=[];
    let nodes=0;
    const paths=new Map(native.map(item=>[item.name,item.path]));
    async function visit(entry,relative,source,depth){
      if(entry.name.startsWith(".")||entry.name.startsWith("~$"))return;
      if(++nodes>200||depth>5||out.length>=50)throw Error("单次拖放最多 50 个文件、5 层目录");
      if(entry.isFile){
        const file=await new Promise((resolve,reject)=>entry.file(resolve,reject));
        out.push({file,relative,source});
        return;
      }
      if(!entry.isDirectory)return;
      const reader=entry.createReader();
      while(true){
        const batch=await new Promise((resolve,reject)=>reader.readEntries(resolve,reject));
        if(!batch.length)break;
        for(const child of batch)await visit(child,relative+"/"+child.name,source?source+"/"+child.name:"",depth+1);
      }
    }
    for(const item of entries){
      if(item.entry)await visit(item.entry,item.entry.name,paths.get(item.entry.name),0);
      else if(item.file)out.push({file:item.file,relative:item.file.name,source:paths.get(item.file.name)});
    }
    if(!entries.length)for(const file of provided)out.push({file,relative:file.name,source:paths.get(file.name)});
    if(!out.length)throw Error("拖入的文件夹里没有可添加的文件");
    return out;
  };
}
const pane=$("assistant"), dropHint=$("dropHint");
const isFileDrop=e=>e.dataTransfer&&Array.from(e.dataTransfer.types).includes("Files");
let dragDepth=0;
window.addEventListener("dragover",event=>{
  if(!isFileDrop(event))return;
  event.preventDefault();
  event.dataTransfer.dropEffect=pane.contains(event.target)&&!pane.hidden?"copy":"none";
},true);
pane.addEventListener("dragenter",event=>{
  if(isFileDrop(event)){event.preventDefault();dragDepth++;dropHint.hidden=false;}
});
pane.addEventListener("dragleave",event=>{
  if(isFileDrop(event)&&--dragDepth<=0){dragDepth=0;dropHint.hidden=true;}
});
window.addEventListener("drop",event=>{
  event.preventDefault();
  dropHint.hidden=true;dragDepth=0;
  if(!isFileDrop(event)||!pane.contains(event.target)||pane.hidden)return;
  const entries=collectDrop(event.dataTransfer);
  const fromNative=window.pywebview?new Promise(resolve=>{
    const listener=e=>{clearTimeout(timer);resolve(e.detail);};
    const timer=setTimeout(()=>{window.removeEventListener("visionagent-native-drop",listener);resolve([]);},450);
    window.addEventListener("visionagent-native-drop",listener,{once:true});
  }):Promise.resolve([]);
  perform(async()=>attachFiles(await entries(await fromNative),"drop"));
},true);
pane.addEventListener("paste",event=>{
  const items=Array.from(event.clipboardData?.items||[]).filter(item=>item.kind==="file"&&item.type.startsWith("image/"));
  if(!items.length)return;
  const files=items.map(item=>item.getAsFile()).filter(Boolean);
  if(!files.length)return;
  event.preventDefault();
  const types={"image/jpeg":"jpg","image/png":"png","image/webp":"webp","image/bmp":"bmp","image/gif":"gif","image/tiff":"tiff"};
  perform(()=>attachFiles(files.map((file,index)=>({file,relative:"截图-"+Date.now()+"-"+(index+1)+"."+(types[file.type]||"png")})),"paste"));
});
function renderAttachments(){
  const entries=[];
  if(state.chat?.scope){
    const chip=node("span",state.chat.scope,"pill");
    chip.title=state.chat.scope;entries.push(chip);
  }
  if(state.window)entries.push(node("span","已授权测试窗口","pill"));
  for(const name of state.files){
    const meta=attachmentData.get(name);
    const chip=node("div",undefined,"attachment-chip");
    const preview=action("",()=>previewAttachment(state.id,name),"quiet attachment-open");
    if(meta?.thumb){
      const image=node("img");image.src=meta.thumb;image.alt="";preview.append(image);
    }
    const copy=node("span",undefined,"attachment-label");
    copy.append(node("strong",name.split("/").at(-1)));
    if(meta)copy.append(node("small",(meta.extension.slice(1).toUpperCase()||"文件")+" · "+sizeLabel(meta.bytes)));
    preview.append(copy);
    preview.title=meta?.previewError||name;preview.setAttribute("aria-label","预览 "+name);
    const remove=action("",()=>removeAttachment(name),"quiet attachment-remove");
    remove.append(icon("failed"));remove.setAttribute("aria-label","移除 "+name);
    chip.append(preview,remove);entries.push(chip);
  }
  $("attachments").replaceChildren(...entries);
  $("settingsScope").textContent=state.chat?.scope||"当前会话未授权文件夹。";
}
$("composer").onsubmit=event=>{
  event.preventDefault();
  perform(async()=>{
    if(state.busy || isActive() || state.importController)return;
    const prompt=$("prompt").value.trim();
    if(!prompt&&!state.files.length)throw Error("请输入任务要求或添加图片");
    state.busy=true;render();
    try{
      const id=await ensureChat();
      const payload={request_id:crypto.randomUUID().replaceAll("-",""),prompt,files:[...state.files],
        model:$("model").value,top_k:$("lookupK").checkValidity()?Number($("lookupK").value)||5:5,
        window_session:state.window?.session||""};
      const submit=()=>post("/api/chats/"+id+"/messages",payload);
      try{await submit();}
      catch(error){
        if(!(error instanceof TypeError)||state.id!==id)throw error;
        // The first HTTP response may have been lost after the turn was committed.
        await submit();
      }
      if(state.id===id){
        $("prompt").value="";clearAttachments();
        await refresh(true);await historyList();
      }
    }finally{state.busy=false;render();}
  });
};
$("prompt").onkeydown=event=>{
  if(event.key==="Enter"&&!event.shiftKey&&!event.isComposing){
    event.preventDefault();$("composer").requestSubmit();
  }
};
$("stop").onclick=()=>perform(async()=>{
  state.importController?.abort();
  if(state.id)await post("/api/chats/"+state.id+"/stop");
  await refresh();
});
function isActive(){
  return state.chat?.turns.some(turn=>turn.status==="thinking"||turn.task&&active.has(turn.task.status))||false;
}
function render(scroll=false){
  renderAttachments();
  $("send").disabled=isActive()||state.busy||!!state.importController;
  $("stop").hidden=!isActive()&&!state.importController;
  $("welcome").hidden=!!state.chat?.turns.length;
  if(state.page==="assistant"){
    $("title").textContent=state.chat?.title||"智能助手";
    $("chatMenu").hidden=!state.id;
  }
  const area=$("conversation"), atEnd=(area.scrollHeight-area.scrollTop-area.clientHeight<85);
  const host=$("messages");
  const old=new Map([...host.children].map(child=>[child.dataset.id,child]));
  const turns=state.chat?.turns||[];
  for(const [index,turn] of turns.entries()){
    const signature=JSON.stringify(turn), previous=old.get(turn.id);
    old.delete(turn.id);
    const block=previous?.signature===signature?previous:renderTurn(turn);
    block.dataset.id=turn.id;block.signature=signature;
    const current=host.children[index];
    if(current!==block){
      if(current===previous&&current)current.replaceWith(block);
      else host.insertBefore(block,current||null);
    }
  }
  for(const element of old.values())element.remove();
  if(scroll||atEnd)area.scrollTop=area.scrollHeight;
}
function inline(text,host){
  const rule=/(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
  let end=0;
  for(const match of text.matchAll(rule)){
    host.append(document.createTextNode(text.slice(end,match.index)));
    const part=match[0];
    if(part.startsWith("\x60"))host.append(node("code",part.slice(1,-1)));
    else if(part.startsWith("**"))host.append(node("strong",part.slice(2,-2)));
    else host.append(document.createTextNode(part.replace(/^\[(.+)\]\((.+)\)$/,"$1 ($2)")));
    end=match.index+part.length;
  }
  host.append(document.createTextNode(text.slice(end)));
  return host;
}
function markdown(text){
  const host=node("div",undefined,"answer markdown"), lines=text.split(/\r?\n/);
  for(let i=0;i<lines.length;i++){
    const line=lines[i];
    if(!line.trim())continue;
    if(line.startsWith("\x60\x60\x60")){
      const values=[];i++;
      while(i<lines.length&&!lines[i].startsWith("\x60\x60\x60"))values.push(lines[i++]);
      const pre=node("pre");pre.append(node("code",values.join("\n")));host.append(pre);continue;
    }
    if(line.includes("|")&&/^\s*\|?[\s:|-]+$/.test(lines[i+1]||"")){
      const cells=value=>value.trim().replace(/^\||\|$/g,"").split("|").map(v=>v.trim());
      const headings=cells(line), rows=[];i+=2;
      while(i<lines.length&&lines[i].includes("|"))rows.push(cells(lines[i++]));
      i--;host.append(table(headings,rows));continue;
    }
    const item=line.match(/^\s*(?:[-*]|\d+\.)\s+(.+)/);
    if(item){
      const list=node(/^\s*\d/.test(line)?"ol":"ul");
      list.append(inline(item[1],node("li")));
      while(/^\s*(?:[-*]|\d+\.)\s+/.test(lines[i+1]||""))
        list.append(inline(lines[++i].replace(/^\s*(?:[-*]|\d+\.)\s+/,""),node("li")));
      host.append(list);continue;
    }
    if(/^#{1,6}\s/.test(line)){host.append(inline(line.replace(/^#+\s+/,""),node("h3")));continue;}
    if(/^>\s?/.test(line)){host.append(inline(line.replace(/^>\s?/,""),node("blockquote")));continue;}
    host.append(inline(line,node("p")));
  }
  return host;
}
function modelDetails(events,reason){
  const details=node("details",undefined,"route-details"), results=events.filter(event=>event.status!=="running");
  const phases={first:"首次响应超时",idle:"输出停顿超时",total:"总时限已到",connect:"连接超时",write:"发送超时"};
  const failure={task_budget:"任务剩余时间不足",provider_timeout:"服务端终止等待",transport_timeout:"网络连接超时",
    length:"输出达到上限",reasoning_only:"没有生成正文",empty:"正文为空",context:"超出上下文",memory:"可用内存不足",
    service:"模型预检失败",protocol:"响应格式异常",filtered:"服务端过滤",unexpected_tools:"未请求的工具调用",
    interrupted:"响应中断",limit:"响应过长",connection:"连接异常",image:"图片输入被拒绝",tools:"不支持工具调用",
    structured:"结构化输出无效",runner:"推理进程中止",think:"不支持思考参数",stream_options:"不支持流式用量参数"};
  details.append(node("summary","模型调用 · "+results.length+(events.at(-1)?.status==="running"?" · 正在调用":"")));
  if(reason)details.append(node("p",reason,"muted"));
  if(results.length)details.append(table(["模型","状态","首次响应","总耗时","输入 / 输出 Token"],
    results.map(m=>[m.model,m.status==="completed"?"已返回":m.status==="cancelled"?"已停止":
      phases[m.timeout_phase]||failure[m.error_code]||("失败"+(m.error_code?" · "+m.error_code:"")),
      duration(m.first_response_ms)||"—",duration(m.ms),(m.input_tokens??"—")+" / "+(m.output_tokens??"—")])));
  return details;
}
function modelActivity(model,writing=false){
  const label=node("small",(writing?"正在生成回复":"正在等待响应")+" · "+model.model,"muted");
  if(model.started)label.append(" · ",elapsedLabel({state:"running",started:model.started}));
  if(!writing&&model.first_timeout===null)label.append(" · 可随时停止");
  return label;
}
function duration(ms){return ms==null?"":ms<1?"<1 ms":ms<1000?Math.round(ms)+" ms":(ms/1000).toFixed(1)+" s";}
function elapsedLabel(step){
  const elem=node("small",duration(step.ms),"elapsed");
  if(step.state==="running"&&step.started)elem.dataset.started=step.started;
  return elem;
}
setInterval(()=>{
  document.querySelectorAll("[data-started]").forEach(el=>{el.textContent=duration(Math.max(0,Math.round(Date.now()-el.dataset.started*1000)));});
},250);
function execution(task){
  const terminal=!active.has(task.status), id=task.id+"-"+(terminal?"final":"active");
  const details=node("details",undefined,"execution");
  details.open=state.showDebug.has(id)||!terminal&&task.status!=="awaiting"&&!state.showDebug.has("closed-"+id);
  details.ontoggle=()=>{
    if(!details.isConnected)return;
    if(details.open){state.showDebug.add(id);state.showDebug.delete("closed-"+id);}
    else {state.showDebug.delete(id);state.showDebug.add("closed-"+id);}
  };
  const count=task.steps.filter(s=>s.state==="done").length;
  details.append(node("summary","执行过程 · "+count+"/"+task.steps.length+(task.elapsed==null?"":" · "+duration(task.elapsed*1000))));
  if(task.route)details.append(node("p",task.route.paths.join(" · ")+" · "+task.route.reason,"muted"));
  if(task.personal_name)details.append(node("p","个人技能 · "+task.personal_name,"muted"));
  for(const description of Object.values(task.skill_notes||{}))
    details.append(node("p",description,"muted"));
  if(task.models?.length)details.append(modelDetails(task.models));
  const groups=[];
  for(const step of task.steps){
    const last=groups.at(-1);
    if(last&&last[0].skill===step.skill)last.push(step);
    else groups.push([step]);
  }
  for(const steps of groups){
    const rows=steps.map(step=>{
      const row=node("details",undefined,"execution-row");
      const rowKey=id+"-"+task.steps.indexOf(step);
      row.open=state.showDebug.has(rowKey);
      row.ontoggle=()=>{if(row.isConnected){if(row.open)state.showDebug.add(rowKey);else state.showDebug.delete(rowKey);}};
      const summary=node("summary");
      const status=step.state==="pending"&&task.status==="awaiting"?"等待确认":({pending:"等待中",running:"执行中",done:"已完成",failed:"失败"})[step.state];
      summary.append(icon(step.state),node("span",step.label,"operation-label"),node("small",status,"status "+step.state),elapsedLabel(step));
      if(step.retries)summary.append(node("small","重试 "+step.retries+" 次","muted"));
      const decision=step.selection;
      const selection=decision?.via==="function_call"
        ? {轮次:decision.round,来源:"本机模型",已参考上轮结果:decision.feedback,绑定参数:decision.arguments}
        : decision?{来源:"原计划",回退原因:decision.reason}:undefined;
      row.append(summary,node("pre",JSON.stringify({工具:step.tool,技能:step.skill_name||step.skill,执行次序:step.sequence,
        调度:selection,参数:step.args,结果:step.diagnostic,异常:step.error},null,2)));
      return row;
    });
    if(rows.length===1){details.append(rows[0]);continue;}
    const group=node("details",undefined,"execution-group");
    const key=id+"-group-"+task.steps.indexOf(steps[0]);
    group.open=state.showDebug.has(key)||steps.some(step=>step.state==="running");
    group.ontoggle=()=>{if(group.isConnected){if(group.open)state.showDebug.add(key);else state.showDebug.delete(key);}};
    group.append(node("summary",(steps[0].skill_name||steps[0].skill)+" · "+steps.filter(s=>s.state==="done").length+"/"+steps.length),...rows);
    details.append(group);
  }
  return details;
}

async function reviewSkill(id){
  const path="/api/skill-drafts/"+id, body=await request(path);
  const content=node("div",undefined,"stack");
  content.append(node("p",body.description),node("p",body.ready===false?"草稿尚未通过审核与测试":"隔离测试通过 · "+body.sandbox_steps+" 项","muted"));
  if(body.kind==="python"){
    content.append(node("p","权限 · 仅输入数据，无外部依赖"));
    if(body.code)content.append(node("pre",body.code));
  }else content.append(node("p","已注册工具 · "+body.tools.join("、")),node("p",body.workflow.actions.join(" → ")));
  const categories={code:"代码错误",dependency:"依赖缺失或未获准",rules:"测试规则错误",parse:"模型输出解析错误",
    model:"模型调用失败",permissions:"权限不足"};
  for(const attempt of body.attempts||[]){
    const attemptDetail=node("details");
    attemptDetail.append(node("summary",attempt.stage+" · "+(attempt.passed?"通过":categories[attempt.category]||"未通过")));
    if(attempt.error)attemptDetail.append(node("p",attempt.error,"muted"));
    for(const test of attempt.tests||[]){
      const example=node("details");
      example.append(node("summary",test.name+(test.passed?" · 通过":" · 失败")),
        node("pre",JSON.stringify({输入:test.input,预期:test.expected,实际:test.actual},null,2)));
      if(test.error)example.append(node("pre",test.error));
      attemptDetail.append(example);
    }
    for(const call of attempt.model_calls||[]){
      const details=node("details");
      details.append(node("summary",[call.model,call.done_reason||call.error_code||call.status,
        (call.output_tokens??"—")+"/"+call.max_tokens+" Token"].join(" · ")),node("pre",JSON.stringify(call,null,2)));
      attemptDetail.append(details);
    }
    if(!attempt.passed)attemptDetail.open=true;
    content.append(attemptDetail);
  }
  const options=body.ready===false?[]:[["确认注册","confirm"]];
  if(body.kind==="python"&&!body.blocked)options.push(["人工修改","edit"]);
  const [choice]=await dialog(body.name,"审核代码、固定测试与模型诊断。",options,null,content);
  if(choice==="edit"){
    const editor=node("textarea");editor.rows=10;
    editor.value=body.code||"";
    const hasTests=!!body.tests?.length;
    if(!hasTests)editor.value=JSON.stringify({name:body.name,description:body.description,code:editor.value,
      dependencies:[],tests:[{name:"样例一",input:null,expected:null},{name:"样例二",input:null,expected:null}]},null,2);
    const [saved]=await dialog("修改技能草稿",hasTests?"仅修改代码，原测试输入和期望结果保持固定。":"此草稿还没有可冻结的测试。请输入完整的技能 JSON。",[["审核并测试","confirm"]],null,editor);
    if(saved==="confirm"){
      const data=hasTests?{code:editor.value}:{proposal:JSON.parse(editor.value)};
      await update(path,{revision:body.revision,...data});
      await refresh();
      await reviewSkill(id);
    }
  }else if(choice==="confirm"){
    notice("正在复测并注册技能…");
    await post(path+"/approve",{revision:body.revision});
    await refresh();notice("技能已注册");
  }
}

function renderTurn(turn){
  const block=node("article",undefined,"turn");
  block.append(node("div",turn.prompt,"bubble prompt"));
  if(turn.files.length){
    const attachments=node("div",undefined,"files turn-files");
    if(turn.scope&&turn.scope===state.chat?.scope)for(const name of turn.files)
      attachments.append(action(name,()=>previewAttachment(turn.chat,name),"quiet"));
    else attachments.textContent=turn.files.join(" · ");
    block.append(attachments);
  }
  const running=turn.models?.at(-1)?.status==="running"&&turn.status==="thinking";
  if(turn.status==="thinking"&&!running){
    const waiting=node("p",turn.routing?.at(-1)?.text||"正在处理请求…","state");
    if(turn.started)waiting.append(" · ",elapsedLabel({state:"running",started:turn.started}));
    block.append(waiting);
  }
  if(turn.routing?.length){
    const details=node("details",undefined,"route-details");
    const candidates=turn.routing.find(event=>event.tools);
    details.append(node("summary",candidates?"工具与技能选择 · "+candidates.tools.length+" 项候选":"工具与技能选择"));
    for(const event of turn.routing){
      if(event.state==="running"&&event===turn.routing.at(-1)&&turn.status==="thinking")continue;
      details.append(node("p",event.text,event.state==="failed"?"risk":"muted"));
      if(event.tools?.length)details.append(table(["技能","候选工具","融合分数"],
        event.tools.map(item=>[item.skill,item.tools.join("、"),item.rrf?.toFixed(4)??"—"])));
      if(event.skills?.length)details.append(node("p","匹配的个人技能 · "+event.skills.join("、"),"muted"));
    }
    block.append(details);
  }
  if(turn.skill_progress?.length)block.append(node("p",turn.skill_progress.join(" → "),"muted"));
  if(turn.partial_answer)block.append(node("small","未完成的回答","muted"),markdown(turn.partial_answer));
  if(turn.answer)block.append(markdown(turn.answer));
  if(turn.skill_draft)block.append(action(turn.skill_ready===false?"查看失败草稿":"审核并注册技能",()=>reviewSkill(turn.skill_draft)));
  if(turn.models?.length){
    if(running)block.append(modelActivity(turn.models.at(-1),!!turn.answer));
    else if(turn.status!=="thinking")block.append(modelDetails(turn.models,turn.model_route||turn.route));
  }
  if(turn.recalled?.length)block.append(node("small","已参考 "+turn.recalled.length+" 条本机记忆","muted"));
  if(turn.status==="answered"||turn.retryable_answer){
    const tools=node("div",undefined,"bar wrap message-actions");
    if(turn.status==="answered"||turn.partial_answer)tools.append(action("复制",async()=>{
      await navigator.clipboard.writeText(turn.partial_answer||turn.answer);notice("已复制");
    },"quiet"));
    if(!turn.files.length&&!turn.skill_progress)tools.append(action(turn.retryable_answer?"重新尝试":"重新生成",async()=>{
      const model=$("model").value;
      await post("/api/chats/"+state.id+"/regenerate/"+turn.id,{prompt:turn.prompt,model});
      await refresh(true);
    },"quiet"));
    block.append(tools);
  }
  if(turn.model)block.append(node("small",turn.model,"muted"));
  if(turn.task)block.append(renderTask(turn.task));
  return block;
}
function renderTask(task){
  const block=node("div",undefined,"task");
  const run=task.steps.find(s=>s.state==="running");
  const model=task.models?.at(-1);
  const cwd=task.scope;
  block.append(node("p",run&&task.status==="running"?(toolLabels[run.tool]||"正在执行")+"…":names[task.status]||task.status,"state"));
  if(task.status==="running"&&model?.status==="running")block.append(modelActivity(model));
  if(task.status==="awaiting") block.append(node("strong",task.title));
  if(task.status==="awaiting"){
    if(cwd)block.append(node("small",cwd,"muted"));
    if(task.steps.length===1&&task.steps[0].tool==="write_word"&&task.steps[0].args?.body){
      const draft=node("details");
      const args=task.steps[0].args;
      draft.append(node("summary","预览 Word 正文"),args.markdown?markdown(args.body):node("pre",args.body));
      block.append(draft);
      block.append(node("small","另存新文件，保留原件 · "+args.target,"muted"));
    }
    const list=node("ol",undefined,"step-list");
    task.steps.forEach(s=>list.append(node("li",s.label)));
    block.append(list,node("p",task.message,"muted"));
    for(const step of task.steps.filter(s=>s.tool==="call_mcp")){
      block.append(node("strong","请核对将要发送的参数"),node("pre",JSON.stringify(step.args.arguments,null,2),"preview"));
      if(step.args.target)block.append(node("small","保存至 "+step.args.target));
    }
    if(task.steps.some(step=>["control_window","fill_form"].includes(step.tool)))block.append(node("p","软件操作无法通过文件撤销恢复。请核对目标窗口与操作范围。","risk"));
  }else if(task.message && ["failed","interrupted","cancelled"].includes(task.status)){
    block.append(node("p",task.message,"muted"));
  }
  const progress=task.file_progress;
  if(progress && ["running","paused","failed"].includes(task.status)){
    const counts=progress.counts;
    const extracted=counts?" · "+counts.characters+" 字符 · "+counts.images+" 张图片 · OCR "+counts.ocr_calls+" 次 · 视觉模型 "+counts.vision_calls+" 次":"";
    block.append(node("p",progress.name+" · "+progress.current+(progress.total?"/"+progress.total:"")+" "+progress.unit+extracted,"muted"));
  }
  const taskId=task.id, chatId=state.id;
  const path="/api/tasks/"+taskId;
  const controls=node("div",undefined,"bar wrap");
  if(task.status==="awaiting"){
    controls.append(action("批准并执行",async()=>{await post(path+"/approve",{revision:task.revision});await refresh();},"primary"));
    controls.append(action("拒绝",async()=>{await post(path+"/control/stop");await refresh();}));
  }
  for(const [status,text,cmd] of [["running","暂停","pause"],["paused","恢复","resume"]]){
    if(task.status===status)controls.append(action(text,async()=>{await post(path+"/control/"+cmd);await refresh();}));
  }
  if(["failed","cancelled","interrupted"].includes(task.status))controls.append(action("重新尝试",async()=>{
    await post("/api/chats/"+chatId+"/retry/"+taskId);await refresh(true);
  }));
  if(!active.has(task.status) && task.changes?.some(c=>["applied","pending"].includes(c.state))){
    controls.append(action("撤销文件改动",async()=>{
      const [ok]=await dialog("撤销文件改动？","将重新核对文件与原目录。",[["撤销","confirm"]]);
      if(ok==="confirm"){const result=await post(path+"/undo");await refresh();notice("已撤销 "+result.restored+" 项");}
    }));
  }
  if(task.can_save_skill)controls.append(action("保存为技能",async()=>{
    const candidate=await request(path+"/skill-candidate");
    notice("正在隔离验证技能…");
    const verification=await post(path+"/skill-test");
    const [choice,name]=await dialog("保存为个人技能","已在隔离工作区验证 "+verification.verified_steps+" 个步骤。此技能仅复用当前授权的文件。",[["保存技能","save"]],candidate.name);
    if(choice==="save"){await post(path+"/skill",{name,description:candidate.description});notice("已验证并保存技能");}
  }));
  if(task.status==="completed"&&task.steps.length&&task.steps.every(s=>s.verified&&s.tool!=="call_mcp"))
    controls.append(action("记住这次流程",()=>views.experience(task),"quiet"));
  if(controls.children.length)block.append(controls);
  if(task.status==="completed"){
    block.append(node("small",task.message,"muted"));
    if(task.changes?.length){
      const differences=node("details");
      differences.append(node("summary","文件变更 · "+task.changes.length),table(["操作","原位置","目标位置","状态"],task.changes.map(c=>[
        {move:"移动",copy:"复制",create:"新建"}[c.op]||c.op,c.old||"—",c.new,{applied:"已验证",pending:"待核对",abandoned:"已放弃",undone:"已撤销"}[c.state]||c.state
      ])));
      block.append(differences);
    }
  }
  for(const file of task.artifacts)block.append(artifact(task,path,file));
  for(const step of task.steps){
    const result=step.result;
    if(!result)continue;
    if(step.tool==="control_window"&&result.message)block.append(node("p",result.message));
    if(step.tool==="fill_form"&&result.verified)block.append(node("p","已填写并回读 "+result.verified+" 个字段。"));
    if(result.summary && (!task.artifacts.length||step.tool.startsWith("describe_image")||step.tool==="search_knowledge")){
      if(step.args.name && task.steps.length>1)block.append(node("strong",step.args.name));
      block.append(markdown(result.summary));
    }
    if(result.retrieval)block.append(views.citations(result));
    if(step.tool==="read_document"&&result.coverage){
      const c=result.coverage;
      block.append(node("small",result.characters+" 字符 · "+(c.images||0)+" 张图片"+(result.cached?" · 缓存命中":" · OCR "+(c.ocr_calls||0)+" 次 · 视觉模型 "+(c.vision_calls||0)+" 次"),"muted"));
    }
    if(result.status && (step.tool!=="read_document" || result.status!=="已提取"))
      block.append(node("small",result.status,"muted"));
    if(step.tool==="list_files" && Array.isArray(result)){
      block.append(table(["文件","大小"],result.map(row=>[row.name,(row.bytes/1048576).toFixed(2)+" MiB"])));
    }
    if(step.tool==="find_duplicates" && Array.isArray(result)){
      block.append(node("p",result.length?result.map(group=>group.join("、")).join("\n"):"未发现相同内容的文件。","bubble"));
    }
    if(step.tool==="observe_window" && state.window){
      const target=node("div");
      block.append(action("查看窗口截图",()=>showCapture(target)),
        action("用本机视觉模型复核",()=>showCapture(target,true),"quiet"),target);
    }
  }
  if(task.failure){
    const failure=node("details",undefined,"route-details");
    failure.append(node("summary","失败详情 · "+task.failure.stage),
      node("pre",JSON.stringify(task.failure,null,2)));
    block.append(failure);
  }
  if(task.steps.length)block.append(execution(task));
  return block;
}
function artifact(task,path,file){
  const row=node("div",undefined,"bar wrap artifact");
  const url=path+"/open?name="+encodeURIComponent(file);
  row.append(node("strong",file.split("/").pop()),action("打开文件",()=>post(url)),action("打开目录",()=>post(url+"&folder=true")),
    action("另存",async()=>{
      const r=await request(path+"/artifact?name="+encodeURIComponent(file),{raw:true});
      const url=URL.createObjectURL(await r.blob()), link=node("a");
      link.href=url;link.download=file.split("/").pop();
      document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),4000);
    }));
  return row;
}
async function showCapture(target,review=false){
  if(!state.window?.session)throw new Error("请重新授权测试窗口");
  if(target.dataset.wait==="1")return;
  target.dataset.wait="1";
  const session=state.window.session;
  target.replaceChildren(node("small",review?"正在用本机视觉模型定位…":"正在读取授权窗口…","muted"));
  if(review)target.append(action("停止",()=>post("/api/visual/stop"),"quiet"));
  let response;
  try{
    response=await post("/api/visual",{ocr:false,use_model:review,window_session:session});
    if(session!==state.window?.session)throw new Error("授权已变化，请重新查看");
  }catch(error){target.replaceChildren();throw error;}
  finally{delete target.dataset.wait;}
  const frame=node("div",undefined,"frame"), image=node("img");
  image.src=response.image;image.alt="已授权测试窗口";
  frame.append(image);target.replaceChildren(frame);
  if(response.annotation)target.append(node("small",response.annotation,"muted"));
  for(const item of response.elements.filter(r=>!review||r.source==="本机视觉模型")){
    const [x,y,r,b]=item.box, box=node("span",undefined,"box");
    box.title=item.name+" · "+item.source;
    Object.assign(box.style,{left:(x/response.width*100)+"%",top:(y/response.height*100)+"%",
      width:((r-x)/response.width*100)+"%",height:((b-y)/response.height*100)+"%"});
    frame.append(box);
  }
}
async function modelList(){
  const list=await request("/api/models"), selected=$("model").value;
  const option=(label,value)=>{const el=node("option",label);el.value=value;return el;};
  $("model").replaceChildren(option("自动","auto"),...list.models.map(name=>option(name,name)));
  $("model").title=list.configured?"自动主模型："+list.configured:"自动调度已配置的模型";
  if([...$("model").options].some(v=>v.value===selected))$("model").value=selected;

}
let skillData=[];
async function loadSkills(){
  const [system,personal]=await Promise.all([request("/api/skills"),request("/api/personal-skills")]);
  skillData=[["系统技能",system.skills],["个人技能",personal.skills]];
  renderSkills();
}
function renderSkills(){
  const q=$("skillSearch").value.trim().toLowerCase(), host=$("skillList");
  host.replaceChildren();
  for(const [category,items] of skillData){
    host.append(node("h2",category,"section-label"));
    const shown=items.filter(skill=>(skill.name+" "+skill.description).toLowerCase().includes(q));
    if(!shown.length)host.append(node("p",q?"未找到相关技能":category==="个人技能"?"完成并验证文件任务后，可从对话保存技能。":"暂无技能","muted"));
    for(const skill of shown){
      const row=node("details",undefined,"skill-row"), summary=node("summary");
      const personal=category==="个人技能", url="/api/personal-skills/"+skill.id;
      summary.append(node("strong",skill.name),node("span",skill.enabled?"已启用":"已停用","muted"));
      const description=node("p",skill.description);
      row.append(summary,description,node("p","工具 · "+(skill.tools||["数据处理"]).join("、"),"muted"));
      if(!personal)row.addEventListener("toggle",async()=>{
        if(!row.open||row.dataset.loading)return;
        row.dataset.loading="true";
        try{description.textContent=(await request("/api/skills/"+skill.id)).description;}
        catch(error){delete row.dataset.loading;notice(error.message,true);}
      });
      const controls=node("div",undefined,"bar wrap");
      controls.append(action(skill.enabled?"停用":"启用",async()=>{
        await update(personal?url:"/api/skills/"+skill.id,{enabled:!skill.enabled},personal?"PATCH":"PUT");
        await loadSkills();
      }));
      if(personal){
        const avg=skill.runs?(skill.elapsed/skill.runs).toFixed(2)+" s":"—";
        row.append(node("p","版本 "+skill.version+" · "+skill.runs+" 次使用 · "+(skill.runs?Math.round(skill.successes/skill.runs*100)+"% 成功":"暂无成功率")+" · 平均 "+avg,"muted"),
          node("p",skill.kind==="python"?"权限 · 仅处理明确提供的数据":"流程 · "+skill.workflow.actions.join(" → ")));
        if(skill.kind==="python"){
          row.append(node("pre",skill.code));
          controls.append(action("在对话修改",()=>fillSkillPrompt("修改技能 "+skill.id+"：")));
        }
        controls.append(action("在对话测试",()=>fillSkillPrompt("测试技能 "+skill.id)),action("在对话运行",()=>fillSkillPrompt("运行技能 "+skill.id+"：")));
        if(skill.workflow?.actions.includes("reports"))controls.append(action("编辑成果格式",async()=>{
          const [choice]=await dialog("编辑成果格式","将重新在隔离工作区运行，并保存为新版本。",[["Excel","xlsx"],["Word","docx"],["Word 和 Excel","both"]]);
          if(choice!=="cancel"){await update(url,{outputs:choice==="both"?["xlsx","docx"]:[choice]},"PATCH");await loadSkills();}
        }));
        controls.append(action("编辑名称和说明",async()=>{
          const [choice,name]=await dialog("编辑技能名称","",[["继续","save"]],skill.name);
          if(choice!=="save")return;
          const [ok,description]=await dialog("编辑适用说明","",[["保存新版本","save"]],skill.description);
          if(ok==="save"){await update(url,{edit:{name,description}},"PATCH");await loadSkills();}
        }),action("恢复版本",async()=>{
          const {versions}=await request(url+"/versions");
          const [choice]=await dialog("恢复技能版本","",versions.filter(v=>v!==skill.version).map(v=>["版本 "+v,String(v)]));
          if(/^\d+$/.test(choice)){await update(url,{version:Number(choice)},"PATCH");await loadSkills();}
        }),action("删除技能",async()=>{
          const [choice]=await dialog("删除技能？","技能及其历史版本将从个人库移除。",[["删除","confirm"]]);
          if(choice==="confirm"){await request(url,{method:"DELETE"});await loadSkills();}
        },"danger"));
      }else row.append(node("p","权限 · "+skill.permission,"muted"));
      row.append(controls);host.append(row);
    }
  }
}
$("skillSearch").oninput=renderSkills;
function fillSkillPrompt(text){show("assistant");$("prompt").value=text;$("prompt").focus();}
$("createSkill").onclick=()=>fillSkillPrompt("创建技能：");

function field(title,value,type="text"){
  const label=node("label",title), input=node("input");
  input.type=type;input.value=value??"";label.append(input);
  return [label,input];
}
function numeric(input,range){
  input.min=range.minimum;input.max=range.maximum;input.step=range.type==="integer"?"1":"any";input.required=true;
  input.title="允许 "+range.minimum+" 至 "+range.maximum;
}
function modelForm(host,role,values,ranges){
  const provider=node("label","提供方"), backend=node("select");
  host.replaceChildren(node("h2",({text:"文本模型",vision:"视觉模型",coding:"编程模型",expert:"增强文本模型",embedding:"向量模型",rerank:"重排模型"})[role]));
  const hints={embedding:"为本地资料建立索引。更换模型后请重新导入文件。",rerank:"可选。使用能返回 JSON 排序的对话模型。",expert:"可选。处理复杂问题，或在主模型失败时接手。"};
  if(hints[role])host.append(node("p",hints[role],"muted"));
  for(const [value,label] of Object.entries({off:"关闭",ollama:"本地 Ollama",openai:"OpenAI 兼容 API"})){
    const option=node("option",label);option.value=value;backend.append(option);
  }
  backend.value=values.backend;provider.append(backend);host.append(provider);
  const details=node("details"), config=node("div",undefined,"options stack");
  details.append(node("summary","推理参数"),config);
  const waiting=node("label",undefined,"check"),continuous=node("input");
  continuous.type="checkbox";continuous.name="wait_until_done";continuous.checked=values.wait_until_done!==false;
  waiting.append(continuous,document.createTextNode("持续等待模型返回，直到手动停止"));
  config.append(waiting);
  const fields={}, rows={};
  for(const [key,label,type] of [["name","模型名称","text"],["base","Base URL","text"],["key","API Key","password"],
    ["first_timeout","首次响应时限（秒）","number"],["timeout","输出停顿时限（秒）","number"],
    ["temperature","温度","number"],["tokens","输出 Token","number"],
    ["context_tokens","上下文 Token","number"],["input_usd_per_m","输入单价（美元 / 百万 Token）","number"],
    ["output_usd_per_m","输出单价（美元 / 百万 Token）","number"]]){
    const [row,input]=field(label,values[key],type);
    input.name=key;
    if(key.endsWith("_usd_per_m")){
      input.min="0";input.max="100000";input.step="any";input.placeholder="留空则不计算费用";
    }else if(type==="number")numeric(input,ranges[key]);
    if(key==="key"){input.autocomplete="off";input.placeholder="留空可保留已保存的密钥";}
    fields[key]=input;rows[key]=row;(type==="number"?config:host).append(row);
  }
  const imageFlag=node("label",undefined,"check"), imageCapable=node("input");
  imageCapable.type="checkbox";imageCapable.checked=!!values.supports_vision;
  imageFlag.append(imageCapable,document.createTextNode("此 API 的主模型支持图片"));
  host.append(imageFlag);
  const controls=node("div",undefined,"bar wrap"), save=node("button","保存","primary");
  save.type="submit";
  const checkPath="/api/settings/model/"+role+"/check";
  let checking=false;
  const check=action("检查连通性",async()=>{
    if(checking){await post(checkPath+"?stop=true");return;}
    checking=true;check.textContent="停止检查";save.disabled=backend.disabled=true;
    try{
      const result=await post(checkPath);
      notice(result.stopped?"检查已停止":"模型连接正常"+(result.dimension?" · "+result.dimension+" 维":""));
    }finally{
      checking=false;check.textContent="检查连通性";save.disabled=backend.disabled=false;
    }
  });
  controls.append(save,check);
  host.append(controls,details);
  continuous.onchange=backend.onchange=()=>{
    rows.key.hidden=backend.value!=="openai";
    rows.input_usd_per_m.hidden=rows.output_usd_per_m.hidden=backend.value!=="openai";
    rows.temperature.hidden=rows.tokens.hidden=role==="embedding";
    rows.first_timeout.hidden=fields.first_timeout.disabled=continuous.checked||backend.value!=="ollama";
    rows.timeout.hidden=fields.timeout.disabled=continuous.checked;
    rows.timeout.firstChild.textContent=backend.value==="ollama"?"输出停顿时限（秒）":"响应及停顿时限（秒）";
    imageFlag.hidden=backend.value!=="openai"||role!=="text";
    rows.base.hidden=rows.name.hidden=details.hidden=backend.value==="off";
    controls.lastChild.disabled=backend.value==="off";
  };
  backend.onchange();
  host.onsubmit=event=>{event.preventDefault();perform(async()=>{
    const data={backend:backend.value,wait_until_done:continuous.checked,
      supports_vision:role==="text"&&backend.value==="openai"?imageCapable.checked:null};
    for(const [key,input] of Object.entries(fields))
      data[key]=input.disabled?values[key]:key.endsWith("_usd_per_m")&&!input.value?null:input.type==="number"?Number(input.value):input.value;
    await update("/api/settings/model/"+role,data);
    await settings();await modelList();notice("模型配置已保存");
  });};
}
const limits={steps:"最大步骤",retries:"只读重试",timeout:"阶段时限（秒，不含模型等待）",file_mib:"文件上限（MiB）",
  pdf_pages:"每份 PDF 页数",ocr_pages:"每份文档图片识别上限",text_batches:"文档批次",model_batches:"模型批次"};
async function settings(){
  const data=await request("/api/settings");
  $("settingsNav").replaceChildren(...[["模型","modelsSection"],["检索与增强","extraModels"],["外部授权","grantSection"],["会话","accessSection"],["记忆","memorySection"],["高级设置","advanced"]].map(([label,id])=>action(label,()=>{
    const section=$(id);if(section.tagName==="DETAILS")section.open=true;
    section.scrollIntoView({block:"start"});
  },"quiet")));
  for(const role of ["text","vision","coding","expert","embedding","rerank"])
    modelForm($(role+"Form"),role,data[role],data.ranges.model);
  const permissions=$("modelGrants"), grantFields={};
  permissions.replaceChildren(node("h2","外部模型数据发送"));
  for(const [name,label] of [["text","允许外部文本模型接收当前文本指令"],["vision","允许外部视觉模型接收专用目录中主动添加的图片"],["coding","允许外部编程模型接收技能开发指令"],
    ["expert","允许外部增强模型接收当前文本指令"],["embedding","授权外部向量服务"],["rerank","授权外部重排服务"],["knowledge","允许以上已授权服务接收知识库片段和检索问题"]]){
    const row=node("label",undefined,"check"),input=node("input");
    input.type="checkbox";input.checked=!!data.grants[name];input.disabled=name!=="knowledge"&&data[name].backend!=="openai";
    row.append(input,document.createTextNode(label));permissions.append(row);grantFields[name]=input;
  }
  const [imageRow,imageRoot]=field("已获外发许可的图片专用目录（绝对路径）",data.grants.image_root);
  permissions.append(imageRow);
  const grantSave=node("button","保存外部授权","primary");grantSave.type="submit";permissions.append(grantSave);
  permissions.onsubmit=event=>{event.preventDefault();perform(async()=>{
    const desired=Object.fromEntries(Object.entries(grantFields).map(([name,input])=>[name,input.checked]));
    if(Object.keys(desired).some(role=>desired[role]&&!data.grants[role])||desired.vision&&imageRoot.value!==data.grants.image_root){
      const [confirmed]=await dialog("允许发送给外部服务？","获准的数据将发送至对应设置中的外部服务。只把确认可外发的图片放进专用目录。可随时撤回授权。",[["同意并保存","confirm"]]);
      if(confirmed!=="confirm")return;
    }
    await update("/api/settings/grants",{...desired,image_root:imageRoot.value.trim()});
    await settings();notice("外部模型授权已保存");
  });};

  const ocrForm=$("ocrForm"), label=node("label","文字识别模型"), model=node("select");
  for(const [name,value] of [["RapidOCR / PP-OCRv4（本机 CPU）","rapidocr"],["关闭识别","off"]]){
    const option=node("option",name);option.value=value;model.append(option);
  }
  model.value=data.ocr.model;label.append(model);
  const save=node("button","保存","primary");save.type="submit";
  ocrForm.replaceChildren(node("h2","文字识别（OCR）"),label,save);
  ocrForm.onsubmit=event=>{
    event.preventDefault();perform(async()=>{await update("/api/settings/ocr",{model:model.value});notice("文字识别模型已保存");});
  };
  const inputs={};
  $("limitFields").replaceChildren(...Object.entries(limits).map(([key,title])=>{
    const [row,input]=field(title,data.limits[key],"number");numeric(input,data.ranges.limits[key]);inputs[key]=input;return row;
  }));
  $("replan").checked=data.limits.replan;
  $("limits").onsubmit=event=>{event.preventDefault();perform(async()=>{
    const values=Object.fromEntries(Object.entries(inputs).map(([key,input])=>[key,Number(input.value)]));
    await update("/api/settings/limits",{...values,replan:$("replan").checked});notice("任务限制已保存");
  });};
  renderAttachments();
  await views.memories();
}
async function loadTools(){
  const {tools}=await request("/api/tools");
  $("toolList").replaceChildren(...tools.map(tool=>{
    const row=node("div",undefined,"bar wrap entry");
    const description=node("details",undefined,"expand");
    description.append(node("summary",tool.description),node("pre",JSON.stringify(tool.schema,null,2)));
    row.append(description,node("small",tool.name,"muted"),node("small",({read:"读取",write:"写入",desktop:"窗口操作",external:"需审批",desktop_read:"窗口读取"})[tool.risk]||tool.risk,"muted"),action(tool.enabled?"停用":"启用",async()=>{
      await update("/api/tools/"+tool.name,{enabled:!tool.enabled});await loadTools();await loadSkills();
    }));
    return row;
  }));
}
$("emergency").onclick=()=>perform(async()=>{await post("/api/emergency");await refresh();notice("已停止活动任务");});
$("loadSystem").onclick=()=>perform(async()=>{
  const data=await request("/api/system");
  $("systemStats").textContent=data.platform+" · Python "+data.python+" · 系统内存 "+data.memory_percent+"% · 进程 "+data.process_mib+" MiB";
  await views.usage();
});
const themeButton=action("切换主题",theme);
$("settings").querySelector(".page-title").append(themeButton);
let subscription;
function subscribe(cid){
  if(subscription?.cid===cid)return;
  subscription?.abort.abort();
  subscription={cid,abort:new AbortController()};
  state.seq=null;
  if(cid)stream(subscription);
}
function receive(event){
  state.seq=Math.max(state.seq||0,event.seq);
  if(event.kind==="knowledge"&&state.page==="knowledge")views.scheduleLibrary();
  if(event.kind==="answer"&&event.chat===state.id&&typeof event.answer==="string"){
    const turn=state.chat?.turns.find(item=>item.id===event.turn);
    if(turn?.status==="thinking"&&event.answer.length>=(turn.answer?.length||0)){
      turn.answer=event.answer;
      render();
    }
    return;
  }
  if(event.kind==="ready"||event.kind==="conversation"&&event.detail===state.id||
     event.task&&state.chat?.turns.some(turn=>turn.task_id===event.task)){
    if(!state.refreshTimer)state.refreshTimer=setTimeout(()=>{
      state.refreshTimer=null;refresh().catch(error=>notice(error.message,true));
    },90);
  }
}
async function stream(connection){
  if(connection!==subscription)return;
  const {cid,abort}=connection;
  try{
    const params=new URLSearchParams({cid});
    if(state.seq!==null)params.set("cursor",state.seq);
    const response=await request("/api/stream?"+params,{raw:true,signal:abort.signal});
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer="";
    while(connection===subscription){
      const part=await reader.read();
      if(part.done||connection!==subscription)break;
      buffer+=part.value;
      let end;
      while((end=buffer.indexOf("\n\n"))>=0){
        const line=buffer.slice(0,end).split("\n").find(row=>row.startsWith("data: "));
        buffer=buffer.slice(end+2);
        if(line)receive(JSON.parse(line.slice(6)));
      }
    }
  }catch(error){
    if(!abort.signal.aborted&&state.id===cid)await refresh().catch(()=>{});
  }
  if(connection===subscription)setTimeout(()=>stream(connection),1800);
}
async function init(){
  if(!token){notice("请通过 VisionAgent 原生窗口启动。",true);return;}
  await Promise.all([historyList(),modelList()]);
  const id=localStorage.getItem("visionagent-current-chat");
  if(id)await openChat(id).catch(()=>localStorage.removeItem("visionagent-current-chat"));
  if(!state.id)subscribe(null);
}
document.addEventListener("DOMContentLoaded",()=>perform(init),{once:true});
