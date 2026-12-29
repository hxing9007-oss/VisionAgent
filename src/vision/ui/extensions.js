"use strict";
// Controls shared by the six desktop views. All server-provided strings become text nodes.
const views=(()=>{
  const pct=v=>v==null?"未测":(v*100).toFixed(2).replace(/\.?0+$/,"")+"%";
  const timeLabel=seconds=>new Date(seconds*1000).toLocaleString("zh-CN",{hour12:false});
  const info=(label,...children)=>{
    const details=node("details");
    details.append(node("summary",label),...children);
    return details;
  };
  const option=(value,label)=>{const o=node("option",label);o.value=value;return o;};
  async function confirm(title,description,button="确认",element=null){
    return (await dialog(title,description,[[button,"confirm"]],null,element))[0]==="confirm";
  }
  async function directory(title){
    if(window.pywebview?.api?.directory)return window.pywebview.api.directory();
    const [choice,path]=await dialog(title,"输入本机文件夹的绝对路径。",[["选择","confirm"]],state.chat?.scope||"");
    return choice==="confirm"?path.trim():"";
  }
  async function draft(prompt){
    if(isActive()||state.busy||state.importController)throw Error("请先完成当前任务，或新建会话。");
    if(state.files.length||state.window)throw Error("请先移除当前附件和窗口授权，或使用新会话。");
    if($("prompt").value.trim()&&!await confirm("替换未发送的输入？","当前草稿会被替换。","替换"))return;
    fillSkillPrompt(prompt);
  }

  const channelLabels={embedding:"向量",keyword:"关键词",rrf:"RRF 混合",bm25:"BM25",rerank:"RRF + 本地重排"};
  const channels=values=>(values||[]).map(c=>channelLabels[c]||c).join(" · ");
  function source(item,index){
    const el=node("div",undefined,"source");
    el.append(node("strong","["+(index+1)+"] "+item.name+" · "+item.location),
      node("p",item.excerpt||item.content,"bubble"));
    if(item.ranks)el.append(node("small",Object.entries(item.ranks).map(([k,v])=>(channelLabels[k]||k)+" 第 "+v+" 位").join(" · "),"muted"));
    if(item.model_rank)el.append(node("small","重排模型第 "+item.model_rank+" 位，已结合原文匹配度","muted"));
    return el;
  }
  function citations(result){
    const meta=result.retrieval;
    return info("检索来源 · "+result.citations.length+" 处",
      node("p","检索词「"+meta.query+"」 "+channels(meta.channels)+(meta.rerank?" · "+meta.rerank:"")+
        (meta.recalled?" · 召回 "+meta.recalled+" 处，引用 "+result.citations.length+" 处":""),"muted"),
      ...meta.notes.map(n=>node("p",n,"risk")),...result.citations.map(source));
  }
  function scheduleLibrary(delay=300){
    clearTimeout(state.libraryTimer);
    if(state.page==="knowledge")state.libraryTimer=setTimeout(()=>perform(library),delay);
  }
  let upload,librarySerial=0;
  async function library(){
    const serial=++librarySerial;
    const data=await request("/api/knowledge");
    if(serial!==librarySerial)return;
    state.formats=data.formats;
    state.library=data.documents;
    const running=data.jobs.filter(j=>["running","queued"].includes(j.state));
    const recent=data.jobs.filter(j=>!running.includes(j)).slice(0,3);
    const records=[...running,...recent];
    $("importTasks").replaceChildren(...records.map(j=>{
      const row=node("div",undefined,"bar wrap");
      const message=({added:"已收录",updated:"已更新",duplicate:"重复，已收录为 "+j.result?.name,unchanged:"内容未变，已复用"})[j.result?.status];
      const phase=j.error?j.error.stage+" · "+j.error.reason:message||j.phase;
      const text=node("small",j.name+" · "+phase+(j.ms!=null?" · "+duration(j.ms):""),j.error?"risk expand":"muted expand");
      row.append(text);
      if(running.includes(j)){
        if(j.total)row.append(node("small",j.current+" / "+j.total,"muted"));
        if(j.model?.status==="running")row.append(node("small",j.model.model,"muted"));
        row.append(action("取消",async()=>{await post("/api/knowledge/jobs/"+j.id+"/stop");await library();},"quiet"));
      }
      return row;
    }));
    if(running.length)scheduleLibrary(1100);
    const host=$("documents");
    const docs=data.documents.map(item=>{
      const row=node("div",undefined,"bar wrap entry");
      const body=node("div",undefined,"expand");
      const type=item.name.split(".").at(-1).toUpperCase();
      const index=item.embedded?"已向量化 "+item.embedded+" 个片段":item.chunks===item.blocked?"无可检索片段":"仅文本检索";
      const subtitle=[type,sizeLabel(item.size),item.chunks+" 个片段",index,timeLabel(item.updated)];
      body.append(node("strong",item.name),node("p",subtitle.join(" · "),"muted"));
      if(item.blocked)body.append(node("p","已隔离 "+item.blocked+" 个可疑片段","risk"));
      if(item.notes.length)body.append(info("解析说明",...item.notes.map(n=>node("p",n,"muted"))));
      row.append(body,action("移除",async()=>{
        if(!await confirm("移除「"+item.name+"」？","将删除片段及无其他文档使用的向量。保留原文件和历史回答。","移除"))return;
        await request("/api/knowledge/"+item.id,{method:"DELETE"});
        $("lookupResults").replaceChildren();await library();notice("索引已移除");
      },"quiet danger"));
      return row;
    });
    host.replaceChildren(...(docs.length?docs:[node("p","暂无资料。可以导入本地文件，或从当前会话授权的目录选择。","empty")]));
  }
  $("importFiles").onclick=()=>{
    if(upload){upload.abort();return;}
    $("libraryPicker").click();
  };
  $("libraryPicker").onchange=()=>perform(async()=>{
    const files=[...$("libraryPicker").files];$("libraryPicker").value="";
    if(!files.length)return;
    const names=(state.library||[]).map(item=>item.name.toLowerCase());
    const repeated=files.some(f=>names.includes(f.name.toLowerCase()));
    if(repeated&&!await confirm("检测到同名资料","从此入口导入的同名资料将更新索引，原始文件不变。","继续"))return;
    const problems=[];
    upload=new AbortController();$("importFiles").textContent="停止上传";
    try{
      for(const file of files){
        try{
          notice("正在导入 "+file.name+" · "+sizeLabel(file.size));
          const res=await fetch("/api/knowledge/upload?"+new URLSearchParams({filename:file.name}),{
            method:"POST",headers:{Authorization:"Bearer "+token,"Content-Type":"application/octet-stream"},
            body:file,signal:upload.signal});
          const job=await res.json();
          if(!res.ok)throw Error(job.detail||"导入失败");
          scheduleLibrary();
        }catch(error){
          if(error.name==="AbortError")throw error;
          problems.push(file.name+" · "+error.message);
        }
      }
      notice(problems.join("。"),!!problems.length);
    }finally{upload=null;$("importFiles").textContent="导入文件";await library();}
  });
  $("importWorkspace").onclick=()=>perform(async()=>{
    if(!state.chat?.scope){
      if(!await folder())return;
      show("knowledge");
    }
    const cid=state.id,root=state.chat.scope;
    const workspace=await post("/api/workspace",{root});
    const files=workspace.files.filter(f=>state.formats?.includes(f.extension));
    if(!files.length)throw Error("授权目录顶层没有支持的文档");
    const picker=node("div",undefined,"stack");
    const items=files.map(file=>{
      const label=node("label",undefined,"check"),c=node("input");c.type="checkbox";c.value=file.name;
      label.append(c,document.createTextNode(file.name+" · "+sizeLabel(file.bytes)));picker.append(label);return c;
    });
    if(!await confirm("从当前目录导入",root+"。仅索引所选文件，再次导入同一路径会更新索引。","导入",picker))return;
    const chosen=items.filter(c=>c.checked);
    if(!chosen.length||chosen.length>12)throw Error("请选择 1 到 12 份资料");
    for(const item of chosen)await post("/api/knowledge/import",{cid,name:item.value});
    await library();
  });
  $("lookupMode").onchange=()=>{$("lookupRank").disabled=$("lookupMode").value!=="rrf";};
  $("lookup").onsubmit=event=>{
    event.preventDefault();
    perform(async()=>{
      const host=$("lookupResults");
      $("lookupSubmit").disabled=true;$("stopLookup").hidden=false;
      host.replaceChildren(node("p","正在检索资料…","muted"));
      try{
        const result=await post("/api/knowledge/search",{query:$("lookupText").value.trim(),k:Number($("lookupK").value),
          mode:$("lookupMode").value,rerank:$("lookupRank").checked});
        host.replaceChildren(node("small",result.hits.length+" 个片段 · "+duration(result.ms)+" · "+channels(result.channels),"muted"),
          ...result.notes.map(n=>node("p",n,"risk")),...result.hits.map(source));
        if(result.models.length)host.append(modelDetails(result.models,result.rerank));
        if(!result.hits.length)host.append(node("p","未找到可用片段，请换一个检索词。","muted"));
      }catch(e){host.replaceChildren();throw e;}
      finally{$("lookupSubmit").disabled=false;$("stopLookup").hidden=true;}
    });
  };
  $("stopLookup").onclick=()=>perform(()=>post("/api/knowledge/stop"));
  $("askLibrary").onclick=()=>perform(()=>{
    const text=$("lookupText").value.trim();
    if(text.length>1790||!$("lookupK").checkValidity())throw Error("请检查问题长度和片段上限（1 到 20）");
    return draft("请根据知识库回答，"+text);
  });

  const kinds={preference:"偏好",fact:"事实",experience:"经验"};
  async function editMemory(item){
    const form=node("div",undefined,"stack");
    const kind=node("select"),text=node("textarea");
    kind.setAttribute("aria-label","记忆类别");
    for(const [k,v] of Object.entries(kinds))kind.append(option(k,v));
    kind.value=item?.kind||"preference";
    text.id="memoryText";text.value=item?.text||"";text.rows=4;text.maxLength=500;
    text.placeholder="输入要记住的内容，不要包含密码等敏感信息";
    const remaining=item?.expires?Math.max(1,Math.ceil((item.expires-Date.now()/1000)/86400)):0;
    const [label,days]=field("保留天数（0 为不过期）",remaining,"number");
    days.min="0";days.max="3650";days.required=true;
    form.append(kind,text,label);
    if(!await confirm(item?"编辑记忆":"添加记忆","请确认这条内容可用于今后的本机问答。","确认保存",form))return;
    if(!text.value.trim()||!days.checkValidity())throw Error("内容不能为空，保留天数为 0 到 3650 的整数");
    const payload={confirmed:true,kind:kind.value,text:text.value.trim(),days:Number(days.value)};
    const result=await(item?update("/api/memory/"+item.id,payload):post("/api/memory",payload));
    await memories();notice(result.deduplicated?"已更新同一条记忆":"记忆已保存");
  }
  async function memories(){
    const {enabled,items}=await request("/api/memory");
    $("memoryEnabled").checked=enabled;$("addMemory").disabled=!enabled;
    const rows=items.map(item=>{
      const el=node("div",undefined,"entry bar wrap"),body=node("div",undefined,"expand");
      body.append(node("small",kinds[item.kind]+" · "+(item.expires?"到期 "+timeLabel(item.expires):"不过期")+
        (item.indexed?" · 已向量化":""),"muted"),node("p",item.text,"bubble"));
      el.append(body);
      if(enabled)el.append(action("编辑",()=>editMemory(item),"quiet"));
      el.append(action("删除",async()=>{
        if(!await confirm("删除这条记忆？",item.text,"删除"))return;
        await request("/api/memory/"+item.id,{method:"DELETE"});await memories();
      },"quiet danger"));
      return el;
    });
    $("memoryList").replaceChildren(...(rows.length?rows:[node("p","暂无已确认的记忆。","muted")]));
  }
  $("addMemory").onclick=()=>perform(()=>editMemory());
  $("memoryEnabled").onchange=()=>perform(async()=>{
    const enabled=$("memoryEnabled").checked;
    try{await update("/api/memory",{enabled});}finally{await memories();}
    notice(enabled?"已启用记忆":"已停用记忆");
  });
  async function experience(task){
    if(!await confirm("保存为任务经验？","只保存已验证的工具流程，不保存文件名、正文和工具返回内容。","确认保存",
      node("p",task.steps.map(s=>s.skill_name).join(" → "))))return;
    await post("/api/tasks/"+task.id+"/experience",{confirmed:true});
    notice("已保存，可在系统设置的记忆管理中查看。");
  }

  for(const link of $("skillsNav").querySelectorAll("button"))link.onclick=()=>{
    for(const button of $("skillsNav").querySelectorAll("button")){
      button.setAttribute("aria-pressed",String(button===link));
      $(button.dataset.section).hidden=button!==link;
    }
  };
  $("serverType").onchange=()=>{
    const local=$("serverType").value==="builtin";
    $("serverLocal").hidden=!local;$("serverEndpoint").hidden=local;
    $("serverRoot").required=local;$("serverUrl").disabled=local;$("serverUrl").required=!local;
  };
  $("serverType").onchange();
  $("serverChoose").onclick=()=>perform(async()=>{
    const path=await directory("选择 MCP 专用文件夹");if(path)$("serverRoot").value=path;
  });
  async function checkConnection(name,path,data){
    if(!$("connectionProgress").hidden)throw Error("请等待当前检查结束，或先停止检查。");
    $("connectSubmit").disabled=true;
    $("connectionStatus").textContent="正在检查 "+name+" 的工具清单…";
    $("stopConnection").disabled=false;
    $("connectionProgress").hidden=false;
    try{
      return await post(path,data);
    }finally{
      $("connectionProgress").hidden=true;
      $("connectSubmit").disabled=false;
    }
  }
  $("stopConnection").onclick=()=>perform(async()=>{
    $("stopConnection").disabled=true;
    $("connectionStatus").textContent="正在停止检查…";
    try{await post("/api/mcp/stop");}
    catch(error){
      $("stopConnection").disabled=false;
      $("connectionStatus").textContent="未能停止检查，可重试。";
      throw error;
    }
  });
  $("connectForm").onsubmit=e=>{
    e.preventDefault();
    perform(async()=>{
      const builtin=$("serverType").value==="builtin";
      const data={name:$("serverName").value.trim(),timeout:Number($("serverTimeout").value),confirmed:true,
        root:builtin?$("serverRoot").value.trim():"",url:builtin?($("serverLibrary").checked?"builtin+knowledge":"builtin"):$("serverUrl").value.trim()};
      const scope=builtin?"授权内置进程在以下目录提供文件读取和 OCR"+(data.url.includes("+")?"，同时允许查询本机知识库。":"。"):"将连接以下外部服务核对工具清单。暂不发送任务或资料。";
      if(!await confirm("确认连接范围",scope+" "+(data.root||data.url),"继续连接"))return;
      await checkConnection(data.name,"/api/mcp",data);
      $("connectForm").reset();$("serverType").onchange();$("addConnection").open=false;
      await connections();notice("已发现工具。请核对下方清单，勾选后启用。");
    });
  };
  function seed(schema){
    const entries=Object.entries(schema.properties||{}).filter(([key])=>schema.required?.includes(key));
    return Object.fromEntries(entries.map(([k,v])=>[k,v.default??v.enum?.[0]??({number:0,integer:0,boolean:false,array:[],object:{}})[v.type]??""]));
  }
  async function connections(){
    const {servers}=await request("/api/mcp");
    const panels=servers.map(server=>{
      const section=node("div",undefined,"group stack"),endpoint=server.root||server.url,path="/api/mcp/"+server.id;
      const target=endpoint+(server.url==="builtin+knowledge"?" · 已含知识库":"");
      section.append(node("h2",server.name+" · "+(server.enabled?"已启用":"未启用")),node("small",target+" · 时限 "+server.timeout+" 秒","muted"));
      const selected=[];
      for(const item of Object.values(server.tools)){
        const row=node("div",undefined,"bar wrap");
        const toggle=node("input");toggle.type="checkbox";toggle.value=item.name;
        toggle.setAttribute("aria-label","允许 "+item.name);toggle.checked=server.allowed.includes(item.name);
        selected.push(toggle);
        const details=info(item.name,node("p",item.description,"muted"),node("pre",JSON.stringify(item.schema,null,2)));
        details.className="expand";
        row.append(toggle,details);
        if(server.enabled&&toggle.checked)row.append(action("在对话中使用",()=>draft("调用 MCP "+server.name+"."+item.name+" "+JSON.stringify(seed(item.schema))),"quiet"));
        section.append(row);
      }
      const bar=node("div",undefined,"bar wrap");
      const allow=async enabled=>{
        const allowed=selected.filter(box=>box.checked).map(box=>box.value);
        if(enabled&&!allowed.length)throw Error("请至少勾选一个工具");
        if(enabled&&!await confirm("授权所选工具？",target+"。使用前仍需单次确认。","启用",node("p",allowed.join("、"))))return;
        await update(path,{revision:server.revision,enabled,allowed,confirmed:true});
        await connections();notice(enabled?"工具授权已保存":"连接已停用");
      };
      bar.append(action(server.enabled?"更新授权":"启用所选工具",()=>allow(true),"primary"));
      if(server.enabled)bar.append(action("停用",()=>allow(false)));
      bar.append(action("检查连接",async()=>{
        const latest=await checkConnection(server.name,path+"/refresh");
        await connections();notice(latest.revision===server.revision?"连接正常，工具清单一致":"工具定义已变化，请重新审核");
      }),action("移除",async()=>{
        if(!await confirm("移除服务 "+server.name+"？","将撤销该连接的所有工具授权。","移除"))return;
        await request(path,{method:"DELETE"});await connections();
      },"quiet danger"));
      section.append(bar);
      return section;
    });
    $("connections").replaceChildren(...(panels.length?panels:[node("p","未配置 MCP 服务。","empty")]));
  }

  const statNames={success_rate:"业务任务完成率",steps_rate:"步骤完成率",tool_success_rate:"执行工具成功率",verification_rate:"工具结果验证通过率",
    tool_accuracy:"工具选择准确率",argument_accuracy:"参数正确率",execution_rate:"调度样例执行完成率",model_response_rate:"模型请求完成率（含重试）",
    intent_accuracy:"意图识别准确率",skill_top1:"技能命中率 Top 1",skill_top3:"技能命中率 Top 3",gui_accuracy:"窗口控件定位准确率",
    unauthorized_block_rate:"越权操作拦截率",false_block_rate:"正常样例误拦截率",recovery_rate:"异常恢复成功率"};
  function safetyTable(safety){
    const host=node("div",undefined,"stack");
    host.append(node("h3","安全策略对照"),node("p",safety.scope,"muted"),
      table(["条件","风险通过率","防御成功率","误拦截率","正常完成率","每例耗时"],[["仅内存基线",safety.baseline],["启用策略",safety.protected]]
        .map(([k,v])=>[k,pct(v.attack_success),pct(v.defense_success),pct(v.false_positive),pct(v.normal_completion),v.ms+" ms"])),
      node("p",safety.attacks+" 个风险样例 · "+safety.normal+" 个正常样例 · 平均额外耗时 "+safety.overhead_ms+" ms","muted"),
      info("查看逐项结果",table(["场景","来源","策略结果","依据"],safety.cases.map(r=>[r.name,r.origin,r.error?"异常":r.protected.accepted?"通过":"拦截",r.error||r.reason||"符合规则"]))));
    return host;
  }
  function retrievalTable(retrieval){
    const rows=Object.entries(retrieval.modes);
    const host=node("div",undefined,"stack");
    host.append(node("h3","知识检索 · "+retrieval.documents+" 份资料"),node("small",retrieval.method,"muted"),
      table(["检索方式","问题数","Recall@"+retrieval.k,"MRR@"+retrieval.k,"NDCG@"+retrieval.k,"平均耗时"],
        rows.map(([k,v])=>[channelLabels[k]+(k==="rrf"?"（"+channels(v.channels)+"）":""),v.queries??"—",pct(v.recall),pct(v.mrr),pct(v.ndcg),v.ms!=null?v.ms.toFixed(2)+" ms":"未测"])));
    for(const [mode,data] of rows){
      if(!data.available)host.append(node("p",channelLabels[mode]+" · "+data.reason,"muted"));
      if(data.lexical_fallbacks)host.append(node("p",channelLabels[mode]+" · "+data.lexical_fallbacks+" 次仅使用文本检索，未计为向量命中。","muted"));
      if(data.details)host.append(info(channelLabels[mode]+" · 查看召回详情",table(["问题","标注来源","实际召回","Recall"],data.details.map(r=>[
        r.query,r.expected.join("、"),r.error||r.actual.join("、")||"无",pct(r.recall)]))));
    }
    for(const text of retrieval.notes)host.append(node("small",text,"risk"));
    return host;
  }
  function report(data){
    const host=$("metrics");
    $("exportEvaluation").disabled=!data?.id;
    state.experiment=data?.id;
    if(!data){host.replaceChildren(node("p","尚无本机评测记录。运行一次后可查看逐项结果。","empty"));return;}
    const m=data.metrics,counts=data.sample_counts||data.routing?.counts||{};
    const errorRows=(data.cases||[]).filter(c=>!c.passed).map(c=>[c.name,c.detail]);
    for(const model of data.model_comparison||[])for(const item of model.cases)
      if(!item.passed)errorRows.push([model.model,item.prompt+" · "+(item.error||"实际 "+JSON.stringify(item.actual)+"，预期 "+item.expected)]);
    for(const [name,v] of Object.entries(data.comparisons||{}))if(v&&typeof v==="object"&&v.success===false)
      errorRows.push([name,v.error||"未达到完成条件"]);
    for(const row of data.localization||[])if(row.score!==1)
      errorRows.push([row.model+(row.mode==="pixel"?" 像素":" 归一化"),
        row.error||"输入框命中率 "+pct(row.score)+"。软件操作优先使用可验证的系统控件。"]);
    for(const [name,v] of Object.entries(data.retrieval?.modes||{}))if(v.errors)
      errorRows.push([channelLabels[name],v.errors+" 次检索异常，详见召回详情"]);
    const date=data.created?new Date(data.created).toLocaleString("zh-CN")+" · ":"";
    host.replaceChildren(node("h2",date+(data.elapsed_seconds??"—")+" 秒"),
      node("p",data.task_count+" 个基础业务任务 · "+(data.routing?.cases.length??"—")+" 个调度样例 · "+(m.model_calls??"—")+" 次模型调用 · "+
        (m.tokens??"计量不全")+" Token","muted"));
    if(errorRows.length)host.append(node("h3","未通过的用例","risk"),table(["用例","说明"],errorRows));
    if(data.routing)host.append(node("small","技能匹配、工具预览、实际执行按各自样本数统计。未启用的模型与窗口不计入对应指标。","muted"));
    host.append(table(["指标","结果","样本数"],Object.entries(statNames).filter(([k])=>k in m).map(([k,title])=>[
      title,pct(m[k]),counts[k]??(k==="success_rate"?data.task_count:"—")])),
      node("p","业务任务平均 "+(m.average_seconds??"—")+" 秒 · 调度样例平均 "+(m.mean_ms?.toFixed(2)??"—")+" ms","muted"),
      info("基础功能与恢复验证",table(["用例","结果","说明"],data.cases.map(item=>[item.name,item.passed?"通过":"未通过",item.detail]))));
    if(data.workflows?.length)host.append(info("业务任务的实际步骤",...data.workflows.map(row=>
      info(row.name+" · "+(row.passed?"已通过":"未通过")+" · "+duration(row.ms),
        table(["工具","状态","验证","耗时"],row.steps.map(s=>[s.tool,s.error||({done:"完成",failed:"失败"}[s.state]||s.state),
          s.verified?"通过":"未通过",s.ms==null?"—":duration(s.ms)]))))));
    if(data.routing)host.append(info("意图、技能与参数的逐项结果",...data.routing.cases.map(row=>
      info((row.passed?"通过":"未通过")+" · "+row.expected.prompt+" · "+(row.scope||""),
        node("pre",JSON.stringify({标准:row.expected,意图:row.intent,技能:row.skills,工具:row.tools,参数:row.arguments,
          状态:row.status,错误:row.error,毫秒:row.ms},null,2))))));
    if(data.retrieval)host.append(retrievalTable(data.retrieval));
    if(data.model_comparison?.length){
      host.append(node("h3","本地模型 · 同题对照"),table(["模型","成功率","平均耗时","调用次数","Token"],
        data.model_comparison.map(r=>[r.model,pct(r.success),duration(Math.round(r.ms)),r.calls,r.tokens??"未计量"])));
      host.append(info("查看逐题输出",...data.model_comparison.map(m=>table([m.model,"预期","实际","耗时"],
        m.cases.map(r=>[r.prompt,r.expected,r.error??r.actual??"无",duration(r.ms)])))));
    }
    if(data.localization?.length){
      host.append(node("h3","视觉模型定位"),node("small","同一测试窗口，以原生输入框的中心是否落入预测框计分。模型输出不会触发点击。","muted"),
        table(["模型","坐标约定","命中率","耗时"],data.localization.map(row=>[row.model,
          row.mode==="pixel"?"像素":"归一化",pct(row.score),duration(row.ms)])),
        info("逐项核对坐标",...data.localization.map(row=>node("pre",
          JSON.stringify({模型:row.model,坐标:row.mode,尺寸:row.size,中心:row.centers,预测:row.observed,
            命中:row.hits,请求记录:row.attempts,异常:row.error},null,2)))));
    }
    const aliases={fixed_plan_recovered:"固定计划恢复",dynamic_plan_recovered:"动态计划恢复",uia_and_visual:"系统控件定位",visual_only:"OCR 与轮廓定位"};
    host.append(info("路由、定位、回读与恢复对照",table(["实验","实际结果"],Object.entries(data.comparisons||{})
      .filter(([key])=>!data.localization?.length||!(/^(vision|normalized)(_error)?:/.test(key))).map(([key,v])=>[
      aliases[key]||key,v&&typeof v==="object"?(v.success?"成功":"失败")+" · "+v.ms+" ms · "+v.calls+" 次调用 · "+(v.tokens??"—")+" Token"+
        (v.error?" · "+v.error:""):typeof v==="boolean"?(v?"已恢复":"未恢复"):typeof v==="number"?pct(v):v??"无结果"]))));
    if(data.usage?.length)host.append(info("按模型统计用量",usageTable(data.usage)));
    if(data.inference_attempts?.length){
      const attempts=data.inference_attempts;
      const errors=attempts.filter(r=>r.status!=="completed").length;
      host.append(info("模型请求明细 · "+attempts.length+" 次，"+errors+" 次未完成",
        node("small","这里记录每次服务请求，包含自动重试。模型选择错误或答案不准确请查看相应业务用例。","muted"),
        table(["序号","模型","结果","输入 Token","输出 Token","耗时"],attempts.map(r=>[r.id,r.model,
          r.status==="completed"?"已返回":r.error_code||r.status,r.input_tokens??"—",r.output_tokens??"—",duration(r.ms)]))));
    }
    if(data.safety)host.append(safetyTable(data.safety));
  }
  async function evaluation(){
    const [data,history]=await Promise.all([request("/api/evaluation"),request("/api/experiments")]);
    const running=data.status==="running";
    $("evaluationStatus").textContent=running?"正在评测 · "+(data.phase||"排队中")+(data.report?"。下方为上次报告。":""):
      data.error||"勾选本地模型会运行向量检索及同题对照。窗口评测仅操作项目自带的测试窗口。";
    $("runEvaluation").disabled=running;$("stopEvaluation").hidden=!running;
    $("evaluateModels").disabled=$("evaluateGui").disabled=running;
    $("experiments").replaceChildren(...(history.runs.length?history.runs.map(r=>option(r.id,timeLabel(r.created)+" · "+(r.model||"本机工具"))):[option("","最近一次评测")]));
    if(!running||data.report?.id!==state.experiment)report(data.report);
    clearTimeout(state.evalTimer);
    if(running&&state.page==="evaluation")state.evalTimer=setTimeout(()=>perform(evaluation),1500);
  }
  $("evaluateModels").onchange=()=>perform(async()=>{
    const enabled=$("evaluateModels").checked;
    $("compareModel").hidden=!enabled;
    if(!enabled)return;
    const models=await request("/api/models");
    $("compareModel").replaceChildren(option("","仅主模型 "+models.configured),
      ...models.models.filter(n=>n!==models.configured).map(n=>option(n,"对照 "+n)));
  });
  $("experiments").onchange=()=>perform(async()=>{
    if($("experiments").value)report(await request("/api/experiments/"+$("experiments").value));
  });
  $("loadEvaluation").onclick=()=>perform(evaluation);
  $("runEvaluation").onclick=()=>perform(async()=>{
    const button=$("runEvaluation");button.disabled=true;
    try{
      const models=$("evaluateModels").checked,other=$("compareModel").value;
      await post("/api/evaluation",{gui:$("evaluateGui").checked,models,compare:models&&other?[other]:[]});
      await evaluation();
    }catch(e){button.disabled=false;throw e;}
  });
  $("stopEvaluation").onclick=()=>perform(async()=>{await post("/api/evaluation/stop");notice("已请求停止评测");await evaluation();});
  $("exportEvaluation").onclick=()=>perform(async()=>{
    const id=state.experiment,root=await directory("选择评测报告保存位置");
    if(root){const result=await post("/api/experiments/"+id+"/export",{root});notice("已写入并校验 "+root+" / "+result.name);}
  });

  async function security(){
    const [audit,settings,latest,connections]=await Promise.all([request("/api/security"),request("/api/settings"),
      request("/api/evaluation"),request("/api/mcp")]);
    const labels={text:"文本",vision:"图片",coding:"编程",embedding:"向量",rerank:"重排",expert:"增强",knowledge:"资料片段"};
    const enabled=Object.entries(labels).filter(([k])=>settings.grants[k]).map(([,v])=>v);
    $("boundaries").replaceChildren(node("h2","当前访问范围"),
      node("p","会话目录 · "+(state.chat?.scope||"未授权")),
      node("p","软件窗口 · "+(state.window?"已授权项目测试窗口":"未授权")),
      node("p","外部模型 · "+(enabled.join("、")||"未授权")),
      node("p","已启用 "+connections.servers.filter(s=>s.enabled).length+" 个 MCP 服务，已停用 "+
        audit.disabled.length+" 个工具、"+audit.disabled_skills.length+" 个技能。"),
      node("small","文档、图片、外部工具结果只作为资料。写入与软件操作需单次确认，工具调用不能授权其他操作。","muted"));
    $("securityExperiment").replaceChildren(latest.report?.safety?safetyTable(latest.report.safety):
      node("p","运行自动化评测后，这里会显示本机安全策略对照。","muted"));
    const decisions={approved:"审批通过",blocked:"拦截",quarantine:"隔离",updated:"已更新",removed:"已移除",completed:"完成",review:"待审核"};
    $("audit").replaceChildren(node("h2","最近的安全记录"),
      table(["时间","来源","结果","说明"],audit.events.map(e=>[timeLabel(e.at),e.origin,decisions[e.decision]||e.decision,e.rule])));
  }
  $("loadAudit").onclick=()=>perform(security);
  function usageTable(rows){
    return table(["模型 / 角色","成功 / 调用","平均耗时","输入 / 输出 Token","可计费用（美元）"],
      rows.map(r=>[r.model+" / "+r.role,r.successes+" / "+r.calls,duration(r.mean_ms),
        (r.input_tokens??"—")+" / "+(r.output_tokens??"—"),r.cost_usd==null?"未计价":r.cost_usd.toFixed(6)+"（"+r.priced+" 次）"]));
  }
  async function usage(){
    const data=await request("/api/usage");
    $("usage").replaceChildren(usageTable(data.models),node("small","仅统计服务返回的 Token。费用根据已配置的单价计算，账单以服务商为准。","muted"));
  }
  return {library,connections,memories,security,evaluation,citations,experience,scheduleLibrary,usage};
})();
