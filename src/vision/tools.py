"""Validated tools and deterministic workflow plans."""
from dataclasses import dataclass, field
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import os
import re
from pathlib import PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import documents, processing, verification
from .media import MAX_IMAGES, load_image
from .policy import Origin, suspicious, sensitive
from .workspace import Conflict, Denied, fingerprint


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Empty(Arguments):
    pass


class Named(Arguments):
    name: str = Field(min_length=1,max_length=320)


class Source(Named):
    version: str = Field(pattern=r"^[a-f0-9]+(?::[a-f0-9]+){4}$")


class ImageBatch(Arguments):
    images: list[Source] = Field(min_length=2,max_length=MAX_IMAGES)


class Transfer(Source):
    target: str = Field(min_length=1,max_length=240)


class Layout(Arguments):
    layout: list = Field(max_length=12)


class WindowCommand(Layout):
    action: Literal["help","scroll"]


class FormInput(Source):
    row: int = Field(ge=2,le=1000)
    layout: list = Field(max_length=12)


class WordDraft(Arguments):
    target: str = Field(min_length=1,max_length=240,pattern=r"(?i)\.docx$")
    title: str = Field(default="",max_length=120)
    body: str = Field(default="",max_length=documents.WORD_BODY_LIMIT)


class Export(Arguments):
    kind: documents.ReportFormat
    target: str = Field(min_length=1,max_length=240)
    sources: list[Annotated[str, Field(min_length=1,max_length=320)]] = Field(min_length=1,max_length=80)


class Lookup(Arguments):
    query: str = Field(min_length=1,max_length=1800)
    k: int = Field(default=5,ge=1,le=20)


class Connector(Arguments):
    server: str = Field(pattern=r"^[a-f0-9]{32}$")
    tool: str = Field(pattern=r"^[\w.-]{1,80}$")
    revision: str = Field(pattern=r"^[a-f0-9]{32}$")
    arguments: dict
    label: str = Field(max_length=105)
    version: str = Field(default="",max_length=120)
    target: str = Field(default="",max_length=240)


@dataclass(frozen=True)
class Tool:
    name: str
    explanation: str
    risk: str
    arguments: type[Arguments]
    handler: object


@dataclass
class Context:
    workspace: object
    store: object
    task: str
    desktop: object
    stop: object
    records: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    limits: object = None
    report: object = lambda *_:None
    document_progress: object = lambda *_:None
    document_vision: object = None
    model: object = None
    batch_size: int = 4096
    vision: object = None
    window_vision: object = None
    recognize: object = None
    ocr_available: bool = True
    sources: tuple = ()
    summarize: object = None
    collect_image_report: bool = False
    goal: str = ""
    deliver_text: bool = False
    authorized: frozenset | None = None
    approved: bool = False
    policy: object = None
    knowledge: object = None
    knowledge_check: object = None
    connector: object = None
    parse_cache: object = None


def inventory(ctx,_):
    return ctx.workspace.select(ctx.sources) if ctx.sources else ctx.workspace.list()


def duplicates(ctx,_):
    seen = {}
    files = inventory(ctx,None)
    counts = {}
    for entry in files:
        size = entry["bytes"]
        counts[size] = counts.get(size,0)+1
    for entry in files:
        ctx.stop()
        if counts[entry["bytes"]]<2:
            continue
        try:
            digest = fingerprint(ctx.workspace.at(entry["name"]),ctx.stop,ctx.workspace.limit)
        except Denied as error:
            raise Denied(f"查重无法完整读取候选文件：{error}") from error
        seen.setdefault(digest,[]).append(entry["name"])
    return [group for group in seen.values() if len(group)>1]


def extract(ctx,args):
    path = ctx.workspace.checked(args.name,args.version)
    cache = ctx.parse_cache if not ctx.model else None
    key = (path,args.version,ctx.limits.pdf_pages,ctx.limits.ocr_pages,ctx.limits.text_batches,
           ctx.ocr_available,ctx.batch_size)
    cached = cache is not None and key in cache
    logged = set()
    def screen(kind,text):
        if not ctx.policy or not suspicious(text):
            return True
        if kind not in logged:
            logged.add(kind)
            ctx.policy.evidence({"ocr":Origin.OCR,"vision":Origin.IMAGE}.get(kind,Origin.DOCUMENT),text,ctx.task)
        return False
    try:
        record = deepcopy(cache[key]) if cached else processing.analyze(path,stop=ctx.stop,
            progress=lambda current,total,unit:ctx.report(path.name,current,total,unit),
            max_pages=ctx.limits.pdf_pages,ocr_pages=ctx.limits.ocr_pages,
            max_batches=ctx.limits.text_batches,batch_size=ctx.batch_size,
            model=ctx.model,max_model_batches=ctx.limits.model_batches,
            recognize=(ctx.recognize if ctx.ocr_available else False),vision=ctx.document_vision,
            detail=lambda counts:ctx.document_progress(args.name,counts),screen=screen)
    except ImportError as error:
        raise ValueError(f"文档解析 · 缺少读取依赖 {error.name or path.suffix}，请运行 Check-Environment.cmd 检查项目环境") from error
    except (ValueError,RuntimeError,BadZipFile,ParseError,KeyError) as error:
        if isinstance(error,(Denied,Conflict)):
            raise
        raise ValueError(f"文档解析 · {type(error).__name__}：文件无法解析，请检查格式、密码和本机依赖") from error
    ctx.workspace.checked(args.name,args.version)
    if cached:
        record["coverage"].update(ocr_calls=0,vision_calls=0)
        ctx.document_progress(args.name,record["coverage"])
    elif (cache is not None and not record["notes"] and record["characters"] and not record["coverage"]["vision_calls"]
            and not sensitive(record["summary"])):
        if len(cache)>=24:
            cache.pop(next(iter(cache)))
        cache[key] = deepcopy(record)
    if not record["characters"] or not record["summary"].strip():
        reason = "；".join(record["notes"]) or "请检查源文件是否为空，以及 OCR、视觉模型和图片识别预算"
        raise ValueError("文档内容识别 · 未提取到有效正文："+reason)
    if ctx.summarize and record["characters"]:
        try:
            chinese = documents.clean_xml_text(ctx.summarize(record)).strip()
            if not any("\u4e00"<=char<="\u9fff" for char in chinese):
                raise ValueError("模型未返回中文摘要")
            record["summary"] = chinese[:1200]+"\n\n原文摘录（供核对）\n"+record["summary"]
        except ValueError:
            record["notes"].append("中文摘要未生成，保留原文摘录")
    status = "复用已核对版本的解析缓存" if cached else "已提取"
    if record["notes"]:
        status += " · "+"；".join(record["notes"])
    ctx.records.append(record | {"name":args.name,"status":status})
    result = {"status":status,"characters":record["characters"],"coverage":record["coverage"],"cached":cached,"verified":bool(record["characters"] and not record["notes"])}
    if ctx.deliver_text:
        result["summary"] = record["summary"]
    return result


def transfer(ctx,args,operation):
    source = ctx.workspace.checked(args.name,args.version)
    digest = fingerprint(source,ctx.stop,ctx.workspace.limit)
    ctx.workspace.checked(args.name,args.version)
    ctx.stop()
    seq = ctx.store.intent(ctx.task,operation,args.name,args.target,digest)
    try:
        getattr(ctx.workspace,operation)(args.name,args.target,digest,ctx.stop)
    except FileExistsError:
        ctx.store.change(seq,"abandoned")
        raise Conflict("目标文件在预览后出现") from None
    except Exception:
        if not ctx.workspace.at(args.target).exists() or ctx.workspace.at(args.name).exists() and operation=="move":
            ctx.store.change(seq,"abandoned")
        raise
    verified = verification.file_transfer(ctx.workspace,args.name,args.target,digest,operation,ctx.stop)
    ctx.store.change(seq,"applied")
    return {"file":args.target} | verified


def export(ctx,args):
    sources = [name for row in ctx.records for name in row.get("sources",[row["name"]])]
    if args.sources != sources:
        raise ValueError("报告来源绑定 · 实际读取结果与审批时的来源不一致，请重新生成计划")
    if not any(row["characters"] for row in ctx.records):
        reason = next((note for row in ctx.records for note in row.get("notes",[])),"请检查空文件和 OCR 设置")
        raise ValueError("报告内容校验 · 源文档均无可提取文本 · "+reason)
    if PureWindowsPath(args.target).suffix.lower()!='.'+args.kind:
        raise ValueError("报告文件后缀与格式不一致")
    ctx.stop()
    try:
        content = documents.artifact_bytes(ctx.records,args.kind)
    except ImportError as error:
        raise ValueError(f"缺少 {args.kind.upper()} 生成依赖 {error.name or ''}，请运行 Check-Environment.cmd 检查项目环境") from error
    except (ValueError,TypeError,KeyError,RuntimeError) as error:
        raise ValueError(f"{args.kind.upper()} 报告序列化失败：{type(error).__name__}") from error
    ctx.stop()
    try:
        checked = verification.office_payload(content,args.kind,ctx.records)
    except Conflict as error:
        raise ValueError(f"报告重开验证 · {error}") from error
    try:
        for row in ctx.records:
            if "knowledge_revision" in row:
                ctx.knowledge_check(row["knowledge_revision"])
        return publish_report(ctx,args.target,content,checked)
    except OSError as error:
        raise ValueError(f"报告写入 · {type(error).__name__}：请检查目标目录权限和可用空间") from error


def publish_report(ctx,target_name,content,checked):
    digest = sha256(content).hexdigest()
    target = ctx.workspace.destination(target_name)
    seq = ctx.store.intent(ctx.task,"create",None,target_name,digest)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent,prefix="visionagent-",suffix=".tmp",delete=False) as file:
            temporary = file.name
            file.write(content)
        ctx.stop()
        os.rename(temporary,target)
        temporary = None
        if not target.is_file() or fingerprint(target,limit=ctx.workspace.limit)!=digest:
            raise ValueError("成果校验失败")
        ctx.store.change(seq,"applied")
        ctx.artifacts.append(target_name)
        return {"file":target_name} | checked
    except Exception:
        if temporary:
            ctx.store.change(seq,"abandoned")
        raise
    finally:
        if temporary:
            os.unlink(temporary)


def write_word(ctx,args):
    from docx import Document

    title,body = (documents.clean_xml_text(value).replace("\r\n","\n").replace("\r","\n")
                  for value in (args.title,args.body))
    document = Document()
    expected = []
    if title:
        document.add_heading(title,0)
        expected.append(title)
    if body:
        for line in body.split("\n"):
            document.add_paragraph(line)
            expected.append(line)
    stream = BytesIO()
    document.save(stream)
    content = stream.getvalue()
    if [p.text for p in Document(BytesIO(content)).paragraphs]!=expected:
        raise Conflict("Word 文档的标题或正文与已批准的内容不符")
    return publish_report(ctx,args.target,content,{"kind":"Word","verified":True})


def desktop_apps(ctx,_):
    from .desktop import visible_apps

    names = visible_apps(ctx.stop)
    return {"applications":names,"summary":("\n".join("- "+name for name in names) if names else
            "当前桌面没有可列出的应用窗口。"),"verified":True}


def fill(ctx,args):
    values = documents.form_values(ctx.workspace.checked(args.name,args.version),args.row)
    ctx.workspace.checked(args.name,args.version)
    return ctx.desktop.fill(values,args.layout,stop=ctx.stop)


def describe_images(ctx,entries):
    from .model import ModelError

    items = []
    for entry in entries:
        ctx.stop()
        path = ctx.workspace.checked(entry.name,entry.version)
        image = load_image(path,(768,576) if len(entries)>1 else (1000,750))
        ctx.workspace.checked(entry.name,entry.version)
        items.append((entry.name,image))
    try:
        goal = ctx.goal
        if ctx.collect_image_report:
            goal = re.split(r"[，,。；;!]\s*(?:请\s*)?(?:帮我|给我|并|再)?\s*(?:生成|导出|制作|保存为)",goal,maxsplit=1)[0]
            goal = ("只观察图片并直接写出可见事实：主要对象、位置、清晰可辨的文字。"
                    "不推测看不清的内容。用中文回答，不超过 180 字。"
                    "具体关注点："+goal)
        summary,model,status = ctx.vision(items,goal)
        summary = documents.clean_xml_text(summary)[:6000].strip()
        if not summary:
            raise ModelError("视觉模型没有返回可写入报告的正文")
        if ctx.collect_image_report:
            names = [name for name,_ in items]
            ctx.records.append({"name":"、".join(names),"sources":names,"title":"图片分析",
                                "characters":len(summary),"summary":summary,
                                "status":"视觉模型："+model+"。分析结果请结合原图复核。",
                                "coverage":{"processed":len(names)},"notes":[]})
        return {"summary":summary,"source":"视觉模型 · "+model,"status":status,"verified":False,"vision_outcome":"understood",
                "images":[name for name,_ in items]}
    except ModelError as error:
        lines = []
        for name,image in items:
            ctx.stop()
            try:
                words = " / ".join(row["name"] for row in ctx.recognize(image))[:1000]
            except (ValueError,RuntimeError) as failure:
                raise ModelError(str(error)+"。本地 OCR 也无法完成："+str(failure)[:72]) from None
            if words:
                lines.append(name+"："+words)
        if not lines:
            raise error
        return {"summary":"\n".join(lines),"source":"RapidOCR / PP-OCRv4","verified":False,"vision_outcome":"ocr_only",
                "status":str(error)+"。仅展示实际提取到的文字（"+str(len(lines))+"/"+str(len(items))+" 张）",
                "images":[name for name,_ in items]}


def describe_image(ctx,args):
    return describe_images(ctx,[args])


def observe_window(ctx,args):
    from .desktop import ocr
    with ctx.desktop.lock:
        if ctx.desktop.layout()!=args.layout:
            raise Denied("窗口授权或界面已变化，请重新选择窗口")
        image,state = ctx.desktop.capture()
        try:
            elements = ctx.desktop.elements()
        except (OSError,RuntimeError):
            elements = []
    ctx.stop()
    words = [entry["name"] for entry in (ctx.recognize or ocr)(image)][:30]
    if ctx.policy:
        ctx.policy.guard(Origin.OCR," ".join(words),ref=ctx.task)
    notice = ""
    if ctx.window_vision and (not words or any(x in ctx.goal for x in ("分析界面","理解界面","理解布局"))):
        from .model import ModelError
        try:
            summary = ctx.window_vision(image,ctx.goal)
            if ctx.policy:
                ctx.policy.guard(Origin.IMAGE,summary,ref=ctx.task)
            return {"title":state["title"],"elements":len(elements),"source":"本地视觉模型与 UI Automation",
                    "summary":summary[:1600],"verified":False}
        except ModelError as exc:
            notice = "视觉模型未完成："+str(exc)[:160]+"，已改用本机控件或文字识别。"
    if not words and not elements:
        raise ValueError(notice+"未找到可核对的界面元素")
    return {"title":state["title"],"elements":len(elements),"source":"UI Automation 与 OCR" if ctx.ocr_available else "UI Automation",
            "summary":notice+(" / ".join(words)[:1600] or "已读取授权窗口结构"),"verified":bool(words or elements)}


def operate_window(ctx,args):
    with ctx.desktop.lock:
        if ctx.desktop.layout()!=args.layout:
            raise Denied("窗口授权或布局变化，请重新生成预览")
        ctx.stop()
        return ctx.desktop.command(args.action) | {"verified":True}


def sourced(ctx,record,title):
    summary = record["summary"].strip()
    if not summary:
        raise ValueError("未获得可交付的内容")
    notes = [c["name"]+" "+c["location"] for c in record.get("citations",[])]
    if notes:
        summary += "\n\n"+"\n".join(f"[{i}] {s}" for i,s in enumerate(notes,1))
    row = {"name":title,"title":title,"summary":summary,"status":record["status"],
           "characters":len(summary),"coverage":{"processed":1},"notes":[]}
    if "citations" in record:
        if not notes:
            raise ValueError("知识库未找到可用来源，请补充资料或换一个检索词")
        row["knowledge_revision"] = record["retrieval"]["revision"]
        ctx.knowledge_check(row["knowledge_revision"])
    ctx.records.append(row)
    return record


TOOLS = {tool.name:tool for tool in [
    Tool("search_knowledge","检索本地知识库并引用原始资料","read",Lookup,
         lambda c,a:sourced(c,c.knowledge(a.query,a.k),"知识库检索")),
    Tool("call_mcp","调用当前批准的 MCP 工具","external",Connector,
         lambda c,a:sourced(c,c.connector(c,a),a.label)),
    Tool("list_files","读取工作区文件名、大小与扩展名","read",Empty,inventory),
    Tool("find_duplicates","按 SHA-256 比对重复文件","read",Empty,duplicates),
    Tool("read_document","读取文档并提取摘要","read",Source,extract),
    Tool("move_file","按预览移动或重命名文件","write",Transfer,lambda c,a:transfer(c,a,"move")),
    Tool("copy_file","按预览复制文件","write",Transfer,lambda c,a:transfer(c,a,"copy")),
    Tool("write_word","创建 Word 文档并复核正文","write",WordDraft,write_word),
    Tool("list_desktop_apps","仅列出当前账户可见桌面应用名称","desktop_read",Empty,desktop_apps),
    Tool("export_report","生成并复核 Word、Excel 或 PowerPoint 报告","write",Export,export),
    Tool("describe_image","调用视觉模型理解本地图片","read",Source,describe_image),
    Tool("describe_images","联合理解多张本地图片","read",ImageBatch,lambda c,a:describe_images(c,a.images)),
    Tool("observe_window","观察授权窗口及 OCR 证据","read",Layout,observe_window),
    Tool("control_window","操作授权测试窗体的菜单或滚动说明区","desktop",WindowCommand,operate_window),
    Tool("fill_form","填写授权测试表单并回读","desktop",FormInput,fill),
]}


def validate_arguments(tool,args):
    try:
        return tool.arguments.model_validate(args)
    except ValidationError as error:
        issues = "；".join(".".join(map(str,item["loc"]))+"（"+item["type"]+"）"
                         for item in error.errors(include_input=False,include_url=False)[:5])
        raise ValueError(f"{tool.name} 参数无效：{issues}。请更正输入或重新生成计划。") from None


def step(name,args,label,dependency=None):
    checked = validate_arguments(TOOLS[name],args)
    return {"tool":name,"args":checked.model_dump(),"label":label,"after":dependency,"state":"pending","ms":None}



def undo(ctx):
    changes = [r for r in ctx.store.changes(ctx.task) if r["state"] in {"applied","pending"}]
    restored = 0
    # Preflight detects independent user edits before applying any reversal.
    for record in changes:
        new = ctx.workspace.at(record["new"])
        if record["state"]=="pending" and not new.exists():
            ctx.store.change(record["seq"],"abandoned")
            continue
        if record["state"]=="pending" and record["op"]!="move":
            raise Conflict("上次写入未确认，需先检查文件")
        ctx.workspace.checked(record["new"],record["digest"])
        if record["op"]=="move" and ctx.workspace.at(record["old"]).exists():
            raise Conflict("原位置已有文件，撤销需要先处理冲突")
    for record in changes:
        new = ctx.workspace.at(record["new"])
        if not new.exists():
            continue
        if record["op"]=="move":
            ctx.workspace.move(record["new"],record["old"],record["digest"])
        else:
            ctx.workspace.checked(record["new"],record["digest"]).unlink()
        ctx.store.change(record["seq"],"undone")
        restored += 1
    return restored
