"""Compose registered skill stages from authorized metadata."""
from . import documents, processing
from .media import IMAGE_SUFFIXES as IMAGES, MAX_IMAGES
from .policy import redact
from .tools import step
from .workspace import Denied, safe_stem, snapshot

TYPES = {".pdf":"文档",".docx":"文档",".doc":"文档",".txt":"文档",".md":"文档",".xlsx":"表格",
         ".xls":"表格",".csv":"表格",".png":"图片",".jpg":"图片",".jpeg":"图片",".webp":"图片",
         ".zip":"压缩包",".7z":"压缩包",".pptx":"演示文稿"}

LEGACY = {"organize":["organize"],"office":["documents","reports"],"table":["documents","reports"],
          "duplicates":["duplicates"],"form":["fill"]}


class Plan:
    def __init__(self,ctx,spec):
        self.ctx = ctx
        self.spec = spec
        self.steps = []
        uses_files = set(spec.get("actions") or LEGACY[spec["scenario"]]) & {"documents","organize","duplicates","images","inventory","fill"}
        self.files = (ctx.workspace.select(spec["sources"]) if spec["sources"] else ctx.workspace.list()) if ctx.workspace and uses_files else []
        self.used = set()

    def add(self,skill,name,args,label,*,depends=None):
        self.steps.append(step(name,args,label,depends) | {"skill":skill})

    def find(self,extensions=None):
        selected = self.files
        selected = [item for item in selected if extensions is None or item["extension"] in extensions]
        if not selected:
            if not self.files:
                raise ValueError("当前授权目录没有可用文件，请添加附件或重新选择目录")
            types = "、".join(sorted(extensions or ()))
            raise ValueError("所选文件与操作不匹配，请添加支持的文件："+types)
        return selected

    def source(self,item):
        path = self.ctx.workspace.at(item["name"])
        self.ctx.stop()
        return {"name":item["name"],"version":snapshot(path,self.ctx.workspace.limit)}


def inventory(plan):
    plan.add("inventory","list_files",{},"查看授权目录中的文件")


def duplicates(plan):
    plan.add("duplicates","find_duplicates",{},"比对文件内容")


def organize(plan):
    ctx,spec = plan.ctx,plan.spec
    operation = "copy_file" if spec["copy_files"] else "move_file"
    for item in plan.find():
        source = plan.source(item)
        path = ctx.workspace.at(item["name"])
        heading = ""
        if spec["rename"] and item["extension"] in documents.FORMATS:
            try:
                heading = processing.title_hint(path)
            except (ValueError,RuntimeError,OSError):
                pass
        basename = safe_stem(heading or path.stem,path.stem)
        folder = "已整理/"+TYPES.get(item["extension"],"其他")
        ordinal = 1
        while True:
            target = folder+"/"+basename+(f"-{ordinal}" if ordinal>1 else "")+path.suffix
            if target.casefold() not in plan.used and not ctx.workspace.at(target).exists():
                break
            ordinal += 1
        plan.used.add(target.casefold())
        plan.add("organize",operation,source | {"target":target},item["name"]+" → "+target)


def read(plan):
    allowed = {".csv",".xlsx"} if plan.spec["scenario"]=="table" else documents.FORMATS
    for item in plan.find(allowed):
        plan.add("documents","read_document",plan.source(item),
                 f"读取 {item['name']} · {item['bytes']/1048576:.2f} MiB")


def create_word(plan):
    target = "VisionAgent-results/"+plan.ctx.task+"/Word 文档.docx"
    args = {"target":target,"title":plan.spec.get("word_title",""),"body":plan.spec.get("word_body",""),
            "markdown":plan.spec.get("word_markdown",False)}
    label = "新建 Word 文档"
    if args["title"]:
        label += " · "+redact(args["title"])
    if args["body"]:
        label += f"（正文 {len(args['body'])} 字符）"
    plan.add("create_word","write_word",args,label)


def desktop_apps(plan):
    plan.add("desktop_apps","list_desktop_apps",{},"查看当前桌面上已打开的应用名称")


def knowledge(plan):
    plan.add("knowledge","search_knowledge",{"query":plan.spec.get("query") or plan.spec["goal"],
             "k":plan.spec.get("top_k",5)},"检索知识库并核对引用来源")


def mcp(plan):
    if not plan.spec.get("connector"):
        raise Denied("没有绑定已审核的 MCP 工具及参数")
    args = plan.spec["connector"]
    plan.add("mcp","call_mcp",args,"外部调用需确认 · "+args["label"],depends=len(plan.steps) or None)


def reports(plan):
    sources = []
    for row in plan.steps:
        if row["tool"] in {"read_document","describe_image"}:
            sources.append(row["args"]["name"])
        elif row["tool"]=="describe_images":
            sources.extend(item["name"] for item in row["args"]["images"])
        elif row["tool"]=="search_knowledge":
            sources.append("知识库检索")
        elif row["tool"]=="call_mcp":
            sources.append(row["args"]["label"])
    if not sources:
        raise ValueError("报告需要先读取文档或分析图片")
    directory = "VisionAgent-results/"+plan.ctx.task
    read_count = len(plan.steps)
    for kind in plan.spec["outputs"]:
        name = {"xlsx":"资料汇总.xlsx","docx":"文档报告.docx","pptx":"文档报告.pptx"}[kind]
        plan.add("reports","export_report",{"target":directory+"/"+name,"kind":kind,"sources":sources},
                 "生成 "+name,depends=read_count)


def images(plan):
    images = plan.find(IMAGES)
    if len(images)>MAX_IMAGES:
        raise ValueError(f"每次最多识别 {MAX_IMAGES} 张图片，请分批添加")
    selected = [plan.source(item) for item in images]
    if len(selected)==1:
        plan.add("images","describe_image",selected[0],"理解图片 "+selected[0]["name"])
    else:
        plan.add("images","describe_images",{"images":selected},f"联合理解 {len(selected)} 张图片")


def window_layout(plan):
    layout = plan.ctx.desktop.layout()
    grant = plan.spec.get("window_session")
    if (plan.spec.get("actions") or grant) and layout[-1][-1]!=grant:
        raise Denied("窗口授权已失效，请重新选择测试窗口")
    return layout


def observe(plan):
    plan.add("observe","observe_window",{"layout":window_layout(plan)},"识别已授权窗口")


def fill(plan):
    tables = plan.find({".csv",".xlsx"})
    if len(tables)!=1:
        raise ValueError("请明确选择一个用于录入的 CSV 或 XLSX 文件")
    source = plan.source(tables[0])
    layout = window_layout(plan)
    found = {row[0] for row in layout[:-1] if row[3]}
    if not {"name","email"}<=found:
        raise Denied("无法确认全部表单输入目标")
    row = plan.spec["row"]
    plan.add("fill","fill_form",source | {"row":row,"layout":layout},f"从 {source['name']} 第 {row} 行填写测试表单")


def control(plan):
    action = plan.spec.get("window_command")
    if action not in {"help","scroll"}:
        raise Denied("请明确请求帮助菜单或滚动说明区")
    label = "选择测试窗口帮助菜单" if action=="help" else "滚动测试窗口说明区"
    plan.add("control","control_window",{"layout":window_layout(plan),"action":action},label)


BUILDERS = {"create_word":create_word,"desktop_apps":desktop_apps,"inventory":inventory,"duplicates":duplicates,"documents":read,"images":images,
            "knowledge":knowledge,"mcp":mcp,"reports":reports,
            "observe":observe,"fill":fill,"control":control,"organize":organize}
ORDER = {name:index for index,name in enumerate(BUILDERS)}


def build(ctx,spec,maximum):
    actions = spec.get("actions") or LEGACY[spec["scenario"]]
    if "desktop_apps" in actions and set(actions)!={"desktop_apps"}:
        raise Denied("请单独确认读取桌面应用名称")
    if ctx.workspace is None and any(action not in {"observe","control","desktop_apps","knowledge","mcp"} for action in actions):
        raise Denied("请先选择授权文件夹")
    if "fill" in actions and "organize" in actions:
        raise Denied("请在独立任务中录入表格和整理源文件")
    result = Plan(ctx,spec)
    for action in sorted(dict.fromkeys(actions),key=ORDER.__getitem__):
        ctx.stop()
        BUILDERS[action](result)
        if len(result.steps)>maximum:
            raise ValueError("计划超过设置的最大步骤数，请缩小文件范围")
    return result.steps
