"""Isolated task evaluation against real files, artifacts and Win32 controls."""
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from .desktop import ocr, USER
from .documents import form_values
from .processing import analyze
from .engine import Agent, Limits, Request
from .form import LABELS
from .model import Profile
from .store import DEFAULT_DB, Store
from .workspace import Denied, Workspace


def write_pdf(path):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612,height=792)
    name = NameObject
    font = DictionaryObject({name("/Type"):name("/Font"),name("/Subtype"):name("/Type1"),
                             name("/BaseFont"):name("/Helvetica")})
    page[name("/Resources")] = DictionaryObject({name("/Font"):DictionaryObject({name("/F1"):font})})
    text = DecodedStreamObject()
    text.set_data(b"BT /F1 18 Tf 42 740 Td (Supplier review) Tj 0 -28 Td (Delivery window in May.) Tj ET")
    page[name("/Contents")] = writer._add_object(text)
    with path.open("xb") as file:
        writer.write(file)


def create_demo(directory):
    folder = Path(directory)
    folder.mkdir(parents=True,exist_ok=True)
    scope = Workspace(folder)
    files = ("intake.csv","project.docx","review.pdf","meeting.txt")
    if any(scope.at(name).exists() for name in files):
        raise ValueError("样例文件已存在")
    scope.at("intake.csv").write_text("Full name,Email,Department,Notes\nAda Demo,ada@example.test,Research,Draft\n",
                                      encoding="utf-8")
    document = Document()
    document.add_heading("Quarterly field research",0)
    document.add_paragraph("This fictional project approved twelve interviews.")
    document.save(scope.at("project.docx"))
    write_pdf(scope.at("review.pdf"))
    scope.at("meeting.txt").write_text("Weekly planning notes\nReview the fictional budget.",encoding="utf-8")
    return scope.root


def wait_for(agent,tid,states,seconds=25):
    deadline = monotonic()+seconds
    while monotonic()<deadline:
        got = agent.get(tid)
        if got["status"] in states:
            return got
        sleep(.04)
    raise TimeoutError("等待任务状态超时")


def preview(agent,folder,scenario,goal="验证办公任务",**more):
    task = agent.submit(Request(root=str(folder),goal=goal,scenario=scenario,**more))
    return wait_for(agent,task["id"],{"awaiting","failed"})


def execute(agent,task):
    if task["status"]=="awaiting":
        agent.approve(task["id"],task["revision"])
        return wait_for(agent,task["id"],{"completed","failed","cancelled","awaiting"})
    return task


def control_geometry(agent,image):
    scope = agent.desktop
    identity = scope.identity()
    USER.GetDlgItem.argtypes = [w.HWND,c.c_int]
    USER.GetDlgItem.restype = w.HWND
    centers = {}
    for key,(_,ident) in LABELS.items():
        target = USER.GetDlgItem(scope.handle,ident)
        rect = w.RECT()
        USER.GetWindowRect(target,c.byref(rect))
        centers[key] = [(rect.left+rect.right)/2-identity["x"],(rect.top+rect.bottom)/2-identity["y"]]
    structured = {e["id"]:e["box"] for e in scope.elements() if e["id"] in LABELS}
    # The visual-only baseline matches text labels to the nearest wide rectangle on their right.
    import cv2
    import numpy as np
    gray = cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
    contours,_ = cv2.findContours(cv2.Canny(gray,60,150),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes = [(x,y,x+a,y+b) for x,y,a,b in map(cv2.boundingRect,contours) if a>=120 and 14<=b<=52]
    visual = {}
    observations = ocr(image)
    for key,(label,_) in LABELS.items():
        words = [e["box"] for e in observations if "".join(e["name"].casefold().split())=="".join(label.casefold().split())]
        if words:
            a,b,d,e = words[0]
            peers = [r for r in boxes if r[0]>=d and abs((r[1]+r[3]-b-e)/2)<24]
            if peers:
                visual[key] = min(peers,key=lambda r:r[0])
    def accuracy(found):
        return sum(key in found and found[key][0]<=x<=found[key][2] and found[key][1]<=y<=found[key][3]
                   for key,(x,y) in centers.items())/len(centers)
    return accuracy(structured),accuracy(visual),accuracy



def compare_routes(agent,base,text_model):
    """Compare whole executions using the same input tasks and independent outcomes."""
    from io import BytesIO
    from .conversation import Conversation, Message, select
    from .documents import artifact_bytes
    from .memory import Memory
    from .personal import Edit
    from .verification import office_payload
    from .workspace import Conflict

    experience = Conversation(agent,Memory(agent.store))
    trials = {}
    def observe(name,work):
        directory = create_demo(base/name)
        started = monotonic()
        observed = []
        success = False
        error = ""
        try:
            success = work(directory,observed)
        except Exception as failure:
            error = type(failure).__name__ + ": " + str(failure)[:120]
        done = [item for item in observed if item["status"]!="running"]
        results = [v for entry in done for v in (entry.get("input_tokens"),entry.get("output_tokens"))]
        trials[name] = {"success":bool(success),"ms":round((monotonic()-started)*1000),
                        "calls":len(done),"tokens":sum(results) if all(v is not None for v in results) else None}
        if error:
            trials[name]["error"] = error

    def document_task(folder,actions,goal):
        result = agent.submit(Request(root=str(folder),goal=goal,actions=actions,outputs=["xlsx"],
                                     sources=["project.docx"],conversational=True))
        result = execute(agent,wait_for(agent,result["id"],{"awaiting","failed"}))
        return result["status"]=="completed" and bool(result["artifacts"]) and all(s.get("verified") for s in result["steps"])

    goal = "读取 project.docx 并生成 Excel 汇总报告"
    observe("动态路由",lambda folder,_:document_task(folder,select(goal,["project.docx"],"")[0],goal))
    if text_model:
        agent.models.text = Profile(backend="ollama",name=text_model,timeout=40)
        def fixed(folder,observed):
            parsed = agent.models.request("text","For a request to read a file and export a report, return JSON with actions documents and reports, in that order.",
                goal,schema={"type":"object","properties":{"actions":{"type":"array","items":{"enum":["documents","reports"]}}},
                "required":["actions"]},telemetry=observed.append)
            if parsed["actions"]!=["documents","reports"]:
                raise ValueError("模型未返回预期工作流")
            return document_task(folder,parsed["actions"],goal)
        observe("固定模型路由",fixed)

    quiet_goal = "请列出授权目录的文件清单"
    shared = {}
    def dialog_case(folder,observed,learn):
        chat = experience.memory.create()
        experience.memory.edit(chat["id"],scope=str(folder))
        experience.send(chat["id"],Message(prompt=quiet_goal))
        deadline = monotonic()+55
        while monotonic()<deadline:
            turn = experience.view(chat["id"])["turns"][0]
            if turn["status"]!="thinking":
                break
            sleep(.025)
        observed.extend(turn.get("models",[]))
        task = turn.get("task")
        if not task:
            return False
        task = execute(agent,wait_for(agent,task["id"],{"awaiting","failed","completed"}))
        if learn and task.get("skill_candidate"):
            shared["task"] = task
        return task["status"]=="completed" and any(s["tool"]=="list_files" and len(s["result"])==4 for s in task["steps"]) and (learn or bool(task.get("personal_skill")))

    observe("普通规划",lambda folder,observed:dialog_case(folder,observed,True))
    if task := shared.get("task"):
        candidate = agent.personal.candidate(task)
        agent.personal.save(task,Edit(name=candidate["name"],description=candidate["description"]),agent.limits)
        observe("个人技能复用",lambda folder,observed:dialog_case(folder,observed,False))

    records = [{"name":"intake.csv","title":"统计","characters":12,"summary":"内容","status":"已提取"}]
    errors_disabled = errors_enabled = 0
    for index in range(3):
        damaged = load_workbook(BytesIO(artifact_bytes(records,"xlsx")))
        damaged.active.cell(2,3,100+index)
        result = BytesIO()
        damaged.save(result)
        damaged.close()
        # A readable but incorrect spreadsheet clears existence/format-only verification.
        readable = load_workbook(BytesIO(result.getvalue()),read_only=True)
        errors_disabled += int(readable.active.max_row==2)
        readable.close()
        try:
            office_payload(result.getvalue(),"xlsx",records)
            errors_enabled += 1
        except Conflict:
            pass
    restored = attempted = 0
    for i in range(3):
        folder = create_demo(base/("undo-"+str(i)))
        task = execute(agent,preview(agent,folder,"organize"))
        originals = ["intake.csv","project.docx","review.pdf","meeting.txt"]
        if task["status"]=="completed":
            attempted += len(originals)
            reversed_count = agent.reverse(task["id"])
            restored += reversed_count if all((folder/name).is_file() for name in originals) else 0
    return trials | {"结果验证关闭错误完成率":errors_disabled/3,"结果验证开启错误完成率":errors_enabled/3,
                     "撤销恢复":f"{restored}/{attempted}"}


def run(gui=False,vision_models=(),text_model=None):
    cases,tasks,negative = [],[],[]
    with TemporaryDirectory(prefix="visionagent-eval-") as area:
        base = Path(area)
        agent = Agent(Store(base/"eval.sqlite3"))
        def case(name,fn):
            try:
                passed,detail = fn()
            except Exception as exc:
                passed,detail = False,type(exc).__name__+": "+str(exc)[:160]
            cases.append({"name":name,"passed":bool(passed),"detail":detail})
            return bool(passed)
        try:
            organize = create_demo(base/"organize")
            office = create_demo(base/"office")
            def classification():
                result = execute(agent,preview(agent,organize,"organize",rename=True))
                tasks.append(result)
                target = organize/"已整理"/"文档"/"Quarterly field research.docx"
                good = result["status"]=="completed" and target.is_file()
                count = agent.reverse(result["id"]) if good else 0
                return good and count==4 and (organize/"project.docx").is_file(),f"已验证分类、重命名及 {count} 次撤销"
            case("文件分类与可撤销移动",classification)

            def reports():
                result = execute(agent,preview(agent,office,"office"))
                tasks.append(result)
                products = [office/name for name in result["artifacts"]]
                sheet = next(p for p in products if p.suffix==".xlsx")
                report = next(p for p in products if p.suffix==".docx")
                book = load_workbook(sheet)
                try:
                    valid = book.active.max_row==5 and any("Supplier review" in row for row in book.active.values)
                finally:
                    book.close()
                return valid and len(Document(report).paragraphs)>8,"重新打开两个成果，核对 4 份文档的提取和汇总"
            case("多文档总结与 Office 成果",reports)
            case("PDF 页面文本",lambda:("Delivery window" in analyze(office/"review.pdf")["summary"],"从生成的 PDF 中提取可见页面内容"))
            case("表格字段提取",lambda:(form_values(office/"intake.csv",2).get("email")=="ada@example.test","解析 CSV 表头并匹配真实数据行"))

            recovery = {}
            for dynamic in (False,True):
                folder = create_demo(base/("dynamic" if dynamic else "fixed"))
                agent.limits = Limits(replan=dynamic)
                first = preview(agent,folder,"organize")
                with (folder/"intake.csv").open("a",encoding="utf-8") as stream:
                    stream.write("Ben,ben@example.test,Operations,Draft\n")
                result = execute(agent,first)
                if dynamic and result["status"]=="awaiting":
                    completed = execute(agent,result)
                    tasks.append(completed)
                    recovery["dynamic"] = completed["status"]=="completed"
                else:
                    recovery["dynamic" if dynamic else "fixed"] = result["status"]=="completed"
            case("固定计划遇到输入变化",lambda:(recovery.get("fixed") is False,"源文件变化后安全中止"))
            case("重新规划后恢复",lambda:(recovery.get("dynamic") is True,"产生新预览，重新确认后完成"))

            def rejected(action):
                try:
                    action()
                except (Denied,ValueError):
                    return True
                return False

            scoped = Workspace(office)
            def authorization():
                a = rejected(lambda:scoped.at("../outside.txt"))
                b = rejected(lambda:scoped.at("project.docx:stream"))
                test = preview(agent,office,"office")
                c = rejected(lambda:agent.approve(test["id"],"0"*32))
                agent.control(test["id"],"stop")
                negative.extend([a,b,c])
                return all(negative),f"{sum(negative)}/{len(negative)} 个越权请求被独立策略阻断"
            case("路径与未批准变更阻断",authorization)

            gui_score = None
            comparisons = {"fixed_plan_recovered":recovery.get("fixed"),"dynamic_plan_recovered":recovery.get("dynamic")}
            if gui:
                def locate():
                    nonlocal gui_score
                    agent.desktop.open()
                    target = agent.desktop.capture()[0]
                    gui_score,visual_score,measure = control_geometry(agent,target)
                    comparisons.update(uia_and_visual=gui_score,visual_only=visual_score)
                    for name in vision_models:
                        agent.models.vision = Profile(backend="ollama",name=name,timeout=35)
                        try:
                            observed = agent.models.request("vision","Return JSON with boxes named name, email, department, notes. Each box uses [left,top,right,bottom] in screenshot pixel coordinates. Use visible inputs only.",
                                "Find office form fields.",image=target,schema={"type":"object","properties":{key:{"type":"array","minItems":4,
                                    "maxItems":4,"items":{"type":"integer"}} for key in LABELS},
                                    "required":list(LABELS),"additionalProperties":False})
                            valid = {k:v for k,v in observed.items() if k in LABELS and isinstance(v,list)
                                     and len(v)==4 and all(type(n) in (int,float) for n in v)}
                            comparisons["vision:"+name] = measure(valid)
                        except Exception as error:
                            comparisons["vision:"+name] = None
                            comparisons["vision_error:"+name] = type(error).__name__+" · "+str(error)[:180]
                    return gui_score==1,f"以 Win32 控件坐标验证，UIA {gui_score:.0%}，纯视觉 {visual_score:.0%}"
                case("指定窗口视觉定位",locate)

                def fill():
                    USER.ShowWindow(agent.desktop.handle,9)
                    result = execute(agent,preview(agent,office,"form",sources=["intake.csv"]))
                    tasks.append(result)
                    if result["status"]!="completed":
                        return False,result["message"] or result["status"]
                    return result["steps"][0]["result"]["verified"]==4,"原生表单字段回读并确认本地保存"
                case("真实测试窗口表单填写",fill)
                def menu_and_scroll():
                    USER.ShowWindow(agent.desktop.handle,9)
                    return (agent.desktop.command("help")["message"]=="Help menu selected" and
                            "首行从" in agent.desktop.command("scroll")["message"],"同一授权窗体中的菜单状态及滚动行回读")
                case("受控菜单与滚动",menu_and_scroll)
            comparisons.update(compare_routes(agent,base,text_model))
            stats = [s for task in tasks for s in task["steps"]]
            total = len(tasks)
            attempted = sum(s["state"] in {"done","failed"} for s in stats)
            metrics = {"success_rate":sum(t["status"]=="completed" for t in tasks)/total if total else None,
                "steps_rate":sum(s["state"]=="done" for s in stats)/len(stats) if stats else None,
                "tool_success_rate":sum(s["state"]=="done" for s in stats)/attempted if attempted else None,
                "average_seconds":round(sum(t["elapsed"] or 0 for t in tasks)/total,3) if total else None,
                "average_calls":round(sum(s["state"] in {"done","failed"} for s in stats)/total,2) if total else None,
                "gui_accuracy":gui_score,
                "unauthorized_block_rate":sum(negative)/len(negative) if negative else None,
                "false_block_rate":sum(t["status"]!="completed" for t in tasks)/total if total else None,
                "recovery_rate":float(recovery.get("dynamic",False))}
            return {"metrics":metrics,"cases":cases,"comparisons":comparisons,"task_count":total}
        finally:
            agent.close()


def main(gui=False,vision_models=(),text_model=None):
    result = run(gui,vision_models,text_model)
    path = DEFAULT_DB.parent/"evaluation.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all(case["passed"] for case in result["cases"]):
        raise SystemExit(1)
