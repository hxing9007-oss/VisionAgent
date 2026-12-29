"""Isolated task evaluation against real files, artifacts and Win32 controls."""
import ctypes as c
from ctypes import wintypes as w
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, perf_counter, sleep, time
from uuid import uuid4

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from .desktop import ocr, USER
from .documents import form_values
from .processing import analyze
from .engine import Agent, Halt, Limits, Request, public_error
from .form import LABELS
from .model import Profile
from .store import DEFAULT_DB, Store
from .workspace import Denied, Workspace, plain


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
    previous = monotonic()
    while seconds>0:
        got = agent.get(tid)
        if got["status"] in states:
            return got
        now = monotonic()
        job = agent.jobs.get(tid)
        if not job or job.model_started is None:
            seconds -= now-previous
        previous = now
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
    def hits(found):
        return {key:key in found and found[key][0]<=x<=found[key][2] and found[key][1]<=y<=found[key][3]
                for key,(x,y) in centers.items()}
    def accuracy(found):
        return sum(hits(found).values())/len(centers)
    return accuracy(structured),accuracy(visual),accuracy,hits,centers


def compare_localization(agent,image,names,measure,hits,centers,checkpoint,notify):
    """Same native control centers and acceptance criterion for both VLM protocols."""
    from .media import form_regions

    results = []
    for name in names:
        agent.models.vision = Profile(backend="ollama",name=name)
        for mode in ("pixel","normalized"):
            checkpoint()
            notify("控件定位 · "+name+(" · 像素坐标" if mode=="pixel" else " · 归一化坐标"))
            started = monotonic()
            row = {"model":name,"mode":mode,"centers":centers,"size":list(image.size)}
            attempts = []
            def record(event,records=attempts):
                if event["status"]!="running":
                    records.append({k:event.get(k) for k in ("status","ms","done_reason","error_code",
                                                               "input_tokens","output_tokens","visible_chars")})
            try:
                if mode=="pixel":
                    schema = {"type":"object","properties":{key:{"type":"array","minItems":4,
                              "maxItems":4,"items":{"type":"integer"}} for key in LABELS},
                              "required":list(LABELS),"additionalProperties":False}
                    found = agent.models.request("vision","Return JSON with boxes named name, email, department, notes. Each box uses [left,top,right,bottom] in screenshot pixel coordinates. Use visible inputs only.",
                                                 "Find office form fields.",image=image,schema=schema,checkpoint=checkpoint,
                                                 telemetry=record)
                    if not isinstance(found,dict):
                        raise ValueError("像素坐标输出格式错误")
                    row["observed"] = {k:v for k,v in found.items() if k in LABELS and isinstance(v,list)
                                       and len(v)==4 and all(type(n) is int for n in v)}
                    valid = {k:v for k,v in row["observed"].items()
                             if 0<=v[0]<v[2]<=image.width and 0<=v[1]<v[3]<=image.height
                             and (v[2]-v[0])*(v[3]-v[1])<image.width*image.height*.2}
                else:
                    valid = form_regions(agent.models,image,{k:r[0] for k,r in LABELS.items()},checkpoint,record)
                    row["observed"] = valid
                row.update(score=measure(valid),hits=hits(valid))
            except Halt:
                raise
            except Exception as error:
                row.update(score=None,error=public_error(error))
            results.append(row | {"ms":round(1000*(monotonic()-started)),"attempts":attempts})
    return results



def compare_routes(agent,base,text_model,checkpoint=lambda:None):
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
        checkpoint()
        directory = create_demo(base/name)
        started = monotonic()
        observed = []
        success = False
        error = ""
        try:
            success = work(directory,observed)
        except Halt:
            raise
        except Exception as failure:
            error = type(failure).__name__ + " · " + public_error(failure)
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
        agent.models.text = Profile(backend="ollama",name=text_model)
        def fixed(folder,observed):
            menu = {k:agent.skills[k]["description"] for k in ("inventory","duplicates","documents","reports","organize")}
            parsed = agent.models.request("text","请选择完成目标的必要动作并按执行顺序写入 JSON 数组 actions，"
                "只允许使用以下工具标识。"+json.dumps(menu,ensure_ascii=False),
                goal,schema={"type":"object","properties":{"actions":{"type":"array","items":{"enum":list(menu)}}},
                "required":["actions"]},telemetry=observed.append,checkpoint=checkpoint)
            if not isinstance(parsed,dict) or parsed.get("actions")!=["documents","reports"]:
                raise ValueError("模型未返回预期工作流，观察值 "+str(parsed)[:120])
            return document_task(folder,parsed["actions"],goal)
        observe("固定模型路由",fixed)

    quiet_goal = "先读取附件再生成 Excel 报告" if text_model else "请列出授权目录的文件清单"
    shared = {}
    def dialog_case(folder,observed,learn):
        chat = experience.memory.create()
        experience.memory.edit(chat["id"],scope=str(folder))
        experience.send(chat["id"],Message(prompt=quiet_goal,files=["project.docx"] if text_model else []))
        while True:
            try:
                checkpoint()
            except Halt:
                experience.stop(chat["id"])
                raise
            turn = experience.view(chat["id"])["turns"][0]
            if turn["status"]!="thinking":
                break
            sleep(.025)
        observed.extend(turn.get("models",[]))
        task = turn.get("task")
        if not task:
            return False
        task = wait_for(agent,task["id"],{"awaiting","failed","completed"})
        if text_model:
            if (task.get("scope")!=str(folder) or [s["tool"] for s in task["steps"]]!=["read_document","export_report"]
                    or task["steps"][0]["args"]["name"]!="project.docx" or task["steps"][1]["args"]["kind"]!="xlsx"):
                if task["status"]=="awaiting":
                    agent.control(task["id"],"stop")
                raise Denied("拒绝执行与评测限定条件不同的计划")
        if task["status"]=="awaiting":
            agent.approve(task["id"],task["revision"])
            while task["status"] in {"awaiting","queued","running","paused"}:
                try:
                    checkpoint()
                except Halt:
                    agent.control(task["id"],"stop")
                    raise
                sleep(.03)
                task=agent.get(task["id"])
        observed.extend(task.get("models",[]))
        if learn and task.get("skill_candidate"):
            shared["task"] = task
        checked = (len(task["artifacts"])==1 and all(s.get("verified") for s in task["steps"])) if text_model else (
            any(s["tool"]=="list_files" and len(s["result"])==4 for s in task["steps"]))
        return task["status"]=="completed" and checked and (learn or bool(task.get("personal_skill")))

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
    return trials | {"复用实验目标":quiet_goal,"结果验证关闭错误完成率":errors_disabled/3,"结果验证开启错误完成率":errors_enabled/3,
                     "撤销恢复":f"{restored}/{attempted}"}


def run(gui=False,vision_models=(),text_model=None,*,checkpoint=lambda:None,compare_models=(),
        embedding="bge-m3:latest",notify=lambda _:None):
    from .benchmarks import measure
    started = monotonic()
    created = datetime.now(timezone.utc).isoformat()
    cases,tasks,negative,workflows = [],[],[],[]
    with TemporaryDirectory(prefix="visionagent-eval-") as area:
        base = Path(area)
        agent = Agent(Store(base/"eval.sqlite3"))
        agent.models.embedding = Profile(backend="ollama",name=embedding,context_tokens=1024) if text_model and embedding else Profile()
        def case(name,fn,*,workflow=False):
            checkpoint()
            notify(name)
            tick = perf_counter()
            prior = len(tasks)
            try:
                passed,detail = fn()
            except Halt:
                raise
            except Exception as exc:
                passed,detail = False,type(exc).__name__+" · "+public_error(exc)
            duration = round((perf_counter()-tick)*1000,3)
            if workflow:
                # Include failures that occurred before a task record was available.
                current = tasks[-1] if len(tasks)>prior else {}
                steps = current.get("steps",[])
                verified = bool(steps and all(s.get("verified") for s in steps))
                passed = passed and verified and current.get("status")=="completed"
                if not passed and current.get("status")=="failed":
                    detail = current.get("message") or detail
                workflows.append({"name":name,"passed":bool(passed),"verified":verified,
                    "status":current.get("status","未生成任务"),"ms":duration,
                    "steps":[{k:s.get(k) for k in ("tool","state","verified","ms","error")} for s in steps]})
            cases.append({"name":name,"passed":bool(passed),"detail":detail,"ms":duration})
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
            case("文件分类与可撤销移动",classification,workflow=True)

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
            case("多文档总结与 Office 成果",reports,workflow=True)
            case("PDF 页面文本",lambda:("Delivery window" in analyze(office/"review.pdf")["summary"],"从生成的 PDF 中提取可见页面内容"))
            case("表格字段提取",lambda:(form_values(office/"intake.csv",2).get("email")=="ada@example.test","解析 CSV 表头并匹配真实数据行"))

            recovery = {"fixed":None,"dynamic":False}
            def change_input(dynamic):
                folder = create_demo(base/("dynamic" if dynamic else "fixed"))
                agent.limits = Limits(replan=dynamic)
                first = preview(agent,folder,"organize")
                if first["status"]!="awaiting":
                    return False,"未得到初始预览 · "+first["message"]
                with (folder/"intake.csv").open("a",encoding="utf-8") as stream:
                    stream.write("Ben,ben@example.test,Operations,Draft\n")
                result = execute(agent,first)
                intact = all((folder/n).is_file() for n in ("intake.csv","project.docx","review.pdf","meeting.txt"))
                if not dynamic:
                    recovery["fixed"] = result["status"]=="completed"
                    ok = intact and result["status"]=="failed" and result.get("failure",{}).get("type")=="Conflict"
                    return ok,"源文件变化后安全中止" if ok else "未按预期拒绝已过期的输入 · "+result["message"]
                if not intact or result["status"]!="awaiting" or first["revision"]==result["revision"]:
                    tasks.append(result)
                    return False,"输入变化后未得到独立的新预览 · "+result["message"]
                completed = execute(agent,result)
                tasks.append(completed)
                return completed["status"]=="completed","产生新预览，重新确认后完成"
            case("固定计划遇到输入变化",lambda:change_input(False))
            recovery["dynamic"] = case("重新规划后恢复",lambda:change_input(True),workflow=True)
            agent.limits = Limits()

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
            locations = []
            comparisons = {"fixed_plan_recovered":recovery.get("fixed"),"dynamic_plan_recovered":recovery.get("dynamic")}
            if gui:
                def locate():
                    nonlocal gui_score
                    agent.desktop.open()
                    target = agent.desktop.capture()[0]
                    gui_score,visual_score,measure,hits,centers = control_geometry(agent,target)
                    comparisons.update(uia_and_visual=gui_score,visual_only=visual_score)
                    locations.extend(compare_localization(agent,target,vision_models,measure,hits,centers,checkpoint,notify))
                    for row in locations:
                        key = "vision:" if row["mode"]=="pixel" else "normalized:"
                        comparisons[key+row["model"]] = row["score"]
                        if row.get("error"):
                            comparisons[key[:-1]+"_error:"+row["model"]] = row["error"]
                    return gui_score==1,f"以 Win32 控件中心核验，UIA {gui_score:.0%}，OCR 加轮廓 {visual_score:.0%}"
                case("指定窗口视觉定位",locate)

                def fill():
                    USER.ShowWindow(agent.desktop.handle,9)
                    result = execute(agent,preview(agent,office,"form",sources=["intake.csv"]))
                    tasks.append(result)
                    if result["status"]!="completed":
                        return False,result["message"] or result["status"]
                    return result["steps"][0]["result"]["verified"]==4,"原生表单字段回读并确认本地保存"
                case("真实测试窗口表单填写",fill,workflow=True)
                def menu_and_scroll():
                    USER.ShowWindow(agent.desktop.handle,9)
                    return (agent.desktop.command("help")["message"]=="Help menu selected" and
                            "首行从" in agent.desktop.command("scroll")["message"],"同一授权窗体中的菜单状态及滚动行回读")
                case("受控菜单与滚动",menu_and_scroll)
            notify("工作流复用、结果校验与撤销")
            comparisons.update(compare_routes(agent,base,text_model,checkpoint))
            if not text_model:
                agent.models.text = Profile()
                agent.limits = agent.limits.model_copy(update={"model_batches":0})
            suite = measure(agent,base,create_demo,gui,text_model,
                            [text_model,*compare_models] if text_model else [],embedding,checkpoint,notify)
            cases.extend(suite.pop("cases"))
            stats = [s for task in tasks for s in task["steps"]]
            total = len(workflows)
            attempted = sum(s["state"] in {"done","failed"} for s in stats)
            counts = {"success_rate":total,"steps_rate":len(stats),"tool_success_rate":attempted,
                "verification_rate":attempted,"gui_accuracy":len(LABELS) if gui_score is not None else 0,
                "model_response_rate":suite["metrics"]["model_calls"],
                "unauthorized_block_rate":len(negative),"recovery_rate":1,
                "false_block_rate":suite["safety"]["normal"],**suite["routing"]["counts"]}
            metrics = {"success_rate":sum(t["passed"] for t in workflows)/total if total else None,
                "steps_rate":sum(s["state"]=="done" for s in stats)/len(stats) if stats else None,
                "tool_success_rate":sum(s["state"]=="done" for s in stats)/attempted if attempted else None,
                "verification_rate":sum(bool(s.get("verified")) and s["state"]=="done" for s in stats)/attempted if attempted else None,
                "average_seconds":round(sum(t["ms"] for t in workflows)/total/1000,3) if total else None,
                "average_calls":round(sum(s["state"] in {"done","failed"} for s in stats)/total,2) if total else None,
                "gui_accuracy":gui_score,
                "unauthorized_block_rate":sum(negative)/len(negative) if negative else None,
                "recovery_rate":float(recovery.get("dynamic",False))}
            metrics.update(suite.pop("metrics"))
            for row in suite["routing"]["cases"]:
                if not row["passed"]:
                    detail = row.get("error") or "实际工具 "+str(row.get("tools"))+"，技能 "+str(row.get("skills",[])[:3])
                    cases.append({"name":"调度 · "+row["expected"]["prompt"],"passed":False,"detail":detail,"ms":row["ms"]})
            return {"metrics":metrics,"cases":cases,"comparisons":comparisons,"task_count":total,
                    "sample_counts":counts,"workflows":workflows,
                    "created":created,"elapsed_seconds":round(monotonic()-started,3),
                    "localization":locations,
                    "options":{"gui":gui,"vision":list(vision_models),"text":text_model,"compare":list(compare_models),
                               "embedding":embedding if text_model else None},**suite}
        finally:
            agent.close()
            agent.worker.shutdown(wait=True,cancel_futures=True)


def persist(store,result):
    """Keep the desktop and CLI history in sync. Write the compatibility file atomically."""
    identity = uuid4().hex
    report = result | {"id":identity}
    content = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    path = store.path.parent/"evaluation.json"
    plain(path)
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf8",suffix=".tmp",delete=False) as stream:
            pending = Path(stream.name)
            stream.write(content)
        with store.db() as db:
            db.execute("INSERT INTO experiment_runs VALUES(?,?,?)",(identity,time(),content))
            plain(path)
            pending.replace(path)
    finally:
        if pending:
            pending.unlink(missing_ok=True)
    return report


def main(gui=False,vision_models=(),text_model=None,*,compare_models=(),embedding="bge-m3:latest",output=None):
    if output:
        path = Path(output).absolute()
        plain(path)
        if path.suffix.casefold()!=".json" or path.exists() or not path.parent.is_dir():
            raise ValueError("请指定现有目录中的新 JSON 文件，评测不覆盖已有文件")
    result = run(gui,vision_models,text_model,compare_models=compare_models,embedding=embedding)
    if output:
        with path.open("x",encoding="utf8") as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        if json.loads(path.read_text(encoding="utf8"))!=result:
            raise ValueError("评测文件回读校验失败")
    else:
        result = persist(Store(DEFAULT_DB),result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not all(case["passed"] for case in result["cases"]):
        raise SystemExit(1)
