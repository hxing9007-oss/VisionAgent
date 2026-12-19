"""Protocol, permission, evidence, and event regressions. Live inference is in live_acceptance."""
from io import BytesIO
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
import httpx
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
import uvicorn

from src.vision.api import make_app
from src.vision.conversation import select
from src.vision.engine import Agent, Request
from src.vision.evaluation import execute, wait_for
from src.vision.memory import Memory
from src.vision.model import FunctionCall, InferenceError, ModelError, ModelHub, Profile
from src.vision.processing import analyze
from src.vision.retrieval import reciprocal_rank_fusion
from src.vision.store import Store
from src.vision.workspace import Denied


class ProtocolTests(unittest.TestCase):
    def test_document_media_and_content_requests_do_not_add_file_moves(self):
        for prompt,files,expected in (
            ("分析这份文档里的图片，给我生成一份Word报告",["计划.docx"],["documents","reports"]),
            ("提取 PDF 中图片的文字",["扫描.PDF"],["documents"]),
            ("阅读幻灯片的内嵌图片",["会议.pptx"],["documents"]),
            ("整理文件内容并生成 Word 报告",["报告.docx"],["documents","reports"]),
            ("整理这些文件并重命名",["报告.docx"],["organize"]),
            ("分析这张图片，给我生成一份 Word 报告",["图片.png"],["images","reports"]),
            ("分析图片并阅读文档，生成Word报告",["图.png","表.docx"],["images","documents","reports"]),
            ("分析这张图片并生成Word报告",["表.docx"],["images","documents","reports"]),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(select(prompt,files,"")[0],expected)

    def test_rrf_is_rank_based_and_tied_votes_are_equal(self):
        channels = {"keyword":{"a":10000,"b":1,"d":0},
                    "bm25":{"b":1.5,"a":.5,"c":.5},
                    "embedding":{"a":.3,"b":.61,"d":float("nan")}}
        fused = reciprocal_rank_fusion(channels)
        self.assertNotIn("d",fused)
        self.assertEqual(fused["c"]["ranks"]["bm25"],2)
        self.assertGreater(fused["b"]["rrf"],fused["a"]["rrf"])
        self.assertAlmostEqual(fused["b"]["rrf"],1/62+2/61)
        channels["keyword"]["a"] = 2
        self.assertEqual(reciprocal_rank_fusion(channels),fused)

    def test_sensitive_tokens_are_blocked_before_external_transmission(self):
        from src.vision.model_access import check_prompt
        for text in ("Bearer example-token","access_token = value",'{"password":"value"}',
                     '请分析 api_key:example',r"读取 C:\files\notes.txt","name@example.test"):
            for payload in (text,json.dumps({"request":text},ensure_ascii=False)):
                with self.subTest(text=text),self.assertRaises(Denied):
                    check_prompt(payload)
        check_prompt("如何统计 Token 消耗？")

    def test_call_shape_and_local_boundary(self):
        call = {"id":"call_42","function":{"name":"read_document","arguments":{"ref":"S1"}}}
        self.assertEqual(FunctionCall.parse([call]),FunctionCall("read_document",{"ref":"S1"},"call_42"))
        for invalid in (None,[],[call,call],[{}],[{"function":{"name":"unknown","arguments":"{}"}}]):
            with self.subTest(invalid=invalid),self.assertRaises(InferenceError):
                FunctionCall.parse(invalid)
        remote = Profile(backend="openai",name="remote",base="https://example.test/v1",key="test-only")
        with self.assertRaisesRegex(ModelError,"本机文本模型"):
            ModelHub().request("text","",profile_override=remote,functions=[{}],external=True)

    def test_incomplete_tool_response_is_never_accepted(self):
        hub = ModelHub()
        body = {"message":{"content":"","tool_calls":[{"function":{"name":"list_files","arguments":{}}}]},
                "done":True,"done_reason":"length"}
        response = httpx.Response(200,json=body)
        with patch.object(hub,"local_models",return_value={hub.text.name:"test"}), \
             patch.object(hub,"capabilities",return_value={"tools"}), \
             patch.object(httpx.Client,"stream") as stream:
            stream.return_value.__enter__.return_value = response
            with self.assertRaises(InferenceError) as error:
                hub.request("text","test",functions=[{"type":"function"}])
            self.assertEqual(error.exception.code,"length")


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="va-integration-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"工作区"
        self.root.mkdir()
        self.store = Store(Path(temp.name)/"records.sqlite")
        self.agent = Agent(self.store)
        self.addCleanup(self.agent.worker.shutdown,wait=True)
        self.addCleanup(self.agent.close)
        self.file = self.root/"保密文件.txt"
        self.file.write_text("仅在本地保留的报告内容",encoding="utf-8")

    def plan(self):
        request = Request(goal="阅读文档并检查重复文件，生成 Word 报告",root=str(self.root),
                          actions=["documents","duplicates","reports"],outputs=["docx"],
                          sources=[self.file.name],conversational=True)
        initial = self.agent.submit(request,model_loop=True)
        task = wait_for(self.agent,initial["id"],{"awaiting","failed"})
        self.assertEqual(task["status"],"awaiting",task["message"])
        self.assertFalse((self.root/"VisionAgent-results").exists())
        return task

    def test_ready_actions_can_change_order_and_results_are_bounded(self):
        replies = [FunctionCall("read_document",{"ref":"S2"},"a"),
                   FunctionCall("find_duplicates",{"ref":"S1"},"b"),
                   FunctionCall("export_report",{"kind":"docx"},"c")]
        with patch.object(self.agent.models,"request",side_effect=replies) as request:
            task = self.plan()
            request.assert_not_called()
            with self.assertRaises(Denied):
                self.agent.approve(task["id"],"earlier")
            task = execute(self.agent,task)
        self.assertEqual(task["status"],"completed",task["message"])
        self.assertEqual([s["sequence"] for s in task["steps"]],[2,1,3])
        self.assertEqual(request.call_count,3)
        initial,second,last = request.call_args_list
        self.assertEqual({f["function"]["name"] for f in initial.kwargs["functions"]},
                         {"find_duplicates","read_document"})
        self.assertNotIn("生成办公成果",str(initial.kwargs["functions"]))
        feedback = second.kwargs["history"][-1]
        self.assertEqual(feedback["role"],"tool")
        self.assertEqual(feedback["tool_call_id"],"a")
        self.assertEqual(json.loads(feedback["content"])["characters"],len(self.file.read_text(encoding="utf-8")))
        self.assertEqual(json.loads(last.kwargs["history"][-1]["content"])["items"],0)
        self.assertEqual(len(last.kwargs["functions"]),1)
        self.assertEqual(last.kwargs["functions"][0]["function"]["name"],"export_report")
        events = self.store.events(task["id"])
        self.assertEqual(sum(e["kind"]=="function_call" for e in events),3)
        for private in (self.file.name,self.file.read_text(encoding="utf-8"),str(self.root)):
            self.assertNotIn(private,str(request.call_args_list))
            self.assertNotIn(private,str(events))
        self.assertIn(self.file.read_text(encoding="utf-8"),
                      [p.text for p in Document(self.root/task["artifacts"][0]).paragraphs])

    def test_invalid_selections_cannot_change_a_preview(self):
        parent = self.root.parent
        for bad in (FunctionCall("export_report",{"kind":"docx"}),FunctionCall("move_file",{}),
                    FunctionCall("read_document",{"ref":"S2","target":"outside"}),
                    FunctionCall("find_duplicates",{"ref":"S9"})):
            with self.subTest(bad=bad),patch.object(self.agent.models,"request",return_value=bad):
                self.root = parent/bad.name
                self.root.mkdir()
                self.file = self.root/"保密文件.txt"
                self.file.write_text("仅在本地保留的报告内容",encoding="utf-8")
                preview = self.plan()
                task = execute(self.agent,preview)
                self.assertEqual(task["status"],"completed",task["message"])
                self.assertEqual(task["steps"][0]["selection"]["via"],"plan")
                self.assertEqual([s["args"] for s in task["steps"]],[s["args"] for s in preview["steps"]])
                self.assertEqual(len(task["artifacts"]),1)
                self.assertTrue(self.file.exists())
                self.assertEqual([c["op"] for c in self.store.changes(task["id"])],["create"])

    def test_revoke_after_approval_stops_at_execution_gate(self):
        def revoke(*_,**kwargs):
            self.agent.disabled.add("read_document")
            return FunctionCall("read_document",{"ref":"S2"})
        with patch.object(self.agent.models,"request",side_effect=revoke):
            task = execute(self.agent,self.plan())
        self.assertEqual(task["status"],"failed")
        self.assertEqual(task["failure"]["type"],"Denied")
        self.assertFalse(task["artifacts"])

    def test_preview_binding_rechecked_at_approval_and_before_execution(self):
        with patch.object(self.agent.models,"request") as model:
            task = self.plan()
            task["steps"][-1]["args"]["target"] = "未预览.docx"
            self.store.save(task)
            with self.assertRaisesRegex(Denied,"原预览"):
                self.agent.approve(task["id"],task["revision"])
            failed = self.agent.get(task["id"])
            self.assertEqual(failed["status"],"failed")
            self.assertEqual(failed["failure"]["stage"],"审批校验")
            task = self.plan()
            # Hold the execution lock until a queued step has changed on disk.
            with self.agent.lock:
                self.agent.approve(task["id"],task["revision"])
                queued = self.agent.get(task["id"])
                queued["steps"][-1]["after"] = 0
                self.store.save(queued)
            failed = wait_for(self.agent,task["id"],{"failed","completed"})
            self.assertEqual(failed["failure"]["stage"],"审批校验")
            self.assertEqual(failed["status"],"failed")
            model.assert_not_called()
        self.assertFalse((self.root/"未预览.docx").exists())
        self.assertFalse((self.root/"VisionAgent-results").exists())

    def test_failed_initialization_and_cancellation_keep_diagnostics(self):
        initial = self.plan()
        with patch.object(self.agent,"context",side_effect=ValueError("模型配置已更改")):
            failed = execute(self.agent,initial)
        self.assertEqual(failed["status"],"failed")
        self.assertEqual(failed["failure"]["stage"],"执行准备")
        self.assertIn("模型配置已更改",failed["message"])
        initial = self.plan()
        def cancel(*args,**kwargs):
            kwargs["telemetry"]({"status":"failed","role":"text","model":"test","ms":100})
            self.agent.control(initial["id"],"stop")
            return FunctionCall("find_duplicates",{"ref":"S1"})
        with patch.object(self.agent.models,"request",side_effect=cancel):
            stopped = execute(self.agent,initial)
        self.assertEqual(stopped["status"],"cancelled")
        self.assertEqual(stopped["models"][-1]["status"],"failed")
        self.assertTrue(all(s["state"]=="pending" for s in stopped["steps"]))

    def test_missing_result_cannot_pass_verification(self):
        from dataclasses import replace
        from src.vision.tools import TOOLS
        invalid = replace(TOOLS["read_document"],handler=lambda *_:{"verified":True})
        with patch.dict(TOOLS,{"read_document":invalid}),patch.object(
                self.agent.models,"request",side_effect=ModelError("本地不可用")):
            task = execute(self.agent,self.plan())
        self.assertEqual(task["status"],"failed")
        self.assertEqual(task["failure"]["stage"],"结果验证")
        self.assertEqual(task["steps"][-1]["state"],"pending")
        self.assertFalse(task["artifacts"])

    def test_multislide_relationships_and_literal_ocr_label(self):
        deck = Presentation()
        for index in range(1,4):
            slide = deck.slides.add_slide(deck.slide_layouts[6])
            slide.shapes.add_textbox(0,0,Inches(4),Inches(1)).text = f"[OCR] 普通正文 {index}"
            cells = slide.shapes.add_table(1,2,0,0,Inches(4),Inches(1)).table
            cells.cell(0,0).text = "页"
            cells.cell(0,1).text = str(index)
        path = self.root/"跨页.pptx"
        deck.save(path)
        record = analyze(path)
        self.assertEqual([b["page"] for b in record["context"]],[1,1,2,2,3,3])
        self.assertEqual([b["kind"] for b in record["context"]],["text","table"]*3)
        self.assertEqual(record["coverage"]["ocr_calls"],0)
        self.assertIn("普通正文 3",record["summary"])
        limited = analyze(path,max_pages=1)
        self.assertTrue(limited["coverage"]["truncated"])
        self.assertNotIn("普通正文 2",str(limited))

    def test_context_is_bounded_and_does_not_retain_unprocessed_text(self):
        doc = Document()
        for i in range(200):
            doc.add_paragraph(f"第{i}条 "+("本地资料"*90))
        doc.save(self.root/"长篇.docx")
        got = analyze(self.root/"长篇.docx")
        self.assertLessEqual(len(got["context"]),12)
        self.assertEqual(got["context"][-1]["index"],200)
        self.assertLessEqual(len(got["summary"]),2000)
        self.file.write_text("a"*64+"NOT_IN_BUDGET",encoding="utf-8")
        partial = analyze(self.file,max_batches=1,batch_size=64)
        self.assertNotIn("NOT_IN_BUDGET",str(partial))
        self.assertTrue(partial["coverage"]["truncated"])

    def test_long_paragraph_preserves_final_evidence_only_after_reading(self):
        doc = Document()
        doc.add_paragraph("会议纪要。"+"预算审议结果，"*850+"最终批准项目编号 E8024")
        path = self.root/"长段.docx"
        doc.save(path)
        full = analyze(path)
        partial = analyze(path,max_batches=1)
        self.assertEqual(full["coverage"]["batches"],2)
        self.assertIn("E8024",full["summary"])
        evidence = json.loads(Agent.summary_input(full,self.agent.models.text))["evidence"]
        self.assertIn("E8024",evidence[-1]["text"])
        self.assertTrue(all(len(block["text"])<=200 for block in full["context"]))
        self.assertNotIn("E8024",str(partial))
        self.assertEqual(partial["coverage"]["batches"],1)
        self.assertTrue(partial["coverage"]["truncated"])

    def test_blank_pdf_does_not_consume_scan_or_visual_budget(self):
        from pypdf import PdfWriter
        writer = PdfWriter()
        writer.add_blank_page(width=600,height=800)
        path = self.root/"空白.pdf"
        with path.open("wb") as stream:
            writer.write(stream)
        def unexpected(*args):
            self.fail("空白页不应调用图像模型")
        record = analyze(path,recognize=unexpected,vision=unexpected)
        self.assertEqual(record["characters"],0)
        self.assertEqual(record["coverage"]["image_attempts"],0)
        self.assertEqual(record["coverage"]["unreadable"],1)

    def test_empty_spreadsheet_and_skipped_picture_do_not_count_as_content(self):
        sheet = self.root/"空白.csv"
        sheet.write_text(",,\n,,\n",encoding="utf-8")
        self.assertEqual(analyze(sheet)["characters"],0)
        image = BytesIO()
        Image.new("RGB",(50,40),"blue").save(image,"PNG")
        doc = Document()
        doc.add_picture(image)
        doc.save(self.root/"图片.docx")
        result = analyze(self.root/"图片.docx",ocr_pages=0)
        self.assertEqual(result["characters"],0)
        self.assertEqual(result["coverage"]["skipped_images"],1)

    def test_dpapi_round_trip_and_provider_grant_rebinding(self):
        from src.vision.model_access import crypt_key
        secret = "disposable-credential-not-for-requests"
        config = {"name":"first","backend":"openai","base":"https://example.test/v1","key":secret}
        with TestClient(make_app(self.agent,key="session"),base_url="http://localhost",
                        headers={"Authorization":"Bearer session"}) as client:
            endpoint = "/api/settings/model/text"
            saved = client.put(endpoint,json=config).raise_for_status()
            self.assertNotIn(secret,saved.text)
            self.assertNotIn(secret,repr(self.agent.models.text))
            client.put("/api/settings/grants",json={"text":True}).raise_for_status()
            self.assertTrue(self.agent.models.granted("text",self.agent.models.text))
            prefs = self.store.preferences()
            self.assertNotIn(secret,str(prefs))
            self.assertEqual(crypt_key(prefs["model_text"]["protected_key"],False),secret)
            client.put(endpoint,json=config|{"name":"second","key":""}).raise_for_status()
            self.assertFalse(client.get("/api/settings").json()["grants"]["text"])
        reopened = Agent(self.store)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.models.text.key,secret)
        self.assertFalse(reopened.models.granted("text",reopened.models.text))
        self.assertNotIn(secret.encode(),self.store.path.read_bytes())

    def test_deleted_chat_does_not_retain_a_retry_or_word_draft(self):
        from src.vision.conversation import Conversation, Message
        memory = Memory(self.store)
        chat = Conversation(self.agent,memory)
        cid = memory.create()["id"]
        memory.edit(cid,scope=str(self.root))
        chat.send(cid,Message(prompt="创建 Word 文档：标题：临时主题，正文：此内容须清理"))
        deadline = monotonic()+10
        while cid in chat.pending and monotonic()<deadline:
            sleep(.02)
        tid = memory.get(cid)["turns"][-1]["task_id"]
        wait_for(self.agent,tid,{"awaiting"})
        self.agent.control(tid,"stop")
        chat.delete(cid)
        self.assertNotIn(tid,self.agent.jobs)
        self.assertNotIn("此内容须清理",str(self.store.task(tid)))
        self.assertNotIn("临时主题",str(self.store.task(tid)))
        with self.assertRaises(Denied):
            self.agent.retry(tid)

    def test_real_sse_cursor_backlog_and_chat_isolation(self):
        app = make_app(self.agent,key="only-for-test")
        memory = Memory(self.store)
        cid = memory.create()["id"]
        other = memory.create()["id"]
        turn = memory.begin(cid,"问题",[])
        with self.store.db() as db:
            for index in range(411):
                self.store.append_event(db,None,"tool_done",str(index))
        turn.update(answer="回答第一段")
        memory.save(turn,streaming=True)
        turn.update(answer="回答第一段和第二段",status="answered",model="protocol")
        memory.save(turn)
        self.assertNotIn("回答第一段",str(self.store.events()))
        self.assertNotIn("回答第一段",str(memory.stream_events(411,other)))
        self.assertNotIn("回答第一段",str(memory.stream_events(411,"")))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0))
            listener.listen()
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app,log_level="error",ws="none",timeout_graceful_shutdown=2))
            worker = Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
            worker.start()
            try:
                deadline = monotonic()+10
                while not server.started and monotonic()<deadline:
                    sleep(.02)
                self.assertTrue(server.started)
                with httpx.Client(base_url=f"http://127.0.0.1:{port}",timeout=5,trust_env=False) as client:
                    self.assertEqual(client.get("/api/stream").status_code,401)
                    client.headers["Authorization"] = "Bearer only-for-test"
                    self.assertEqual(client.get("/api/stream",headers={"Last-Event-ID":"bad"}).status_code,422)
                    events = []
                    with client.stream("GET","/api/stream",params={"cursor":2,"cid":cid},
                                       headers={"Last-Event-ID":"7"}) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if line.startswith("data: "):
                                event = json.loads(line[6:])
                                events.append(event)
                                if event["kind"]=="conversation":
                                    break
                    self.assertEqual([e["seq"] for e in events],list(range(8,415)))
                    self.assertEqual([e["answer"] for e in events if e["kind"]=="answer"],
                                     ["回答第一段","回答第一段和第二段"])
                    client.delete("/api/chats/"+cid).raise_for_status()
                    self.assertNotIn("回答第一段",str(memory.stream_events(411,cid)))
            finally:
                server.should_exit = True
                worker.join(8)
                self.assertFalse(worker.is_alive())

    def test_restart_finds_old_active_tasks_and_requires_new_approval(self):
        task = self.plan()
        self.agent.close()
        with self.store.db() as db:
            db.executemany("INSERT INTO tasks VALUES(?,?,?)",
                           [(f"old{i}",2**34+i,'{"status":"completed"}') for i in range(275)])
        restored = Agent(self.store)
        self.addCleanup(restored.close)
        self.assertEqual(restored.get(task["id"])["status"],"interrupted")
        with self.assertRaises(Denied):
            restored.approve(task["id"],task["revision"])
        new = restored.retry(task["id"])
        fresh = wait_for(restored,new["id"],{"awaiting","failed"})
        self.assertEqual(fresh["status"],"awaiting")
        self.assertNotEqual(fresh["revision"],task["revision"])
        self.assertFalse(fresh["artifacts"])


if __name__=="__main__":
    unittest.main(verbosity=2)
