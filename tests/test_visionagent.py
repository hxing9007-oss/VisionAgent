"""Regression tests for the desktop loopback workflows and authorization."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from openpyxl import load_workbook
from io import BytesIO

from src.vision.api import make_app
from src.vision.documents import artifact_bytes
from src.vision.engine import Agent
from src.vision.evaluation import create_demo, execute, preview, wait_for
from src.vision.model import ModelError, ModelHub, Profile
from src.vision.store import Store
from src.vision.workspace import Conflict, Denied, Workspace, fingerprint


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.area = TemporaryDirectory()
        self.addCleanup(self.area.cleanup)
        self.agent = Agent(Store(Path(self.area.name)/"routing.sqlite3"))
        self.addCleanup(self.agent.close)
        from src.vision.conversation import Conversation
        from src.vision.memory import Memory
        self.conversation = Conversation(self.agent,Memory(self.agent.store))
        self.unavailable = patch.object(self.agent.models,"embedding_digest",side_effect=ModelError("offline"))
        self.unavailable.start()
        self.addCleanup(self.unavailable.stop)

    def plan(self,hints,files=(),window="",prompt="先列出文件，然后找重复文件"):
        turn = self.conversation.memory.begin(self.conversation.memory.create()["id"],prompt,[])
        result = self.conversation.plan_actions(turn,prompt,files,window,"workspace",hints,
                    self.agent.models.main("auto"),lambda:None,lambda data:None)
        return result,turn

    def test_candidates_and_authorized_fallback(self):
        from src.vision.model_access import grant_binding
        external = Profile(backend="openai",base="https://example.test/v1",name="test",key="test-key")
        self.agent.models.text = external
        self.agent.models.grants = {"text":grant_binding(external)}
        hints = ["inventory","duplicates"]
        with patch.object(self.agent.models,"request",side_effect=[{"actions":["unregistered"]},{"actions":hints}]) as request:
            (actions,reason,_), turn = self.plan(hints)
            self.assertEqual(actions,hints)
            self.assertIn("外部",reason)
            self.assertEqual([call.kwargs["profile_override"].backend for call in request.call_args_list],["ollama","openai"])
            candidates = next(event["tools"] for event in turn["routing"] if "tools" in event)
            self.assertGreaterEqual(len(candidates),3)
            self.assertLessEqual(len(candidates),5)
            persisted = self.conversation.memory.get(turn["chat"])["turns"][0]
            self.assertEqual(turn["routing"],persisted["routing"])
        with patch.object(self.agent.models,"request",side_effect=ModelError("offline")) as request:
            self.plan(hints,files=["private.txt"])
            self.assertEqual(request.call_count,1)
            self.assertFalse(request.call_args.kwargs["external"])
        self.agent.models.grants.clear()
        with patch.object(self.agent.models,"request",side_effect=ModelError("offline")) as request:
            self.plan(hints)
            self.assertEqual(request.call_count,1)

    def test_index_refreshes_after_edits_and_delete(self):
        from src.vision.personal import Edit, policy, signature
        flow = policy({"actions":["inventory"],"outputs":["docx"],"rename":False,"copy_files":False})
        draft = {"target":"","name":"费用目录清单","description":"核对每月文件","workflow":flow,
                 "tools":["list_files"],"signature":signature("核对每月文件")}
        self.agent.personal.test(draft,self.agent.limits)
        skill = self.agent.personal.register(draft)
        index = self.agent.retrieval
        self.assertTrue(any(e.key==skill["id"] for e in index.refresh()))
        self.assertEqual(index.resolve_named("费用目录清单"),skill["id"])
        edited = Edit(name="月度目录审核",description="检查付款附件")
        self.agent.personal.update(skill["id"],edit=edited,limits=self.agent.limits)
        self.assertEqual(index.resolve_named(edited.name),skill["id"])
        self.assertIsNone(index.resolve_named(draft["name"]))
        self.assertTrue(any(e.description==edited.description for e in index.refresh()))
        self.agent.personal.update(skill["id"],enabled=False)
        self.assertFalse(any(e.key==skill["id"] for e in index.refresh()))
        self.agent.personal.delete(skill["id"])
        self.assertIsNone(index.resolve_named(edited.name))

    def test_index_and_skill_list_do_not_open_skill_body(self):
        with patch("src.vision.skills.Path.read_text",side_effect=AssertionError("eager body read")):
            from src.vision.planning import BUILDERS
            from src.vision.skills import load_skills
            from src.vision.tools import TOOLS
            self.assertIn("documents",load_skills(TOOLS,BUILDERS))
            self.assertTrue(self.agent.retrieval.refresh())

    def test_transient_read_retries_and_invalid_arguments_are_redacted(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from src.vision.tools import TOOLS, step
        from uuid import uuid4
        ctx = SimpleNamespace(task=uuid4().hex,stop=lambda:None,authorized=None,approved=True,goal="批准测试调用")
        raw = step("list_files",{},"列出文件")
        read = TOOLS["list_files"]
        with patch.dict(TOOLS,{"list_files":replace(read,handler=lambda *_:None)}):
            with self.assertRaisesRegex(ValueError,"list_files 参数无效") as error:
                self.agent.perform(ctx,raw | {"args":{"private":"SHOULD_NOT_APPEAR"}},1)
            self.assertNotIn("SHOULD_NOT_APPEAR",str(error.exception))
        from unittest.mock import Mock
        handler = Mock(side_effect=[TimeoutError(),{"verified":True}])
        with patch.dict(TOOLS,{"list_files":replace(read,handler=handler)}):
            self.assertEqual(self.agent.perform(ctx,raw,1),{"verified":True})
            self.assertEqual(raw["retries"],1)
        write = Mock(side_effect=TimeoutError())
        with patch.dict(TOOLS,{"list_files":replace(read,risk="write",handler=write)}):
            with self.assertRaises(TimeoutError):
                self.agent.perform(ctx,raw,1)
            self.assertEqual(write.call_count,1)

class Workflow(unittest.TestCase):
    def setUp(self):
        self.area = TemporaryDirectory()
        self.addCleanup(self.area.cleanup)
        self.root = Path(self.area.name)
        self.agent = Agent(Store(self.root/"task.sqlite3"))
        self.addCleanup(self.agent.worker.shutdown,wait=True)
        self.addCleanup(self.agent.close)
        self.folder = create_demo(self.root/"files")

    def job(self,scenario,**more):
        return preview(self.agent,self.folder,scenario,**more)

    def test_nested_attachment_is_scoped_and_previews_are_bounded(self):
        from PIL import Image

        conversation = TestClient(make_app(self.agent,key="attachment-test"),base_url="http://localhost",
                                  headers={"Authorization":"Bearer attachment-test"})
        cid = conversation.post("/api/chats").json()["id"]
        path = f"/api/chats/{cid}"
        self.assertTrue(conversation.patch(path,json={"scope":str(self.folder)}).is_success)
        payload = BytesIO()
        Image.new("RGB",(320,200),"blue").save(payload,format="PNG")
        upload = conversation.post("/api/workspace/import",params={"cid":cid,"filename":"Docs/sample.png","relative":True},
                                   content=payload.getvalue(),headers={"Content-Type":"application/octet-stream"})
        self.assertEqual(upload.json()["name"],"Docs/sample.png")
        thumbs = conversation.get(path+"/attachment",params={"name":"Docs/sample.png","view":"thumb"})
        self.assertEqual(thumbs.headers["content-type"],"image/jpeg")
        with Image.open(BytesIO(thumbs.content)) as image:
            self.assertLessEqual(image.width,100)
        self.assertFalse(conversation.get(path+"/attachment",params={"name":"../outside.png"}).is_success)
        self.assertFalse(conversation.post("/api/workspace/import",params={"cid":cid,"filename":"../x.png","relative":True},
                                          content=b"x",headers={"Content-Type":"application/octet-stream"}).is_success)
        self.assertEqual(conversation.get(path).json()["turns"],[])

    def test_exact_preview_and_report_files(self):
        task = self.job("office",sources=["review.pdf","project.docx"])
        self.assertEqual(len(task["steps"]),4)
        with self.assertRaises(Denied):
            self.agent.approve(task["id"],"0"*32)
        self.assertFalse((self.folder/"VisionAgent-results").exists())
        finished = execute(self.agent,task)
        self.assertEqual(finished["status"],"completed",finished["message"])
        self.assertEqual(len(finished["artifacts"]),2)
        self.assertEqual(self.agent.reverse(task["id"]),2)
        self.assertTrue((self.folder/"review.pdf").exists())

    def test_copy_keeps_original_and_undo_does_not_delete_modified_data(self):
        task = execute(self.agent,self.job("organize",copy_files=True))
        self.assertEqual(task["status"],"completed",task["message"])
        self.assertTrue((self.folder/"project.docx").exists())
        product = Workspace(self.folder).at(task["steps"][0]["args"]["target"])
        with product.open("ab") as stream:
            stream.write(b"independent edit")
        with self.assertRaises(Conflict):
            self.agent.reverse(task["id"])
        self.assertTrue(product.exists())

    def test_destination_race_preserves_preexisting_data(self):
        scope = Workspace(self.folder)
        source = self.folder/"meeting.txt"
        target = self.folder/"existing.txt"
        target.write_text("preexisting",encoding="utf-8")
        with self.assertRaises(Conflict):
            scope.move(source.name,target.name,fingerprint(source))
        self.assertEqual(target.read_text(encoding="utf-8"),"preexisting")

    def test_stop_before_approval(self):
        task = self.job("organize")
        self.agent.control(task["id"],"stop")
        with self.assertRaises(Denied):
            self.agent.approve(task["id"],task["revision"])
        self.assertTrue((self.folder/"review.pdf").exists())

    def test_disabled_tool(self):
        self.agent.disabled.add("move_file")
        self.assertEqual(self.job("organize")["status"],"failed")
        self.assertTrue((self.folder/"review.pdf").exists())

    def test_workspace_rejects_other_authorities(self):
        scope = Workspace(self.folder)
        for candidate in ("../escape.txt","C:/Windows/win.ini","review.pdf:secret","NUL.txt"):
            with self.subTest(candidate=candidate),self.assertRaises(Denied):
                scope.at(candidate)

    def test_large_plan_only_uses_metadata(self):
        path = self.folder/"long.txt"
        with path.open("wb") as stream:
            stream.truncate(105*1024*1024)
        with patch("src.vision.tools.fingerprint",side_effect=AssertionError("hash during planning")), patch(
                "src.vision.processing.analyze",side_effect=AssertionError("parse during planning")):
            plan = self.job("office",sources=[path.name])
        self.assertEqual(plan["status"],"awaiting",plan["message"])
        self.assertIn("105.00 MiB",plan["steps"][0]["label"])

    def test_document_batch_limit_and_stop(self):
        from src.vision.processing import analyze
        path = self.folder/"long.txt"
        path.write_text("Readable fixture sentence.\n"*100,encoding="utf-8")
        progress = []
        result = analyze(path,max_batches=2,batch_size=128,progress=lambda *args:progress.append(args))
        self.assertEqual(result["coverage"]["batches"],2)
        self.assertTrue(result["coverage"]["truncated"])
        self.assertEqual(len(progress),2)

        def cancel():
            raise TimeoutError("cancelled")
        with self.assertRaises(TimeoutError):
            analyze(path,stop=cancel)

    def test_binary_import_and_reuse_existing_path_guard(self):
        api = TestClient(make_app(self.agent,"fixture-key"),base_url="http://127.0.0.1")
        headers = {"Authorization":"Bearer fixture-key","Content-Type":"application/octet-stream"}
        params = {"root":str(self.folder),"filename":"stream-test.txt"}
        sent = api.post("/api/workspace/import",params=params,headers=headers,content=b"sample")
        self.assertEqual(sent.status_code,200,sent.text)
        self.assertEqual((self.folder/"stream-test.txt").read_bytes(),b"sample")
        rejected = api.post("/api/workspace/import",params=params,headers=headers,content=b"replace")
        self.assertEqual(rejected.status_code,422)
        self.assertEqual((self.folder/"stream-test.txt").read_bytes(),b"sample")

    def test_auth_and_backend_interface(self):
        api = TestClient(make_app(self.agent,"fixture-key"),base_url="http://127.0.0.1")
        auth = {"Authorization":"Bearer fixture-key"}
        self.assertEqual(api.get("/health").status_code,200)
        self.assertEqual(api.get("/api/tasks").status_code,401)
        self.assertEqual(api.get("/api/tasks",headers={**auth,"Origin":"https://outside.example"}).status_code,403)
        response = api.post("/api/tasks",headers=auth,json={"goal":"整理目录","root":str(self.folder)})
        self.assertEqual(response.status_code,202,response.text)
        tid = response.json()["id"]
        task = wait_for(self.agent,tid,{"awaiting","failed"})
        self.assertEqual(task["status"],"awaiting")
        self.assertEqual(api.post(f"/api/tasks/{tid}/approve",headers=auth,json={"revision":task["revision"]}).status_code,200)
        self.assertEqual(wait_for(self.agent,tid,{"completed","failed"})["status"],"completed")
        self.assertEqual(api.get("/api/events",headers=auth).status_code,200)


class StudioRegression(unittest.TestCase):
    def test_draft_only_persists_with_message_and_limits_reopen(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.sqlite3"
            agent = Agent(Store(path))
            with TestClient(make_app(agent,key="local"),base_url="http://localhost",
                            headers={"Authorization":"Bearer local"}) as client:
                draft = client.post("/api/chats").json()
                self.assertEqual(client.get("/api/chats").json()["chats"],[])
                with agent.store.db() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM chats").fetchone()[0],0)
                values = client.get("/api/settings").json()["limits"]
                self.assertTrue(client.put("/api/settings/limits",json=values|{"file_mib":10240}).is_success)
                self.assertIn("1048576",client.put("/api/settings/limits",json=values|{"file_mib":1048577}).json()["detail"])
                self.assertTrue(client.delete("/api/chats/"+draft["id"]).is_success)
            restarted = Agent(Store(path))
            try:
                self.assertEqual(restarted.limits.file_mib,10240)
            finally:
                restarted.close()

    def test_failed_skill_freezes_cases_and_can_be_edited_after_three_repairs(self):
        fake_cases = [{"name":"期望总和","input":[2,3],"expected":5},
                      {"name":"空列表","input":[],"expected":0}]
        faulty_code = "def run(data):\n return len(data)"
        with TemporaryDirectory() as folder:
            agent = Agent(Store(Path(folder)/"state.sqlite3"))
            attempts = [{"name":"求和","description":"计算总和","code":faulty_code,"dependencies":[],"tests":fake_cases}]
            attempts.extend({"code":faulty_code} for _ in range(3))
            try:
                with patch.object(agent.models,"request",side_effect=attempts) as request:
                    key,draft = agent.studio.draft("求和",lambda:None,lambda _:None,lambda _:None)
                self.assertEqual(request.call_count,4)
                self.assertFalse(draft["ready"])
                first = draft["attempts"][0]["tests"][0]
                self.assertEqual((first["name"],first["expected"],first["actual"]),("期望总和",5,2))
                self.assertEqual(draft["tests"],fake_cases)
                with self.assertRaises(Denied):
                    agent.studio.approve(key,draft["revision"])
                edited = agent.studio.manual(key,draft["revision"],"def run(data):\n return sum(data)")
                self.assertEqual(edited["tests"],fake_cases)
                self.assertTrue(edited["ready"])
                self.assertTrue(agent.studio.approve(key,edited["revision"])["enabled"])
            finally:
                agent.close()


    def test_generated_skill_runs_only_audited_input_operations(self):
        from src.vision.skill_studio import audit,execute
        for source in (
            "import os\ndef run(data):\n return data",
            "def run(data):\n return data.__class__",
            "def run(data):\n return open('secrets.txt')",
            "def run(data):\n return data * 100000",
        ):
            with self.subTest(source=source),self.assertRaises(Denied):
                audit(source)
        self.assertEqual(execute("def run(data):\n return sum(data)",[3,4,8]),15)


class ModelBoundaries(unittest.TestCase):
    def test_image_attachment_is_not_misrouted_as_window_and_remote_evidence_needs_both_grants(self):
        from src.vision.conversation import select

        self.assertEqual(select("请查看这张截图",["report/screen.png"],"")[0],["images"])
        self.assertEqual(select("请查看这张截图",["report/screen.png"],"some_window")[0],["images"])
        hub = ModelHub()
        remote = Profile(backend="openai",base="https://example.test/v1",name="text",key="example")
        with patch.object(hub,"supports_image",side_effect=lambda _profile,dedicated=False,**kwargs:dedicated), \
                patch.object(hub,"request",return_value="observed image") as call:
            answer,model,_ = hub.analyze_images(remote,"描述",[("screen.png",object())],allow_image=True)
            self.assertEqual((answer,model),("observed image",hub.vision.name))
            self.assertEqual([args[0] for args,kwargs in call.call_args_list],["vision"])

    def test_vision_retries_thinking_only_cutoff_and_parses_completed_stream(self):
        import json
        from base64 import b64decode
        import httpx
        from PIL import Image

        client = httpx.Client
        requests, events = [], []

        def serve(request):
            if request.url.path=="/api/tags":
                return httpx.Response(200,json={"models":[{"name":"qwen3-vl:2b","size":1}]})
            payload = json.loads(request.content)
            requests.append(payload)
            if len(requests)==1:
                packets = [{"message":{"thinking":"private reasoning","content":""},"done":True,
                            "done_reason":"length","eval_count":896}]
            else:
                packets = [{"message":{"content":"正式"},"done":False},
                           {"message":{"content":"回答"},"done":False},
                           {"message":{"content":""},"done":True,"done_reason":"stop","eval_count":12}]
            return httpx.Response(200,content="\n".join(json.dumps(part) for part in packets))

        hub = ModelHub()
        with patch("src.vision.model.httpx.Client",side_effect=lambda **kw:client(transport=httpx.MockTransport(serve),**kw)):
            self.assertEqual(hub.request("vision","Describe",image=Image.new("RGB",(32,20)),telemetry=events.append),"正式回答")
        self.assertEqual([p["options"]["num_predict"] for p in requests],[896,1280])
        self.assertEqual([e["status"] for e in events],["running","failed","running","completed"])
        self.assertEqual(events[1]["error_code"],"length")
        self.assertNotIn("private reasoning",repr(events))
        self.assertNotIn("format",requests[0])
        self.assertTrue(b64decode(requests[0]["messages"][1]["images"][0]).startswith(b"\xff\xd8"))

    def test_missing_done_rejects_partial_stream(self):
        import httpx
        from src.vision.model import read_answer

        response = httpx.Response(200,content='{"message":{"content":"部分正文"},"done":false}\n')
        with self.assertRaisesRegex(ModelError,"结束标记"):
            read_answer(response,True,True,None,lambda:None,{"reasoning_present":False})

    def test_remote_model_requires_per_call_grant(self):
        hub = ModelHub()
        hub.text = Profile(backend="openai",name="model",key="fictional",base="https://test.example/v1")
        with patch("src.vision.model.httpx.Client") as transport, self.assertRaises(ModelError):
            hub.request("text","Plan","untrusted document or task")
        transport.assert_not_called()

    def test_office_outputs_remove_illegal_code_points_without_losing_valid_text(self):
        from docx import Document
        from pptx import Presentation
        from src.vision.documents import clean_xml_text
        from src.vision.verification import office_payload

        good = "中文 English 😀\t缩进\n次行"
        bad = "\0\x07\x0b\ufffe\uffff\ud800\ufdd0\U0001ffff"
        self.assertEqual(clean_xml_text(good+bad),good)
        records = [{"name":"资料.txt"+bad,"title":"标题😀"+bad,"characters":27,
                    "summary":good+bad,"status":"已提取"+bad,"coverage":{"processed":1},
                    "table":{"headers":["字段\t值"+bad],"numbers":{0:(1,2,2,2)},"rows":1}}]
        for kind in ("docx","xlsx","pptx"):
            with self.subTest(kind=kind):
                content = artifact_bytes(records,kind)
                self.assertTrue(office_payload(content,kind,records)["verified"])
                if kind=="docx":
                    self.assertIn(good,[p.text for p in Document(BytesIO(content)).paragraphs])
                elif kind=="xlsx":
                    book = load_workbook(BytesIO(content),read_only=True)
                    try:
                        self.assertEqual(book.active["D2"].value,good)
                        self.assertEqual(book["数值统计"]["B2"].value,"字段\t值")
                    finally:
                        book.close()
                else:
                    self.assertIn(good,Presentation(BytesIO(content)).slides[0].placeholders[1].text)
        with self.assertRaises(Conflict):
            office_payload(b"invalid ZIP","docx",records)


    def test_formula_like_cell_is_text(self):
        data = artifact_bytes([{"name":"fixture.csv","title":"=1+1","characters":3,
                                "summary":"=2+2","status":"已提取"}],"xlsx")
        book = load_workbook(BytesIO(data))
        try:
            self.assertEqual(book.active["B2"].data_type,"s")
            self.assertEqual(book.active["D2"].value,"=2+2")
        finally:
            book.close()


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.area = TemporaryDirectory()
        self.addCleanup(self.area.cleanup)
        self.root = Path(self.area.name)
        self.agent = Agent(Store(self.root/"conversation.db"))
        self.addCleanup(self.agent.worker.shutdown,wait=True)
        self.addCleanup(self.agent.close)
        self.folder = create_demo(self.root/"workspace")
        self.api = TestClient(make_app(self.agent,"fixture-key"),base_url="http://127.0.0.1")
        self.api.headers.update({"Authorization":"Bearer fixture-key"})
        self.cid = self.api.post("/api/chats",json={}).json()["id"]
        self.path = f"/api/chats/{self.cid}"
        self.api.patch(self.path,json={"scope":str(self.folder)}).raise_for_status()

    def wait(self, predicate):
        from time import monotonic, sleep
        end = monotonic()+10
        while monotonic()<end:
            chat = self.api.get(self.path).json()
            if predicate(chat):
                return chat["turns"][-1]
            sleep(.04)
        self.fail("会话未达到等待状态")

    def send(self,prompt,files=()):
        response = self.api.post(self.path+"/messages",json={"prompt":prompt,"files":list(files)})
        self.assertEqual(response.status_code,202,response.text)

    def test_direct_reply_and_restored_context(self):
        with patch.object(self.agent.models,"request",return_value="直接回答") as chat:
            self.send("什么是文件校验？")
            result = self.wait(lambda c:c["turns"][-1]["status"]=="answered")
            self.assertNotIn("task_id",result)
            self.send("解释上一条回答里的术语")
            result = self.wait(lambda c:len(c["turns"])==2 and c["turns"][-1]["status"]=="answered")
            self.assertIn("直接回答",chat.call_args.args[2])
        self.api.patch(self.path,json={"title":"验收对话"}).raise_for_status()
        self.assertEqual(self.api.get("/api/chats",params={"q":"验收"}).json()["chats"][0]["id"],self.cid)
        self.assertEqual(self.api.get(self.path).json()["turns"][0]["answer"],"直接回答")

    def test_image_word_report_consumes_visual_result(self):
        from docx import Document
        from PIL import Image

        Image.new("RGB",(64,64),"red").save(self.folder/"figure.jpg")
        with patch.object(self.agent.models,"analyze_images",return_value=("图中是一块红色色块。","fixture-vision","")):
            self.send("分析这张图片，给我生成一份 Word 报告。",["figure.jpg"])
            task = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="awaiting")["task"]
            self.assertEqual([step["tool"] for step in task["steps"]],["describe_image","export_report"])
            self.assertEqual(task["steps"][-1]["args"]["sources"],["figure.jpg"])
            self.api.post(f"/api/tasks/{task['id']}/approve",json={"revision":task["revision"]}).raise_for_status()
            result = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")["task"]
        document = Document(self.folder/result["artifacts"][0])
        self.assertIn("图中是一块红色色块。",[paragraph.text for paragraph in document.paragraphs])
        self.assertTrue(result["steps"][-1]["result"]["verified"])

    def test_word_summary_reuses_only_previously_read_sources(self):
        self.send("阅读论文",["project.docx","review.pdf"])
        self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")
        with patch.object(self.agent.models,"request",return_value="论文中文总结。") as model:
            self.send("根据我上面发的论文总结成一个word文档，用中文")
            task = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="awaiting")["task"]
            self.assertEqual([s["tool"] for s in task["steps"]],["read_document","read_document","export_report"])
            self.assertEqual(set(task["steps"][-1]["args"]["sources"]),{"project.docx","review.pdf"})
            model.assert_not_called()
            self.api.post(f"/api/tasks/{task['id']}/approve",json={"revision":task["revision"]}).raise_for_status()
            finished = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")["task"]
            self.assertEqual(model.call_count,2)
        from docx import Document
        content = Document(self.folder/finished["artifacts"][0])
        self.assertEqual(sum("论文中文总结。" in p.text for p in content.paragraphs),2)

    def test_plain_word_creation_has_no_model_dependency(self):
        from docx import Document

        with patch.object(self.agent.models,"request",side_effect=AssertionError("Word creation must use its local tool")):
            self.send("创建 Word 文档：标题：验收，正文：文字😀")
            task = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="awaiting")["task"]
            self.assertEqual([step["tool"] for step in task["steps"]],["write_word"])
            self.api.post(f"/api/tasks/{task['id']}/approve",json={"revision":task["revision"]}).raise_for_status()
            done = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")["task"]
        opened = Document(self.folder/done["artifacts"][0])
        self.assertEqual([paragraph.text for paragraph in opened.paragraphs],["验收","文字😀"])

    def test_desktop_skill_reuses_tool_and_requires_runtime_approval(self):
        with patch.object(self.agent.models,"request",side_effect=AssertionError("desktop inventory should reuse the tool")), \
             patch("src.vision.desktop.visible_apps",return_value=["Editor","Reader"]) as inventory:
            self.send("生成技能：可以进行桌面应用识别并告诉我都有什么")
            turn = self.wait(lambda c:c["turns"][-1].get("skill_ready") is True)
            link = "/api/skill-drafts/"+turn["skill_draft"]
            draft = self.api.get(link).raise_for_status().json()
            registered = self.api.post(link+"/approve",json={"revision":draft["revision"]}).raise_for_status().json()
            self.send("运行技能："+registered["id"])
            task = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="awaiting")["task"]
            inventory.assert_not_called()
            self.api.post(f"/api/tasks/{task['id']}/approve",json={"revision":task["revision"]}).raise_for_status()
            done = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")["task"]
            self.assertEqual(done["steps"][0]["result"]["applications"],["Editor","Reader"])
            inventory.assert_called_once()

    def test_reading_runs_directly_and_write_waits_for_approval(self):
        with patch.object(self.agent.models,"request",return_value="测试摘要"):
            self.send("阅读并总结这个文档",["project.docx"])
            read = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")
        self.assertEqual([s["tool"] for s in read["task"]["steps"]],["read_document"])
        self.assertIn("Quarterly",read["task"]["steps"][0]["result"]["summary"])
        self.send("检查重复文件，读取文档并生成 Word 报告",["project.docx"])
        approval = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="awaiting")["task"]
        self.assertEqual([s["tool"] for s in approval["steps"]],["find_duplicates","read_document","export_report"])
        self.assertFalse((self.folder/"VisionAgent-results").exists())
        self.api.post(f"/api/tasks/{approval['id']}/approve",json={"revision":approval["revision"]}).raise_for_status()
        done = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="completed")["task"]
        self.assertTrue((self.folder/done["artifacts"][0]).is_file())
        self.assertEqual(self.api.delete(self.path).status_code,200)
        self.assertEqual(self.api.get(self.path).status_code,404)
        self.assertTrue((self.folder/done["artifacts"][0]).is_file())
        self.assertNotIn("summary",self.agent.get(read["task_id"])["steps"][0]["result"])

    def test_disabled_skill_and_missing_window_grant(self):
        self.api.put("/api/skills/documents",json={"enabled":False}).raise_for_status()
        self.send("阅读这份文档",["project.docx"])
        blocked = self.wait(lambda c:c["turns"][-1].get("task",{}).get("status")=="failed")
        self.assertIn("停用",blocked["task"]["message"])
        self.send("填写测试表单",["intake.csv"])
        denied = self.wait(lambda c:c["turns"][-1]["status"]=="error")
        self.assertIn("授权测试窗口",denied["answer"])
