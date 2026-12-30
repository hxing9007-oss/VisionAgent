"""Regression checks for real local files, dispatch and lifecycle failures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openpyxl import Workbook

from src.vision import documents, processing, verification
from src.vision.api import make_app
from src.vision.conversation import select
from src.vision.engine import Agent, Request
from src.vision.evaluation import execute, preview, wait_for, write_pdf
from src.vision.model import InferenceError, Profile, ResponseWindow, read_answer
from src.vision.store import Store
from src.vision.tools import TOOLS


class Stability(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"中文 目录"
        self.root.mkdir()
        self.agent = Agent(Store(Path(temp.name)/"audit.sqlite3"))
        self.addCleanup(self.agent.worker.shutdown,wait=True)
        self.addCleanup(self.agent.close)

    def client(self,agent=None):
        return TestClient(make_app(agent or self.agent,key="local-test"),base_url="http://localhost",
                          headers={"Authorization":"Bearer local-test"})

    def test_request_id_survives_redelivery_and_new_submission_is_distinct(self):
        with self.client() as client:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            fields = {"prompt":"生成 Word 文档：本地测试","request_id":"a"*32}
            send = lambda data:client.post(path+"/messages",json=data)
            first = send(fields).raise_for_status().json()
            again = send(fields).raise_for_status().json()
            self.assertTrue(again["replayed"])
            self.assertEqual(first["id"],again["id"])
            self.assertEqual(send(fields|{"prompt":"查看目录"}).status_code,403)
            self.agent.worker.submit(lambda:None).result(timeout=5)
            turns = client.get(path).json()["turns"]
            self.assertEqual(len(turns),1)
            plan = wait_for(self.agent,turns[0]["task_id"],{"awaiting","failed"})
            done = execute(self.agent,plan)
            self.assertEqual(done["status"],"completed")
            self.assertEqual(send(fields).json()["id"],first["id"])
            self.assertEqual(len(self.agent.store.tasks()),1)
            new = send(fields|{"request_id":"b"*32}).raise_for_status().json()
            self.assertNotEqual(new["id"],first["id"])
            self.agent.worker.submit(lambda:None).result(timeout=5)
            task_id = client.get(path).json()["turns"][-1]["task_id"]
            wait_for(self.agent,task_id,{"awaiting"})
            self.agent.control(task_id,"stop")
            self.assertNotIn(task_id,self.agent.jobs)
            self.assertIn(task_id,self.agent.recent_requests)
            client.delete(path).raise_for_status()
            self.assertNotIn(task_id,self.agent.recent_requests)

    def test_registry(self):
        registered = {name for item in self.agent.skills.values() for name in item["tools"]}
        self.assertEqual(registered,set(TOOLS))
        for key,tool in TOOLS.items():
            self.assertEqual(tool.name,key)
            self.assertTrue(callable(tool.handler))
            self.assertEqual(tool.arguments.model_json_schema()["type"],"object")

    def test_routes(self):
        cases = [
            ("把附件整理成 Word 报告",["材料.txt"],["documents","reports"]),
            ("将图片整理成 Word",["照片.png"],["images","reports"]),
            ("提取图片文字",["图片.png"],["images"]),
            ("请不要移动文件，只列出文件清单",[],["inventory"]),
            ("列出重复文件",[],["duplicates"]),
            ("不要重命名，复制文件",["资料.txt"],["organize"]),
            ("总结附件并生成Word报告",["文档.pdf"],["documents","reports"]),
            ("给我介绍一下这份word文档",["介绍.docx"],["documents"]),
            ("总结Word文档",["介绍.docx"],["documents"]),
            ("读取这份Word文档并生成一份Word报告",["介绍.docx"],["documents","reports"]),
        ]
        for prompt,files,expected in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(select(prompt,files,"")[0],expected)

    def test_form_blank(self):
        book = Workbook()
        book.active.append(["姓名","邮箱"])
        book.active.append(["甲",None])
        path = self.root/"空字段.xlsx"
        book.save(path)
        with self.assertRaisesRegex(ValueError,"邮箱"):
            documents.form_values(path,2)

    def test_table_office_and_statistics(self):
        csv = self.root/"销售.csv"
        csv.write_text("名称,,成本\n甲,40,12\n乙,60,23\n",encoding="utf-8-sig")
        record = processing.analyze(csv)
        self.assertEqual(record["table"]["numbers"][1],(2,40,60,50))
        for kind in ("docx","xlsx","pptx"):
            with self.subTest(kind=kind):
                data = documents.artifact_bytes([record],kind)
                self.assertTrue(verification.office_payload(data,kind,[record])["verified"])
                with self.assertRaises(ValueError):
                    verification.office_payload(data[:100],kind,[record])

    def test_exact_boundary_and_large_stream(self):
        path = self.root/"测试.txt"
        path.write_bytes(b"x"*4096)
        self.assertFalse(processing.analyze(path,max_batches=1)["coverage"]["truncated"])
        with path.open("wb") as stream:
            chunk = b"abcdefg\n"*131072
            for _ in range(101):
                stream.write(chunk)
        record = processing.analyze(path,max_batches=30000)
        self.assertEqual(record["coverage"]["batches"],101*256)
        self.assertFalse(record["coverage"]["truncated"])

    def test_pdf_and_nested_word(self):
        path = self.root/"中文.pdf"
        write_pdf(path)
        record = processing.analyze(path)
        self.assertIn("Supplier review",record["summary"])
        self.assertEqual(record["coverage"]["processed"],1)
        data = documents.artifact_bytes([record],"docx")
        path = self.root/"回读.docx"
        path.write_bytes(data)
        self.assertIn("Supplier review",processing.analyze(path)["summary"])

    def test_empty_and_corrupt(self):
        for filename,data in (("空.txt",b""),("坏.docx",b"broken"),("坏.pdf",b"broken")):
            with self.subTest(filename=filename):
                (self.root/filename).write_bytes(data)
                task = execute(self.agent,preview(self.agent,self.root,"office",sources=[filename]))
                self.assertEqual(task["status"],"failed")
                self.assertFalse(task["artifacts"])
                self.assertEqual(task["failure"]["stage"],"工具执行")
                self.assertIn("tool",task["failure"])
                self.assertIn("output",task["failure"])

    def test_missing_office_dependency(self):
        (self.root/"doc.txt").write_text("实际报告内容",encoding="utf-8")
        for fmt,module in (("pptx","pptx"),("docx","docx"),("xlsx","openpyxl")):
            with self.subTest(fmt=fmt),patch.dict("sys.modules",{module:None}):
                task = preview(self.agent,self.root,"office",outputs=[fmt])
                self.assertEqual(task["status"],"awaiting")
                task = execute(self.agent,task)
                self.assertEqual(task["status"],"failed")
                self.assertIn("依赖",task["message"])
                self.assertIn(module,task["message"])
                self.assertEqual(task["failure"]["tool"],"export_report")
                self.assertFalse(task["artifacts"])

    def test_startup_and_plain_text_without_office_packages(self):
        import subprocess
        import sys
        # A fresh process also checks that other tests have not already loaded Office.
        script = """
import sys
from pathlib import Path
sys.modules.update(docx=None,openpyxl=None,pptx=None)
from fastapi.testclient import TestClient
from src.vision.api import make_app
from src.vision.engine import Agent
from src.vision.processing import analyze
from src.vision.store import Store
root = Path(sys.argv[1])
agent = Agent(Store(root/'without-office.sqlite'))
with TestClient(make_app(agent,key='isolated'),base_url='http://localhost',
                headers={'Authorization':'Bearer isolated'}) as client:
    assert client.get('/health').raise_for_status().json()['status']=='ok'
    assert client.get('/api/skills').raise_for_status().json()['skills']
    assert client.get('/api/chats').raise_for_status().json()['chats']==[]
    assert analyze(root/'sample.txt')['summary']=='plain text'
    evaluation = client.post('/api/evaluation',json={})
    assert 400<=evaluation.status_code<500 and 'docx' in evaluation.text
"""
        (self.root/"sample.txt").write_text("plain text",encoding="utf-8")
        child = subprocess.run([sys.executable,"-B","-X","utf8","-c",script,str(self.root)],
                               cwd=Path(__file__).resolve().parents[1],capture_output=True,timeout=45)
        self.assertEqual(child.returncode,0,child.stderr.decode("utf-8",errors="replace"))

    def test_incomplete_nonstream(self):
        response = httpx.Response(200,json={"message":{"content":"部分"}})
        with self.assertRaises(InferenceError):
            read_answer(response,True,False,None,lambda:None,{"reasoning_present":False})

    def test_unusable_ollama_metadata_is_a_protocol_failure(self):
        """Malformed preflight must not abort the calling router with a TypeError."""
        hub = self.agent.models
        for endpoint,response in (
                ("tags",httpx.Response(200,content=b"not JSON")),
                ("tags",httpx.Response(200,json={"models":[None]})),
                ("tags",httpx.Response(200,json={"models":[{"name":"local","size":"large"}]})),
                ("show",httpx.Response(200,json=["vision"])),
                ("show",httpx.Response(200,json={"capabilities":"vision"})),
                ("ps",httpx.Response(200,json={"models":"unavailable"}))):
            with self.subTest(endpoint=endpoint),patch.object(hub,"control_request",return_value=response):
                response.request = httpx.Request("GET","http://127.0.0.1/api/"+endpoint)
                with self.assertRaises(InferenceError) as error:
                    if endpoint=="tags":
                        hub.local_models(None,hub.text.base)
                    elif endpoint=="show":
                        hub.capabilities(None,hub.text.base,"local","v1")
                    else:
                        hub._last_local = (hub.text.base,"local")
                        try:
                            hub.release_previous(None,None,lambda:None)
                        finally:
                            hub._last_local = None
                self.assertEqual(error.exception.code,"protocol")
                self.assertIn("/api/"+endpoint,str(error.exception))
                self.assertFalse(hub._capabilities)

    def test_untrusted_finish_reasons_do_not_complete_answers(self):
        import json
        for reason in (["stop"],"error","content_filter","tool_calls"):
            chunk = {"choices":[{"delta":{"content":"unverified"},"finish_reason":reason}]}
            response = httpx.Response(200,content="data: "+json.dumps(chunk)+"\r\n\r\ndata: [DONE]\r\n")
            with self.subTest(reason=reason):
                with self.assertRaises(InferenceError) as error:
                    read_answer(response,False,True,None,lambda:None,{"reasoning_present":False})
                self.assertIn(error.exception.code,{"protocol","filtered","unexpected_tools"})

    def test_bounded_model_frames_accept_split_utf8_and_reject_oversize(self):
        frame = 'data: {"choices":[{"delta":{"content":"中文"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n'
        stream = (bytes([b]) for b in frame.encode())
        self.assertEqual(read_answer(httpx.Response(200,content=stream),False,True,None,lambda:None,
                                     {"reasoning_present":False}),"中文")
        seen = []
        def oversized():
            for i in range(512):
                seen.append(i)
                yield b" "*32768
        with self.assertRaises(InferenceError) as error:
            read_answer(httpx.Response(200,content=oversized()),True,True,None,lambda:None,{"reasoning_present":False})
        self.assertEqual(error.exception.code,"limit")
        self.assertLess(len(seen),512)

    def test_disabled_personal_skill_after_preview(self):
        from src.vision.personal import policy,signature
        flow = policy({"actions":["create_word"],"outputs":["docx"],"rename":False,"copy_files":False})
        draft = {"name":"新文档","description":"测试","workflow":flow,"target":None,
                 "tools":["write_word"],"signature":signature("创建Word")}
        self.agent.personal.test(draft,self.agent.limits)
        skill = self.agent.personal.register(draft)
        req = Request(root=str(self.root),goal="创建Word",actions=["create_word"],
                      outputs=["docx"],personal_skill=skill["id"])
        tid = self.agent.submit(req)["id"]
        task = wait_for(self.agent,tid,{"awaiting","failed"})
        self.assertEqual(task["personal_skill"],skill["id"])
        self.agent.personal.update(skill["id"],enabled=False)
        final = execute(self.agent,task)
        self.assertEqual(final["status"],"failed")
        self.assertFalse(final["artifacts"])

    def test_session_attachments_limits_and_history(self):
        client = self.client()
        cid = client.post("/api/chats").json()["id"]
        path = "/api/chats/"+cid
        client.patch(path,json={"scope":str(self.root)}).raise_for_status()
        self.assertFalse(client.get("/api/chats").json()["chats"])
        client.put("/api/settings/limits",json={"file_mib":10240}).raise_for_status()
        self.assertEqual(self.agent.store.preferences()["limits"]["file_mib"],10240)
        self.assertEqual(client.put("/api/settings/limits",json={"timeout":-10}).status_code,422)
        client.post("/api/workspace/import",params={"cid":cid,"filename":"资料.txt"},
                    content=b"hello",headers={"Content-Type":"application/octet-stream"}).raise_for_status()
        client.post(path+"/messages",json={"prompt":"读取附件","files":["资料.txt"]}).raise_for_status()
        self.agent.worker.submit(lambda:None).result(10)
        self.agent.worker.submit(lambda:None).result(10)
        self.assertEqual(client.get(path).json()["turns"][0]["task"]["status"],"completed")
        client.patch(path,json={"title":"已重命名"}).raise_for_status()
        self.assertEqual(client.get(path).json()["title"],"已重命名")
        client.delete(path).raise_for_status()
        self.assertEqual(client.get(path).status_code,404)
        self.assertTrue((self.root/"资料.txt").exists())

    def test_partial_settings_restart(self):
        client = self.client()
        client.put("/api/settings/limits",json={"timeout":420,"file_mib":10240}).raise_for_status()
        client.put("/api/settings/limits",json={"retries":2}).raise_for_status()
        client.put("/api/settings/ocr",json={"model":"off"}).raise_for_status()
        for role in ("text","vision","coding"):
            profile = client.get("/api/settings").json()[role]
            profile["timeout"] = 65
            profile["first_timeout"] = 150
            client.put("/api/settings/model/"+role,json=profile).raise_for_status()
        client.put("/api/tools/move_file",json={"enabled":False}).raise_for_status()
        client.put("/api/skills/images",json={"enabled":False}).raise_for_status()
        reopened = Agent(Store(self.agent.store.path))
        self.addCleanup(reopened.close)
        self.assertEqual((reopened.limits.timeout,reopened.limits.file_mib,reopened.limits.retries),(420,10240,2))
        self.assertEqual(reopened.models.ocr_profile.model,"off")
        self.assertIn("move_file",reopened.disabled)
        self.assertIn("images",reopened.disabled_skills)
        for role in ("text","vision","coding"):
            self.assertEqual(reopened.models.profile(role).timeout,65)
            self.assertEqual(reopened.models.profile(role).first_timeout,150)
            self.assertIsNone(reopened.models.profile(role).first_limit)
        self.assertEqual(reopened.models.main("qwen2.5:3b").first_timeout,150)
        self.assertIsNone(reopened.models.main("qwen2.5:3b").first_limit)

    def test_timeout_settings_backwards_compatible(self):
        client = self.client()
        old = {"backend":"ollama","name":"qwen3:1.7b","timeout":25}
        saved = client.put("/api/settings/model/text",json=old).raise_for_status().json()
        self.assertEqual((saved["timeout"],saved["first_timeout"]),(25,90))
        self.assertTrue(saved["wait_until_done"])
        self.assertEqual(Profile.model_validate(old|{"timeout":120}).first_timeout,120)
        for field in ("timeout","first_timeout"):
            bounds = client.get("/api/settings").json()["ranges"]["model"][field]
            self.assertEqual((bounds["minimum"],bounds["maximum"]),(3,600))
            for invalid in (2,601):
                error = client.put("/api/settings/model/text",json=old|{field:invalid})
                self.assertTrue(400<=error.status_code<500)
                self.assertIn("600",error.json()["detail"])
        self.assertEqual(self.agent.models.main("auto").first_timeout,90)

    def test_first_response_and_progress_have_independent_budgets(self):
        with patch("src.vision.model.monotonic",return_value=0) as now:
            details = {}
            window = ResponseWindow("local",90,25,lambda:None,details)
            now.return_value = 32
            window.progress(False)
            now.return_value = 44
            window.progress(True)
            self.assertEqual(details,{"first_response_ms":32000,"first_text_ms":44000})
            for second in (67,89,112,135):
                now.return_value = second
                window.progress(True)
            now.return_value = 161
            with self.assertRaisesRegex(InferenceError,"停顿超时"):
                window.check()
            self.assertEqual(details["timeout_phase"],"idle")

            window = ResponseWindow("local",90,25,lambda:None,details)
            now.return_value += 91
            with self.assertRaisesRegex(InferenceError,"首次响应超时"):
                window.check()
            self.assertEqual(details["timeout_phase"],"first")

            window = ResponseWindow("local",90,25,lambda:None,details)
            for _ in range(10):
                now.return_value += 20
                window.progress(True)
            now.return_value += 15
            with self.assertRaisesRegex(InferenceError,"总时限"):
                window.check()
            self.assertEqual(details["timeout_phase"],"total")

    def test_continuous_inference_preserves_tool_budget_and_cancellation(self):
        from src.vision.engine import Job, Limits, Halt
        job = Job(None,Request(goal="测试推理"),Limits(timeout=10))
        with patch("src.vision.engine.monotonic",return_value=0) as clock, \
                patch("src.vision.model.monotonic",side_effect=clock):
            job.deadline = 10
            clock.return_value = 2
            def slow():
                details = {}
                window = ResponseWindow("local",None,3,job.optional_inference,details)
                clock.return_value += 3600
                window.progress(False)
                clock.return_value += 3600
                window.progress(True)
                self.assertEqual(details,{"first_response_ms":3600000,"first_text_ms":7200000})
                self.assertEqual(job.remaining(),8)
                return "ok"
            self.assertEqual(job.run_model(slow),"ok")
            self.assertEqual(job.remaining(),8)
            def cancel():
                clock.return_value += 3600
                job.cancelled = True
                job.checkpoint()
            with self.assertRaisesRegex(Halt,"用户已停止"):
                job.run_model(cancel)
            self.assertIsNone(job.model_started)
            self.assertEqual(job.remaining(),8)
            job.cancelled = False
            clock.return_value += 9
            with self.assertRaisesRegex(Halt,"执行时限"):
                job.checkpoint()

    def test_wait_without_client_deadlines_across_providers(self):
        """Inspect actual HTTPX timeout extensions, then reject the call at the gateway."""
        from PIL import Image
        import json
        from src.vision.model_access import grant_binding
        hub = self.agent.models
        client = httpx.Client
        calls = []
        def service(request):
            limits = request.extensions["timeout"]
            self.assertEqual(limits,dict.fromkeys(("connect","read","write","pool")))
            if request.url.path=="/api/tags":
                return httpx.Response(200,json={"models":[{"name":name,"size":1,"digest":"test"}
                     for name in ("chosen",hub.text.name,hub.coding.name,hub.vision.name)]})
            if request.url.path=="/api/show":
                return httpx.Response(200,json={"capabilities":["tools","vision"]})
            if request.url.path=="/api/ps":
                return httpx.Response(200,json={"models":[]})
            calls.append((request.url.path,json.loads(request.content)["model"]))
            return httpx.Response(504,text="Gateway Timeout")
        def rejected(call,**options):
            previous = len(calls)
            with self.assertRaises(InferenceError) as captured:
                call(**options)
            self.assertEqual(captured.exception.code,"provider_timeout")
            self.assertIn("504",str(captured.exception))
            self.assertEqual(len(calls),previous+1)

        with patch("src.vision.model.httpx.Client",side_effect=lambda **kw:client(
                transport=httpx.MockTransport(service),**kw)):
            for role in ("text","coding","vision"):
                options = {"image":Image.new("RGB",(12,12),"blue")} if role=="vision" else {}
                if role=="coding":
                    options["schema"] = {"type":"object"}
                rejected(hub.request,role=role,instruction="test",**options)
                remote = Profile(backend="openai",name="remote",base="https://example.test/v1",key="test-only",
                                 timeout=3,first_timeout=3)
                hub.grants[role] = grant_binding(remote)
                if role=="vision":
                    hub.grants["image_root"] = str(self.root.resolve())
                    options["image_scope"] = str(self.root)
                rejected(hub.request,role=role,instruction="test",external=True,
                         profile_override=remote,on_chunk=(lambda _:None) if role=="text" else None,**options)
            self.assertTrue(hub.supports_image(hub.vision))
            rejected(hub.request,role="text",instruction="test",profile_override=hub.main("chosen"),
                     functions=[{"type":"function"}])
            rejected(hub.embed,texts=["test"],checkpoint=lambda:None,telemetry=lambda _:None)
        self.assertEqual(len(calls),8)

    def test_external_vision_rechecks_scope_before_transport(self):
        from PIL import Image
        from src.vision.model import ModelError
        from src.vision.model_access import grant_binding
        hub = self.agent.models
        profile = Profile(backend="openai",name="remote",base="https://example.test/v1",key="test-only")
        hub.grants["vision"] = grant_binding(profile)
        original = str(self.root.resolve())
        with patch("src.vision.model.httpx.Client.stream") as transport:
            for replacement in ("",str(self.root.parent.resolve())):
                with self.subTest(replacement=replacement):
                    hub.grants["image_root"] = replacement
                    with self.assertRaisesRegex(ModelError,"图片目录授权"):
                        hub.request("vision","test",image=Image.new("RGB",(12,12)),external=True,
                                    profile_override=profile,image_scope=original)
                    transport.assert_not_called()

    def test_continuous_wait_stops_preflight_queue_and_model_checks(self):
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        from concurrent.futures import ThreadPoolExecutor
        arrived,closed = Event(),Event()
        class Stall(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_GET(self):
                arrived.set()
                self.connection.settimeout(12)
                try:
                    if not self.connection.recv(1):
                        closed.set()
                except ConnectionError:
                    closed.set()
        with ThreadingHTTPServer(("127.0.0.1",0),Stall) as server:
            worker = Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                hub = self.agent.models
                hub.text = Profile(backend="ollama",base=f"http://127.0.0.1:{server.server_port}",
                                   name="local",timeout=3,first_timeout=3)
                with self.client() as client,ThreadPoolExecutor(max_workers=2) as checks:
                    path = "/api/settings/model/text/check"
                    check = checks.submit(client.post,path)
                    self.assertTrue(arrived.wait(5))
                    chat = "/api/chats/"+client.post("/api/chats").json()["id"]
                    client.post(chat+"/messages",json={"prompt":"你好"}).raise_for_status()
                    self.assertFalse(closed.wait(3.25))
                    self.assertFalse(check.done())
                    self.assertEqual(client.get(chat).json()["turns"][-1]["status"],"thinking")
                    client.post(chat+"/stop").raise_for_status()
                    self.agent.worker.submit(lambda:None).result(timeout=3)
                    self.assertEqual(client.get(chat).json()["turns"][-1]["status"],"stopped")
                    self.assertFalse(closed.is_set())
                    client.post(path+"?stop=true").raise_for_status()
                    self.assertTrue(check.result(timeout=3).json()["stopped"])
                    self.assertTrue(closed.wait(1))
                    self.assertFalse(hub.lock.locked())
                    arrived.clear()
                    closed.clear()
                    check = checks.submit(client.post,path)
                    self.assertTrue(arrived.wait(5))
                    client.post("/api/emergency").raise_for_status()
                    self.assertTrue(check.result(timeout=3).json()["stopped"])
                    self.assertTrue(closed.wait(1))
            finally:
                server.shutdown()
                worker.join(3)

    def test_http_stall_retry_and_stop_before_headers(self):
        """A real loopback peer withholds bytes. The client must close its own socket."""
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        import json
        started,closed = Event(),Event()
        requests = []
        class Stall(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass

            def do_GET(self):
                models = [{"name":"local","size":1}] if self.path=="/api/tags" else []
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"models":models}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                if len(requests)==1:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"message":{"content":"unverified partial"},"done":false}\n')
                    self.wfile.flush()
                started.set()
                self.connection.settimeout(12)
                try:
                    if not self.connection.recv(1):
                        closed.set()
                except ConnectionError:
                    closed.set()

        with ThreadingHTTPServer(("127.0.0.1",0),Stall) as server:
            worker = Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                hub = self.agent.models
                hub.text = Profile(backend="ollama",base=f"http://127.0.0.1:{server.server_port}",
                                   name="local",timeout=3,first_timeout=90,wait_until_done=False)
                with self.client() as client:
                    path = "/api/chats/"+client.post("/api/chats").json()["id"]
                    client.post(path+"/messages",json={"prompt":"请解释注意力机制"}).raise_for_status()
                    self.assertTrue(started.wait(5))
                    self.agent.worker.submit(lambda:None).result(timeout=8)
                    self.assertTrue(closed.wait(2))
                    turn = client.get(path).json()["turns"][-1]
                    self.assertEqual(turn["status"],"error")
                    self.assertEqual(turn["failure"]["phase"],"idle")
                    self.assertEqual(turn["models"][-1]["error_code"],"timeout")
                    self.assertEqual(turn["partial_answer"],"unverified partial")
                    self.assertTrue(turn["retryable_answer"])
                    self.assertEqual(len(requests),1)
                    started.clear()
                    closed.clear()
                    client.post(path+"/regenerate/"+turn["id"],json={"model":"auto"}).raise_for_status()
                    self.assertTrue(started.wait(5))
                    start = monotonic()
                    client.post(path+"/stop").raise_for_status()
                    self.agent.worker.submit(lambda:None).result(timeout=4)
                    self.assertTrue(closed.wait(1))
                    self.assertLess(monotonic()-start,4)
                    stopped = client.get(path).json()["turns"][-1]
                    self.assertEqual(stopped["status"],"stopped")
                    self.assertEqual(stopped["models"][-1]["status"],"cancelled")
                    self.assertNotIn("failure",stopped)
                    self.assertEqual(len(requests),2)
                    self.assertEqual(requests[1]["messages"],requests[0]["messages"])
                    self.assertFalse(hub.lock.locked())
                    started.clear()
                    closed.clear()
                    hub.text = hub.text.model_copy(update={"first_timeout":3,"timeout":60})
                    client.post(path+"/messages",json={"prompt":"请解释注意力机制"}).raise_for_status()
                    self.assertTrue(started.wait(5))
                    self.agent.worker.submit(lambda:None).result(timeout=8)
                    self.assertTrue(closed.wait(2))
                    cold = client.get(path).json()["turns"][-1]
                    self.assertEqual(cold["status"],"error")
                    self.assertEqual(cold["failure"]["phase"],"first")
                    self.assertNotIn("partial_answer",cold)
                    self.assertIn("首次响应超时",cold["answer"])
                    self.assertEqual(requests[2]["messages"],requests[0]["messages"])
            finally:
                server.shutdown()
                worker.join(3)

    def test_followup_document_uses_only_complete_reply_without_embedding(self):
        from src.vision.memory import Memory
        from docx import Document
        memory = Memory(self.agent.store)
        with self.client() as client,patch.object(self.agent.models,"embed") as embed, \
                patch.object(self.agent.models,"request") as model:
            cid = memory.create()["id"]
            path = "/api/chats/"+cid
            memory.edit(cid,scope=str(self.root))
            for status,answer in (("error","超时"),("stopped","部分回答"),("answered","完整回答\n正文示例")):
                turn = memory.begin(cid,"介绍一个概念",[])
                turn.update(status=status,model="local",answer=answer,scope=str(self.root))
                memory.save(turn)
                client.post(path+"/messages",json={"prompt":"生成文档"}).raise_for_status()
                for _ in range(2):
                    self.agent.worker.submit(lambda:None).result(timeout=5)
                current = client.get(path).json()["turns"][-1]
                if status!="answered":
                    self.assertNotIn("task",current)
                    self.assertIn("指定",current["answer"])
                    continue
                task = current["task"]
                self.assertEqual(task["status"],"awaiting")
                self.assertFalse(task["artifacts"])
                self.assertEqual([s["tool"] for s in task["steps"]],["write_word"])
                self.assertEqual(task["steps"][0]["args"]["body"],answer)
                done = execute(self.agent,task)
                self.assertEqual(done["status"],"completed")
                doc = Document(self.root/done["artifacts"][0])
                self.assertEqual("\n".join(p.text for p in doc.paragraphs),answer)
            embed.assert_not_called()
            model.assert_not_called()

    def test_word_intent_distinguishes_prose_references_files_and_advice(self):
        from src.vision.writing import draft_subject, word_request
        for prompt in ("生成介绍ai的word文档","生成介绍ai的文档","生产介绍ai的word文档",
                       "介绍transformer生成文档","请生成一份 Word 文档，介绍机器学习的基本原理",
                       "生成ai知识放到word文档里","介绍一下人工智能，并把它保存到 Word 文档中",
                       "写一份文档介绍自然语言处理","给我一份介绍图像识别的 Word 文档"):
            with self.subTest(prompt=prompt):
                self.assertEqual(select(prompt,[],"")[0],["create_word"])
                self.assertEqual(word_request(prompt).kind,"draft")
                self.assertNotRegex(draft_subject(prompt),r"(?i)word|文档|保存到|放到|把它")
        for prompt,subject in (("请生成一个Word文档，里面写一篇介绍AI的文章","写一篇介绍人工智能（AI）的文章"),
                               ("生成AI知识并将其放入一份word文档中","人工智能（AI）知识"),
                               ("将AI知识导出到 Word","人工智能（AI）知识"),
                               ("请介绍一下AI，请以word形式输出","介绍一下人工智能（AI）")):
            with self.subTest(prompt=prompt):
                self.assertEqual(word_request(prompt).kind,"draft")
                self.assertEqual(draft_subject(prompt),subject)
        for prompt in ("放到word文档里","把上面的回答做成Word","将你上面生成的介绍ai的文本放到这个文档里",
                       "请把刚才的内容写入 Word 文件","把它放进文档里","生成文档","上一条回答保存为docx",
                       "创建一个Word文档","新建 DOCX","把那段话放到word里面","放到word文档里去","给我个 Word 版本"):
            with self.subTest(prompt=prompt):
                self.assertEqual(word_request(prompt).kind,"answer")
        for prompt in ("如何创建Word文档？","不要生成 Word 文件，只解释步骤","Word 文档怎么生成？",
                       "给我介绍 Word","不要放在Word里","请别写进Word文档"):
            self.assertEqual(select(prompt,[],"")[0],[])
        self.assertEqual(select("创建 Word 文档：正文：知识库管理",[],"")[0],["create_word"])
        self.assertEqual(select("请阅读附件并生成Word文档",["稿件.txt"],"")[0],["documents","reports"])
        self.assertEqual(select("请查知识库里的预算并生成 Word 文档",[],"")[0],["knowledge","reports"])
        self.assertEqual(select("把上次上传的论文总结成一个 Word 文档",[],"")[0],["documents","reports"])
        self.assertEqual(select("分析这张图片并放到Word里",["图.jpg"],"")[0],["images","reports"])

    def word_turn(self,client,path,prompt):
        client.post(path+"/messages",json={"prompt":prompt}).raise_for_status()
        for _ in range(2):
            self.agent.worker.submit(lambda:None).result(timeout=8)
        return client.get(path).json()["turns"][-1]

    def test_word_draft_is_bound_before_approval_and_never_scans_files(self):
        from docx import Document
        from src.vision.workspace import Workspace
        private = self.root/"无关的笔记.txt"
        private.write_text("不在本次任务范围内",encoding="utf8")
        article = "人工智能简介\n\n人工智能可以帮助识别图像。\x00\n第二段正文。"
        with self.client() as client, patch.object(self.agent.models,"request",return_value=article) as model, \
                patch.object(Workspace,"list",side_effect=AssertionError("禁止遍历目录")), \
                patch.object(self.agent.models,"embed",side_effect=AssertionError("无需嵌入")):
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            turn = self.word_turn(client,path,"生成ai知识放到word文档里。")
            model.assert_called_once()
            self.assertNotIn("word",model.call_args.args[2].lower())
            self.assertNotIn(private.name,model.call_args.args[2])
            task = turn["task"]
            self.assertEqual(task["status"],"awaiting")
            self.assertEqual([s["tool"] for s in task["steps"]],["write_word"])
            self.assertEqual(task["steps"][0]["args"]["title"],"人工智能简介")
            self.assertEqual(task["steps"][0]["args"]["body"],"人工智能可以帮助识别图像。\n第二段正文。")
            self.assertFalse(list(self.root.rglob("*.docx")))
            done = execute(self.agent,task)
            self.assertEqual(done["status"],"completed")
            doc = Document(self.root/done["artifacts"][0])
            self.assertEqual([p.text for p in doc.paragraphs],["人工智能简介","人工智能可以帮助识别图像。","第二段正文。"])
            self.assertEqual(private.read_text("utf8"),"不在本次任务范围内")
            self.assertEqual(self.agent.reverse(done["id"]),1)
            self.assertFalse(list(self.root.rglob("*.docx")))

    def test_word_draft_rejects_tutorial_refusal_empty_and_truncated_output(self):
        failures = [" \x00","打开Word文档，点击新建，再复制粘贴。",
                    "抱歉，我无法创建文件。","# 只有标题","超"*12001,InferenceError("length","模型正文被截断")]
        with self.client() as client,patch.object(self.agent.models,"request",side_effect=failures):
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            for i in range(len(failures)):
                with self.subTest(index=i):
                    turn = self.word_turn(client,path,"生成关于人工智能的Word文档")
                    self.assertEqual(turn["status"],"error")
                    self.assertEqual(turn["failure"]["stage"],"撰写 Word 正文")
                    self.assertNotIn("task_id",turn)
                    self.assertNotIn("工具计划",turn["answer"])
            self.assertFalse(list(self.root.rglob("*.docx")))

    def test_disabled_word_tool_stops_before_drafting(self):
        with self.client() as client,patch.object(self.agent.models,"request") as model:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            self.agent.disabled.add("write_word")
            turn = self.word_turn(client,path,"生成介绍AI的Word文档")
            self.assertEqual(turn["status"],"error")
            self.assertIn("停用",turn["answer"])
            self.assertNotIn("task",turn)
            model.assert_not_called()

    def test_failed_word_plan_retries_original_request_under_same_grant(self):
        from docx import Document
        from src.vision.memory import Memory
        memory = Memory(self.agent.store)
        cid = memory.create()["id"]
        path = "/api/chats/"+cid
        memory.edit(cid,scope=str(self.root))
        reply = memory.begin(cid,"介绍机器学习",[])
        memory.save(reply | {"status":"answered","model":"local","answer":"写入这一轮的完整答案。","scope":str(self.root)})
        bad = memory.begin(cid,"放到word文档里",[])
        memory.save(bad | {"status":"error","scope":str(self.root),
                           "failure":{"stage":"任务规划","type":"ModelError"},"answer":"未能生成可验证的工具计划"})
        later = memory.begin(cid,"介绍另一个主题",[])
        memory.save(later | {"status":"answered","model":"local","answer":"不属于当时的上下文。","scope":str(self.root)})
        url = path+"/regenerate/"+bad["id"]
        with self.client() as client, patch.object(self.agent.models,"request") as model:
            self.assertTrue(client.get(path).json()["turns"][1]["retryable_answer"])
            client.post(url,json={"prompt":"移动文件"}).raise_for_status()
            for _ in range(2):
                self.agent.worker.submit(lambda:None).result(timeout=8)
            task = client.get(path).json()["turns"][-1]["task"]
            self.assertEqual(task["status"],"awaiting")
            self.assertEqual([s["tool"] for s in task["steps"]],["write_word"])
            self.assertFalse(list(self.root.rglob("*.docx")))
            done = execute(self.agent,task)
            doc = Document(self.root/done["artifacts"][0])
            self.assertEqual([p.text for p in doc.paragraphs],["写入这一轮的完整答案。"])
            other = self.root/"另一个授权目录"
            other.mkdir()
            client.patch(path,json={"scope":str(other)}).raise_for_status()
            self.assertNotIn("retryable_answer",client.get(path).json()["turns"][1])
            self.assertEqual(client.post(url,json={}).status_code,403)
            self.assertFalse(list(other.rglob("*")))
            model.assert_not_called()

    def test_cancelled_word_retry_recovers_content_but_not_approval_after_restart(self):
        from docx import Document
        text = "第一段：人工智能\n中英文 AI\t复测 😀"
        with self.client() as client:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            pending = self.word_turn(client,path,"创建 Word 文档：标题：正文复测，正文："+text)["task"]
            self.assertEqual(pending["status"],"awaiting")
            client.post(path+"/stop").raise_for_status()
            self.assertEqual(self.agent.get(pending["id"])["status"],"cancelled")
        self.agent.close()
        reopened = Agent(Store(self.agent.store.path))
        self.addCleanup(reopened.worker.shutdown,wait=True)
        self.addCleanup(reopened.close)
        with self.client(reopened) as client:
            turn = client.post(path+"/retry/"+pending["id"]).raise_for_status().json()
            tid = turn["task_id"]
            self.assertNotEqual(tid,pending["id"])
            plan = wait_for(reopened,tid,{"awaiting","failed"})
            self.assertEqual(plan["status"],"awaiting")
            self.assertEqual(plan["steps"][0]["args"]["body"],text)
            approval = "/api/tasks/"+tid+"/approve"
            self.assertEqual(client.post(approval,json={"revision":pending["revision"]}).status_code,403)
            self.assertFalse(list(self.root.rglob("*.docx")))
            client.post(approval,json={"revision":plan["revision"]}).raise_for_status()
            done = wait_for(reopened,tid,{"completed","failed"})
            self.assertEqual(done["status"],"completed")
            self.assertEqual(len(done["artifacts"]),1)
            doc = Document(self.root/done["artifacts"][0])
            self.assertEqual([p.text for p in doc.paragraphs],["正文复测",*text.splitlines()])

    def test_legacy_reply_can_cross_only_own_blank_word_and_failed_export(self):
        from docx import Document
        from src.vision.memory import Memory
        memory = Memory(self.agent.store)
        text = "# 机器学习简介\n\n## 原理\n- **学习**：观察数据。\n- **预测**：判断新样本。\n"+"一段正文。"*500+"\n结束。"
        with self.client() as client,patch.dict("os.environ",{"LOCALAPPDATA":str(self.root)}), \
                patch.object(self.agent.models,"request",side_effect=AssertionError("不重写原回答")), \
                patch.object(self.agent.models,"embed",side_effect=AssertionError("不查技能索引")):
            cid = memory.create()["id"]
            path = "/api/chats/"+cid
            turn = memory.begin(cid,"生成介绍机器学习的文档",[])
            memory.save(turn | {"status":"answered","model":"local","answer":text,"scope":""})
            blank = self.word_turn(client,path,"创建空白 Word 文档")["task"]
            done = execute(self.agent,blank)
            root = Path(memory.get(cid)["scope"])
            original = root/done["artifacts"][0]
            before = original.read_bytes()
            prompt = "将你上面生成的介绍机器学习的文本放到这个文档里"
            failed = memory.begin(cid,prompt,[])
            memory.save(failed | {"status":"error","scope":str(root),"failure":{"stage":"任务规划"},"answer":"规划失败"})
            follow = self.word_turn(client,path,prompt)
            self.assertFalse(follow.get("models"))
            self.assertEqual(follow["task"]["status"],"awaiting")
            self.assertEqual(follow["task"]["steps"][0]["args"]["body"],text)
            result = execute(self.agent,follow["task"])
            self.assertEqual(result["status"],"completed",result["message"])
            self.assertEqual(original.read_bytes(),before)
            self.assertNotEqual(done["artifacts"],result["artifacts"])
            doc = Document(root/result["artifacts"][0])
            self.assertEqual([p.style.name for p in doc.paragraphs[:3]],["Title","Heading 1","List Bullet"])
            self.assertTrue(any(r.bold for r in doc.paragraphs[2].runs))
            self.assertEqual(doc.paragraphs[-2].text,"一段正文。"*500)
            self.assertEqual(doc.paragraphs[-1].text,"结束。")

    def test_word_export_does_not_read_past_failed_replies_or_changed_workspaces(self):
        from src.vision.memory import Memory
        memory = Memory(self.agent.store)
        with self.client() as client,patch.object(self.agent.models,"request") as model:
            for case in ("workspace","empty","failed","partial","stopped","skill","prior_file"):
                with self.subTest(case=case):
                    # Empty chat drafts are private to the Memory instance that created them.
                    cid = client.post("/api/chats").json()["id"] if case=="empty" else memory.create()["id"]
                    path = "/api/chats/"+cid
                    if case!="empty":
                        memory.edit(cid,scope=str(self.root))
                        base = memory.begin(cid,"介绍深度学习",[])
                        memory.save(base | {"status":"answered","model":"local","scope":str(self.root),"answer":"历史回答"})
                        if case=="workspace":
                            folder = self.root/"另一个目录"
                            folder.mkdir()
                            memory.edit(cid,scope=str(folder))
                        else:
                            last = memory.begin(cid,"另一条回答",["输入.txt"] if case=="prior_file" else [])
                            status = {"failed":"error","stopped":"stopped"}.get(case,"answered")
                            memory.save(last | {"status":status,"model":"local","scope":str(self.root),"answer":"不能导出",
                                "partial_answer":"片段" if case=="partial" else "",
                                "skill_progress":["测试"] if case=="skill" else []})
                    result = self.word_turn(client,path,"放到Word文档里")
                    self.assertNotIn("task",result)
                    self.assertIn("请指定",result["answer"])
            model.assert_not_called()
            self.assertFalse(list(self.root.rglob("*.docx")))

    def test_explicit_plain_word_keeps_markup_and_fenced_code_is_inert(self):
        from io import BytesIO
        from docx import Document
        body = "# 原样文字\n\n**并非加粗**\n- 保留符号"
        raw,_ = documents.word_bytes("",body,False)
        self.assertEqual("\n".join(p.text for p in Document(BytesIO(raw)).paragraphs),body)
        code = chr(96)*3
        data,_ = documents.word_bytes("",f"## 例子\n{code}\n{body}\n{code}",True)
        doc = Document(BytesIO(data))
        self.assertEqual("\n".join(p.text for p in doc.paragraphs[2:-1]),body)

    def test_word_followup_rebinds_only_document_just_read(self):
        from docx import Document
        for name in ("指定","无关"):
            (self.root/(name+".txt")).write_text(name+"资料",encoding="utf8")
        with self.client() as client:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            client.post(path+"/messages",json={"prompt":"读取文档","files":["指定.txt"]}).raise_for_status()
            self.agent.worker.submit(lambda:None).result(timeout=5)
            initial = client.get(path).json()["turns"][-1]
            self.assertEqual(wait_for(self.agent,initial["task_id"],{"completed","failed"})["status"],"completed")
            next_turn = self.word_turn(client,path,"放到Word文档里")
            self.assertEqual(next_turn["files"],["指定.txt"])
            task = next_turn["task"]
            self.assertEqual([s["tool"] for s in task["steps"]],["read_document","export_report"])
            result = execute(self.agent,task)
            text = "\n".join(p.text for p in Document(self.root/result["artifacts"][0]).paragraphs)
            self.assertIn("指定资料",text)
            self.assertNotIn("无关",text)

    def test_read_word_attachment_does_not_request_export_or_leak_format(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("正文有春季项目资料 6107。")
        source = self.root/"资料.docx"
        doc.save(source)
        original = source.read_bytes()
        with self.client() as client:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            for prompt,expected in (("给我介绍一下这个word文档，直接展示在对话里面",["read_document"]),
                                    ("读取这个 Word 文档并生成 Excel 报告",["read_document","export_report"])):
                client.post(path+"/messages",json={"prompt":prompt,"files":[source.name]}).raise_for_status()
                self.agent.worker.submit(lambda:None).result(timeout=8)
                turn = client.get(path).json()["turns"][-1]
                task = wait_for(self.agent,turn["task_id"],{"completed","failed","awaiting"})
                self.assertEqual([s["tool"] for s in task["steps"]],expected)
                if len(expected)==1:
                    self.assertEqual(task["status"],"completed")
                    self.assertIn("6107",task["steps"][0]["result"]["summary"])
                    self.assertFalse(task["artifacts"])
                    self.assertEqual(list(self.root.rglob("*.docx")),[source])
                else:
                    self.assertEqual(task["status"],"awaiting")
                    self.assertEqual(task["steps"][-1]["args"]["kind"],"xlsx")
                    done = execute(self.agent,task)
                    self.assertEqual(done["status"],"completed")
                    self.assertTrue(done["steps"][-1]["verified"])
                self.assertEqual(source.read_bytes(),original)

    def test_missing_word_body_needs_clarification_instead_of_blank_file(self):
        with self.client() as client:
            path = "/api/chats/"+client.post("/api/chats").json()["id"]
            client.patch(path,json={"scope":str(self.root)}).raise_for_status()
            for prompt in ("创建一个Word文档","生成word文档","创建 Word 文档：正文：\x00"):
                turn = self.word_turn(client,path,prompt)
                self.assertNotIn("task",turn)
                self.assertIn("创建空白 Word 文档",turn["answer"])
                self.assertFalse(turn.get("models"))
            self.assertFalse(list(self.root.rglob("*.docx")))

    def test_optional_model_budget_preserves_time_for_report(self):
        from src.vision.engine import Limits
        from src.vision.model import ModelError
        self.agent.limits = Limits(timeout=30)
        self.agent.models.text = self.agent.models.text.model_copy(update={"timeout":300,"first_timeout":420})
        path = self.root/"预算.txt"
        path.write_text("读到原文后保留这段文字。",encoding="utf-8")
        task = preview(self.agent,self.root,"office",sources=[path.name],outputs=["docx"],chinese_report=True)
        def exhaust(*args,**kwargs):
            job = self.agent.jobs[task["id"]]
            job.deadline = monotonic()+2.9
            with self.assertRaisesRegex(ModelError,"剩余时间"):
                kwargs["checkpoint"]()
            job.checkpoint()
            kwargs["checkpoint"]()

        with patch.object(self.agent.models,"request",side_effect=exhaust) as model:
            done = execute(self.agent,task)
        model.assert_called_once()
        self.assertEqual(done["status"],"completed")
        self.assertIn("原文摘录",done["steps"][0]["result"]["status"])
        self.assertFalse(done["steps"][0]["verified"])
        self.assertTrue(done["steps"][-1]["verified"])
        self.assertIn("保留这段文字",processing.analyze(self.root/done["artifacts"][0])["summary"])

    def test_failed_vision_does_not_create_report(self):
        from PIL import Image
        from src.vision.model import Profile, OCRProfile
        self.agent.models.vision = Profile()
        self.agent.models.text = Profile()
        self.agent.models.ocr_profile = OCRProfile(model="off")
        Image.new("RGB",(60,60),"blue").save(self.root/"图片.png")
        plan = preview(self.agent,self.root,"auto",actions=["images","reports"],
                       sources=["图片.png"],outputs=["docx"])
        task = execute(self.agent,plan)
        self.assertEqual(task["status"],"failed")
        self.assertEqual(task["failure"]["tool"],"describe_image")
        self.assertEqual(task["steps"][1]["state"],"pending")
        self.assertFalse(task["artifacts"])

    def test_import_and_retry_after_scope_change(self):
        client = self.client()
        cid = client.post("/api/chats").json()["id"]
        path = "/api/chats/"+cid
        client.patch(path,json={"scope":str(self.root)}).raise_for_status()
        (self.root/"空.txt").touch()
        client.post(path+"/messages",json={"prompt":"读取文件","files":["空.txt"]}).raise_for_status()
        for _ in range(2):
            self.agent.worker.submit(lambda:None).result(15)
        task = client.get(path).json()["turns"][0]["task"]
        self.assertEqual(task["status"],"failed")
        client.patch(path,json={"scope":""}).raise_for_status()
        response = client.post(path+"/retry/"+task["id"])
        self.assertEqual(response.status_code,403)
        self.assertEqual(len(client.get(path).json()["turns"]),1)

    def test_missing_or_malformed_model_and_timeout(self):
        from src.vision.model import ModelHub
        hub = ModelHub()
        for payload,expected in (({"message":{"content":"半句"},"done":True,"done_reason":"length"},"length"),
                                 ({"message":{"content":""},"done":True},"empty"),
                                 ({"message":{"content":123},"done":True},"protocol"),
                                 ({"message":{"content":"not JSON"},"done":True},"structured")):
            with self.subTest(expected=expected):
                with patch.object(hub,"local_models",return_value={hub.text.name:"test"}), patch.object(
                        httpx.Client,"stream") as transport:
                    transport.return_value.__enter__.return_value = httpx.Response(200,json=payload)
                    with self.assertRaises(InferenceError) as error:
                        hub.request("text","test",schema={"type":"object"} if expected=="structured" else None)
                    self.assertEqual(error.exception.code,expected)
        with patch.object(hub,"local_models",side_effect=httpx.ReadTimeout("timeout")):
            with self.assertRaises(InferenceError) as error:
                hub.request("text","test")
            self.assertEqual(error.exception.code,"timeout")

    def test_mixed_input_candidate_binding(self):
        from src.vision.conversation import Conversation
        from src.vision.memory import Memory
        from src.vision.model import ModelError
        memory = Memory(self.agent.store)
        chat = memory.create()
        turn = memory.begin(chat["id"],"先分析图片，再总结文档",["a.png","b.txt"])
        conversation = Conversation(self.agent,memory)
        self.agent.disabled.add("describe_images")
        with patch.object(self.agent.models,"embedding_digest",side_effect=ModelError("offline")), patch.object(
                self.agent.models,"request",return_value={"actions":["images","documents"]}):
            actions,_,_ = conversation.plan_actions(turn,turn["prompt"],turn["files"],"",str(self.root),
                    ["images","documents"],self.agent.models.text,lambda:None,lambda _:None)
        self.assertEqual(actions,["images","documents"])
        tools = next(row["tools"] for row in turn["routing"] if "tools" in row)
        self.assertIn(["describe_image"],[entry["tools"] for entry in tools])

    def test_generated_expression_and_function_use_same_review_and_isolation(self):
        from src.vision.skill_studio import audit, candidate_source, execute
        from src.vision.workspace import Denied
        expression = "max(data) if data else 0"
        complete = "def run(data):\n    return "+expression
        self.assertEqual(candidate_source(complete),complete)
        self.assertEqual(audit(candidate_source(expression)),audit(complete))
        self.assertEqual(execute(candidate_source(expression),[3,7,2]),7)
        self.assertEqual(execute(candidate_source(expression),[]),0)
        for code in ("max(data)\nreturn 1","def run(data):\n    return","def run(data: list):\n    return max(data)",
                     "data.copy()","data * 3","total = 1\nreturn total","max(data); print(data)"):
            with self.subTest(code=code),self.assertRaises(Denied):
                audit(candidate_source(code))

    def test_generated_examples_keep_native_json_types_and_fixed_expected_values(self):
        from copy import deepcopy
        from src.vision.skill_studio import Proposal, Repair, SkillFailure, generation_schema, test_package
        goal = "统计列表长度，输入是一个 JSON 数组，直接返回元素个数，空数组返回 0。"
        schema = generation_schema(Proposal,goal,"expression")
        props = schema["$defs"]["Example"]["properties"]
        self.assertEqual((props["input"]["type"],props["expected"]["type"]),("array","integer"))
        self.assertEqual(list(generation_schema(Repair,goal,"expression")["properties"]),["code"])
        unrelated = generation_schema(Proposal,"处理输入并给出结果","expression")
        self.assertNotIn("type",unrelated["$defs"]["Example"]["properties"]["input"])
        checks = [{"input":[],"expected":0},{"input":["中文",None,False],"expected":3}]
        body = {"code":"def run(data):\n    return len(data)","goal":goal,"dependencies":[],"tests":checks}
        self.assertEqual(test_package(body),2)
        for name,bad in (("input","[]"),("expected","0"),("expected",False)):
            with self.subTest(name=name,bad=bad):
                invalid = deepcopy(body)
                invalid["tests"][0][name] = bad
                before = deepcopy(invalid)
                with self.assertRaises(SkillFailure) as failure:
                    test_package(invalid)
                self.assertEqual(failure.exception.category,"rules")
                self.assertIn(name,str(failure.exception))
                self.assertEqual(invalid,before)

    def test_failed_skill_dependency_and_fixed_inputs(self):
        from src.vision.skill_studio import SkillFailure, test_package
        body = {"code":"def run(data):\n    return sum(data)","dependencies":["not-installed"],
                "tests":[{"input":[1],"expected":1},{"input":[2],"expected":2}]}
        with self.assertRaises(SkillFailure) as error:
            test_package(body)
        self.assertEqual(error.exception.category,"dependency")
        body["dependencies"] = []
        body["tests"][1]["input"] = [1]
        with self.assertRaises(SkillFailure) as error:
            test_package(body)
        self.assertEqual(error.exception.category,"rules")

    def test_api_error_record_and_redaction(self):
        client = self.client()
        response = client.put("/api/settings/limits",json={"file_mib":-1,"extra":"PRIVATE_TEST_VALUE"})
        self.assertEqual(response.status_code,422)
        event = self.agent.store.events()[0]
        self.assertEqual(event["kind"],"api_error")
        self.assertIn("RequestValidationError",event["detail"])
        self.assertNotIn("PRIVATE_TEST_VALUE",event["detail"])

    def test_approval_download_and_undo(self):
        client = self.client()
        payload = {"root":str(self.root),"goal":"生成 Word","actions":["create_word"],"word_body":"验收中文"}
        task = client.post("/api/tasks",json=payload).raise_for_status().json()
        tid = task["id"]
        route = "/api/tasks/"+tid
        plan = wait_for(self.agent,tid,{"awaiting","failed"})
        self.assertEqual(plan["status"],"awaiting")
        self.assertFalse(client.get(route).json()["artifacts"])
        client.post(route+"/approve",json={"revision":plan["revision"]}).raise_for_status()
        task = wait_for(self.agent,tid,{"completed","failed"})
        self.assertEqual(task["status"],"completed")
        name = task["artifacts"][0]
        response = client.get(route+"/artifact",params={"name":name}).raise_for_status()
        self.assertEqual(response.content,(self.root/name).read_bytes())
        self.assertEqual(client.post(route+"/undo").json()["restored"],1)
        self.assertEqual(client.get(route+"/artifact",params={"name":name}).status_code,403)


    def test_embedded_images_and_tables_keep_document_order(self):
        from io import BytesIO
        from docx import Document
        from PIL import Image
        from pptx import Presentation
        from pptx.util import Inches
        from src.vision.model import ModelError

        image = BytesIO()
        Image.new("RGB",(90,45),"red").save(image,format="PNG")
        docx = self.root/"混合.docx"
        word = Document()
        word.add_paragraph("开头 BEFORE")
        word.add_picture(BytesIO(image.getvalue()))
        cells = word.add_table(rows=1,cols=2).rows[0].cells
        cells[0].text = "列名"
        cells[1].text = "42"
        word.add_paragraph("结尾 END")
        word.save(docx)

        pptx = self.root/"混合.pptx"
        deck = Presentation()
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_textbox(0,0,Inches(3),Inches(1)).text = "开头 BEFORE"
        slide.shapes.add_picture(BytesIO(image.getvalue()),0,Inches(1))
        table = slide.shapes.add_table(1,2,0,Inches(2),Inches(3),Inches(1)).table
        table.cell(0,0).text = "列名"
        table.cell(0,1).text = "42"
        slide.shapes.add_textbox(0,Inches(3),Inches(3),Inches(1)).text = "结尾 END"
        deck.save(pptx)

        def failed_ocr(_):
            raise ModelError("文字识别未返回可用内容")

        for path in (docx,pptx):
            with self.subTest(path=path.name):
                record = processing.analyze(path,recognize=failed_ocr,vision=lambda _: "红色图形 😀")
                summary = record["summary"]
                terms = ("开头 BEFORE","[视觉模型] 红色图形 😀","列名 | 42","结尾 END")
                self.assertEqual([summary.index(term) for term in terms],sorted(summary.index(term) for term in terms))
                self.assertEqual(record["coverage"]["images"],1)
                self.assertEqual(record["coverage"]["ocr_calls"],1)
                self.assertEqual(record["coverage"]["vision_calls"],1)
                self.assertEqual(record["coverage"]["recognized_images"],1)

    def test_pdf_table_geometry_and_image_order(self):
        from io import BytesIO
        from PIL import Image
        from pypdf import PdfReader, PdfWriter, Transformation
        from pypdf.generic import DecodedStreamObject, NameObject
        pdf = self.root/"底稿.pdf"
        write_pdf(pdf)
        writer = PdfWriter(clone_from=pdf)
        page = writer.pages[0]
        text = DecodedStreamObject()
        text.set_data(b"BT /F1 14 Tf 40 730 Td (TOP) Tj 0 -70 Td (ITEM) Tj 175 0 Td (42) Tj -175 -430 Td (BOTTOM) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(text)
        raster = BytesIO()
        Image.new("RGB",(100,60),"red").save(raster,"PDF")
        page.merge_transformed_page(PdfReader(raster).pages[0],Transformation().translate(40,400))
        mixed = self.root/"图文.pdf"
        with mixed.open("wb") as stream:
            writer.write(stream)
        record = processing.analyze(mixed,recognize=lambda _: [{"name":"EMBEDDED"}])
        summary = record["summary"]
        self.assertIn("ITEM | 42",summary)
        self.assertLess(summary.index("ITEM"),summary.index("EMBEDDED"))
        self.assertLess(summary.index("EMBEDDED"),summary.index("BOTTOM"))
        self.assertEqual(record["coverage"]["images"],1)

    def test_empty_document_blocks_export_and_requires_sources(self):
        from src.vision.tools import step
        with self.assertRaisesRegex(ValueError,"sources"):
            step("export_report",{"kind":"docx","target":"output.docx"},"导出")
        path = self.root/"空白.docx"
        from docx import Document
        Document().save(path)
        task = execute(self.agent,preview(self.agent,self.root,"office",sources=[path.name],outputs=["docx"]))
        self.assertEqual(task["status"],"failed")
        self.assertEqual(task["failure"]["tool"],"read_document")
        self.assertIn("文档内容识别",task["message"])
        self.assertEqual(task["steps"][1]["state"],"pending")
        self.assertFalse(task["artifacts"])
