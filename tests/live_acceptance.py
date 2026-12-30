"""Explicit Windows acceptance run with local models and a disposable, authenticated app."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import json
import unittest

from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from src.vision.api import make_app
from src.vision.engine import Agent
from src.vision.processing import analyze
from src.vision.store import Store


class LiveAcceptance(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="vision-accept-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"业务验收"
        self.root.mkdir()
        self.agent = Agent(Store(Path(temp.name)/"data.sqlite3"))
        self.addCleanup(self.agent.worker.shutdown,wait=True)
        self.client = TestClient(make_app(self.agent,key="acceptance"),base_url="http://localhost",
                                 headers={"Authorization":"Bearer acceptance"})
        self.client.__enter__()
        self.addCleanup(self.client.__exit__,None,None,None)
        self.path = "/api/chats/"+self.client.post("/api/chats").json()["id"]
        self.client.patch(self.path,json={"scope":str(self.root)}).raise_for_status()
        self.image = Image.new("RGB",(720,360),"white")
        draw = ImageDraw.Draw(self.image)
        draw.rectangle((50,30,260,190),fill="red")
        draw.text((45,215),"VISION 2026",fill="black",font=ImageFont.truetype("arial.ttf",70))
        self.image.save(self.root/"图一.png")
        Image.new("RGB",(300,300),"blue").save(self.root/"蓝色.png")

    def ask(self,prompt,files=(),expected=(),window=""):
        started = monotonic()
        self.client.post(self.path+"/messages",json={"prompt":prompt,"files":list(files),
                         "window_session":window}).raise_for_status()
        approved = False
        while monotonic()-started<390:
            turn = self.client.get(self.path).json()["turns"][-1]
            task = turn.get("task",{})
            status = task.get("status",turn["status"])
            if status=="awaiting" and not approved:
                self.assertEqual([s["tool"] for s in task["steps"]],list(expected))
                self.client.post("/api/tasks/"+task["id"]+"/approve",json={"revision":task["revision"]}).raise_for_status()
                approved = True
            if status in {"failed","cancelled","error","completed","answered","stopped"}:
                break
            sleep(.12)
        tools = [s["tool"] for s in task.get("steps",[])]
        models = [m for m in turn.get("models",[])+task.get("models",[]) if m["status"]!="running"]
        result = turn.get("answer") or " ".join(s["result"].get("summary","") for s in task.get("steps",[])
                                      if isinstance(s.get("result"),dict) and s["result"].get("summary"))
        print(json.dumps({"prompt":prompt,"files":files,"tools":tools,"models":models,"status":status,
              "message":task.get("message"),"output":result[:500] if "list_desktop_apps" not in tools else "应用清单已回读","seconds":round(monotonic()-started,2)},
              ensure_ascii=False),flush=True)
        self.assertEqual(status,"completed" if expected else "answered",task.get("message",result))
        self.assertEqual(tools,list(expected))
        return turn,result

    def test_hybrid_function_call_loop(self):
        """A successful deterministic fallback cannot count as a successful model loop."""
        files = ["计划.txt","副本.txt"]
        evidence = "蓝色季度项目预算 2345 元。临时演示资料。"
        for name in files:
            (self.root/name).write_text(evidence,encoding="utf-8")
        turn,_ = self.ask("先查找重复文件，再阅读文档并生成 Word 报告",files,
                          ["find_duplicates","read_document","read_document","export_report"])
        candidates = next(e["tools"] for e in turn["routing"] if "tools" in e)
        self.assertEqual({k for c in candidates for k in c["ranks"]},{"keyword","bm25","embedding"})
        self.assertTrue(any(m["role"]=="embedding" and m["status"]=="completed" for m in turn["models"]))
        task = turn["task"]
        selections = [s["selection"] for s in sorted(task["steps"],key=lambda s:s["sequence"])]
        print("function_call",json.dumps(selections,ensure_ascii=False),flush=True)
        self.assertEqual([s["via"] for s in selections],["function_call"]*4)
        self.assertEqual([s["feedback"] for s in selections],[False,True,True,True])
        self.assertEqual(task["steps"][0]["result"],[files])
        paragraphs = [p.text for p in Document(self.root/task["artifacts"][0]).paragraphs]
        self.assertEqual(paragraphs.count(evidence),2)
        for name in files:
            self.assertIn(name,paragraphs)
            self.assertEqual((self.root/name).read_text(encoding="utf-8"),evidence)

    def test_mixed_slides_to_verified_word(self):
        from pptx import Presentation
        from pptx.util import Inches
        deck = Presentation()
        one = deck.slides.add_slide(deck.slide_layouts[6])
        one.shapes.add_textbox(0,0,Inches(6),Inches(1)).text = "第一页的会议记录"
        table = one.shapes.add_table(1,2,0,Inches(2),Inches(4),Inches(1)).table
        table.cell(0,0).text,table.cell(0,1).text = "计划","456"
        two = deck.slides.add_slide(deck.slide_layouts[6])
        two.shapes.add_picture(str(self.root/"图一.png"),0,0)
        deck.save(self.root/"讨论.pptx")
        turn,_ = self.ask("阅读文档并生成 Word 报告",["讨论.pptx"],["read_document","export_report"])
        task = turn["task"]
        coverage = task["steps"][0]["result"]["coverage"]
        self.assertEqual(coverage["processed"],2)
        self.assertEqual(coverage["by_kind"],{"text":1,"table":1,"ocr":1})
        text = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        self.assertLess(text.index("第一页的会议记录"),text.index("计划 | 456"))
        self.assertLess(text.index("计划 | 456"),text.index("2026"))
        self.assertTrue(task["steps"][-1]["verified"])

    def test_embedded_docx_image_and_followup(self):
        doc = Document()
        doc.add_picture(str(self.root/"图一.png"))
        path = self.root/"截图记录.docx"
        doc.save(path)
        original = path.read_bytes()
        turn,_ = self.ask("分析这份文档里的图片，给我生成一份 Word 报告。",[path.name],
                          ["read_document","export_report"])
        task = turn["task"]
        coverage = task["steps"][0]["result"]["coverage"]
        self.assertEqual(coverage["by_kind"],{"ocr":1})
        self.assertEqual(coverage["recognized_images"],1)
        self.assertEqual(coverage["vision_calls"],0)
        text = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        self.assertIn("2026",text)
        self.assertTrue(task["steps"][-1]["verified"])
        turn,answer = self.ask("再提取刚才文档中的图片文字",expected=["read_document"])
        self.assertEqual(turn["files"],[path.name])
        self.assertIn("2026",answer)
        self.assertEqual(path.read_bytes(),original)

    def test_text(self):
        turn,answer = self.ask("请只回答这个算式的结果，六加七等于多少？")
        self.assertRegex(answer,"13|十三")
        model = turn["models"][-1]
        self.assertEqual(model["status"],"completed")
        self.assertLessEqual(0,model["first_response_ms"])
        self.assertLessEqual(model["first_response_ms"],model["first_text_ms"])
        self.assertLessEqual(model["first_text_ms"],model["ms"])
        followup,_ = self.ask("生成文档",expected=["write_word"])
        task = followup["task"]
        self.assertFalse(followup.get("models") or task.get("models"))
        self.assertTrue(task["steps"][0]["verified"])
        report = Document(self.root/task["artifacts"][0])
        self.assertEqual("\n".join(p.text for p in report.paragraphs),answer)

    def test_topic_to_word_without_input_files(self):
        """The model writes the article. File instructions must not become a Word tutorial."""
        unrelated = self.root/"无关材料.txt"
        unrelated.write_text("Unrelated sample 91346",encoding="utf8")
        for prompt in ("生成ai知识放到word文档里","生成介绍ai的文档","生成介绍ai的word文档",
                       "介绍transformer生成文档"):
            with self.subTest(prompt=prompt):
                turn,_ = self.ask(prompt,expected=["write_word"])
                calls = [m for m in turn["models"] if m["status"]!="running"]
                self.assertEqual([m["role"] for m in calls],["text"])
                self.assertEqual(calls[0]["status"],"completed")
                self.assertFalse(turn["files"])
                task = turn["task"]
                self.assertTrue(task["steps"][0]["verified"])
                self.assertEqual(len(task["artifacts"]),1)
                doc = Document(self.root/task["artifacts"][0])
                text = "\n".join(p.text for p in doc.paragraphs)
                self.assertGreater(len(text),80)
                self.assertNotRegex(text,r"(?i)word|91346|生成文档")
                if "transformer" in prompt:
                    self.assertIn("自注意力",text)
                else:
                    self.assertIn("人工智能",text)
                print("Word 已核对",len(text),"字符",text[:55],flush=True)

    def test_complete_ai_reply_to_word(self):
        _,answer = self.ask("介绍一下人工智能的定义和两个生活中的应用。请用中文纯文本，不用标题或列表。")
        self.assertIn("人工智能",answer)
        follow,_ = self.ask("放到word文档里",expected=["write_word"])
        task = follow["task"]
        self.assertFalse(follow.get("models") or task.get("models"))
        self.assertEqual(task["steps"][0]["args"]["body"],answer)
        self.assertTrue(task["steps"][0]["verified"])
        text = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        self.assertIn("人工智能",text)
        self.assertGreater(len(text),80)

    def test_plain_topic_in_granted_workspace_then_export(self):
        turn,answer = self.ask("生成 AI 知识，用两段话讲解人工智能的定义与应用")
        self.assertEqual(turn["route"],"直接回答")
        self.assertNotIn("task",turn)
        self.assertIn("人工智能",answer)
        follow,_ = self.ask("生成word文档",expected=["write_word"])
        self.assertFalse(follow.get("models"))
        step = follow["task"]["steps"][0]
        self.assertEqual(step["args"]["body"],answer)
        self.assertTrue(step["verified"])
        doc = Document(self.root/follow["task"]["artifacts"][0])
        self.assertIn("人工智能","\n".join(p.text for p in doc.paragraphs))

    def test_image_only(self):
        _,answer = self.ask("",["图一.png"],["describe_image"])
        self.assertRegex(answer,"红|2026|VISION")

    def test_image_report(self):
        turn,answer = self.ask("分析这张图片，给我生成一份 Word 报告。",["图一.png"],["describe_image","export_report"])
        self.assertRegex(answer,"红|2026|VISION")
        doc = Document(self.root/turn["task"]["artifacts"][0])
        self.assertIn(answer,[p.text for p in doc.paragraphs])

    def test_multi_images(self):
        _,answer = self.ask("两张图片的主要颜色分别是什么？",["图一.png","蓝色.png"],["describe_images"])
        self.assertIn("蓝",answer)

    def test_scan_ocr(self):
        path = self.root/"扫描页.pdf"
        self.image.save(path,"PDF",resolution=100)
        report = analyze(path)
        print("OCR",report["summary"],flush=True)
        self.assertEqual(report["coverage"]["ocr_pages"],1)
        self.assertIn("2026",report["summary"])
        self.assertEqual(report["coverage"]["unreadable"],0)

    def test_document(self):
        (self.root/"记录.txt").write_text("会议确定每月五日检查水质。项目负责人为陈老师。",encoding="utf-8")
        turn,_ = self.ask("总结附件并生成中文 Word、Excel 和 PPT 报告",["记录.txt"],
                          ["read_document","export_report","export_report","export_report"])
        task = turn["task"]
        self.assertEqual({Path(path).suffix for path in task["artifacts"]},{".docx",".xlsx",".pptx"})
        self.assertTrue(all(s["verified"] for s in task["steps"]))
        text = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        self.assertIn("水质",text)

    def test_report_queue_outlasts_task_and_profile_limits(self):
        from concurrent.futures import ThreadPoolExecutor
        self.client.put("/api/settings/limits",json={"timeout":10}).raise_for_status()
        self.client.put("/api/settings/model/text",json={"backend":"ollama","name":"qwen3:1.7b",
            "timeout":3,"first_timeout":3}).raise_for_status()
        source = self.root/"会议.txt"
        original = "项目负责人陈老师将在每月五日组织例行水质检查，并提交检测数据。"
        source.write_text(original,encoding="utf-8")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.agent.models.lock:
                pending = pool.submit(self.ask,"总结附件并生成中文 Word 报告",[source.name],
                                      ["read_document","export_report"])
                start = monotonic()
                while monotonic()-start<10:
                    with self.agent.lock:
                        waiting = any(job.model_started is not None for job in self.agent.jobs.values())
                    if waiting or pending.done():
                        break
                    sleep(.04)
                self.assertTrue(waiting)
                sleep(10.25)
                self.assertFalse(pending.done())
            turn,_ = pending.result()
        task = turn["task"]
        self.assertGreater(task["elapsed"],10)
        self.assertEqual([m["status"] for m in task["models"]],["running","completed"])
        self.assertTrue(all(step["verified"] for step in task["steps"]))
        text = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        self.assertIn(original,text)
        self.assertIn("原文摘录（供核对）",text)
        self.assertEqual(source.read_text(encoding="utf-8"),original)

    def test_generated_skill(self):
        turn,_ = self.ask("创建技能：求和，输入是整数数组，返回所有元素之和，空数组返回0。")
        url = "/api/skill-drafts/"+turn["skill_draft"]
        draft = self.client.get(url).json()
        self.assertTrue(draft["ready"],draft["attempts"][-1].get("error"))
        self.assertGreaterEqual(draft["sandbox_steps"],2)
        self.assertFalse(self.agent.personal.list())
        skill = self.client.post(url+"/approve",json={"revision":draft["revision"]}).raise_for_status().json()
        self.ask("测试技能 "+skill["id"])
        _,answer = self.ask("运行技能 "+skill["id"]+"：[7,11,19]")
        self.assertEqual(json.loads(answer),37)

    def test_desktop_list(self):
        turn,_ = self.ask("列出当前桌面已打开的应用",expected=["list_desktop_apps"])
        self.assertIsInstance(turn["task"]["steps"][0]["result"]["applications"],list)

    def test_embedding_deduplicates_batch_without_reordering(self):
        logs = []
        result = self.agent.models.embed(["春季植树","车站末班车","春季植树"],lambda:None,logs.append)
        self.assertEqual(len(result),3)
        self.assertEqual(result[0],result[2])
        self.assertIsNot(result[0],result[2])
        self.assertNotEqual(result[0],result[1])
        ended = [item for item in logs if item["status"]=="completed"]
        self.assertEqual([(d["requested_inputs"],d["inputs"]) for d in ended],[(3,2)])
        self.assertEqual(sum(r["calls"] for r in self.agent.store.usage()),1)

    def test_knowledge_report_and_vector_cache(self):
        from src.vision.workspace import Workspace
        from src.vision.knowledge import Knowledge
        space = Workspace(self.root)
        for name,amount in (("第甲组.md",42),("第乙组.txt",25)):
            (self.root/name).write_text(f"风筝项目预算为 {amount} 万元。",encoding="utf8")
            entry = self.agent.knowledge.ingest(space,name)
            self.assertEqual(entry["new_vectors"],1)
        self.assertEqual(self.agent.knowledge.ingest(space,"第甲组.md")["status"],"unchanged")
        self.agent.knowledge = Knowledge(self.agent)
        replay = self.agent.knowledge.search("风筝预算",mode="embedding")
        self.assertEqual(len(replay["hits"]),2)
        count = self.agent.store.usage()[0]["calls"]
        self.agent.knowledge.search("风筝预算",mode="embedding")
        self.assertEqual(self.agent.store.usage()[0]["calls"],count)
        turn,_ = self.ask("请对比知识库中甲组和乙组的风筝项目预算，并生成 Word 报告",
                          expected=["search_knowledge","export_report"])
        task = turn["task"]
        result = task["steps"][0]["result"]
        self.assertEqual(set(result["retrieval"]["channels"]),{"embedding","keyword","bm25"})
        self.assertEqual({r["name"] for r in result["citations"]},{"第甲组.md","第乙组.txt"})
        content = "\n".join(p.text for p in Document(self.root/task["artifacts"][0]).paragraphs)
        for token in ("42","25","第甲组.md","第乙组.txt","片段 1"):
            self.assertIn(token,content)
        self.assertNotIn("无法生成",content)

    def test_local_fallback_and_grant(self):
        self.client.put("/api/settings/model/text",json={"backend":"ollama","name":"missing-for-acceptance:0"}).raise_for_status()
        self.client.put("/api/settings/model/expert",json={"backend":"ollama","name":"qwen2.5:3b"}).raise_for_status()
        turn,answer = self.ask("请问 12 加 5 等于多少？只给出数字。")
        self.assertEqual(turn["model"],"qwen2.5:3b")
        self.assertIn("17",answer)
        self.assertTrue(any(r["state"]=="failed" for r in turn["routing"]))
        self.assertTrue(all(m.get("backend","ollama")=="ollama" for m in turn["models"]))

    def test_partial_vector_update_and_snapshot_recovery(self):
        from pptx import Presentation
        from pptx.util import Inches
        from src.vision.knowledge import Knowledge
        from src.vision.workspace import Workspace
        scope=Workspace(self.root)
        index=self.agent.knowledge
        name="分组安排.pptx"
        def write(last):
            presentation=Presentation()
            for text in ("周一海星社团开会。","周二讲解植物的种类。",last):
                slide=presentation.slides.add_slide(presentation.slide_layouts[6])
                slide.shapes.add_textbox(Inches(1),Inches(1),Inches(7),Inches(2)).text=text
            presentation.save(self.root/name)
        write("周三举行旧年会。")
        first=index.ingest(scope,name)
        self.assertEqual(first["new_vectors"],3)
        write("周五举行麦田展览。")
        changed=index.ingest(scope,name)
        self.assertEqual(changed["id"],first["id"])
        self.assertEqual(changed["new_vectors"],1)
        self.assertEqual(index.search("麦田展览",mode="embedding")["hits"][0]["location"],"第 3 页")
        with self.agent.store.db() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM kb_vectors").fetchone()[0],3)
            db.execute("UPDATE kb_snapshot SET digest='invalid-checksum'")
        reloaded=Knowledge(self.agent)
        self.assertEqual(reloaded.search("麦田展览",mode="embedding")["hits"][0]["location"],"第 3 页")
        with self.agent.store.db() as db:
            self.assertNotEqual(db.execute("SELECT digest FROM kb_snapshot").fetchone()[0],"invalid-checksum")
        reloaded.remove(first["id"])
        self.assertFalse(index.search("麦田展览")["hits"])
        with self.agent.store.db() as db:
            for table in ("kb_chunks","kb_vectors","kb_snapshot"):
                self.assertEqual(db.execute("SELECT count(*) FROM "+table).fetchone()[0],0)

    def test_real_rerank_and_capabilities(self):
        from src.vision.model import ModelError
        from src.vision.workspace import Workspace
        route="/api/settings/model/"
        self.client.put(route+"embedding",json={"backend":"ollama","name":"qwen3:1.7b"}).raise_for_status()
        with self.assertRaisesRegex(ModelError,"向量能力"):
            self.agent.models.embedding_digest()
        self.client.put(route+"embedding",json={"backend":"off"}).raise_for_status()
        self.client.put(route+"rerank",json={"backend":"ollama","name":"qwen2.5:3b",
                        "temperature":0,"tokens":128}).raise_for_status()
        space=Workspace(self.root)
        for label,record in (("交通","春季公共汽车发车时间为早上八点。"),("社团","春季社团成员参加活动。")):
            name=label+".txt"
            (self.root/name).write_text(record,encoding="utf8")
            self.agent.knowledge.ingest(space,name)
        found=self.client.post("/api/knowledge/search",json={"query":"春季公共汽车发车时间","k":2}).raise_for_status().json()
        self.assertTrue(any(m["status"]=="completed" and m["role"]=="rerank" for m in found["models"]),found["notes"])
        self.assertEqual(found["rerank"],"qwen2.5:3b",found["notes"])
        self.assertEqual(found["hits"][0]["name"],"交通.txt")
        self.assertEqual({h["name"] for h in found["hits"]},{"交通.txt","社团.txt"})

    def test_long_term_local_recall(self):
        entry = self.client.post("/api/memory",json={"text":"我最喜欢的颜色是蓝色。","kind":"preference","confirmed":True}).raise_for_status().json()
        turn,text = self.ask("请根据我的偏好告诉我，我最喜欢什么颜色？")
        self.assertEqual(turn["recalled"],[entry["id"]])
        self.assertIn("蓝",text)
        self.assertTrue(self.client.get("/api/memory").json()["items"][0]["indexed"])
        self.client.delete("/api/memory/"+entry["id"]).raise_for_status()
        self.assertEqual(self.agent.recall.recall("我喜欢什么颜色",lambda:None,None),[])

    def test_window(self):
        self.assertEqual(self.client.post("/api/visual",json={"ocr":False}).status_code,403)
        session = self.client.post("/api/window/open").raise_for_status().json()["session"]
        payload={"window_session":session,"ocr":False}
        shot=self.client.post("/api/visual",json=payload).raise_for_status().json()
        self.assertTrue(shot["image"].startswith("data:image/png;base64,"))
        self.assertTrue(shot["elements"])
        self.ask("识别当前窗口",expected=["observe_window"],window=session)
        self.ask("选择窗口帮助菜单",expected=["control_window"],window=session)
        self.client.post("/api/window/close").raise_for_status()
        self.assertEqual(self.client.post("/api/visual",json=payload).status_code,403)


if __name__=="__main__":
    unittest.main(verbosity=2)
