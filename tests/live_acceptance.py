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
        _,answer = self.ask("请只回答这个算式的结果，六加七等于多少？")
        self.assertRegex(answer,"13|十三")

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

    def test_window(self):
        session = self.client.post("/api/window/open").raise_for_status().json()["session"]
        self.ask("识别当前窗口",expected=["observe_window"],window=session)
        self.ask("选择窗口帮助菜单",expected=["control_window"],window=session)


if __name__=="__main__":
    unittest.main(verbosity=2)
