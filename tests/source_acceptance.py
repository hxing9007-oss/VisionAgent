"""Cross-format retrieval assessment. Ground truth is independent of the returned chunk IDs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

from src.vision.benchmarks import average, ranking
from src.vision.engine import Agent, public_error
from src.vision.knowledge import Knowledge
from src.vision.model import Profile
from src.vision.store import Store
from src.vision.workspace import Workspace, plain

# All inputs describe a fictional community centre. Labels are fixed before indexing.
# A matching filename alone is insufficient when a department has multiple revisions.
SLIDES = "场馆排期.pptx"
BOOK = "物资清单.xlsx"
SCAN = "入场凭证.pdf"
TERMS = "使用约定.docx"
NEWS = "通知.md"
GUIDE = "接待记录.txt"
SNACKS = "餐食.csv"
CASES = (
    ("春季陶艺体验课安排在哪个教室", [(SLIDES,"白瓷教室",1)]),
    ("秋季陶艺体验课改到哪里", [(SLIDES,"竹影教室",3)]),
    ("版画体验课有多少个席位", [(SLIDES,"26 个席位",2)]),
    ("北库编号 NX084 的展示架库存是多少", [(BOOK,"671",("北库",85))]),
    ("南库编号 SX084 的展示架库存是多少", [(BOOK,"439",("南库",85))]),
    ("北库 NX012 的物品数量", [(BOOK,"318",("北库",13))]),
    ("夏令营最迟提前几天退订", [(TERMS,"提前九天",None)]),
    ("冬令营交还门卡的押金是多少", [(TERMS,"165 元",None)]),
    ("节日临时开放的咨询处在哪里", [(NEWS,"银杏廊",None)]),
    ("如何为听力不便的访客预约手语陪同", [(GUIDE,"白鹭服务台",None)]),
    ("清茶套餐的标价是多少", [(SNACKS,"43",None)]),
    ("找出编号 BETA 的入场凭证号码", [(SCAN,"8612",2)]),
    ("GAMMA PASS number", [(SCAN,"4973",3)]),
    ("比较春季陶艺体验课教室和节日临时咨询处的位置",
        [(SLIDES,"白瓷教室",1),(NEWS,"银杏廊",None)]),
    ("对比北库 NX084 展示架的数量和清茶套餐标价",
        [(BOOK,"671",("北库",85)),(SNACKS,"43",None)]),
    ("分别查找冬令营门卡押金和手语陪同的预约地点",
        [(TERMS,"165 元",None),(GUIDE,"白鹭服务台",None)]),
    ("北库编号 NX093 的展示架库存是多少", [(BOOK,"NX093 | 展示架 | 113",("北库",94))]),
)


def fixtures(root):
    deck = Presentation()
    for title,body in (("春季陶艺体验课","白瓷教室，18 个席位"),("版画体验课","墨池教室，26 个席位"),
                       ("秋季陶艺体验课","竹影教室，24 个席位")):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    deck.save(root/SLIDES)

    book = Workbook()
    book.active.title = "北库"
    book.create_sheet("南库")
    for sheet,prefix in zip(book.worksheets,("N","S"),strict=True):
        sheet.append(["分区","货品编号","物资","库存件数"])
        for i in range(1,97):
            key = f"{prefix}X{i:03}"
            amount = {"NX084":671,"SX084":439,"NX012":318}.get(key,20+i)
            sheet.append([sheet.title,key,("展示架","插线板","遮阳伞")[i%3],amount])
    book.save(root/BOOK)
    book.close()

    agreement = Document()
    agreement.add_heading("活动预约和退订",0)
    agreement.add_paragraph("夏令营最迟提前九天办理退订，冬令营最迟提前七天办理。")
    table = agreement.add_table(rows=2,cols=2)
    for row,(name,price) in enumerate((("冬令营门卡押金","165 元"),("夏令营门卡押金","120 元"))):
        table.cell(row,0).text = name
        table.cell(row,1).text = price
    agreement.save(root/TERMS)
    (root/NEWS).write_text("# 节日临时开放安排\n咨询处设在银杏廊，储物柜设在前厅。","utf8")
    filler = "".join(f"值班记录第 {i} 期，核对志愿者签到和访客手册，下班前清点物品。\n" for i in range(1,54))
    (root/GUIDE).write_text(filler+"听力不便的访客可以前往白鹭服务台预约手语陪同。\n"+filler,"utf8")
    (root/SNACKS).write_text("项目,标价\n清茶套餐,43\n咖啡套餐,58\n","utf8")
    images = []
    font = ImageFont.truetype("arial.ttf",68)
    for label in ("ALPHA PASS 1205","BETA PASS 8612","GAMMA PASS 4973"):
        image = Image.new("RGB",(1100,240),"white")
        ImageDraw.Draw(image).text((70,65),label,font=font,fill="black")
        images.append(image)
    images[0].save(root/SCAN,"PDF",save_all=True,append_images=images[1:])


def supports(hit,expected):
    file,token,where = expected
    if hit["name"]!=file or token not in hit["content"]:
        return False
    if isinstance(where,tuple):
        interval = re.fullmatch(r"(.+) 第 (\d+)–(\d+) 行",hit["location"])
        return bool(interval and interval[1]==where[0] and int(interval[2])<=where[1]<=int(interval[3]))
    if where is not None:
        return hit["location"]==f"第 {where} 页" and (file!=SCAN or hit["kind"]=="ocr")
    return bool(hit["location"])


def delivered(index,question,expected):
    """Verify what would be written into a report, separately from raw Top-K results."""
    # Keep local vector search active. No generative model can paraphrase the target value.
    data = index.answer(question,3,Profile(),lambda:None,None)
    parts = re.split(r"^\[(\d+)\] [^\n]+\n",data["summary"],flags=re.MULTILINE)
    quoted = {int(i):text.strip() for i,text in zip(parts[1::2],parts[2::2],strict=True)}
    excerpts = [{"name":item["name"],"location":item["location"],"kind":item["kind"],
                 "content":quoted.get(item["index"],"")} for item in data["citations"]]
    missing = [entry[0] for entry in expected if not any(supports(hit,entry) for hit in excerpts)]
    return {"status":data["status"],"excerpt":data["summary"],"missing":missing,"complete":not missing}


def evaluate(agent,root):
    start = perf_counter()
    space = Workspace(root)
    documents = []
    for file in sorted(root.iterdir()):
        stats = agent.knowledge.ingest(space,file.name)
        documents.append({k:stats[k] for k in ("name","new_vectors","chunks","blocked","notes")})
    # Cold read of the SQLite-backed index; this cannot reuse ingest's in-memory FAISS object.
    index = Knowledge(agent)
    rows = []
    for question,expected in CASES:
        tick = perf_counter()
        try:
            result = index.search(question,3,"rrf",cache_query=True)
            hits = result["hits"]
            notes = result["notes"]
            channels = result["channels"]
        except Exception as exc:
            hits,notes,channels = [],[public_error(exc)],[]
        elapsed = (perf_counter()-tick)*1000
        try:
            answer = delivered(index,question,expected)
        except Exception as exc:
            answer = {"complete":False,"error":public_error(exc)}
        files = [name for name,_,_ in expected]
        names = [h["name"] for h in hits]
        evidence = [h["name"] if any(supports(h,x) for x in expected) else "" for h in hits]
        observed = [{k:h[k] for k in ("name","location","kind","content")} for h in hits]
        rows.append(dict(query=question,expected=expected,actual=observed,channels=channels,notes=notes,
                         files=ranking(names,files,3),evidence=ranking(evidence,files,3),
                         all_supported=all(file in evidence for file in files),delivery=answer,ms=round(elapsed,3)))
    metrics = {key:{m:average(r[key][m] for r in rows) for m in ("recall","mrr","ndcg")}
               for key in ("files","evidence")}
    return dict(version=2,k=3,created=datetime.now(timezone.utc).isoformat(),documents=documents,
        elapsed_seconds=round(perf_counter()-start,3),queries=len(rows),mean_ms=average(r["ms"] for r in rows),
        fully_supported=sum(r["all_supported"] for r in rows),fully_delivered=sum(r["delivery"]["complete"] for r in rows),
        metrics=metrics,
        channel_counts=dict(Counter(c for r in rows for c in r["channels"])),cases=rows,
        usage=agent.store.usage(),inference_attempts=agent.store.inference_attempts())


def main():
    cli = argparse.ArgumentParser(description="核对混合检索的文件、页码、工作表行号和原文证据")
    cli.add_argument("--output",type=Path,required=True)
    path = cli.parse_args().output.absolute()
    plain(path)
    if path.suffix.lower()!=".json" or path.exists() or not path.parent.is_dir():
        cli.error("请指定现有目录中的新 JSON 文件")
    with TemporaryDirectory(prefix="visionagent-sources-") as temp:
        root = Path(temp)/"测试资料"
        root.mkdir()
        fixtures(root)
        agent = Agent(Store(Path(temp)/"isolated.sqlite3"))
        try:
            report = evaluate(agent,root)
        finally:
            agent.close()
            agent.worker.shutdown(wait=True,cancel_futures=True)
    with path.open("x",encoding="utf8") as stream:
        json.dump(report,stream,ensure_ascii=False,allow_nan=False,indent=2)
    saved = json.loads(path.read_text("utf8"))
    if len(saved["cases"])!=len(CASES) or saved["metrics"]!=report["metrics"]:
        raise ValueError("报告回读不一致")
    fields = ("queries","fully_supported","fully_delivered","metrics","channel_counts","elapsed_seconds")
    print(json.dumps({k:saved[k] for k in fields}))
    if saved["channel_counts"].get("embedding")!=len(CASES) or any(not r["new_vectors"] for r in saved["documents"]):
        raise SystemExit("部分查询或资料缺少向量，详见报告中的实际通道和提示")


if __name__=="__main__":
    main()
