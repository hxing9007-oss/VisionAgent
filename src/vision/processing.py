"""Incremental local document passes and bounded summary reduction."""
from collections import deque
from contextlib import closing
from csv import reader
from itertools import islice
import math
from io import BytesIO
from posixpath import dirname, join, normpath
import re
from xml.etree.ElementTree import fromstring, iterparse
from zipfile import ZipFile
from threading import Lock

from .documents import clean_xml_text

WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
PDF_LOCK = Lock()


DRAW = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
PPT = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def package_relations(package, part):
    filename = join(dirname(part), "_rels", part.rsplit("/",1)[-1]+".rels")
    if filename not in package.namelist():
        return {}
    root = fromstring(package.read(filename))
    return {entry.attrib["Id"]:normpath(entry.attrib["Target"].lstrip("/") if entry.attrib["Target"].startswith("/")
                                      else join(dirname(part),entry.attrib["Target"]))
            for entry in root if entry.get("TargetMode")!="External"}


def package_picture(package, relations, node):
    reference = node.get(REL+"embed") or node.get(REL+"id")
    target = relations.get(reference)
    if not target or not target.startswith(("word/media/","ppt/media/")):
        raise ValueError("没有可读取的内嵌图片部件")
    from .media import load_image
    info = package.getinfo(target)
    if info.file_size>12*1024*1024:
        raise ValueError("单张内嵌图片超过 12 MiB")
    return load_image(BytesIO(package.read(info)),(1300,1000))


def paragraph_blocks(node, tag, picture=None):
    """Keep inline pictures in position and separate recognizer output from literal labels."""
    controls = {tag+"tab":"\t", tag+"br":"\n", tag+"cr":"\n"}
    pieces = []
    for child in node.iter():
        if child.tag==tag+"t":
            pieces.append(child.text or "")
        elif child.tag in controls:
            pieces.append(controls[child.tag])
        elif picture and child.tag in {DRAW+"blip","{urn:schemas-microsoft-com:vml}imagedata"}:
            if pieces:
                yield "text","".join(pieces)
                pieces.clear()
            if block := picture(child):
                yield block
    if pieces:
        yield "text","".join(pieces)


def row_blocks(row, tag, picture=None):
    pieces = []
    for col,cell in enumerate(row.findall(tag+"tc")):
        if col:
            pieces.append(" | ")
        for index,paragraph in enumerate(cell.iter(tag+"p")):
            if index:
                pieces.append(" / ")
            for kind, text in paragraph_blocks(paragraph,tag,picture):
                if kind=="text":
                    pieces.append(text)
                    continue
                if any(v.strip() for v in pieces if v not in {" | "," / "}):
                    yield "table","".join(pieces)
                pieces.clear()
                yield kind,text
    if any(v.strip() for v in pieces if v not in {" | "," / "}):
        yield "table","".join(pieces)


def docx_units(path, images=None):
    from .documents import check_archive

    check_archive(path)
    with ZipFile(path) as package, package.open("word/document.xml") as stream:
        relations = package_relations(package,"word/document.xml") if images else {}
        picture = (lambda node: images(lambda:package_picture(package,relations,node))) if images else None
        stack = []
        for event, node in iterparse(stream, events=("start","end")):
            if event=="start":
                stack.append(node)
                continue
            stack.pop()
            nested = any(parent.tag in {WORD+"p",WORD+"tr"} for parent in stack)
            if not nested:
                if node.tag==WORD+"p":
                    yield from paragraph_blocks(node,WORD,picture)
                elif node.tag==WORD+"tr":
                    yield from row_blocks(node,WORD,picture)
                if stack:
                    stack[-1].remove(node)


def pptx_units(path,images,progress,max_pages,coverage):
    from .documents import check_archive

    check_archive(path)
    with ZipFile(path) as package:
        part = "ppt/presentation.xml"
        slides_by_id = package_relations(package,part)
        root = fromstring(package.read(part))
        slides = list(root.iter(PPT+"sldId"))
        coverage.update(total=len(slides),unit="页",truncated=len(slides)>max_pages)
        for number,slide in enumerate(slides[:max_pages],1):
            part = slides_by_id[slide.get(REL+"id")]
            if not part.startswith("ppt/slides/"):
                raise ValueError("幻灯片部件路径无效")
            relations = package_relations(package,part)
            tree = fromstring(package.read(part))

            def picture(node,relations=relations):
                return images(lambda:package_picture(package,relations,node))

            def blocks(node):
                if node.tag==PPT+"pic":
                    for blip in node.iter(DRAW+"blip"):
                        if block := picture(blip):
                            yield block
                elif node.tag==DRAW+"tr":
                    yield from row_blocks(node,DRAW,picture)
                elif node.tag==DRAW+"p":
                    yield from paragraph_blocks(node,DRAW,picture)
                else:
                    for child in node:
                        yield from blocks(child)
            coverage["processed"] = number
            yield from blocks(tree)
            progress(number,len(slides),"页")


def text_units(path):
    import codecs

    with path.open("rb") as stream:
        sample = stream.read(65536)
        decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
        try:
            decoder.decode(sample,final=False)
        except UnicodeError:
            decoder = codecs.getincrementaldecoder("gb18030")("replace")
        else:
            decoder = codecs.getincrementaldecoder("utf-8-sig")("replace")
        yield decoder.decode(sample)
        while data := stream.read(65536):
            yield decoder.decode(data)
        yield decoder.decode(b"",final=True)


def table_rows(path, limit=None, columns=50):
    from .documents import check_archive

    if path.suffix.lower()==".csv":
        with path.open("rb") as peek:
            import codecs
            try:
                codecs.getincrementaldecoder("utf-8-sig")().decode(peek.read(65536),final=False)
                encoding = "utf-8-sig"
            except UnicodeError:
                encoding = "gb18030"
        with path.open(encoding=encoding,errors="replace",newline="") as stream:
            def bounded_lines():
                while line := stream.readline(1_000_001):
                    if len(line)>1_000_000:
                        raise ValueError("CSV 单行超过处理预算")
                    yield line
            yield from (row[:columns] for row in islice(reader(bounded_lines()),limit))
        return
    if path.suffix.lower()!=".xlsx":
        raise ValueError("表格须为 XLSX 或 CSV")
    from openpyxl import load_workbook

    check_archive(path)
    book = load_workbook(path,read_only=True,data_only=True,keep_links=False)
    try:
        sheet = book.worksheets[0]
        yield from islice(sheet.iter_rows(max_col=min(columns,sheet.max_column or columns),values_only=True),limit)
    finally:
        book.close()


def sheet_units(path,stop,coverage):
    from openpyxl import load_workbook
    from .documents import check_archive
    check_archive(path)
    book = load_workbook(path,read_only=True,data_only=True,keep_links=False)
    try:
        for sheet in book.worksheets:
            for line,row in enumerate(sheet.iter_rows(values_only=True,max_col=min(sheet.max_column or 128,128)),1):
                stop()
                cells = [str(v)[:2000] if v is not None else "" for v in row]
                if any(s.strip() for s in cells):
                    coverage["sheet"] = sheet.title
                    coverage["line"] = line
                    if (sheet.max_column or 0)>128 or any(len(str(v))>2000 for v in row):
                        coverage["truncated"] = True
                    yield "table"," | ".join(cells)
    finally:
        book.close()


def title_hint(path):
    """Only sample formats that support a bounded read during planning."""
    with_content = path.suffix.lower()
    if with_content in {".txt",".md"}:
        from .documents import decode_text
        with path.open("rb") as stream:
            line = stream.readline(512)
        return decode_text(line).strip("# \r\n")[:100]
    if with_content==".docx" and path.stat().st_size <= 2*1024*1024:
        stream = docx_units(path)
        try:
            return next((line[:100] for _,line in islice(stream,4) if line.strip()),"")
        finally:
            stream.close()
    return ""


def pdf_text_blocks(text_page):
    rectangles = []
    count = text_page.count_chars()
    if count>250_000:
        text = text_page.get_text_range(0,250_000)
        return [(0,0,text)], True
    total = text_page.count_rects()
    for index in range(min(total,3000)):
        left,bottom,right,top = text_page.get_rect(index)
        text = text_page.get_text_bounded(left,bottom,right,top).strip()
        if text:
            rectangles.append((top,left,right,bottom,text))
    rectangles.sort(key=lambda row:(-row[0],row[1]))
    lines = []
    for top,left,right,bottom,text in rectangles:
        if not lines or abs(top-lines[-1][0])>max(2,(top-bottom)*.4):
            lines.append((top,[(left,right,text)]))
        else:
            lines[-1][1].append((left,right,text))
    blocks = []
    for top,items in lines:
        items.sort()
        left,edge,text = items[0]
        for start,end,value in items[1:]:
            if value!=text or start>=edge:
                text += (" | " if start-edge>16 else " ")+value
            edge = max(edge,end)
        # PDF generators can encode columns as spaced text within one rectangle.
        text = re.sub(r"[^\S\r\n\t]{3,}|\t+"," | ",text)
        blocks.append((top,left,text))
    return blocks,total>3000


def pdf_units(path,stop,progress,max_pages,coverage,images):
    import pypdfium2 as pdfium
    from pypdfium2.raw import FPDF_PAGEOBJ_IMAGE

    def bitmap_image(page):
        width,height = page.get_size()
        scale = min(2.2,1800/max(1,width,height),math.sqrt(2_800_000/max(1,width*height)))
        with closing(page.render(scale=scale)) as bitmap:
            return bitmap.to_pil().convert("RGB")

    def embedded_image(obj):
        width,height = obj.get_px_size()
        if width*height>8_000_000:
            raise ValueError("PDF 内嵌图片超过 800 万像素")
        # The PDFium-owned buffer lives as long as its views. Close the PIL view after
        # conversion and let the bitmap's buffer finalizer release the foreign allocation.
        bitmap = obj.get_bitmap()
        with bitmap.to_pil() as view:
            image = view.convert("RGB")
        image.thumbnail((1300,1000))
        return image

    with PDF_LOCK, pdfium.PdfDocument(str(path)) as document:
        total = len(document)
        coverage.update(total=total,unit="页",ocr_pages=0,unreadable=0)
        for index in range(min(total,max_pages)):
            stop()
            coverage["processed"] = index+1
            with closing(document[index]) as page:
                with closing(page.get_textpage()) as text_page:
                    blocks,truncated = pdf_text_blocks(text_page)
                coverage["truncated"] |= truncated
                objects = list(islice(page.get_objects(filter=[FPDF_PAGEOBJ_IMAGE]),257))
                coverage["truncated"] |= len(objects)>256
                if not any(text.strip() for _,_,text in blocks):
                    if not objects and next(iter(page.get_objects()),None) is None:
                        # A blank page is not an image to interpret. Preserve budget for actual scans.
                        coverage["unreadable"] += 1
                        progress(index+1,total,"页")
                        continue
                    recognized = images(lambda:bitmap_image(page),count=len(objects),page=True)
                    if recognized:
                        yield recognized
                    else:
                        coverage["unreadable"] += 1
                else:
                    for obj in objects[:256]:
                        left,_,_,top = obj.get_bounds()
                        blocks.append((top,left,obj))
                    for _,_,value in sorted(blocks,key=lambda block:(-round(block[0]/4),block[1])):
                        if isinstance(value,str):
                            yield ("table" if " | " in value else "text"),value
                        elif block := images(lambda value=value:embedded_image(value)):
                            yield block
            progress(index+1,total,"页")
        if total>max_pages:
            coverage["truncated"] = True


def clip_excerpt(text,limit):
    """Keep the beginning and conclusion of a processed span within a hard budget."""
    if len(text)<=limit:
        return text
    if limit<4:
        return text[:max(0,limit)]
    head = limit*2//3
    return text[:head]+"…"+text[-(limit-head-1):]


def excerpt(batch, rich=False):
    lines = [line for line in batch.splitlines() if line.strip()]
    if not lines:
        return ""
    if rich:
        preferred = [i for i,line in enumerate(lines) if line.startswith(("[OCR]","[视觉模型]")) or " | " in line]
        selected = sorted(set(range(min(8,len(lines)))) | set(preferred[:8]) | {len(lines)-1})
        width = min(300,1800//len(selected)-1)
        return "\n".join(clip_excerpt(lines[i],width) for i in selected)
    if len(lines)==1:
        return clip_excerpt(lines[0],105)
    return "\n".join(clip_excerpt(lines[i],64) for i in sorted({0,len(lines)//2,len(lines)-1}))


def analyze(path, *, stop=lambda:None, progress=lambda *_:None, max_pages=250,
            ocr_pages=24, max_batches=4096, batch_size=4096, max_model_batches=12,
            model=None, recognize=None, vision=None, detail=lambda _:None, capture=None, screen=None):
    """Process bounded input windows and reduce each into representative excerpts."""
    suffix = path.suffix.lower()
    table = {"rows":0,"headers":[],"numbers":{}}
    def table_units():
        for index,row in enumerate(table_rows(path)):
            stop()
            if index==0:
                table["headers"] = [clean_xml_text(str(v) if v is not None else "")[:100] for v in row]
            else:
                table["rows"] += 1
                for col,value in enumerate(row):
                    if isinstance(value,bool):
                        continue
                    try:
                        n = float(value)
                    except (ValueError,TypeError,OverflowError):
                        continue
                    if not math.isfinite(n):
                        continue
                    count,low,high,mean = table["numbers"].get(col,(0,n,n,0))
                    table["numbers"][col] = count+1,min(low,n),max(high,n),mean*(count/(count+1))+n/(count+1)
            cells = [str(v)[:1000] if v is not None else "" for v in row]
            if any(clean_xml_text(cell).strip() for cell in cells):
                yield "table"," | ".join(cells)
    coverage = {"processed":0,"total":None,"unit":"批","truncated":False,"batches":0}
    coverage.update(images=0,ocr_calls=0,vision_calls=0,recognized_images=0,skipped_images=0,
                    characters=0,image_attempts=0,by_kind={})
    image_errors = []
    if recognize is None:
        from .desktop import ocr as recognize

    def pictures(load, *, count=1, page=False):
        stop()
        coverage["images"] += count
        detail(coverage)
        if coverage["image_attempts"]>=ocr_pages:
            coverage["skipped_images"] += count
            return ""
        coverage["image_attempts"] += 1
        try:
            image = load()
        except (KeyError,ValueError,OSError,RuntimeError,ImportError) as error:
            if len(image_errors)<5:
                image_errors.append(f"图片解码（{type(error).__name__}）：{error}")
            return ""
        text = ""
        method = "ocr"
        if recognize:
            coverage["ocr_calls"] += 1
            if page:
                coverage["ocr_pages"] += 1
            detail(coverage)
            try:
                text = "\n".join(row["name"] for row in recognize(image))
            except (ValueError,RuntimeError,ImportError,OSError) as error:
                if len(image_errors)<5:
                    image_errors.append(f"OCR（{type(error).__name__}）：{error}")
        if not clean_xml_text(text).strip() and vision:
            coverage["vision_calls"] += 1
            method = "vision"
            detail(coverage)
            try:
                text = vision(image)
            except (ValueError,RuntimeError,ImportError,OSError) as error:
                if len(image_errors)<5:
                    image_errors.append(f"视觉识别（{type(error).__name__}）：{error}")
        text = clean_xml_text(text).strip()[:1200]
        if text:
            coverage["recognized_images"] += 1
        elif len(image_errors)<5:
            image_errors.append("图片没有返回可用的识别内容")
        detail(coverage)
        return (method,text) if text else None

    if suffix==".pdf":
        units = pdf_units(path,stop,progress,max_pages,coverage,pictures)
    elif suffix in {".txt",".md",".markdown"}:
        units = (("text",text) for text in text_units(path))
    elif suffix==".docx":
        units = docx_units(path,pictures)
    elif suffix==".pptx":
        units = pptx_units(path,pictures,progress,max_pages,coverage)
    elif suffix==".xlsx" and capture:
        units = sheet_units(path,stop,coverage)
    elif suffix in {".csv",".xlsx"}:
        units = table_units()
    else:
        raise ValueError("不支持此文档格式")
    # Retain bounded, typed excerpts only. Never keep a whole file or image in the plan.
    first_blocks, last_blocks = {}, deque(maxlen=4)
    markers = deque()
    to_capture = deque()
    block_count = consumed = 0
    last_page = None
    first, last = [], deque(maxlen=3)
    title = ""
    pending = ""
    characters = 0
    model_count = 0
    fallback = False
    isolated = 0

    def capture_accepted(final=False):
        # Decoding and PDF/Office parsing can read ahead of the batch budget.
        # Publish a unit only after it was consumed, clipping the very last one.
        while to_capture:
            start,kind,unit,page,sheet,line = to_capture[0]
            count = consumed-start
            if count<len(unit) and not final:
                break
            to_capture.popleft()
            if count>0:
                capture(kind,unit[:count],page,sheet,line)

    def accept(batch):
        nonlocal title, characters, model_count, fallback, block_count, consumed, last_page
        stop()
        # Locations and labels are metadata, never evidence that an empty file contains text.
        characters += len(batch.strip())
        coverage["characters"] = characters
        tagged = []
        offset = 0
        while markers and markers[0][0] < consumed+len(batch):
            start,end,kind,page = markers.popleft()
            # A paragraph, OCR block or text stream may span several batches. Only sample the
            # part already processed, and keep a continuation for the next batch.
            if end>consumed+len(batch):
                markers.appendleft((consumed+len(batch),end,kind,page))
            start -= consumed
            sample = clip_excerpt(batch[start:end-consumed].strip(),200)
            if not sample:
                continue
            block_count += 1
            counts = coverage["by_kind"]
            counts[kind] = counts.get(kind,0)+1
            block = {"index":block_count,"kind":kind,"page":page,"text":sample}
            if block_count<=4 or counts[kind]==1:
                first_blocks[block_count] = block
            last_blocks.append(block)
            tagged.append(batch[offset:start])
            offset = start
            if page and page!=last_page:
                tagged.append(f"第 {page} 页\n")
                last_page = page
            if kind in {"ocr","vision"}:
                tagged.append("[OCR] " if kind=="ocr" else "[视觉模型] ")
        consumed += len(batch)
        if capture:
            capture_accepted()
        if not title and batch.strip():
            title = batch.strip().splitlines()[0].strip("# ")[:100]
        batch = "".join(tagged)+batch[offset:]
        detail(coverage)
        coverage["batches"] += 1
        if suffix not in {".pdf",".pptx"}:
            coverage["processed"] = coverage["batches"]
            progress(coverage["processed"],None,"批")
        summary = excerpt(batch,rich=suffix in {".docx",".pdf",".pptx"})
        if summary and model and not fallback and model_count<max_model_batches:
            try:
                refined = model(batch)
                if refined:
                    summary += "（本地模型摘要：" + clean_xml_text(refined)[:100] + "）"
                model_count += 1
            except ValueError as error:
                fallback = getattr(error,"code",type(error).__name__)
        if summary:
            if len(first)<3:
                first.append(summary)
            else:
                last.append(summary)
    try:
        for kind, raw in units:
            stop()
            unit = clean_xml_text(raw)
            if not unit:
                continue
            if coverage["batches"]>=max_batches:
                coverage["truncated"] = True
                break
            page = coverage["processed"] if coverage["unit"]=="页" else None
            if screen and not screen(kind,unit):
                isolated += 1
                continue
            if capture:
                to_capture.append((consumed+len(pending),kind,unit,page,coverage.get("sheet"),coverage.get("line")))
            if value := unit.lstrip():
                end = consumed+len(pending)+len(unit)
                markers.append((end-len(value),end,kind,page))
            pending += unit if suffix in {".txt",".md",".markdown"} else unit+"\n"
            while len(pending)>=batch_size and coverage["batches"]<max_batches:
                boundary = pending.rfind("\n",batch_size//2,batch_size+1)
                boundary = boundary+1 if boundary>=0 else batch_size
                accept(pending[:boundary])
                pending = pending[boundary:]
            if pending and coverage["batches"]>=max_batches:
                coverage["truncated"] = True
                break
        if pending and coverage["batches"]<max_batches:
            accept(pending)
        if capture:
            capture_accepted(final=True)
    finally:
        units.close()
    flags = image_errors[:]
    if isolated:
        flags.append(f"已隔离 {isolated} 个含可疑指令的内容块")
    if coverage["skipped_images"]:
        flags.append(f"{coverage['skipped_images']} 张图片超过识别预算")
    if coverage["truncated"]:
        flags.append("达到资源预算，仅汇总已处理部分")
    if coverage.get("unreadable"):
        flags.append(f"{coverage['unreadable']} 页无可用文字（扫描或 OCR 预算不足）")
    if fallback:
        flags.append(f"本地摘要失败（{fallback}），已切换到本地摘录")
    if model and model_count==max_model_batches and coverage["batches"]>model_count:
        flags.append("其余批次采用本地摘录")
    first_blocks.update((block["index"],block) for block in last_blocks)
    context = [first_blocks[index] for index in sorted(first_blocks)]
    summaries = first+list(last)
    budget = (2000-len(summaries)+1)//max(1,len(summaries))
    summary = "\n".join(clip_excerpt(s,budget) for s in summaries)
    # A one-line file or standalone OCR result has no distinct document heading.
    if title==summary.strip() or context and context[0]["kind"]!="text":
        title = ""
    return {"name":path.name,"title":title or path.stem,"characters":characters,"context":context,
            "summary":summary,"coverage":coverage,
            "model_batches":model_count,"notes":flags,"table":table if table["headers"] else None}
