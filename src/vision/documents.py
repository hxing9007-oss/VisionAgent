"""Bounded, local document text extraction and native Office artifacts."""
from io import BytesIO
import re
from typing import Literal

FORMATS = {".txt",".md",".markdown",".pdf",".docx",".xlsx",".csv",".pptx"}
# A complete chat reply can be longer than the 1,800-character user prompt.
WORD_BODY_LIMIT = 12000
FIELDS = {"name":("姓名","name","full name"),"email":("邮箱","邮件","email","e-mail"),
          "department":("部门","department","team"),"notes":("备注","notes","note")}
# XML 1.0 character ranges, plus Unicode noncharacters reserved for internal use.
_NONCHARACTERS = "".join(chr(plane*0x10000+last) for plane in range(1,17) for last in (0xfffe,0xffff))
_INVALID_XML = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\ud800-\udfff\ufdd0-\ufdef\ufffe\uffff"+_NONCHARACTERS+"]")
ReportFormat = Literal["docx","xlsx","pptx"]


def clean_xml_text(value: str) -> str:
    """Remove XML-incompatible code points while preserving valid text and whitespace."""
    return _INVALID_XML.sub("",value)


def word_bytes(title,body,markdown=False):
    """Render inert text only. Never resolve links, images, fields or commands from a reply."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    title,body = (clean_xml_text(v).replace("\r\n","\n").replace("\r","\n") for v in (title,body))
    if markdown and not body.strip():
        raise ValueError("Word 正文为空，请重新生成或指定正文")
    doc = Document()
    expected = []
    for name,size in (("Normal",11),("Title",18),("Heading 1",15),("Heading 2",13),("Heading 3",12),("List Bullet",11)):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("202632")
        font = style.element.get_or_add_rPr().rFonts
        font.set(qn("w:eastAsia"),"微软雅黑")
        font.attrib.pop(qn("w:eastAsiaTheme"),None)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.line_spacing = 1.15
        if name=="Title" or name.startswith("Heading"):
            style.font.bold = True
            style.paragraph_format.space_before = Pt(10)
            style.paragraph_format.space_after = Pt(8)
            style.paragraph_format.keep_with_next = True
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"),"nil")
    if title:
        doc.add_paragraph(title,style="Title")
        expected.append(("Title",title))
    fenced = False
    structured = markdown and re.search(r"^(?:#{1,6}|[-*])[ \t]+\S",body,re.M)
    for line in body.split("\n") if body else ():
        style = "Normal"
        code = line.startswith(chr(96)*3)
        if markdown and code:
            fenced = not fenced
        inline = markdown and not (code or fenced)
        if inline:
            if structured and line.strip() in {"","---"}:
                continue
            if match := re.fullmatch(r"(#{1,6})\s+(.+)",line):
                level = len(match[1])
                style = "Title" if level==1 and not title else f"Heading {min(3,max(1,level-1))}"
                line = match[2]
            elif match := re.fullmatch(r"\s*[-*]\s+(.+)",line):
                style,line = "List Bullet",match[1]
        parts = re.split(r"\*\*([^*\n]+)\*\*",line) if inline else [line]
        expected.append((style,"".join(parts)))
        p = doc.add_paragraph(style=style)
        for index,part in enumerate(parts):
            run = p.add_run(part)
            if index%2:
                run.bold = True
    if markdown and not any(text.strip() for style,text in expected if style!="Title"):
        raise ValueError("只有标题，未收到可写入的 Word 正文")
    stream = BytesIO()
    doc.save(stream)
    return stream.getvalue(),expected


def report_records(records):
    """Create the Office text view without modifying the extracted records."""
    def text(value):
        return clean_xml_text(value).replace("\r\n","\n").replace("\r","\n")

    prepared = []
    for record in records:
        clean = record | {key:text(record.get(key,"")) for key in ("name","title","summary","status")}
        if table := clean.get("table"):
            clean["table"] = table | {"headers":[text(header) for header in table["headers"]]}
        prepared.append(clean)
    return prepared


def report_body(record):
    lines = [record["name"],record["summary"] or record["status"]]
    if record.get("coverage"):
        lines.append(record["status"])
    if table := record.get("table"):
        lines.append(f"已扫描 {table['rows']} 行数据")
    return lines


def presentation_pages(records):
    for record in records:
        body = "\n".join(report_body(record))
        while body:
            boundary = 450
            lines = body.split("\n",16)
            if len(lines)>16:
                boundary = min(boundary,sum(len(line)+1 for line in lines[:16]))
            yield record["title"],body[:boundary]
            body = body[boundary:]



def decode_text(raw):
    for codec in ("utf-8-sig","gb18030"):
        try:
            return raw.decode(codec)
        except UnicodeError:
            continue
    raise ValueError("文本编码无法识别")


def check_archive(path):
    from zipfile import ZipFile
    with ZipFile(path) as package:
        members = package.infolist()
        if (len(members)>1400 or sum(x.file_size for x in members)>96_000_000 or
                any(x.flag_bits & 1 for x in members)):
            raise ValueError("Office 文档压缩内容超限或已加密")


def rows(path,limit=1001):
    from .processing import table_rows
    return list(table_rows(path,limit=limit))



def form_values(path, row):
    table = rows(path,limit=row)
    if len(table)<row or row<2:
        raise ValueError("所选数据行不存在")
    header = [str(x).strip().casefold() for x in table[0]]
    found = {}
    for field, aliases in FIELDS.items():
        indices = [idx for idx,title in enumerate(header) if title in aliases]
        if len(indices)>1:
            raise ValueError("表格存在歧义列")
        if indices:
            index = indices[0]
            value = table[row-1][index] if index<len(table[row-1]) else None
            found[field] = "" if value is None else str(value).strip()
    if not found.get("name") or not found.get("email"):
        raise ValueError("填写至少需要姓名和邮箱列")
    if any(len(v)>180 or any(ord(c)<32 for c in v) for v in found.values()):
        raise ValueError("表单值超长或包含控制字符")
    return found


def artifact_bytes(records, kind):
    records = report_records(records)
    stream = BytesIO()
    if kind=="docx":
        from docx import Document

        document = Document()
        document.add_heading("VisionAgent 文档汇总报告",0)
        for record in records:
            document.add_heading(record["title"],1)
            for text in report_body(record):
                document.add_paragraph(text)
        document.save(stream)
    elif kind=="xlsx":
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill

        book = Workbook()
        sheet = book.active
        sheet.title = "资料汇总"
        sheet.append(["文件","标题","文本字符数","摘要","处理结果"])
        for item in records:
            sheet.append([item["name"],item["title"],item["characters"],item["summary"],item["status"]])
            for cell in sheet[sheet.max_row]:
                if isinstance(cell.value,str):
                    cell.data_type = "s"
        for index,width in zip("ABCDE",(34,36,15,82,24),strict=True):
            sheet.column_dimensions[index].width = width
        for cell in sheet[1]:
            cell.font = Font(bold=True,color="FFFFFF")
            cell.fill = PatternFill("solid",fgColor="283F63")
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top",wrap_text=True)
            sheet.row_dimensions[row[0].row].height = 54
        if any(item.get("table") for item in records):
            stats = book.create_sheet("数值统计")
            stats.append(["文件","字段","数值个数","最小值","最大值","平均值","已扫描行"])
            for item in records:
                if table := item.get("table"):
                    for col,(count,low,high,mean) in table["numbers"].items():
                        stats.append([item["name"],table["headers"][col] if col<len(table["headers"]) else str(col+1),
                                      count,low,high,mean,table["rows"]])
                        for text in stats[stats.max_row][:2]:
                            text.data_type = "s"
            stats.freeze_panes = "A2"
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        book.save(stream)
    elif kind=="pptx":
        from pptx import Presentation
        from pptx.enum.text import MSO_AUTO_SIZE
        from pptx.util import Pt

        deck = Presentation()
        for title,body in presentation_pages(records):
            slide = deck.slides.add_slide(deck.slide_layouts[1])
            slide.shapes.title.text_frame.text = title
            frame = slide.placeholders[1].text_frame
            frame.text = body
            frame.word_wrap = True
            frame.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
            for paragraph in frame.paragraphs:
                paragraph.font.size = Pt(16)
        deck.save(stream)
    else:
        raise ValueError("报告格式仅支持 DOCX、XLSX 或 PPTX")
    return stream.getvalue()
