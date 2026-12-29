"""Independent postconditions for registered operations."""
from io import BytesIO
from zipfile import BadZipFile, ZipFile
from lxml.etree import XMLSyntaxError

from .documents import presentation_pages, report_body, report_records

from .workspace import Conflict, fingerprint


def tool_result(step,result,ctx,previous_records):
    """Validate tool-specific postconditions before a step is marked done or returned to a model."""
    name,args = step["tool"],step["args"]
    if name in {"list_files","find_duplicates"}:
        if not isinstance(result,list):
            raise ValueError(f"{name} 未返回清单")
        if name=="list_files" and not all(isinstance(item,dict) and isinstance(item.get("name"),str)
                                          and type(item.get("bytes")) is int and item["bytes"]>=0 for item in result):
            raise ValueError("文件清单缺少名称或大小")
        if name=="find_duplicates" and not all(isinstance(group,list) and len(group)>1
                                                and all(isinstance(item,str) for item in group) for group in result):
            raise ValueError("重复文件分组无效")
        return True
    if not isinstance(result,dict):
        raise ValueError(f"{name} 未返回结构化结果")
    if name=="fill_form":
        if (result.get("saved") is not True or type(result.get("verified")) is not int
                or result["verified"]<2 or result["verified"]!=len(result.get("fields",[]))):
            raise ValueError("填写结果与回读字段不一致")
        return True
    verified = result.get("verified")
    if type(verified) is not bool:
        raise ValueError(f"{name} 缺少有效的验证标记")
    if name in {"call_mcp","search_knowledge"}:
        if not result.get("summary") or not verified or len(ctx.records)!=previous_records+1:
            raise ValueError("检索或外部工具未返回有效资料")
        if name=="search_knowledge":
            if not result.get("citations"):
                raise ValueError("检索没有返回来源，无法验证")
            for index,item in enumerate(result["citations"],1):
                if item["index"]!=index or not all(item.get(k) for k in ("name","location","excerpt","document")):
                    raise ValueError("检索来源缺少文件、位置或原文")
        elif args.get("target") and (result.get("file")!=args["target"] or args["target"] not in ctx.artifacts
                or not ctx.workspace.at(args["target"]).is_file()):
            raise ValueError("MCP 报告未通过本地发布校验")
        return True
    if name in {"describe_image","describe_images"}:
        if not result.get("summary") or result.get("vision_outcome") not in {"understood","ocr_only"}:
            raise ValueError("视觉模型没有返回可用识别结果")
        if result["vision_outcome"]=="ocr_only" or not ctx.collect_image_report:
            return False
    if name in {"read_document","describe_image","describe_images"}:
        if len(ctx.records)!=previous_records+1:
            raise ValueError("没有生成与当前来源对应的上下文记录")
        record = ctx.records[-1]
        expected = [img["name"] for img in args["images"]] if "images" in args else [args["name"]]
        if (record.get("sources",[record["name"]])!=expected or not record.get("summary","").strip()
                or not record.get("characters") or result.get("characters",record["characters"])!=record["characters"]):
            raise ValueError("来源、字符数或识别内容与当前步骤不一致")
        return verified and name=="read_document" and not record.get("notes")
    if name=="observe_window":
        if not result.get("summary"):
            raise ValueError("授权窗口没有可用的观察结果")
        return verified
    if not verified:
        raise ValueError(f"{name} 未通过执行结果验证")
    if name in {"write_word","export_report","copy_file","move_file"}:
        target = args["target"]
        if result.get("file")!=target or not ctx.workspace.at(target).is_file():
            raise ValueError("目标文件不存在或与计划不一致")
        if name in {"write_word","export_report"} and target not in ctx.artifacts:
            raise ValueError("成果未通过发布校验")
    if name=="list_desktop_apps" and not isinstance(result.get("applications"),list):
        raise ValueError("应用清单格式无效")
    if name=="control_window" and not result.get("message"):
        raise ValueError("缺少窗口操作反馈")
    return True


def office_payload(content,kind,records):
    try:
        with ZipFile(BytesIO(content)) as package:
            if package.testzip() is not None:
                raise Conflict("报告 ZIP 部件的校验和不匹配")
        return office_content(content,kind,report_records(records))
    except (BadZipFile,XMLSyntaxError,KeyError,AttributeError,TypeError,IndexError,ValueError) as error:
        if isinstance(error,Conflict):
            raise
        raise Conflict(f"{kind.upper()} 报告无法重新打开或内容结构不完整") from error


def office_content(content,kind,records):
    if kind=="pptx":
        from pptx import Presentation

        deck = Presentation(BytesIO(content))
        actual = [(slide.shapes.title.text_frame.text,slide.placeholders[1].text_frame.text) for slide in deck.slides]
        if actual!=list(presentation_pages(records)):
            raise Conflict("PPT 成果的页数、标题或正文与任务记录不符")
        return {"kind":"PowerPoint","records":len(records),"slides":len(actual),"verified":True}
    if kind=="docx":
        from docx import Document

        parsed = Document(BytesIO(content))
        expected = ["VisionAgent 文档汇总报告"]
        for record in records:
            expected.extend([record["title"],*report_body(record)])
        if [p.text for p in parsed.paragraphs]!=expected:
            raise Conflict("Word 成果的标题、条目或摘要与任务记录不符")
        return {"kind":"Word","records":len(records),"verified":True}
    from openpyxl import load_workbook

    workbook = load_workbook(BytesIO(content),read_only=True,data_only=False)
    try:
        rows = list(workbook.active.values)
        expected = [(r["name"],r["title"],r["characters"],r["summary"],r["status"]) for r in records]
        if not rows or rows[0]!=("文件","标题","文本字符数","摘要","处理结果") or [
                tuple("" if v is None else v for v in row) for row in rows[1:]]!=expected:
            raise Conflict("Excel 成果的字段、行数或数据与处理结果不符")
        stats = [
            (r["name"], r["table"]["headers"][col] if col<len(r["table"]["headers"]) else str(col+1),
             count,low,high,mean,r["table"]["rows"])
            for r in records if r.get("table")
            for col,(count,low,high,mean) in r["table"]["numbers"].items()
        ]
        if any(r.get("table") for r in records):
            stats_rows = list(workbook["数值统计"].values)
            if not stats_rows or stats_rows[0]!=("文件","字段","数值个数","最小值","最大值","平均值","已扫描行"):
                raise Conflict("Excel 数值统计字段不符")
            actual = [tuple("" if value is None else value for value in row) for row in stats_rows[1:]]
            from math import isclose
            if len(actual)!=len(stats) or any(
                not all(isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) if isinstance(b,float) and isinstance(a,(int,float))
                        else a==b for a,b in zip(row,want,strict=True))
                for row,want in zip(actual,stats)
            ):
                raise Conflict("Excel 数值统计与分批累计结果不符")
        return {"kind":"Excel","records":len(expected),"stat_rows":len(stats),"verified":True}
    finally:
        workbook.close()


def file_transfer(workspace,source,target,digest,operation,stop):
    src,dst = workspace.at(source),workspace.at(target)
    exists = src.exists()
    if exists != (operation=="copy") or fingerprint(dst,stop,workspace.limit)!=digest:
        raise Conflict("目标内容或源文件状态未通过校验")
    if exists and fingerprint(src,stop,workspace.limit)!=digest:
        raise Conflict("复制期间源文件发生变化")
    return {"verified":True,"source_before":True,"source_after":exists,"target_after":True}
