"""Optional stdio MCP provider. Never starts a desktop Agent or writes caller paths."""
import argparse
from base64 import b64encode
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Literal

from mcp.server.fastmcp import FastMCP

from .documents import FORMATS, artifact_bytes, clean_xml_text
from .media import IMAGE_SUFFIXES, load_image
from .policy import Policy, redact, suspicious
from .processing import analyze
from .verification import office_payload
from .workspace import Denied, Workspace, component, snapshot


def report_records(title,body):
    title,body = (clean_xml_text(s).strip() for s in (title,body))
    if not title or not body or len(title)>120 or len(body)>8000 or suspicious(title+"\n"+body):
        raise ValueError("报告标题或正文无效")
    return [{"name":"MCP","title":title,"characters":len(body),"summary":body,"status":"已提供正文"}]


def create_server(root,database=None,*,file_mib=512,pages=250,ocr_pages=24,batches=40000,ocr=True):
    workspace = Workspace(root,file_mib*1024*1024)
    server = FastMCP("VisionAgent",log_level="ERROR")

    def source(name,formats):
        component(name)
        workspace.select([name])
        path = workspace.at(name)
        if path.suffix.lower() not in formats:
            raise Denied("不支持的文件类型")
        return path,snapshot(path,workspace.limit)

    def safe(text):
        if not text.strip() or suspicious(text):
            raise Denied("未识别到有效内容或内容需要人工审核")
        return redact(text)[:6000]

    @server.tool()
    def parse_document(name:str)->dict:
        """读取授权文件夹顶层文档并提取摘要。name 为文件名，含扩展名。"""
        path,version = source(name,FORMATS)
        with redirect_stdout(sys.stderr):
            data = analyze(path,max_pages=pages,ocr_pages=ocr_pages,max_batches=batches,
                           recognize=None if ocr else False,screen=lambda _kind,text:not suspicious(text))
        workspace.checked(name,version)
        return {"summary":safe(data["summary"]),"characters":data["characters"],"notes":data["notes"]}

    if ocr:
        @server.tool()
        def recognize_text(name:str)->dict:
            """对授权文件夹中的图片执行本地 OCR，name 为文件名。"""
            from .desktop import ocr as recognize
            path,version = source(name,IMAGE_SUFFIXES)
            with redirect_stdout(sys.stderr):
                text = "\n".join(row["name"] for row in recognize(load_image(path)))
            workspace.checked(name,version)
            return {"summary":safe(text),"characters":len(text)}

    @server.tool()
    def generate_report(title:str,body:str,kind:Literal["docx","xlsx","pptx"]="docx")->dict:
        """由标题和正文生成经回读验证的 Office 文件，仅返回字节，不写入磁盘。"""
        rows = report_records(title,body)
        content = artifact_bytes(rows,kind)
        office_payload(content,kind,rows)
        return {"kind":kind,"base64":b64encode(content).decode("ascii"),"sha256":sha256(content).hexdigest()}

    if database:
        from .knowledge import Knowledge
        from .store import Store
        if not Path(database).is_file():
            raise Denied("未找到授权的知识库")
        store = Store(database)
        index = Knowledge(SimpleNamespace(store=store,policy=Policy(store)))

        @server.tool()
        def query_knowledge(query:str,k:int=5)->dict:
            """用 BM25 查询已单独授权的本地知识库并返回来源。"""
            result = index.search(query,k,mode="bm25")
            return {"sources":[{"name":redact(row["name"]),"location":row["location"],
                                "text":safe(row["content"])} for row in result["hits"]]}
    return server


def main():
    cli = argparse.ArgumentParser(description="VisionAgent stdio MCP")
    cli.add_argument("--root",required=True)
    cli.add_argument("--database",help="仅在明确授权知识检索时传入现有数据库路径")
    cli.add_argument("--file-mib",type=int,default=512)
    cli.add_argument("--pages",type=int,default=250)
    cli.add_argument("--ocr-pages",type=int,default=24)
    cli.add_argument("--batches",type=int,default=40000)
    cli.add_argument("--no-ocr",dest="ocr",action="store_false")
    create_server(**vars(cli.parse_args())).run(transport="stdio")


if __name__=="__main__":
    main()
