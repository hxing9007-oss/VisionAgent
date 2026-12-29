"""Official MCP SDK transport. No shell commands, remote references, sampling or client filesystem roots."""
import asyncio
from contextlib import AsyncExitStack
from datetime import timedelta
import json
import os
import re
import sys
from time import monotonic
from urllib.parse import urlsplit

import httpx

from .policy import redact, sensitive, suspicious
from .workspace import APP, Denied, MIB


class MCPError(ValueError):
    pass


def endpoint(value):
    if value in {"builtin","builtin+knowledge"}:
        return value
    try:
        part = urlsplit(value)
        host,port = part.hostname,part.port
        local = host in {"127.0.0.1","::1","localhost"}
        if (not host or part.username is not None or part.password is not None or part.query or part.fragment
                or part.scheme not in ({"http","https"} if local else {"https"}) or port==0
                or not re.fullmatch(r"[\w.:\-\[\]]+",part.netloc,re.ASCII)
                or not re.fullmatch(r"/[a-zA-Z0-9._~/-]*",part.path) or ".." in part.path
                or "@" in value or any(c.isspace() for c in value)):
            raise ValueError
        return value
    except ValueError:
        raise Denied("MCP 地址需为本机回环 HTTP 或 HTTPS，禁止凭证、查询串、跳转和任意启动命令") from None


def encode(value):
    try:
        return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    except (TypeError,ValueError,RecursionError):
        raise Denied("MCP 数据不是有效的 JSON") from None


def review_schema(schema,depth=0):
    # Avoid remote resolution and provider-controlled regex/recursive validation.
    if depth>10:
        raise Denied("MCP Schema 超过嵌套限制")
    if isinstance(schema,dict):
        for key,value in schema.items():
            if key in {"$ref","$dynamicRef","$recursiveRef","$id","$schema","pattern","patternProperties",
                       "contentSchema","anyOf","allOf","oneOf","if","then","else","not","dependentSchemas"}:
                raise Denied("暂不接受引用、正则或组合式 MCP Schema")
            review_schema(value,depth+1)
    elif isinstance(schema,list):
        for child in schema:
            review_schema(child,depth+1)


def descriptor(item):
    from jsonschema import Draft202012Validator, SchemaError

    name,desc,schema = item.name,item.description or "",item.inputSchema
    combined = encode([name,desc,schema,item.outputSchema])
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}",name) or len(combined)>16000 or len(desc)>1200:
        raise Denied("MCP 工具清单名称或内容超限")
    if suspicious(combined) or sensitive(combined):
        raise Denied("MCP 工具描述或参数包含不可信指令或敏感信息")
    if schema.get("type")!="object" or not isinstance(schema.get("properties",{}),dict):
        raise Denied("MCP 参数根节点必须是对象")
    review_schema(schema)
    if item.outputSchema:
        review_schema(item.outputSchema)
        try:
            Draft202012Validator.check_schema(item.outputSchema)
        except SchemaError:
            raise Denied("MCP 输出 Schema 无效") from None
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise Denied("MCP Schema 未通过 JSON Schema 检查") from None
    return {"name":name,"description":desc,"schema":schema,"output":item.outputSchema}


def validate(schema,arguments):
    from jsonschema import Draft202012Validator

    if not isinstance(arguments,dict) or len(encode(arguments))>10000:
        raise Denied("MCP 参数必须是长度不超过 10000 字符的 JSON 对象")
    if set(arguments)-set(schema.get("properties",{})):
        raise Denied("MCP 参数含未声明字段")
    error = next(Draft202012Validator(schema).iter_errors(arguments),None)
    if error:
        path = ".".join(map(str,error.path)) or "输入"
        raise Denied(f"MCP 参数 {redact(path)[:80]} 未通过校验（{error.validator}）")


class BoundedStream(httpx.AsyncByteStream):
    def __init__(self,wrapped):
        self.wrapped = wrapped

    async def __aiter__(self):
        count = 0
        async for block in self.wrapped:
            count += len(block)
            if count>2*MIB:
                raise MCPError("MCP HTTP 消息超过 2 MiB")
            yield block

    async def aclose(self):
        await self.wrapped.aclose()


async def _http_response(response):
    if response.is_redirect or response.headers.get("content-encoding","identity")!="identity":
        raise MCPError("拒绝 MCP 服务跳转或压缩响应")
    response.stream = BoundedStream(response.stream)


async def _roundtrip(config,limits,database,ocr,tool,authorize):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.client.streamable_http import streamable_http_client

    url = endpoint(config["url"])
    timeout = config["timeout"]
    async with AsyncExitStack() as stack:
        if url.startswith("builtin"):
            args = ["-B","-X","utf8","-m","src.vision.mcp_server","--root",config["root"],
                    "--file-mib",str(limits.file_mib),"--pages",str(limits.pdf_pages),
                    "--ocr-pages",str(limits.ocr_pages),"--batches",str(limits.text_batches)]
            if url=="builtin+knowledge":
                args.extend(("--database",str(database)))
            if not ocr:
                args.append("--no-ocr")
            env = {k:os.environ[k] for k in ("SystemRoot","WINDIR","SystemDrive","TEMP","TMP") if k in os.environ}
            env.update(PYTHONUTF8="1",PYTHONNOUSERSITE="1")
            spec = StdioServerParameters(command=sys.executable,args=args,cwd=APP,env=env)
            err = stack.enter_context(open(os.devnull,"w",encoding="utf-8"))
            reader,writer = await stack.enter_async_context(stdio_client(spec,errlog=err))
        else:
            client = await stack.enter_async_context(httpx.AsyncClient(timeout=timeout,trust_env=False,
                headers={"Accept-Encoding":"identity"},follow_redirects=False,event_hooks={"response":[_http_response]}))
            reader,writer,_ = await stack.enter_async_context(streamable_http_client(url,http_client=client))
        session = await stack.enter_async_context(ClientSession(reader,writer,read_timeout_seconds=timedelta(seconds=timeout)))
        await session.initialize()
        catalog = {}
        cursor = None
        for _ in range(8):
            page = await session.list_tools(cursor=cursor)
            for item in page.tools:
                spec = descriptor(item)
                if spec["name"] in catalog or len(catalog)>=64:
                    raise Denied("工具名称重复或服务超过 64 个工具")
                catalog[spec["name"]] = spec
            cursor = page.nextCursor
            if not cursor:
                break
        if cursor or not catalog:
            raise Denied("服务没有工具或工具分页超出限制")
        if not tool:
            return catalog
        authorize(catalog)
        value = await session.call_tool(tool.tool,arguments=tool.arguments)
        if value.isError:
            detail = " ".join(v.text for v in value.content if v.type=="text")
            if suspicious(detail):
                detail = "服务返回需要隔离的异常内容"
            raise MCPError("MCP 工具返回错误："+(redact(detail)[:180] or "服务未返回异常说明"))
        if value.structuredContent is not None:
            return value.structuredContent
        content = "\n".join(v.text for v in value.content if v.type=="text")
        if not content.strip():
            raise MCPError("MCP 未返回可核对的文本或结构化结果")
        return content


async def _watch(config,checkpoint,*args):
    end = monotonic()+config["timeout"]
    work = asyncio.create_task(_roundtrip(config,*args))
    try:
        while not work.done():
            checkpoint()
            if monotonic()>=end:
                raise MCPError(f"MCP 连接或执行超过 {config['timeout']} 秒，请检查服务状态")
            await asyncio.wait([work],timeout=.15)
        return work.result()
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work,return_exceptions=True)


def exchange(config,agent,checkpoint,tool=None,authorize=None):
    """A session is short-lived. Re-discover and re-check before every confirmed call."""
    checkpoint()
    started = monotonic()
    try:
        return asyncio.run(_watch(config,checkpoint,agent.limits,agent.store.path,
                                  agent.models.ocr_profile.model!="off",tool,authorize))
    except (Denied,MCPError):
        raise
    except Exception as error:
        # AnyIO can group transport shutdown failures with the original error.
        # ClientSession also wraps fail_after() in an MCP error with HTTP code 408.
        checkpoint()
        def causes(exc):
            if isinstance(exc,BaseExceptionGroup):
                for child in exc.exceptions:
                    yield from causes(child)
            else:
                yield exc
        reasons = list(causes(error))
        for cause in reasons:
            if isinstance(cause,(Denied,MCPError)) or type(cause).__name__ in {"Halt","Cancelled"}:
                raise cause from None
        codes = [getattr(getattr(c,"error",None),"code",None) for c in reasons]
        statuses = [getattr(getattr(c,"response",None),"status_code",None) for c in reasons]
        if (monotonic()-started>=config["timeout"] or any(isinstance(c,(TimeoutError,httpx.TimeoutException)) for c in reasons)
                or any(v in (408,504) for v in codes+statuses)):
            raise MCPError(f"MCP 连接或读取超时（本地上限 {config['timeout']} 秒），请检查服务") from None
        status = next(filter(None,statuses),None)
        code = next(filter(None,codes),None)
        hint = f"HTTP {status}" if status else f"MCP {code}" if code else type(reasons[0]).__name__
        raise MCPError(f"MCP 连接或协议交互失败（{hint}），请检查服务、地址和权限") from None
