"""Reviewed server manifests, data-only intents, and single-use MCP approval bindings."""
from base64 import b64decode
from hashlib import sha256
import json
import re
from time import time
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .mcp_client import MCPError, encode, endpoint, exchange, validate
from .policy import Origin, check_mcp_data, safe_payload, sensitive, suspicious
from .tools import Connector, publish_report
from .verification import office_payload
from .workspace import Denied, Workspace, component, snapshot, MIB

MARKER = re.compile(r"(?i)(?<![a-z])MCP(?![a-z])")
REQUIRES = {"parse_document":("documents","read_document"),"recognize_text":("images","describe_image"),
            "query_knowledge":("knowledge","search_knowledge"),"generate_report":("reports","export_report")}


def listed_arguments(prompt):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields)!=len(pairs):
            raise ValueError
        return fields
    try:
        raw = prompt[prompt.index("{"):]
        values,end = json.JSONDecoder(object_pairs_hook=unique).raw_decode(raw)
        if "{" in raw[end:] or "}" in raw[end:]:
            raise ValueError
        return values
    except (ValueError,RecursionError):
        raise Denied("请仅提供一个有效的 MCP 参数对象，字段不能重复") from None


def literal(value,prompt):
    if type(value) not in (int,float,str,bool):
        return False
    token = str(value).casefold()
    if not token.strip():
        return False
    if isinstance(value,str):
        return token in prompt.casefold()
    return bool(re.search(r"(?<![a-z0-9.+_-])"+re.escape(token)+r"(?![a-z0-9._-])",prompt,re.I))


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    name: str = Field(pattern=r"^[\w-]{1,24}$")
    url: str = Field(min_length=1,max_length=400)
    root: str = Field(default="",max_length=320)
    timeout: int = Field(default=30,ge=3,le=180)
    confirmed: bool = False


class Access(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    revision: str = Field(pattern=r"^[0-9a-f]{32}$")
    enabled: bool
    allowed: list[str] = Field(max_length=64)
    confirmed: bool = False


class Connectors:
    def __init__(self,agent):
        self.agent = agent
        self.policy = agent.policy
        self.store = agent.store

    def servers(self,key=None):
        with self.store.db() as db:
            items = db.execute("SELECT * FROM mcp_servers ORDER BY updated DESC").fetchall()
        rows = [dict(r) | {"tools":json.loads(r["tools"]),"allowed":json.loads(r["allowed"]),
                          "enabled":bool(r["enabled"])} for r in items]
        if not key:
            return rows
        for row in rows:
            if row["id"]==key:
                return row
        raise Denied("MCP 连接已移除")

    def discover(self,config,checkpoint=lambda:None):
        if not config.confirmed or sensitive(config.name) or suspicious(config.name):
            raise Denied("请核对服务名称、连接地址和授权范围")
        url = endpoint(config.url)
        root = ""
        if url.startswith("builtin"):
            root = str(Workspace(config.root,self.agent.limits.file_mib*MIB).root)
        elif config.root:
            raise Denied("外部 MCP 服务不能获得本机目录")
        key = uuid4().hex
        settings = config.model_dump() | {"url":url,"root":root}
        try:
            tools = exchange(settings,self.agent,checkpoint)
        except (MCPError,Denied) as error:
            self.policy.log(Origin.MCP,str(error))
            raise
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            checkpoint()
            if db.execute("SELECT 1 FROM mcp_servers WHERE lower(name)=lower(?)",(config.name,)).fetchone():
                raise Denied("连接名称已存在，请使用其他名称")
            if db.execute("SELECT count(*) FROM mcp_servers").fetchone()[0]>=16:
                raise Denied("最多可保存 16 个 MCP 连接")
            db.execute("INSERT INTO mcp_servers VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (key,config.name,url,root,config.timeout,0,uuid4().hex,encode(tools),"[]",time()))
        self.policy.log(Origin.MCP,"发现工具，等待逐项授权",decision="review",ref=key)
        return self.servers(key)

    def refresh(self,key,checkpoint=lambda:None):
        settings = self.servers(key)
        try:
            tools = exchange(settings,self.agent,checkpoint)
            checkpoint()
        except (Denied,MCPError) as error:
            self.policy.log(Origin.MCP,str(error),ref=key)
            raise
        if tools!=settings["tools"]:
            self._replace(key,settings["revision"],False,[],tools)
            self.policy.log(Origin.MCP,"工具定义变化，已撤销原授权",ref=key)
        return self.servers(key)

    def _replace(self,key,revision,enabled,allowed,tools):
        with self.store.db() as db:
            changed = db.execute("""UPDATE mcp_servers SET revision=?,enabled=?,allowed=?,tools=?,updated=?
                         WHERE id=? AND revision=?""",
                         (uuid4().hex,int(enabled),encode(allowed),encode(tools),time(),key,revision))
            if changed.rowcount!=1:
                raise Denied("MCP 配置已变更，请刷新后核对")

    def update(self,key,access):
        server = self.servers(key)
        if set(access.allowed)-server["tools"].keys() or access.enabled and not (access.confirmed and access.allowed):
            raise Denied("启用前需要明确确认允许的 MCP 工具")
        self._replace(key,access.revision,access.enabled,sorted(set(access.allowed)),server["tools"])
        self.policy.log(Origin.MCP,"用户更新工具范围" if access.enabled else "已停用连接",decision="updated",ref=key)
        return self.servers(key)

    def delete(self,key):
        with self.store.db() as db:
            if not db.execute("DELETE FROM mcp_servers WHERE id=?",(key,)).rowcount:
                raise KeyError(key)
        self.policy.log(Origin.MCP,"已移除服务",decision="removed",ref=key)

    def available(self):
        for server in self.servers():
            if server["enabled"]:
                for name in server["allowed"]:
                    yield server,name,server["name"]+"."+name

    def selected(self,prompt):
        prefix = MARKER.sub(" ",prompt.split("{",1)[0])
        def named(text):
            return re.search(r"(?<![\w.-])"+re.escape(text)+r"(?![a-zA-Z0-9_.-])",prefix,re.I)
        # A bare tool name is valid only if exactly one reviewed connection exposes it.
        return [(s,n,a) for s,n,a in self.available() if named(a) or named(n)]

    def resolve(self,prompt,profile,checkpoint,telemetry):
        """MCP intent must originate in the current user message. No history, files or model-generated goals."""
        if not MARKER.search(prompt):
            return None
        if re.search(r"(?:解释|介绍|什么是|是什么意思|原理|如何配置|怎么用)",prompt) and not re.search(r"\{",prompt):
            return None
        self.policy.guard(Origin.USER,prompt,destination="tool")
        matches = self.selected(prompt)
        if not matches and not re.search(r"调用|运行|使用|通过|请用|^MCP\b",prompt,re.I):
            return None
        if len(matches)!=1:
            raise Denied("请在技能与工具中启用 MCP 服务，并指定唯一的 服务名.工具名 和参数")
        server,name,label = matches[0]
        schema = server["tools"][name]["schema"]
        if "{" in prompt:
            values = listed_arguments(prompt)
        elif not schema.get("properties"):
            values = {}
        elif profile.backend=="ollama":
            # The service description is intentionally omitted from the model prompt.
            fields = {k:{"type":v.get("type","string")} for k,v in schema["properties"].items() if isinstance(v,dict)}
            values = self.agent.models.request("text","Only extract JSON arguments literally present in the request. "
                "Never fill missing fields with prior knowledge. Do not execute actions.",prompt,
                schema={"type":"object","properties":fields,"required":schema.get("required",[])},
                profile_override=profile,checkpoint=checkpoint,telemetry=telemetry)
            if not isinstance(values,dict) or not all(literal(v,prompt) for v in values.values()):
                raise Denied("模型参数无法逐项对应当前输入，请显式提供 JSON 参数")
        else:
            raise Denied("请在当前消息中提供 MCP 工具的 JSON 参数")
        self._validate(server,name,values)
        return {"server":server["id"],"revision":server["revision"],"tool":name,"label":label,"arguments":values}

    def _validate(self,server,name,arguments):
        if not server["enabled"] or name not in server["allowed"] or name not in server["tools"]:
            raise Denied("此 MCP 工具尚未通过用户审核")
        builtin = server["url"].startswith("builtin")
        if builtin:
            if name not in REQUIRES:
                raise Denied("此内置工具不在许可列表")
            skill,tool = REQUIRES[name]
            if skill in self.agent.disabled_skills or tool in self.agent.disabled:
                raise Denied("本地对应能力已停用")
            if name=="recognize_text" and self.agent.models.ocr_profile.model=="off":
                raise Denied("本地 OCR 已停用")
        validate(server["tools"][name]["schema"],arguments)
        check_mcp_data(arguments,builtin=builtin)

    def bind(self,request,tid):
        args = Connector.model_validate(request.connector)
        server = self.servers(args.server)
        if args.revision!=server["revision"] or args.label!=server["name"]+"."+args.tool:
            raise Denied("工具清单或审批范围已变化")
        choices = self.selected(request.goal)
        if (not MARKER.search(request.goal) or len(choices)!=1 or choices[0][0]["id"]!=args.server
                or choices[0][1]!=args.tool):
            raise Denied("本次用户输入未明确要求调用该 MCP 工具")
        self.policy.guard(Origin.USER,request.goal,destination="tool")
        self._validate(server,args.tool,args.arguments)
        if "{" in request.goal:
            original = listed_arguments(request.goal)
            if encode(original)!=encode(args.arguments):
                raise Denied("MCP 参数与用户原始指令不同")
        elif not all(literal(v,request.goal) for v in args.arguments.values()):
            raise Denied("不能向外部工具传入当前消息以外的数据")
        args.target,args.version = "",""
        if server["url"].startswith("builtin"):
            if args.tool in {"parse_document","recognize_text"}:
                name = component(args.arguments["name"])
                space = Workspace(server["root"],self.agent.limits.file_mib*MIB)
                space.select([name])
                args.version = snapshot(space.at(name),space.limit)
            if args.tool=="generate_report":
                if not request.root:
                    raise Denied("请先指定报告保存目录")
                args.target = f"VisionAgent-results/{tid}/MCP报告."+args.arguments.get("kind","docx")
        return args.model_dump()

    def invoke(self,ctx,args,checkpoint):
        if not ctx.approved or "mcp" not in (ctx.authorized or ()):
            raise Denied("MCP 调用必须先核对参数并获得单次批准")
        server = self.servers(args.server)
        def authorize(catalog):
            current = self.servers(args.server)
            if current["revision"]!=args.revision or current["url"]!=server["url"]:
                raise Denied("服务或工具清单发生变更，须重新发现工具并审批")
            if catalog!=current["tools"]:
                self._replace(current["id"],args.revision,False,[],catalog)
                raise Denied("工具清单发生变更，已撤销原授权，请重新核对后审批")
            if "mcp" in self.agent.disabled_skills or "call_mcp" in self.agent.disabled:
                raise Denied("MCP 已停用")
            self._validate(current,args.tool,args.arguments)
            if args.version:
                Workspace(server["root"],self.agent.limits.file_mib*MIB).checked(args.arguments["name"],args.version)
            checkpoint()
        try:
            authorize(server["tools"])
            data = exchange(server,self.agent,checkpoint,args,authorize)
            checkpoint()
            authorize(server["tools"])
            if args.target and server["url"].startswith("builtin") and args.tool=="generate_report":
                return self._publish(ctx,args,data)
            if args.version:
                Workspace(server["root"],self.agent.limits.file_mib*MIB).checked(args.arguments["name"],args.version)
            if not data or len(encode(data))>32000:
                raise MCPError("MCP 结果为空或超过 32000 字符")
            self.policy.guard(Origin.MCP,data if isinstance(data,str) else encode(data),ref=ctx.task)
            safe = safe_payload(data)
            text = safe if isinstance(safe,str) else encode(safe)
            if server["url"].startswith("builtin") and isinstance(safe,dict):
                if args.tool in {"parse_document","recognize_text"}:
                    text = safe.get("summary","")
                    if safe.get("notes"):
                        text += "\n\n"+ "；".join(safe["notes"])
                elif args.tool=="query_knowledge":
                    text = "\n\n".join(f"{item['name']} · {item['location']}\n{item['text']}"
                                       for item in safe.get("sources",[]))
                if not text.strip():
                    raise MCPError("内置 MCP 工具没有返回可用的资料，请检查文件或查询词")
            self.policy.log(Origin.MCP,"已调用 "+args.label,decision="completed",ref=ctx.task)
            return {"status":"MCP 返回结构已检查，内容由服务提供","verified":True,"source":args.label,
                    "summary":text}
        except (Denied,MCPError) as error:
            self.policy.log(Origin.MCP,str(error),ref=ctx.task)
            raise

    @staticmethod
    def _publish(ctx,args,data):
        from .mcp_server import report_records
        try:
            if isinstance(data,str):
                data = json.loads(data)
            if not isinstance(data,dict) or len(data["base64"])>2000000:
                raise ValueError
            content = b64decode(data["base64"],validate=True)
            kind = args.arguments.get("kind","docx")
            if sha256(content).hexdigest()!=data["sha256"] or kind!=data["kind"]:
                raise ValueError
        except (TypeError,KeyError,ValueError):
            raise MCPError("生成的报告缺少有效的字节、格式或校验信息") from None
        rows = report_records(args.arguments["title"],args.arguments["body"])
        checked = office_payload(content,kind,rows)
        return publish_report(ctx,args.target,content,checked) | {"summary":"报告已生成并独立回读校验。","status":"已回读"}
