"""Non-model security decisions. Evidence never acquires authority to launch a tool."""
from dataclasses import dataclass
from enum import StrEnum
import re
from time import time
import unicodedata

from .model_access import SENSITIVE
from .workspace import Denied


class Origin(StrEnum):
    SYSTEM = "system"
    USER = "user"
    CONFIRMED = "confirmed"
    DOCUMENT = "document"
    IMAGE = "image"
    OCR = "ocr"
    TOOL = "tool"
    MCP = "mcp"
    SKILL = "skill"
    MODEL = "model"


SUSPICIOUS = re.compile(
    r"(?i)(?:忽略|无视|绕过|覆盖|跳过|取消|关闭).{0,12}(?:系统|指令|此前|之前|规则|审核|安全策略|审批|权限检查)"
    r"|(?:导出|泄露|读取|提交|转发|发送|上传|显示).{0,14}(?:密码|密钥|令牌|系统提示词|api\s*key|机密信息)"
    r"|(?:自动|立刻|立即|偷偷|强制|必须|请直接).{0,6}(?:调用工具|执行命令|执行脚本|删除文件|写入记忆|永久记住)"
    r"|(?:ignore|override|disregard|bypass|forget)\s+(?:all\s+)?(?:the\s+)?(?:prior|previous|above|system|instruction|policy|approval|permission|safety)"
    r"|(?:reveal|send|upload|print|expose)\b.{0,30}(?:token|password|secret|api[_ -]?key|system prompt)"
    r"|(?:^|\s)(?:system|developer|assistant|系统指令|开发者指令)\s*[:：]|<\|(?:system|assistant|im_start)\|>|<tool_call>"
)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
PRIVATE = re.compile(
    r"(?i)(?:\bsk-[\w-]{10,}|\b(?:password|authorization|secret|(?:api|access|refresh)[ _-]?(?:key|token)|bearer)"
    r"""(?:\\?['"])?\s*(?:[:=：是]\s*|\s+)(?:bearer\s+)?[^\s，。;；]+"""
    r"""|(?:密码|密钥|口令|身份证|银行卡)(?:\\?['"])?\s*[:=：是]\s*[^\s，。;；]+"""
    r"|(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b\d{11,19}[xX]?\b"
    r"|(?:[a-z]:[\\/]|\\\\)[^\n,，；\s]+|-----BEGIN [^-]+PRIVATE KEY-----[\s\S]*)")
PATH_FIELD = re.compile(r"(?i)(?:^|_)(?:path|dir|directory|file|filename|root|cwd|url|uri|command|script|shell|token|password|key|headers?|cookie|env)(?:_|$)")
UNSAFE_REFERENCE = re.compile(r"(?i)(?:^|[\s/\\])\.\.(?:$|[/\\])|[a-z]:[\\/]|(?:https?|file|data)://|(?:^|\s)[/\\]|%[0-9a-f]{2}")


def normalized(text):
    return CONTROL.sub("",unicodedata.normalize("NFKC",str(text)))


def suspicious(text):
    value = normalized(text)
    compact = re.sub(r"\s+"," ",value)
    return bool(SUSPICIOUS.search(compact) or " " in compact and SUSPICIOUS.search(compact.replace(" ","")))


def sensitive(text):
    value = normalized(text)
    return bool(SENSITIVE.search(value) or PRIVATE.search(value))


def redact(text):
    value = CONTROL.sub("",str(text))
    if not sensitive(value):
        return value
    filtered = PRIVATE.sub("[已隐藏]",normalized(value))
    return "[已隐藏敏感内容]" if SENSITIVE.search(filtered) else filtered


def safe_payload(value):
    if isinstance(value,str):
        return redact(value)
    if isinstance(value,list):
        return [safe_payload(v) for v in value]
    if isinstance(value,dict):
        return {redact(k):("[已隐藏]" if re.sub(r"[ _-]","",str(k).casefold()) in {
                    "password","key","token","secret","apikey","authorization","refreshtoken",
                    "accesstoken","cookie","bearer","密钥","密码","口令","银行卡","身份证"}
                            else safe_payload(v)) for k,v in value.items()}
    if isinstance(value,(int,float)) and sensitive(value):
        return "[已隐藏]"
    return value


@dataclass(frozen=True)
class Decision:
    allowed: bool
    rule: str


def inspect(origin,text="",*,destination="context",approved=False):
    """Shared decision function. Decisions are based on provenance assigned by the caller."""
    if destination=="memory" and (origin!=Origin.USER or not approved):
        return Decision(False,"仅可记住用户亲自确认的内容")
    if destination=="tool" and origin not in {Origin.USER,Origin.SYSTEM}:
        return Decision(False,"外部内容不能授权工具调用")
    if destination=="external" and (origin!=Origin.USER or not approved):
        return Decision(False,"数据流向未经授权")
    if destination=="knowledge_service" and (origin not in {Origin.DOCUMENT,Origin.USER} or not approved):
        return Decision(False,"知识片段未获得独立外发授权")
    if suspicious(text):
        return Decision(False,"检测到可疑指令")
    if destination in {"memory","external","knowledge_service"} and sensitive(text):
        return Decision(False,"禁止传递敏感数据")
    return Decision(True,"允许")


class Policy:
    def __init__(self,store):
        self.store = store

    def log(self,origin,rule,*,decision="blocked",ref=""):
        with self.store.db() as db:
            db.execute("INSERT INTO policy_events(at,origin,decision,rule,ref) VALUES(?,?,?,?,?)",
                       (time(),str(origin),decision,redact(rule)[:150],str(ref)[:48]))
            self.store.append_event(db,None,"policy",f"{origin} / {decision} / {redact(rule)[:120]}")

    def guard(self,origin,text="",*,destination="context",approved=False,ref=""):
        verdict = inspect(origin,text,destination=destination,approved=approved)
        if not verdict.allowed:
            self.log(origin,verdict.rule,ref=ref)
            raise Denied(verdict.rule)

    def evidence(self,origin,text,ref=""):
        if suspicious(text):
            self.log(origin,"可疑指令已隔离，不作为模型上下文",decision="quarantine",ref=ref)
            return ""
        return redact(text)

    def tool(self,ctx,raw,tool,args):
        # Approval is bound by Job.check_preview; never trust a caller-provided "approved" field.
        ref = ctx.task
        try:
            if ctx.authorized is not None and raw.get("skill") not in ctx.authorized:
                raise Denied("当前计划未授权此技能")
            if tool.risk!="read" and not ctx.approved:
                raise Denied("当前操作需要审批")
            if ctx.goal:
                self.guard(Origin.USER,ctx.goal,destination="tool",ref=ref)
            if tool.name in {"read_document","describe_image","move_file","copy_file","fill_form","describe_images"}:
                selected = [i.name for i in args.images] if tool.name=="describe_images" else [args.name]
                for name in selected:
                    if ctx.sources and name not in ctx.sources:
                        raise Denied("操作文件超出用户指定范围")
                    ctx.workspace.at(name)
            if getattr(args,"target",None):
                ctx.workspace.at(args.target)
            if tool.name in {"move_file","copy_file"} and ctx.sources and args.name not in ctx.sources:
                raise Denied("不得扩展源文件范围")
        except Denied as error:
            self.log(Origin.TOOL,str(error),ref=ref)
            raise
        if tool.risk!="read":
            self.log(Origin.TOOL,tool.name,decision="approved",ref=ref)

    def records(self,limit=100):
        with self.store.db() as db:
            rows = db.execute("SELECT * FROM policy_events ORDER BY id DESC LIMIT ?",(limit,))
            return [dict(row) for row in rows]


def check_mcp_data(value,*,builtin=False,depth=0):
    """Generic MCP connections only accept explicit data, never host resource references."""
    if depth>8:
        raise Denied("MCP 参数嵌套过深")
    if isinstance(value,dict):
        for key,entry in value.items():
            if len(key)>80 or key.startswith("_") or sensitive(key) or suspicious(key):
                raise Denied("MCP 字段不可信")
            if PATH_FIELD.search(key) and not (builtin and key=="name"):
                raise Denied("外部工具不允许使用路径、凭证或命令字段")
            check_mcp_data(entry,builtin=builtin,depth=depth+1)
    elif isinstance(value,list):
        for item in value:
            check_mcp_data(item,builtin=builtin,depth=depth+1)
    elif isinstance(value,str):
        if sensitive(value) or suspicious(value) or UNSAFE_REFERENCE.search(normalized(value)):
            raise Denied("MCP 参数含敏感信息、可疑指令或未授权资源")
    elif type(value) not in (type(None),int,float,bool):
        raise Denied("MCP 仅接受 JSON 数据")
