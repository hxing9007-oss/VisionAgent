"""Persist Windows user-bound API keys and enforce external model grants."""
import base64
import ctypes
from ctypes import wintypes
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .workspace import Denied

SENSITIVE = re.compile(
    r"(?i)(?:\bbearer\s+\S+|(?:api[_ -]?key|password|secret|authorization|bearer|"
    r"(?:access|refresh)[_ -]?token|身份证|银行卡|密码|密钥)"
    r"(?:\\?[\"'])?\s*[:=：是]\s*\S+|\bsk-[\w-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY|"
    r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b\d{11,19}[xX]?\b|[A-Z]:[\\/]|\\\\[^\\]+\\)"
)


class Grant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: bool = False
    vision: bool = False
    coding: bool = False
    embedding: bool = False
    rerank: bool = False
    expert: bool = False
    knowledge: bool = False
    image_root: str = Field(default="",max_length=300)


class Blob(ctypes.Structure):
    _fields_ = [("size",wintypes.DWORD),("data",ctypes.POINTER(ctypes.c_ubyte))]


def crypt_key(value,protect):
    """Use Windows DPAPI for the current user. No plaintext credential is persisted."""
    if not value:
        return ""
    raw = value.encode("utf-8") if protect else base64.b64decode(value,validate=True)
    source = (ctypes.c_ubyte*len(raw)).from_buffer_copy(raw)
    inbound = Blob(len(raw),source)
    outbound = Blob()
    function = ctypes.windll.crypt32.CryptProtectData if protect else ctypes.windll.crypt32.CryptUnprotectData
    if not function(ctypes.byref(inbound),None,None,None,None,1,ctypes.byref(outbound)):
        raise Denied("Windows 无法处理此 API 密钥，请重新输入")
    try:
        result = ctypes.string_at(outbound.data,outbound.size)
        return base64.b64encode(result).decode("ascii") if protect else result.decode("utf-8")
    finally:
        ctypes.windll.kernel32.LocalFree(outbound.data)


def grant_binding(profile):
    return [profile.base.rstrip("/"),profile.name]


def check_prompt(text):
    if SENSITIVE.search(text):
        raise Denied("检测到可能的敏感信息或本机路径，已阻止发送到外部模型")


def vision_scope(grants,root):
    allowed = grants.get("image_root")
    return bool(allowed and root and Path(root).resolve()==Path(allowed))
