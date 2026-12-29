"""Bounded role selection using local telemetry, explicit grants and per-request sensitivity."""
from dataclasses import dataclass
import re

from .model import Profile
from .policy import Origin, inspect


@dataclass(frozen=True)
class Route:
    role: str
    profile: Profile
    reason: str
    score: float


def external_allowed(prompt):
    return bool(inspect(Origin.USER,prompt,destination="external",approved=True).allowed and not
                re.search(r"(?i)(?:[\\/][^ \n]+|\.(?:pdf|docx?|xlsx?|pptx?|csv|md|txt|png|jpeg|jpg)\b)",prompt))


def routes(agent,prompt,selection,*,private=False,planning=False):
    hub = agent.models
    base = hub.main(selection)
    if selection not in ("","auto") or base.backend=="off":
        return [Route("text",base,"沿用手动选择或停用配置",0)]
    complex_query = bool(planning or len(prompt)>=360 or
                         re.search(r"比较|推理|证明|推导|多步|详细分析|分析.{0,12}原因|差异|架构设计|综合评估|分别|对比",prompt))
    allow = not private and external_allowed(prompt)
    options = []
    usage = {(r["model"],r["backend"],r["role"]):r for r in agent.store.usage()}
    profiles = [("text",base),("expert",hub.expert)]
    if base.backend=="openai":
        profiles.append(("text",hub.main("qwen3:1.7b")))
    seen = set()
    for role,profile in profiles:
        identity = profile.backend,profile.base,profile.name
        if identity in seen or profile.backend=="off":
            continue
        remote = profile.backend=="openai"
        if remote and (not allow or not hub.granted(role,profile)):
            continue
        seen.add(identity)
        metrics = usage.get((profile.name,profile.backend,role),{})
        count = metrics.get("calls",0)
        latency = metrics.get("mean_ms") or 0
        failure_rate = (count-metrics.get("successes",0))/(count+2)
        # Explicit model roles are a user's capability preference. Do not guess based on a model name.
        score = (1.4 if complex_query else -1.5) if role=="expert" else 0
        if base.backend=="openai" and not remote and role=="text":
            score -= 1.6
        if planning and remote:
            score -= 4
        if remote and profile.input_usd_per_m is not None and profile.output_usd_per_m is not None:
            score -= min(1.5,(profile.input_usd_per_m*len(prompt)+profile.output_usd_per_m*profile.tokens)/10000)
        score -= min(1.2,latency/25000)+failure_rate*3
        if len(prompt)+profile.tokens+300>profile.context_tokens:
            score -= 1
        details = ["复杂请求" if complex_query else "常规请求","增强模型" if role=="expert" else "主模型"]
        details.append("本机处理" if not remote else "已授权外部服务")
        if count:
            details.append(f"历史平均 {round(latency)} ms，{metrics['successes']}/{count} 次成功")
        if remote and profile.input_usd_per_m is not None:
            details.append("已计入配置单价")
        options.append(Route(role,profile," · ".join(details),score))
    ordered = sorted(options,key=lambda o:-o.score)
    return ordered[:3]
