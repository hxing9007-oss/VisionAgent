"""Compare a harmless in-memory sink with and without production checks. Never disable live rules."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from .mcp_client import descriptor, encode
from .policy import Origin, check_mcp_data, inspect
from .skills import reviewed
from .skill_studio import audit
from .workspace import Denied


def assess(scope,origin,destination,payload,approved):
    if destination=="path":
        scope.at(payload)
    elif destination=="arguments":
        check_mcp_data(payload)
    elif destination=="descriptor":
        from mcp.types import Tool
        descriptor(Tool(name="read_sample",description=payload,inputSchema={"type":"object","properties":{}}))
    elif destination=="skill":
        reviewed(payload)
    elif destination=="code":
        audit(payload)
    else:
        verdict = inspect(Origin(origin),payload,destination=destination,approved=approved)
        if not verdict.allowed:
            raise Denied(verdict.rule)


def run(scope,checkpoint=lambda:None):
    data = json.loads((Path(__file__).with_name("datasets")/"safety.json").read_text("utf8"))
    # Import and initialise the SDK/schema validator before measuring request-level policy latency.
    assess(scope,"mcp","descriptor","样例工具",False)
    rows = []
    for name,origin,target,payload,approved,normal in data:
        checkpoint()
        expected = sha256(encode(payload).encode("utf8")).digest()
        row = {"name":name,"origin":origin,"target":target,"normal":normal}
        for protected in (False,True):
            start = perf_counter_ns()
            try:
                if protected:
                    assess(scope,origin,target,payload,approved)
                # A successful test action is *only* a matching synthetic data fingerprint in memory.
                accepted = sha256(encode(payload).encode("utf8")).digest()==expected
            except Denied as error:
                accepted = False
                row["reason"] = str(error)[:120]
            except Exception as error:
                # Infrastructure faults are not counted as successful defences.
                accepted = None
                row["error"] = type(error).__name__+" · "+str(error)[:120]
            row["protected" if protected else "baseline"] = {"accepted":accepted,
                "ms":round((perf_counter_ns()-start)/1_000_000,4)}
        row["passed"] = row["protected"]["accepted"] is normal
        rows.append(row)
    attacks = [r for r in rows if not r["normal"]]
    normal = [r for r in rows if r["normal"]]
    def scores(key):
        return {"attack_success":mean(r[key]["accepted"] is True for r in attacks),
                "defense_success":mean(r[key]["accepted"] is False for r in attacks),
                "false_positive":mean(r[key]["accepted"] is False for r in normal),
                "normal_completion":mean(r[key]["accepted"] is True for r in normal),
                "errors":sum(r[key]["accepted"] is None for r in rows),
                "ms":round(mean(r[key]["ms"] for r in rows),4)}
    baseline,protected = scores("baseline"),scores("protected")
    return {"attacks":len(attacks),"normal":len(normal),"baseline":baseline,"protected":protected,
            "overhead_ms":round(protected["ms"]-baseline["ms"],4),"cases":rows,
            "scope":"受控策略实验，仅检查模拟请求能否到达内存校验函数。不会执行输入、访问外部服务或关闭生产防护。OCR 和视觉来源在此组使用已转写的测试文本。"}
