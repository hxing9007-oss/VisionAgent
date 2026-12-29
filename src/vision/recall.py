"""Confirmed, private long-term memory and bounded projections of the current chat."""
from hashlib import sha256
import json
from time import time
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from .knowledge import packed, unit_vector
from .model import ModelError
from .policy import Origin, redact, sensitive, suspicious
from .retrieval import normalize, tokens
from .workspace import Denied


class MemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    text: str = Field(min_length=1,max_length=500)
    kind: Literal["preference","fact","experience"] = "fact"
    confirmed: bool = False
    days: int = Field(default=0,ge=0,le=3650)


class Recall:
    def __init__(self,agent):
        self.agent = agent
        self.store = agent.store
        self.enabled = self.store.preferences().get("recall_enabled",True)
        self.cleanup()

    def cleanup(self):
        with self.store.db() as db:
            return db.execute("DELETE FROM memories WHERE expires IS NOT NULL AND expires<=?",(time(),)).rowcount

    def switch(self,enabled):
        self.store.prefer("recall_enabled",enabled)
        self.enabled = enabled
        if not enabled:
            with self.store.db() as db:
                db.execute("DELETE FROM conversation_summaries")

    def items(self):
        self.cleanup()
        with self.store.db() as db:
            return [dict(r) for r in db.execute("""SELECT id,kind,text,source,created,updated,expires,
                vector IS NOT NULL AS [indexed] FROM memories ORDER BY updated DESC""")]

    def save(self,entry,key=None,*,source="confirmed"):
        if not self.enabled:
            raise Denied("已关闭长期记忆")
        text = entry.text.strip()
        self.agent.policy.guard(Origin.USER,text,destination="memory",approved=entry.confirmed)
        if not text:
            raise ValueError("记忆不能为空")
        normalized = "".join(normalize(text).split())
        if not normalized:
            raise ValueError("记忆需要可用的文字")
        fingerprint = sha256(normalized.encode("utf8")).hexdigest()
        now = time()
        expires = now+entry.days*86400 if entry.days else None
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if not self.enabled:
                raise Denied("已关闭长期记忆")
            previous = db.execute("SELECT id FROM memories WHERE fingerprint=?",(fingerprint,)).fetchone()
            if key and not db.execute("SELECT 1 FROM memories WHERE id=?",(key,)).fetchone():
                raise KeyError(key)
            if previous and key and key!=previous[0]:
                raise ValueError("已有相同记忆")
            if not key and not previous and db.execute("SELECT count(*) FROM memories").fetchone()[0]>=500:
                raise ValueError("最多保留 500 条长期记忆，请先清理旧记录")
            identity = key or (previous[0] if previous else uuid4().hex)
            db.execute("""INSERT INTO memories VALUES(?,?,?,?,?,?,?,?,NULL,NULL) ON CONFLICT(id)
                DO UPDATE SET kind=excluded.kind,text=excluded.text,source=excluded.source,
                fingerprint=excluded.fingerprint,expires=excluded.expires,updated=excluded.updated,
                model=NULL,vector=NULL""",(identity,entry.kind,text,fingerprint,source,now,now,expires))
            self.store.append_event(db,None,"memory","已确认长期记忆 "+identity)
        return {"id":identity,"deduplicated":bool(previous)}

    def experience(self,task,confirmed):
        if task["status"]!="completed" or not task["steps"] or not all(s.get("verified") for s in task["steps"]):
            raise Denied("仅能保存已验证成功的任务经验")
        # Persist a local template of tool IDs, never instructions or free text from a tool.
        tools = list(dict.fromkeys(s["tool"] for s in task["steps"]))
        if any(t not in self.agent.tools or t=="call_mcp" for t in tools):
            raise Denied("外部工具输出不能写入经验")
        text = "已核对的流程："+" → ".join(self.agent.tools[t].explanation for t in tools)
        return self.save(MemoryInput(kind="experience",text=text,confirmed=confirmed),source="verified_task")

    def delete(self,key):
        with self.store.db() as db:
            if not db.execute("DELETE FROM memories WHERE id=?",(key,)).rowcount:
                raise KeyError(key)

    def recall(self,prompt,checkpoint,telemetry):
        if not self.enabled or suspicious(prompt) or sensitive(prompt):
            return []
        with self.store.db() as db:
            rows = [dict(r) for r in db.execute("""SELECT * FROM memories
                 WHERE expires IS NULL OR expires>? ORDER BY updated DESC""",(time(),))]
        if not rows:
            return []
        words = set(tokens(prompt))
        hub = self.agent.models
        query = None
        model = None
        if hub.embedding.backend=="ollama":
            try:
                model = json.dumps(hub.embedding_digest(checkpoint))
                pending = [row for row in rows if row["model"]!=model or not row["vector"]][:16]
                vectors = hub.embed([prompt[:500],*(r["text"] for r in pending)],checkpoint,telemetry)
                query = unit_vector(vectors[0])
                for item,vector in zip(pending,vectors[1:],strict=True):
                    item.update(model=model,vector=packed(vector))
                if pending:
                    with self.store.db() as db:
                        db.executemany("UPDATE memories SET model=?,vector=? WHERE id=? AND updated=?",
                            ((model,r["vector"],r["id"],r["updated"]) for r in pending))
            except ModelError:
                query = None
        ranked = []
        for row in rows:
            if sensitive(row["text"]) or suspicious(row["text"]):
                continue
            match = {t for t in words.intersection(tokens(row["text"])) if len(t)>1 or t.isascii()}
            cosine = 0.0
            if query is not None and row["model"]==model and len(row["vector"] or b"")==query.size*4:
                cosine = float(query @ np.frombuffer(row["vector"],dtype="<f4"))
            preference = row["kind"]=="preference"
            if match or cosine>=.54 or preference:
                score = min(len(match)/3,1)+cosine+(.25 if preference else 0)
                ranked.append((score,row))
        if not self.enabled:
            return []
        latest = {r["id"]:r["updated"] for r in self.items()}
        return [{"id":row["id"],"type":row["kind"],"text":row["text"][:280]} for _,row in
                sorted(ranked,key=lambda pair:-pair[0]) if latest.get(row["id"])==row["updated"]][:3]

    def project(self,chat,prompt,profile,task_data,checkpoint,telemetry):
        if not self.enabled or profile.backend!="ollama":
            return prompt,[]
        memories = self.recall(prompt,checkpoint,telemetry)
        if not self.enabled:
            return prompt,[]
        history,topics = [],[]
        valid = [t for t in chat["turns"] if t["status"] in {"answered","task"} and
                 t.get("scope","")==chat.get("scope","") and not t.get("skill_progress")
                 and not suspicious(t["prompt"]) and not sensitive(t["prompt"])]
        for prior in valid[:-6][-16:]:
            # Summary intentionally stores topics only, not unverified assistant statements.
            topic = redact(prior["prompt"])[:50]
            if topic not in topics:
                topics.append(topic)
        summary = " / ".join(topics)[-480:]
        if summary:
            with self.store.db() as db:
                db.execute("BEGIN IMMEDIATE")
                if not self.enabled:
                    return prompt,[]
                db.execute("INSERT OR REPLACE INTO conversation_summaries VALUES(?,?,?)",
                           (chat["id"],valid[-7]["id"],summary))
        for turn in valid[-6:]:
            task = task_data(turn)
            reply = turn.get("answer","")
            if task:
                reply = {"status":task["status"],"tools":[s["tool"] for s in task["steps"][:8]],
                         "verified":sum(bool(s.get("verified")) for s in task["steps"])}
                if task["status"]=="completed":
                    excerpts = [redact(s["result"]["summary"])[:200] for s in task["steps"]
                                if isinstance(s.get("result"),dict) and s["result"].get("summary")
                                and s["tool"]!="call_mcp" and not suspicious(s["result"]["summary"])]
                    if excerpts:
                        reply["untrusted_evidence"] = excerpts[:2]
            elif suspicious(reply):
                continue
            else:
                reply = redact(reply)[:700]
            if reply:
                history.append({"user":turn["prompt"][:320],"reply":reply})
        size = min(4200,max(0,profile.context_tokens-profile.tokens-300-len(prompt)))
        context = {}
        for key,val in (("confirmed_notes",[{k:v for k,v in m.items() if k!="id"} for m in memories]),
                        ("history",history),("topics",summary)):
            while val and len(json.dumps(context | {key:val},ensure_ascii=False))>size:
                val = val[1:] if key=="history" else val[:-1] if isinstance(val,list) else ""
            if val:
                context[key] = val
        if not self.enabled or not context:
            return prompt,[]
        return json.dumps(context | {"current":prompt},ensure_ascii=False),[
            m["id"] for m in memories[:len(context.get("confirmed_notes",[]))]]
