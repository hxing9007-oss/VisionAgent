"""Conversation history stored in the same SQLite database as execution."""
import json
from threading import RLock
from time import time
from uuid import uuid4

from .workspace import Denied


class Memory:
    def __init__(self,store):
        self.store = store
        self.drafts = {}
        self.lock = RLock()
        with store.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, updated REAL NOT NULL, scope TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY, chat TEXT NOT NULL, created REAL NOT NULL, body TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS turns_by_chat ON turns(chat,created);
            """)
            # Recover a clean history state after an interrupted model call.
            for row in db.execute("SELECT id,body FROM turns WHERE json_extract(body,'$.status')='thinking'").fetchall():
                body = json.loads(row["body"])
                body.update(status="error",answer="上次会话中断，请重新发送。")
                db.execute("UPDATE turns SET body=? WHERE id=?",(json.dumps(body,ensure_ascii=False),row["id"]))
            # Associate pre-conversation tasks once without modifying their undo records.
            if not db.execute("SELECT 1 FROM preferences WHERE name='history_migrated'").fetchone():
                rows = db.execute("SELECT id,updated,body FROM tasks ORDER BY updated").fetchall()
                if rows:
                    cid = uuid4().hex
                    db.execute("INSERT INTO chats VALUES (?,?,?,?)",(cid,"早期任务记录",time(),""))
                    for task in rows:
                        data = json.loads(task["body"])
                        tid = uuid4().hex
                        body = {"id":tid,"chat":cid,"prompt":data["title"],"status":"task",
                                "task_id":task["id"],"files":[]}
                        db.execute("INSERT INTO turns VALUES (?,?,?,?)",
                                   (tid,cid,task["updated"],json.dumps(body,ensure_ascii=False)))
                db.execute("INSERT INTO preferences VALUES ('history_migrated','true')")

    def list(self,query=""):
        with self.store.db() as db:
            if query:
                rows = db.execute("""SELECT id,title,updated FROM chats
                    WHERE EXISTS (SELECT 1 FROM turns WHERE turns.chat=chats.id) AND (instr(lower(title),lower(?))>0 OR EXISTS (
                        SELECT 1 FROM turns WHERE turns.chat=chats.id AND
                        instr(lower(json_extract(turns.body,'$.prompt')),lower(?))>0
                    )) ORDER BY updated DESC LIMIT 150""",(query,query))
            else:
                rows = db.execute("SELECT id,title,updated FROM chats WHERE EXISTS (SELECT 1 FROM turns WHERE turns.chat=chats.id) ORDER BY updated DESC LIMIT 150")
            return [dict(r) for r in rows]

    def ids(self):
        with self.store.db() as db:
            return [row[0] for row in db.execute("SELECT id FROM chats")]

    def create(self):
        cid = uuid4().hex
        with self.lock:
            if len(self.drafts)>=100:
                self.drafts.pop(next(iter(self.drafts)))
            self.drafts[cid] = {"id":cid,"title":"新会话","updated":time(),"scope":"","turns":[]}
            return dict(self.drafts[cid])

    def get(self,cid):
        with self.lock:
            if cid in self.drafts:
                return dict(self.drafts[cid])
        with self.store.db() as db:
            row = db.execute("SELECT * FROM chats WHERE id=?",(cid,)).fetchone()
            if not row:
                raise KeyError(cid)
            turns = [json.loads(r["body"]) for r in db.execute(
                "SELECT body FROM turns WHERE chat=? ORDER BY created",(cid,))]
            return dict(row) | {"turns":turns}

    def scope(self,cid,connection=None):
        """Read only the current grant. Do not deserialize the complete chat to check a path."""
        draft = self.drafts.get(cid)
        if draft is not None:
            return draft["scope"]
        if connection is not None:
            # A large SQLite writer may have an exclusive lock. Reuse its transaction.
            row = connection.execute("SELECT scope FROM chats WHERE id=?",(cid,)).fetchone()
            return row[0] if row else None
        with self.store.db() as db:
            return self.scope(cid,db)

    def edit(self,cid,*,title=None,scope=None):
        with self.lock:
            if cid in self.drafts:
                self.drafts[cid].update({k:v for k,v in {"title":title,"scope":scope}.items() if v is not None})
                return dict(self.drafts[cid])
        self.get(cid)
        with self.store.db() as db:
            if title is not None:
                db.execute("UPDATE chats SET title=?,updated=? WHERE id=?",(title,time(),cid))
            if scope is not None:
                db.execute("UPDATE chats SET scope=?,updated=? WHERE id=?",(scope,time(),cid))
                db.execute("DELETE FROM conversation_summaries WHERE chat=?",(cid,))
        return self.get(cid)

    def begin(self,cid,prompt,files,*,request_id="",request_hash=""):
        chat = self.get(cid)
        if len(chat["turns"])>=250:
            raise Denied("会话已达到 250 条，请开启新会话")
        turn = {"id":uuid4().hex,"chat":cid,"prompt":prompt,"files":files,"status":"thinking","started":time()}
        if request_id:
            turn.update(request_id=request_id,request_hash=request_hash)
        with self.lock,self.store.db() as db:
            is_draft = cid in self.drafts
            if is_draft:
                db.execute("INSERT INTO chats VALUES (?,?,?,?)",(cid,chat["title"],time(),chat["scope"]))
            if not chat["turns"] and chat["title"]=="新会话":
                db.execute("UPDATE chats SET title=? WHERE id=?",(" ".join(prompt.split())[:36],cid))
            db.execute("UPDATE chats SET updated=? WHERE id=?",(time(),cid))
            db.execute("INSERT INTO turns VALUES (?,?,?,?)",(turn["id"],cid,turn["started"],json.dumps(turn,ensure_ascii=False)))
        if is_draft:
            with self.lock:
                self.drafts.pop(cid,None)
        return turn

    def save(self,turn,*,streaming=False):
        with self.store.db() as db:
            db.execute("UPDATE turns SET body=? WHERE id=?",(json.dumps(turn,ensure_ascii=False),turn["id"]))
            db.execute("UPDATE chats SET updated=? WHERE id=?",(time(),turn["chat"]))
            if turn.get("answer") and (streaming or turn.get("model") and turn["status"]=="answered"):
                # An event carries only a cursor. Deleting a chat must also remove replayable text.
                ref = f'{turn["chat"]}:{turn["id"]}:{len(turn["answer"])}'
                self.store.append_event(db,None,"answer",ref)
            if not streaming:
                self.store.append_event(db,None,"conversation",turn["chat"])

    def stream_events(self,after,cid):
        events = self.store.events(after=after,forward=True)
        if not cid:
            return events
        replies = [e for e in events if e["kind"]=="answer" and e["detail"].startswith(cid+":")]
        if replies:
            with self.store.db() as db:
                for event in replies:
                    _,turn,count = event["detail"].split(":")
                    row = db.execute("""
                        SELECT substr(json_extract(body,'$.answer'),1,?) FROM turns
                        WHERE chat=? AND id=? AND json_extract(body,'$.status') IN ('thinking','answered')
                    """,(int(count),cid,turn)).fetchone()
                    if row and row[0]:
                        event.update(chat=cid,turn=turn,answer=row[0])
        return events

    def delete(self,cid):
        with self.lock:
            if self.drafts.pop(cid,None) is not None:
                return
        self.get(cid)
        with self.store.db() as db:
            linked = db.execute("SELECT json_extract(body,'$.task_id') FROM turns WHERE chat=?",(cid,)).fetchall()
            for row in linked:
                task_id = row[0]
                if not task_id:
                    continue
                found = db.execute("SELECT body FROM tasks WHERE id=?",(task_id,)).fetchone()
                if found:
                    task = json.loads(found["body"])
                    for step in task["steps"]:
                        if isinstance(step.get("result"),dict):
                            step["result"].pop("summary",None)
                            step["result"].pop("applications",None)
                            step["result"].pop("citations",None)
                            step["result"].pop("retrieval",None)
                        if step["tool"] in {"call_mcp","search_knowledge"}:
                            step["args"] = {}
                        if step["tool"]=="write_word":
                            step["args"].pop("body",None)
                            step["args"].pop("title",None)
                            step["label"] = "创建 Word 文档"
                    task.pop("retry_request",None)
                    task.pop("skill_candidate",None)
                    db.execute("UPDATE tasks SET body=? WHERE id=?",
                               (json.dumps(task,ensure_ascii=False),task_id))
            db.execute("DELETE FROM conversation_summaries WHERE chat=?",(cid,))
            db.execute("DELETE FROM turns WHERE chat=?",(cid,))
            db.execute("DELETE FROM chats WHERE id=?",(cid,))
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='skill_drafts'").fetchone():
                db.execute("DELETE FROM skill_drafts WHERE json_extract(body,'$.chat')=?",(cid,))
