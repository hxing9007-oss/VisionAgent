"""SQLite task plans, structured events and file undo intents."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import time

from .workspace import APP
from .schema import migrate

DEFAULT_DB = APP / "outputs" / "visionagent" / "tasks.sqlite3"


class Store:
    def __init__(self,path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as conn:
            migrate(conn)

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path,timeout=8)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA secure_delete=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self,task,*,event=None):
        with self.db() as db:
            db.execute("INSERT INTO tasks VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated,body=excluded.body",
                       (task["id"],time(),json.dumps(task,ensure_ascii=False)))
            if event:
                self.append_event(db,task["id"],*event)

    def task(self,tid):
        with self.db() as db:
            row = db.execute("SELECT body FROM tasks WHERE id=?",(tid,)).fetchone()
            return json.loads(row["body"]) if row else None

    def tasks(self,limit=100):
        with self.db() as db:
            return [json.loads(r["body"]) for r in db.execute("SELECT body FROM tasks ORDER BY updated DESC LIMIT ?",(limit,))]

    def active_tasks(self):
        with self.db() as db:
            return [json.loads(r["body"]) for r in db.execute("""
                SELECT body FROM tasks WHERE json_extract(body,'$.status')
                IN ('planning','awaiting','queued','running','paused')""")]

    def has_active(self,ids):
        if not ids:
            return False
        marks = ",".join("?" for _ in ids)
        with self.db() as db:
            return db.execute(f"""SELECT 1 FROM tasks WHERE id IN ({marks}) AND json_extract(body,'$.status')
                IN ('planning','awaiting','queued','running','paused') LIMIT 1""",ids).fetchone() is not None

    def linked_tasks(self,ids):
        if not ids:
            return {}
        query = ",".join("?" for _ in ids)
        with self.db() as db:
            records = {r["id"]:json.loads(r["body"]) | {"changes":[]} for r in db.execute(
                f"SELECT id,body FROM tasks WHERE id IN ({query})",ids)}
            for row in db.execute(f"SELECT * FROM changes WHERE task IN ({query}) ORDER BY seq DESC",ids):
                if row["task"] in records:
                    records[row["task"]]["changes"].append(dict(row))
        return records

    @staticmethod
    def append_event(db,tid,kind,detail):
        db.execute("INSERT INTO events(task,kind,detail,at) VALUES(?,?,?,?)",
                   (tid,kind,detail,datetime.now(timezone.utc).isoformat()))

    def event(self,tid,kind,detail):
        with self.db() as db:
            self.append_event(db,tid,kind,detail)

    def last_event(self):
        with self.db() as db:
            return db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]

    def events(self,tid=None,after=0,*,forward=False):
        query = "SELECT * FROM events WHERE seq>?"
        params = [after]
        if tid:
            query += " AND task=?"
            params.append(tid)
        with self.db() as db:
            order = "ASC" if forward else "DESC"
            return [dict(r) for r in db.execute(query+f" ORDER BY seq {order} LIMIT 200",params)]

    def intent(self,tid,op,old,new,digest):
        with self.db() as db:
            return db.execute("INSERT INTO changes(task,op,old,new,digest,state) VALUES(?,?,?,?,?,'pending')",
                              (tid,op,old,new,digest)).lastrowid

    def change(self,seq,state):
        with self.db() as db:
            db.execute("UPDATE changes SET state=? WHERE seq=?",(state,seq))

    def changes(self,tid):
        with self.db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM changes WHERE task=? ORDER BY seq DESC",(tid,))]

    def preferences(self):
        with self.db() as db:
            return {r["name"]:json.loads(r["value"]) for r in db.execute("SELECT * FROM preferences")}

    def prefer(self,name,value):
        with self.db() as db:
            db.execute("INSERT INTO preferences VALUES (?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                       (name,json.dumps(value,ensure_ascii=False)))

    def record_model(self,event):
        columns = ("role","model","backend","status","ms","input_tokens","output_tokens","cost_usd","error_code")
        values = [event.get(k) for k in columns]
        for i in (5,6):
            if type(values[i]) is not int or not 0<=values[i]<10**12:
                values[i] = None
        with self.db() as db:
            db.execute("""INSERT INTO model_usage(at,role,model,backend,status,ms,input_tokens,
                       output_tokens,cost_usd,error) VALUES(?,?,?,?,?,?,?,?,?,?)""",[time(),*values])

    def usage(self):
        with self.db() as db:
            return [dict(r) for r in db.execute("""SELECT role,model,backend,count(*) calls,
                sum(status='completed') successes,round(avg(ms)) mean_ms,sum(input_tokens) input_tokens,
                sum(output_tokens) output_tokens,sum(cost_usd) cost_usd,count(cost_usd) priced,
                sum(input_tokens IS NOT NULL AND output_tokens IS NOT NULL) metered
                FROM model_usage GROUP BY role,model,backend ORDER BY max(id) DESC""")]

    def inference_attempts(self):
        """Per-call receipts for an isolated experiment. Omit prompts, images and responses."""
        with self.db() as db:
            return [dict(row) for row in db.execute("""SELECT id,role,model,backend,status,ms,
                input_tokens,output_tokens,cost_usd,error AS error_code FROM model_usage ORDER BY id""")]
