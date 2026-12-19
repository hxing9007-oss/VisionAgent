"""SQLite task plans, structured events and file undo intents."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import time

from .workspace import APP

DEFAULT_DB = APP / "outputs" / "visionagent" / "tasks.sqlite3"


class Store:
    def __init__(self,path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, updated REAL NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, task TEXT, kind TEXT NOT NULL, detail TEXT NOT NULL, at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_by_task ON events(task,seq);
                CREATE TABLE IF NOT EXISTS changes (
                    seq INTEGER PRIMARY KEY, task TEXT NOT NULL, op TEXT NOT NULL, old TEXT, new TEXT NOT NULL,
                    digest TEXT NOT NULL, state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS preferences (
                    name TEXT PRIMARY KEY, value TEXT NOT NULL
                );
            """)

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path,timeout=8)
        connection.row_factory = sqlite3.Row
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
