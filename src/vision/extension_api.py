"""Authenticated extensions of the desktop API. Non-persistent jobs only own temporary uploads."""
import asyncio
from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock
from time import monotonic, perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .connectors import Access, ServerConfig
from .documents import FORMATS
from .engine import Halt, public_error
from .policy import Origin
from .recall import MemoryInput
from .workspace import Denied, Workspace, component, MIB


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)


class Search(Fields):
    query: str = Field(min_length=1,max_length=1800)
    k: int = Field(default=5,ge=1,le=20)
    mode: Literal["keyword","bm25","embedding","rrf"] = "rrf"
    rerank: bool = True


class Source(Fields):
    cid: str = Field(pattern=r"^[a-f0-9]{32}$")
    name: str = Field(min_length=1,max_length=320)


class Enabled(Fields):
    enabled: bool


class Confirm(Fields):
    confirmed: bool


async def receive(request,out,limit,timeout):
    """One bounded stream writer for attachments and imports. No base64 or in-memory request body."""
    expected = int(request.headers["content-length"])
    received = 0
    if request.headers.get("content-type")!="application/octet-stream":
        raise HTTPException(415,"导入须使用二进制文件流")
    try:
        async with asyncio.timeout(timeout):
            async for chunk in request.stream():
                received += len(chunk)
                if received>expected or received>limit:
                    raise HTTPException(413,"导入文件超限")
                if chunk:
                    await asyncio.to_thread(out.write,chunk)
        if received!=expected:
            raise HTTPException(400,"文件传输未完成")
        return received
    except TimeoutError:
        raise HTTPException(408,"文件导入超时，请重试") from None


class LibraryJobs:
    def __init__(self,agent):
        self.agent = agent
        self.lock = RLock()
        self.jobs = OrderedDict()
        self.stops = {}
        self.futures = {}

    def check(self):
        if "knowledge" in self.agent.disabled_skills or "search_knowledge" in self.agent.disabled:
            raise Denied("知识库检索已停用，请在技能与工具中启用")

    def list(self):
        with self.lock:
            return deepcopy(list(self.jobs.values())[::-1])

    def cancel(self,key=None):
        with self.lock:
            if key and key not in self.stops:
                raise Denied("导入已经结束")
            for identity,event in list(self.stops.items()):
                if key is None or identity==key:
                    event.set()
                    self.jobs[identity]["phase"] = "正在安全停止"
                    if task:=self.futures.get(identity):
                        task.cancel()

    def submit(self,space,name,*,directory=None,verify=lambda db:None):
        self.check()
        if "documents" in self.agent.disabled_skills or "read_document" in self.agent.disabled:
            raise Denied("文档读取已停用")
        space.select([name])
        if Path(name).suffix.lower() not in FORMATS:
            raise ValueError("此文件格式无法导入知识库")
        key = uuid4().hex
        stop = Event()
        with self.lock:
            if len(self.stops)>=12:
                raise Denied("导入队列已满，最多同时排队 12 项")
            while len(self.jobs)>=32:
                self.jobs.pop(next(k for k in self.jobs if k not in self.stops))
            self.stops[key] = stop
            self.jobs[key] = {"id":key,"name":name,"state":"queued","phase":"等候导入","current":0,"total":None}
        def checkpoint(db=None):
            if stop.is_set():
                raise Halt("用户已取消本次导入")
            self.check()
            if "documents" in self.agent.disabled_skills or "read_document" in self.agent.disabled:
                raise Denied("导入过程中已停用文档读取")
            verify(db)
        def update(**data):
            with self.lock:
                self.jobs[key].update(data)
            self.agent.store.event(None,"knowledge",key)
        tick = 0
        def progress(phase,current,total):
            nonlocal tick
            if monotonic()-tick<.35 and self.jobs[key]["phase"]==phase and current!=total:
                return
            tick = monotonic()
            update(phase=phase,current=current,total=total)
        def telemetry(data):
            update(model=data)
        def execute():
            started = perf_counter()
            try:
                checkpoint()
                update(state="running",phase="正在读取")
                result = self.agent.knowledge.ingest(space,name,source="upload:"+name.casefold() if directory else None,
                    checkpoint=checkpoint,progress=progress,telemetry=telemetry,precommit=checkpoint)
                update(state="completed",phase="导入完成",result=result)
            except Exception as error:
                reason = public_error(error)
                info = {"type":type(error).__name__,"stage":self.jobs[key]["phase"],
                        "reason":reason,"suffix":Path(name).suffix.lower()}
                self.agent.store.event(None,"knowledge_error",json.dumps(info,ensure_ascii=False))
                update(state="cancelled" if isinstance(error,Halt) else "failed",error=info)
            finally:
                with self.lock:
                    self.jobs[key]["ms"] = round((perf_counter()-started)*1000,3)
                    self.stops.pop(key,None)
        try:
            with self.lock:
                future = self.agent.index_worker.submit(execute)
                self.futures[key] = future
        except Exception:
            with self.lock:
                self.jobs.pop(key,None)
                self.stops.pop(key,None)
            raise
        def finish(done):
            with self.lock:
                self.futures.pop(key,None)
                if done.cancelled():
                    self.stops.pop(key,None)
                    self.jobs[key].update(state="cancelled",phase="已取消排队",ms=0)
            if directory:
                directory.cleanup()
        future.add_done_callback(finish)
        return {"id":key}


def install(app,agent,memory,operation,stop_operation):
    library = LibraryJobs(agent)
    recall = agent.recall
    servers = agent.connectors

    @app.get("/api/knowledge")
    def documents():
        return {"documents":agent.knowledge.documents(),"jobs":library.list(),"formats":sorted(FORMATS)}

    @app.post("/api/knowledge/upload",status_code=202)
    async def upload(request:Request,filename:str):
        library.check()
        component(filename)
        if Path(filename).suffix.lower() not in FORMATS or filename.startswith((".","~$")):
            raise Denied("文件名或格式不支持")
        directory = TemporaryDirectory(prefix="VisionAgent-import-")
        try:
            scope = Workspace(directory.name,agent.limits.file_mib*MIB)
            with scope.destination(filename).open("xb") as out:
                await receive(request,out,scope.limit,agent.limits.timeout)
            return library.submit(scope,filename,directory=directory)
        except BaseException:
            directory.cleanup()
            raise

    @app.post("/api/knowledge/import",status_code=202)
    def from_workspace(data:Source):
        root = memory.scope(data.cid)
        if not root:
            raise Denied("当前会话尚未授权文件夹")
        checked = 0
        def verify(db):
            nonlocal checked
            if db is not None or monotonic()-checked>.5:
                checked = monotonic()
                if memory.scope(data.cid,db)!=root:
                    raise Denied("工作区授权已更改")
        scope = Workspace(root,agent.limits.file_mib*MIB)
        return library.submit(scope,data.name,verify=verify)

    @app.delete("/api/knowledge/{key}")
    def forget(key:str):
        agent.knowledge.remove(key)
        return {"ok":True}

    @app.post("/api/knowledge/jobs/{key}/stop")
    def cancel(key:str):
        library.cancel(key)
        return {"ok":True}

    @app.post("/api/knowledge/search")
    def search(data:Search):
        library.check()
        start = perf_counter()
        events = []
        with operation("search") as cancelled:
            def checkpoint():
                cancelled()
                library.check()
            try:
                result = agent.knowledge.search(data.query,data.k,data.mode,rerank=data.rerank,
                    checkpoint=checkpoint,telemetry=events.append)
                checkpoint()
            except Halt:
                raise Denied("检索已取消") from None
        return result | {"ms":round((perf_counter()-start)*1000,3),"models":events}

    @app.post("/api/knowledge/stop")
    def stop_search():
        stop_operation("search")
        return {"ok":True}

    @app.get("/api/memory")
    def memories():
        return {"enabled":recall.enabled,"items":recall.items()}

    @app.put("/api/memory")
    def switch(data:Enabled):
        recall.switch(data.enabled)
        return memories()

    @app.post("/api/memory")
    def remember(data:MemoryInput):
        return recall.save(data)

    @app.put("/api/memory/{key}")
    def edit(key:str,data:MemoryInput):
        return recall.save(data,key)

    @app.delete("/api/memory/{key}")
    def remove(key:str):
        recall.delete(key)
        return {"ok":True}

    @app.post("/api/tasks/{tid}/experience")
    def experience(tid:str,data:Confirm):
        return recall.experience(agent.get(tid),data.confirmed)

    @app.get("/api/mcp")
    def connections():
        return {"servers":servers.servers()}

    def inspect_service(fn,value):
        with operation("mcp") as checkpoint:
            try:
                return fn(value,checkpoint)
            except Halt:
                raise Denied("MCP 连接检查已取消") from None

    @app.post("/api/mcp")
    def connect(data:ServerConfig):
        return inspect_service(servers.discover,data)

    @app.post("/api/mcp/stop")
    def stop_connection():
        stop_operation("mcp")
        return {"ok":True}

    @app.post("/api/mcp/{key}/refresh")
    def refresh(key:str):
        return inspect_service(servers.refresh,key)

    @app.put("/api/mcp/{key}")
    def approve(key:str,data:Access):
        return servers.update(key,data)

    @app.delete("/api/mcp/{key}")
    def disconnect(key:str):
        servers.delete(key)
        return {"ok":True}

    @app.get("/api/security")
    def security():
        return {"events":agent.policy.records(),"sources":[item.value for item in Origin],
                "disabled":sorted(agent.disabled),"disabled_skills":sorted(agent.disabled_skills)}

    @app.get("/api/usage")
    def usage():
        return {"models":agent.store.usage()}

    return library
