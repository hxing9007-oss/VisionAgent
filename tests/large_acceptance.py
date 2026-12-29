"""Large-file release check using actual fixed-length HTTP uploads and Office round trips."""
from hashlib import file_digest
import json
from pathlib import Path
import secrets
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest

from docx import Document
import httpx
import uvicorn

from src.vision.api import make_app
from src.vision.engine import Agent
from src.vision.model import Profile
from src.vision.store import Store
from src.vision.workspace import MIB


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").digest()


def wait(client,path,targets,seconds=240):
    until = monotonic()+seconds
    while monotonic()<until:
        state = client.get(path).raise_for_status().json()
        if state["status"] in targets or state["status"] in {"cancelled","failed","interrupted"}:
            return state
        sleep(.1)
    raise TimeoutError("未在验收时限内完成文件任务")


class StreamingTests(unittest.TestCase):
    def test_loopback_upload_plan_read_and_export(self):
        with TemporaryDirectory(prefix="va-large-") as directory,socket.socket() as sock:
            root=Path(directory)
            scope=root/"授权工作区"
            scope.mkdir()
            agent=Agent(Store(root/"isolated.sqlite3"))
            agent.models.text=Profile()
            agent.models.embedding=Profile()
            key=secrets.token_urlsafe(32)
            sock.bind(("127.0.0.1",0))
            sock.listen()
            server=uvicorn.Server(uvicorn.Config(make_app(agent,key),log_level="error",access_log=False))
            thread=Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
            thread.start()
            try:
                start=monotonic()
                while not server.started and monotonic()-start<12:
                    sleep(.01)
                self.assertTrue(server.started)
                with httpx.Client(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}",trust_env=False,timeout=180,
                        headers={"Authorization":"Bearer "+key}) as client:
                    for size in (33,101):
                        with self.subTest(mib=size):
                            self.check_document(client,root,scope,size)
                self.assertFalse(agent.store.usage())
            finally:
                server.should_exit=True
                thread.join(15)
                agent.worker.shutdown(wait=True)
                self.assertFalse(thread.is_alive())

    def check_document(self,client,root,scope,size):
        name=f"流式材料 {size}.txt"
        original=root/name
        block=(b"STREAM_CHUNK "+b"alpha beta "*370).ljust(4083,b".")+b" STREAM_MID.\n"
        self.assertEqual(len(block),4096)
        with original.open("wb") as stream:
            # Only the first and final frames carry sentinels. Interior frames must not
            # allow a preview or a truncated read to pass the final DOCX verification.
            chunk=block*256
            stream.write(block.replace(b"STREAM_CHUNK",b"STREAM_BEGIN")+block*255)
            for _ in range(size-2):
                stream.write(chunk)
            stream.write(block*255+block.replace(b"STREAM_MID",b"STREAM_END"))
        self.assertEqual(original.stat().st_size,size*MIB)
        expected=checksum(original)
        start=monotonic()
        with original.open("rb") as body:
            entry=client.post("/api/workspace/import",params={"root":str(scope),"filename":name},content=body,
                headers={"Content-Type":"application/octet-stream","Content-Length":str(size*MIB)}).raise_for_status().json()
        self.assertEqual(entry["bytes"],size*MIB)
        self.assertEqual(checksum(scope/name),expected)
        uploaded=monotonic()
        preview=client.post("/api/tasks",json={"root":str(scope),"goal":"提取附件内容并生成 Word 报告",
            "actions":["documents","reports"],"sources":[name],"outputs":["docx"],"conversational":True}
            ).raise_for_status().json()
        path="/api/tasks/"+preview["id"]
        plan=wait(client,path,{"awaiting"})
        planned=monotonic()
        self.assertEqual(plan["status"],"awaiting",plan.get("message"))
        self.assertEqual([s["tool"] for s in plan["steps"]],["read_document","export_report"])
        self.assertNotIn("STREAM_BEGIN",json.dumps(plan))
        self.assertNotIn("STREAM_END",json.dumps(plan))
        self.assertNotIn("STREAM_CHUNK",json.dumps(plan))
        self.assertIn(f"{size}.00 MiB",plan["steps"][0]["label"])
        client.post(path+"/approve",json={"revision":plan["revision"]}).raise_for_status()
        task=wait(client,path,{"completed"})
        completed=monotonic()
        self.assertEqual(task["status"],"completed",task.get("message"))
        data=task["steps"][0]["result"]
        counts=data["coverage"]
        self.assertFalse(data["cached"])
        self.assertFalse(counts["truncated"])
        self.assertEqual(counts["batches"],size*256)
        self.assertEqual(data["characters"],size*256*4095)
        self.assertTrue(all(step["verified"] for step in task["steps"]))
        self.assertEqual(len(task["artifacts"]),1)
        report=scope/task["artifacts"][0]
        text="\n".join(p.text for p in Document(report).paragraphs)
        self.assertIn("STREAM_BEGIN",text)
        self.assertIn("STREAM_END",text)
        self.assertLess(text.index("STREAM_BEGIN"),text.index("STREAM_END"))
        self.assertEqual(checksum(scope/name),expected)
        self.assertEqual(checksum(original),expected)
        print(json.dumps({"mib":size,"bytes":entry["bytes"],"batches":counts["batches"],
            "characters":counts["characters"],"upload_check_ms":round(1000*(uploaded-start)),
            "plan_ms":round(1000*(planned-uploaded)),"execute_ms":round(1000*(completed-planned)),
            "docx_bytes":report.stat().st_size,"source_unchanged":True}),flush=True)


if __name__=="__main__":
    unittest.main()
