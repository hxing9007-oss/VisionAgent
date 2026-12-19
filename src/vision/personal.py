"""Harvest and version declarative skills from verified local file workflows."""
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from .planning import build
from .store import Store
from .tools import Context, TOOLS
from .workspace import Denied, Workspace

PERMITTED = {"create_word","desktop_apps","inventory","duplicates","documents","reports","organize"}
LABELS = {"create_word":"创建 Word 文档","desktop_apps":"查看桌面应用","inventory":"查看文件","duplicates":"查找重复文件","documents":"读取文档",
          "reports":"生成报告","organize":"整理文件"}


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1,max_length=60)
    description: str = Field(min_length=1,max_length=300)


def signature(prompt,files=()):
    value = prompt.casefold()
    for name in sorted(files,key=len,reverse=True):
        value = value.replace(name.casefold(),"指定文件")
    value = re.sub(r"\d+","数字",value)
    return sha256(re.sub(r"[\W_]","",value).encode("utf-8")).hexdigest()


def policy(spec):
    actions = list(dict.fromkeys(spec["actions"]))
    if not actions or set(actions)-PERMITTED or "reports" in actions and "documents" not in actions:
        raise Denied("个人技能仅支持可独立验证的本地文件和文档流程")
    if "desktop_apps" in actions and actions!=["desktop_apps"]:
        raise Denied("桌面应用清单需单独审批")
    outputs = list(dict.fromkeys(spec["outputs"]))
    if not outputs or set(outputs)-{"docx","xlsx","pptx"}:
        raise Denied("成果格式无效")
    if actions==["desktop_apps"]:
        return {"actions":actions,"outputs":outputs,"rename":False,"copy_files":False,"inputs":["当前桌面"],
                "validation":["每次运行须确认","只返回当前账户可见窗口的应用名称"]}
    return {"actions":actions,"outputs":outputs,"rename":bool(spec["rename"]),
            "copy_files":bool(spec["copy_files"]),"inputs":["当前授权目录","当前附加文件"],
            "validation":["重新绑定文件与元数据","执行原有权限检查及审批","校验文件变更或 Office 内容"]}


class PersonalSkills:
    def __init__(self,store):
        self.store = store
        self.root = store.path.parent/"personal-skills"
        self.lock = RLock()
        with store.db() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS personal_skills (
                id TEXT PRIMARY KEY, enabled INTEGER NOT NULL, version INTEGER NOT NULL,
                runs INTEGER NOT NULL DEFAULT 0, successes INTEGER NOT NULL DEFAULT 0, elapsed REAL NOT NULL DEFAULT 0
              );
              CREATE TABLE IF NOT EXISTS skill_versions (
                skill TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY(skill,version)
              );
            """)

    def list(self):
        with self.store.db() as db:
            return [dict(r) | json.loads(r["body"]) for r in db.execute("""
                SELECT p.*, v.body FROM personal_skills p JOIN skill_versions v
                ON p.id=v.skill AND p.version=v.version ORDER BY p.rowid DESC
            """)]

    def index_metadata(self):
        with self.store.db() as db:
            rows = db.execute("""
                SELECT p.id, p.enabled,
                       json_extract(v.body,'$.name') AS name,
                       json_extract(v.body,'$.description') AS description,
                       json_extract(v.body,'$.signature') AS signature,
                       json_extract(v.body,'$.workflow') AS workflow,
                       json_extract(v.body,'$.tools') AS tools
                FROM personal_skills p JOIN skill_versions v
                ON p.id=v.skill AND p.version=v.version ORDER BY p.rowid DESC
            """)
            return [dict(row) | {"workflow":json.loads(row["workflow"] or "{}"),
                                 "tools":json.loads(row["tools"] or "[]")} for row in rows]

    def get(self,key):
        for item in self.list():
            if item["id"]==key:
                return item
        raise KeyError(key)

    def versions(self,key):
        self.get(key)
        with self.store.db() as db:
            return [r[0] for r in db.execute("SELECT version FROM skill_versions WHERE skill=? ORDER BY version DESC",(key,))]

    def candidate(self,task):
        spec = task.get("skill_candidate")
        if task["status"]!="completed" or not spec or not all(step.get("verified") for step in task["steps"]):
            raise Denied("只有完成且通过结果校验的文件任务才能沉淀")
        return {"name":"与".join(LABELS[a] for a in spec["actions"])[:50],
                "description":"使用当前会话的文件引用复用已验证的步骤。",
                "workflow":policy(spec),"signature":spec["signature"],
                "tools":list(dict.fromkeys(step["tool"] for step in task["steps"]))}

    def test(self,candidate,limits):
        """Execute in a fresh workspace using only generated fixtures."""
        workflow = candidate["workflow"]
        if workflow["actions"]==["desktop_apps"]:
            from .desktop import application_names
            fixture = {1:"Editor.exe",2:"EDITOR.exe",3:"",4:"Reader.exe"}
            if application_names([4,1,2,1,3],fixture.get)!=["Editor","Reader"]:
                raise Denied("隔离的应用名称归并测试失败")
            return 1
        with TemporaryDirectory(prefix="visionagent-skill-test-") as temp:
            folder = Path(temp)
            source = folder/"input.txt"
            source.write_text("Isolated test record.\n12 rows verified.\n",encoding="utf-8")
            if "duplicates" in workflow["actions"]:
                (folder/"duplicate.txt").write_bytes(source.read_bytes())
            workspace = Workspace(folder)
            trial = Store(folder/"journal"/"test.sqlite3")
            ctx = Context(workspace,trial,"probe",None,lambda:None,limits=limits)
            spec = workflow | {"scenario":"auto","sources":["input.txt"]}
            steps = build(ctx,spec,limits.steps)
            if not steps:
                raise Denied("候选技能没有可执行步骤")
            for step in steps:
                tool = TOOLS[step["tool"]]
                result = tool.handler(ctx,tool.arguments.model_validate(step["args"]))
                if isinstance(result,dict) and result.get("verified") is False:
                    raise Denied("隔离测试的结果未通过验证")
                if tool.name=="find_duplicates" and not any(set(group)=={"input.txt","duplicate.txt"} for group in result):
                    raise Denied("隔离测试未找到已知重复文件")
        return len(steps)

    def register(self,draft):
        body = {k:v for k,v in draft.items() if k not in {"goal","chat","target","base_version","revision","attempts","ready"}}
        key = draft["target"] or uuid4().hex
        with self.lock,self.store.db() as db:
            version = 1
            if draft["target"]:
                current = db.execute("SELECT version FROM personal_skills WHERE id=?",(key,)).fetchone()
                if not current or current[0]!=draft["base_version"]:
                    raise Denied("技能版本已变化，请重新生成修改草稿")
                version = db.execute("SELECT MAX(version)+1 FROM skill_versions WHERE skill=?",(key,)).fetchone()[0]
                db.execute("UPDATE personal_skills SET version=? WHERE id=?",(version,key))
            else:
                db.execute("INSERT INTO personal_skills(id,enabled,version) VALUES (?,1,1)",(key,))
            self.write_version(key,body)
            db.execute("INSERT INTO skill_versions VALUES (?,?,?)",(key,version,json.dumps(body,ensure_ascii=False)))
        return self.get(key)

    def write_version(self,key,body):
        item = self.root/key
        item.mkdir(parents=True,exist_ok=True)
        if body.get("kind")=="python":
            files = {"SKILL.md":"# "+body["name"]+"\n\n"+body["description"]+"\n\n输入和结果为 JSON。权限仅限于处理提供的数据。\n",
                     "tool.py":body["code"]+"\n","manifest.json":json.dumps({
                         "name":body["name"],"entry":"run","permissions":[],"dependencies":[]
                     },ensure_ascii=False,indent=2),"dependencies.txt":"无外部依赖\n",
                     "tests.json":json.dumps(body["tests"],ensure_ascii=False,indent=2)}
            for path,value in files.items():
                pending = item/(path+".tmp")
                pending.write_text(value,encoding="utf-8")
                pending.replace(item/path)
            return
        workflow = body["workflow"]
        for path,value in {"workflow.json":json.dumps(workflow | {"tools":body["tools"],"name":body["name"],"description":body["description"]},ensure_ascii=False,indent=2)+"\n",
                "SKILL.md":"# "+body["name"]+"\n\n"+body["description"]+"\n\n## Steps\n\n"+
                           "\n".join("- "+LABELS[a] for a in workflow["actions"])+"\n\n## Verification\n\n"+
                           "\n".join("- "+v for v in workflow["validation"])+"\n"}.items():
            pending = item/(path+".tmp")
            pending.write_text(value,encoding="utf-8")
            pending.replace(item/path)

    def save(self,task,edit,limits):
        with self.lock:
            body = self.candidate(task) | edit.model_dump()
            body["sandbox_steps"] = self.test(body,limits)
            key = uuid4().hex
            self.write_version(key,body)
            with self.store.db() as db:
                db.execute("INSERT INTO personal_skills(id,enabled,version) VALUES (?,1,1)",(key,))
                db.execute("INSERT INTO skill_versions VALUES (?,1,?)",(key,json.dumps(body,ensure_ascii=False)))
            return self.get(key)

    def update(self,key,edit=None,enabled=None,version=None,outputs=None,limits=None):
        with self.lock:
            self.get(key)
            with self.store.db() as db:
                active = db.execute("SELECT version FROM personal_skills WHERE id=?",(key,)).fetchone()[0]
                if version is not None:
                    active = version
                row = db.execute("SELECT body FROM skill_versions WHERE skill=? AND version=?",(key,active)).fetchone()
                if not row:
                    raise KeyError(version)
                body = json.loads(row[0])
                if edit or outputs is not None:
                    if edit:
                        body.update(edit.model_dump())
                    if outputs is not None:
                        if "reports" not in body.get("workflow",{}).get("actions",[]):
                            raise Denied("只有包含报告步骤的技能可以更改成果格式")
                        body["workflow"] = policy(body["workflow"] | {"outputs":outputs})
                        body["sandbox_steps"] = self.test(body,limits)
                    active = db.execute("SELECT MAX(version)+1 FROM skill_versions WHERE skill=?",(key,)).fetchone()[0]
                    db.execute("INSERT INTO skill_versions VALUES (?,?,?)",(key,active,json.dumps(body,ensure_ascii=False)))
                if edit or outputs is not None or version is not None:
                    self.write_version(key,body)
                    db.execute("UPDATE personal_skills SET version=? WHERE id=?",(active,key))
                if enabled is not None:
                    db.execute("UPDATE personal_skills SET enabled=? WHERE id=?",(int(enabled),key))
            return self.get(key)

    def delete(self,key):
        with self.lock:
            self.get(key)
            with self.store.db() as db:
                db.execute("DELETE FROM skill_versions WHERE skill=?",(key,))
                db.execute("DELETE FROM personal_skills WHERE id=?",(key,))
            directory = self.root/key
            for filename in ("workflow.json","SKILL.md","tool.py","manifest.json","dependencies.txt","tests.json"):
                (directory/filename).unlink(missing_ok=True)
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()

    def match(self,prompt,files,actions,*,preferred=()):
        if set(actions)-PERMITTED:
            return None
        sig = signature(prompt,files)
        order = {key:i for i,key in enumerate(preferred)}
        for item in sorted(self.index_metadata(),key=lambda skill:order.get(skill["id"],len(order))):
            if not item["workflow"]:
                continue
            flow = policy(item["workflow"])
            if item["enabled"] and (
                    not actions and item["signature"]==sig or
                    set(flow["actions"])==set(actions) and
                    (item["signature"]==sig or not {"reports","organize"}.intersection(actions))):
                return self.get(item["id"])
        return None

    def record(self,key,success,seconds):
        with self.store.db() as db:
            db.execute("UPDATE personal_skills SET runs=runs+1,successes=successes+?,elapsed=elapsed+? WHERE id=?",
                       (int(success),seconds,key))
