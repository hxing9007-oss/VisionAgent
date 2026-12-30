"""Review and execute opt-in, data-only generated Python skill packages."""
import ast
import hashlib
import json
import re
from time import monotonic
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .model import ModelError
from .isolation import run_reviewed

from .workspace import Denied

FUNCTIONS = {"abs","all","any","bool","float","int","len","list","max","min","round","sorted","str","sum"}
METHODS = {"get","strip","lower","upper","split","startswith","endswith","count"}
EXPRESSIONS = (ast.Expression,ast.Constant,ast.Name,ast.Load,ast.List,ast.Tuple,ast.Dict,ast.Subscript,
               ast.Slice,ast.IfExp,ast.Compare,ast.BoolOp,ast.BinOp,ast.UnaryOp,ast.Call,ast.Attribute,
               ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.And,ast.Or,ast.Not,
               ast.UAdd,ast.USub,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.In,ast.NotIn)


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="",max_length=80)
    input: object
    expected: object


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1,max_length=60)
    description: str = Field(min_length=1,max_length=300)
    code: str = Field(min_length=1,max_length=5000)
    dependencies: list[str] = Field(max_length=8)
    tests: list[Example] = Field(min_length=2,max_length=8)


class Repair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1,max_length=5000)


class SkillFailure(Denied):
    def __init__(self,category,message,tests=None):
        super().__init__(message)
        self.category = category
        self.tests = tests or []


def example_types(goal):
    """Only bind explicitly specified JSON types. Leave ambiguous inputs unconstrained."""
    types = {"整数":int,"数字":float,"数值":float,"布尔值":bool,"字符串":str,"对象":dict}
    compact = re.sub(r"\s+","",goal.lower())
    fields = {}
    for name,marker in (("input",r"输入|接收|传入"),("expected",r"返回|输出")):
        match = re.search(r"(?:"+marker+r")(?:值|参数)?(?:类型)?(?:为|是|[:：])?(?:一个|单个)?(?:json)?"
                          r"([^，。；,;！？!?]{1,22})(?=[，。；,;！？!?]|$)",compact)
        if not match:
            continue
        phrase = match[1]
        if phrase in types:
            fields[name] = TypeAdapter(types[phrase])
        elif name=="expected" and re.fullmatch(r"(?:数组|列表|字符串)?(?:的)?(?:元素)?(?:个数|数量|总数|长度)",phrase):
            fields[name] = TypeAdapter(int)
        elif array := re.fullmatch(r"(?:(整数|数字|数值|布尔值|字符串)(?:组成的|的)?)?(?:数组|列表)",phrase):
            fields[name] = TypeAdapter(list[types.get(array[1],object)])
    return fields


def generation_schema(schema,goal,expression_rule):
    result = schema.model_json_schema()
    result["properties"]["code"]["description"] = expression_rule
    if schema is Proposal:
        properties = result["$defs"]["Example"]["properties"]
        for name,adapter in example_types(goal).items():
            properties[name].update(adapter.json_schema())
    return result


def candidate_source(code):
    """Only wrap a whole expression. Never extract a fragment from a rejected program."""
    expression = code.strip()
    try:
        ast.parse(expression,mode="eval")
    except (SyntaxError,ValueError,RecursionError):
        # Older models return complete functions. Audit those without editing them.
        return code
    return "def run(data):\n    return ("+expression+")"


def audit(source):
    if len(source)>5000:
        raise Denied("代码审核失败，完整函数超过 5000 个字符")
    try:
        program = ast.parse(source)
    except SyntaxError as error:
        raise Denied(f"代码审核失败，第 {error.lineno} 行语法错误") from None
    except (ValueError,RecursionError):
        raise Denied("代码审核失败，源码无效或嵌套过深") from None
    body = program.body
    if len(body)!=1 or not isinstance(body[0],ast.FunctionDef):
        raise Denied("技能必须只定义 run(data) 函数")
    fn = body[0]
    args = fn.args
    if (fn.name!="run" or fn.decorator_list or fn.returns or [arg.arg for arg in args.args]!=["data"] or
            args.args[0].annotation or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or
            args.defaults or len(fn.body)!=1 or not isinstance(fn.body[0],ast.Return) or fn.body[0].value is None):
        raise Denied("run(data) 必须只有一条 return 表达式")
    expression = ast.Expression(fn.body[0].value)
    nodes = list(ast.walk(expression))
    if len(nodes)>120:
        raise Denied("代码审核失败，表达式过于复杂")
    for n in nodes:
        if not isinstance(n,EXPRESSIONS):
            raise Denied("代码审核失败，不允许 "+type(n).__name__)
        if isinstance(n,ast.Name) and n.id not in FUNCTIONS|{"data"}:
            raise Denied("代码审核失败，使用了未授权名称")
        if isinstance(n,ast.Constant) and (type(n.value) not in {bool,int,float,str,type(None)} or
                isinstance(n.value,str) and len(n.value)>200 or type(n.value) is int and abs(n.value)>10**9):
            raise Denied("代码审核失败，常量不受支持")
        if isinstance(n,ast.Attribute) and n.attr not in METHODS:
            raise Denied("代码审核失败，调用了未授权属性")
        if isinstance(n,ast.Call):
            target = n.func
            allowed = isinstance(target,ast.Name) and target.id in FUNCTIONS or isinstance(target,ast.Attribute) and target.attr in METHODS
            if not allowed or n.keywords or len(n.args)>4:
                raise Denied("代码审核失败，调用超出工具白名单")
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Mult,ast.Mod)):
            raise Denied("代码审核失败，禁用可能扩展字符串或容器的运算")
    return ast.unparse(expression.body)


# The child runs a fixed entry point. The reviewed expression has only JSON
# values and whitelisted pure operations, and no Python imports or capabilities.
CHILD = """
import json, sys
expression, data, names = json.loads(sys.stdin.read())
import builtins
scope = {name:getattr(builtins,name) for name in names}
scope["__builtins__"] = {}
result = eval(compile(expression,"<reviewed skill>","eval"),scope,{"data":data})
output = json.dumps(result,ensure_ascii=True,allow_nan=False)
if len(output)>16000:
    raise ValueError("output limit")
sys.stdout.write(output)
"""


def json_value(value):
    raw = json.dumps(value,ensure_ascii=True,allow_nan=False,sort_keys=True)
    if len(raw)>16000:
        raise Denied("技能输入或测试样本超出 16,000 个 JSON 字符")
    return raw


def execute(code,value):
    expression = audit(code)
    data = json.loads(json_value(value))
    return json.loads(run_reviewed(CHILD,json_value([expression,data,sorted(FUNCTIONS)])))


def test_package(body,checkpoint=lambda:None,report=lambda _:None):
    if body["dependencies"]:
        raise SkillFailure("dependency","依赖检查失败：隔离运行不提供这些依赖："+", ".join(body["dependencies"]))
    try:
        audit(body["code"])
    except Denied as error:
        raise SkillFailure("code",str(error)) from error
    # The provider can ignore its schema. Reject a wrong type without rewriting any frozen test.
    for name,adapter in example_types(body.get("goal","")).items():
        for index,case in enumerate(body["tests"],1):
            try:
                adapter.validate_python(case.get(name),strict=True)
            except ValidationError as error:
                expected = json.dumps(adapter.json_schema(),ensure_ascii=False)
                raise SkillFailure("rules",f"测试用例 {index} 的 {name} 类型不符，要求 {expected}，"
                                   f"收到 {type(case.get(name)).__name__}，请检查原始测试样例") from error
    try:
        keys = [json_value(case["input"]) for case in body["tests"]]
        for case in body["tests"]:
            json_value(case["expected"])
    except (Denied,ValueError,TypeError,KeyError) as error:
        raise SkillFailure("rules","测试规则无效："+str(error)) from error
    if not 2<=len(keys)<=8 or len(set(keys))!=len(keys):
        raise SkillFailure("rules","测试规则要求 2 至 8 个不同的输入")
    logs = []
    for i,example in enumerate(body["tests"],1):
        checkpoint()
        item = {"name":example.get("name") or f"用例 {i}","input":example["input"],"expected":example["expected"],
                "actual":None,"passed":False}
        try:
            item["actual"] = execute(body["code"],example["input"])
            item["passed"] = json_value(item["actual"])==json_value(item["expected"])
            if not item["passed"]:
                item["error"] = "实际值与固定预期在 JSON 类型或内容上不同"
        except (Denied,ValueError) as error:
            item["error"] = str(error)
        logs.append(item)
        report(item)
    failed = [item["name"] for item in logs if not item["passed"]]
    if failed:
        raise SkillFailure("code","隔离测试失败："+", ".join(failed),logs)
    return len(logs)


def revision(body):
    return hashlib.sha256(json.dumps(body,sort_keys=True,ensure_ascii=True).encode()).hexdigest()[:32]


class SkillStudio:
    def __init__(self,agent):
        self.agent = agent
        self.store = agent.store
        with self.store.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS skill_drafts (id TEXT PRIMARY KEY, body TEXT NOT NULL)")

    def get(self,key):
        with self.store.db() as db:
            row = db.execute("SELECT body FROM skill_drafts WHERE id=?",(key,)).fetchone()
        if not row:
            raise KeyError(key)
        return json.loads(row[0])

    def find(self,name):
        key = self.agent.retrieval.resolve_named(name)
        if key is None:
            raise Denied("找不到唯一对应的技能，请使用完整技能名称或 ID")
        return self.agent.personal.get(key)

    def save_draft(self,key,body):
        body["revision"] = revision({k:v for k,v in body.items() if k!="revision"})
        with self.store.db() as db:
            db.execute("INSERT INTO skill_drafts VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                       (key,json.dumps(body,ensure_ascii=True)))

    def draft(self,goal,checkpoint,telemetry,progress,workflow=None,target=None,chat=None):
        key = uuid4().hex
        body = {"kind":"workflow" if workflow else "python","name":(target or {}).get("name",goal[:60]),
                "description":goal[:300],"target":target["id"] if target else None,
                "base_version":target["version"] if target else None,"chat":chat,"goal":goal,
                "attempts":[],"sandbox_steps":0,"ready":False}
        progress("检查现有工具")
        if workflow is not None:
            body.update(workflow)
            try:
                progress("审核已注册工具与权限")
                body["sandbox_steps"] = self.test(body,checkpoint)
                body["ready"] = True
            except Denied as error:
                body["attempts"].append({"stage":"工具流程审核","category":"permissions","error":str(error)})
        elif re.search(r"(?:桌面应用|桌面程序|所有窗口|已运行软件|运行中的应用).{0,16}(?:识别|列出)|"
                       r"(?:识别|列出).{0,16}(?:桌面应用|桌面程序|所有窗口|已运行软件|运行中的应用)",goal):
            body["attempts"].append({"stage":"工具能力检查","category":"permissions",
                "error":"现有观察工具只识别明确授权的单个测试窗口。列出桌面应用或全局窗口需要额外授权工具，数据技能无权访问。"})
            body["blocked"] = True
            progress("工具权限检查未通过")
        else:
            self.generate(body,target,checkpoint,telemetry,progress,key)
        self.save_draft(key,body)
        return key,body

    def generate(self,body,target,checkpoint,telemetry,progress,key):
        profile = self.agent.models.coding
        functions = ", ".join(sorted(FUNCTIONS))
        methods = ", ".join(sorted(METHODS))
        expression_rule = (
            "The code field must be ONE Python expression using the variable data. "
            "The host adds the function signature and return statement. "
            "Do not write def, return, type annotations, comments or multiple statements. "
            'Example for sorting a list: {"code":"sorted(data)"}. ')
        rules = (expression_rule+
            "data is one JSON value "
            "(object, list, string, number, boolean or null). The return value must be JSON serializable. "
            "Allowed: indexing/slices, literals, inline x if condition else y, comparisons, + - / //, builtins "
            +functions+" and methods "+methods+". Builtins and methods use positional arguments only. "
            "No imports, dependencies, comprehensions, assignment, multiply, modulo, filesystem, desktop, network or commands. "
            "The runtime provides no access to registered desktop/file tools. "
            "sum(data) adds numeric elements, len(data) counts elements, and sorted(data) orders elements. "
            "Return only schema-valid JSON.")
        budget = profile.tokens
        last = None
        for index in range(4):
            checkpoint()
            attempt = {"stage":"生成代码" if index==0 else f"修复 {index}/3","model_calls":[],"tests":[]}
            body["attempts"].append(attempt)
            progress(attempt["stage"])
            try:
                if body.get("tests"):
                    schema = Repair
                    prompt = {"request":body["goal"],"candidate":body["code"],"fixed_tests":body["tests"],
                              "diagnostics":{"error":last.get("error"),"tests":last.get("tests",[])}}
                    if index>1:
                        prompt.pop("candidate")
                    instruction = ("Implement the user request from the beginning using the fixed tests. Previous code is known wrong. "
                                   "Never copy failing behavior. Return only the code field with a corrected expression for all fixed inputs. "
                                   +rules)
                else:
                    schema = Proposal
                    prompt = {"request":body["goal"]}
                    if target and target.get("code") and profile.backend=="ollama":
                        prompt["previous_code"] = target["code"]
                    if last:
                        prompt["previous_failure"] = last.get("error")
                    instruction = rules+(
                        " Provide name, description, code, dependencies as [], and 2 to 4 named tests "
                        "with different JSON inputs and explicit expected values. Match the user's input type exactly, "
                        "e.g. pass lists as JSON arrays, never as quoted JSON strings.")
                data = json.dumps(prompt,ensure_ascii=False,allow_nan=False).encode("utf-8","backslashreplace").decode("utf-8")
                if len(data)+len(instruction)>profile.context_tokens*3:
                    raise SkillFailure("model","编程模型上下文不足以容纳完整代码和固定测试，请增加上下文或手动修改代码")
                try:
                    output_schema = generation_schema(schema,body["goal"],expression_rule)
                    response = self.agent.models.request("coding",instruction,data,schema=output_schema,
                        external=self.agent.models.granted("coding",profile),profile_override=profile.model_copy(update={"tokens":budget,"temperature":max(profile.temperature,.15*index)}),
                        checkpoint=checkpoint,telemetry=telemetry,trace=attempt["model_calls"].append)
                except Denied as error:
                    raise SkillFailure("permissions",str(error)) from error
                except ModelError as error:
                    code = getattr(error,"code","")
                    if code=="length":
                        budget = min(8192,max(budget+512,int(budget*1.5)))
                    raise SkillFailure("parse" if code in {"length","structured","protocol","empty","reasoning_only","limit","interrupted"} else "model",
                                       str(error)) from error
                try:
                    candidate = schema.model_validate(response).model_dump()
                except ValidationError as error:
                    messages = [(".".join(map(str,item["loc"])) or "响应根节点")+" "+item["msg"]
                                for item in error.errors(include_input=False,include_context=False)]
                    raise SkillFailure("parse","模型输出结构错误："+ "；".join(messages)) from error
                candidate["code"] = candidate_source(candidate["code"])
                body.update(candidate)
                if target:
                    body["name"] = target["name"]
                progress("审核代码、权限和依赖")
                audit_code = body["code"]
                if body["dependencies"]:
                    raise SkillFailure("dependency","依赖检查失败：当前隔离工具不提供 "+", ".join(body["dependencies"]))
                try:
                    audit(audit_code)
                except Denied as error:
                    raise SkillFailure("code",str(error)) from error
                progress("执行固定用例")
                def report(item,attempt=attempt):
                    attempt["tests"].append(item)
                    progress(item["name"]+(" 通过" if item["passed"] else " 失败"))
                body["sandbox_steps"] = test_package(body,checkpoint,report)
                body["ready"] = True
                attempt["passed"] = True
                progress("全部测试通过，等待注册确认")
            except SkillFailure as error:
                attempt.update(category=error.category,error=str(error),passed=False)
                last = attempt
                progress("未通过："+str(error).splitlines()[0])
            self.save_draft(key,body)
            if body["ready"] or attempt.get("category") in {"rules","dependency","model","permissions"}:
                break

    def manual(self,key,expected,code,proposal=None):
        with self.agent.personal.lock:
            body = self.get(key)
            if body["revision"]!=expected or body["kind"]!="python" or body.get("blocked"):
                raise Denied("此草稿版本不可修改")
            if body.get("tests"):
                if proposal is not None:
                    raise Denied("此草稿的测试已固定，只能修改代码")
                body["code"] = code
            elif proposal is not None:
                body.update(proposal.model_dump())
            else:
                raise Denied("请先提供包含代码和至少两个测试的完整技能草稿")
            attempt = {"stage":"人工修改","tests":[]}
            body["attempts"].append(attempt)
            body.update(ready=False,sandbox_steps=0)
            try:
                body["sandbox_steps"] = test_package(body,report=attempt["tests"].append)
                body["ready"] = attempt["passed"] = True
            except SkillFailure as error:
                attempt.update(category=error.category,error=str(error),passed=False)
            self.save_draft(key,body)
            return body

    def test(self,body,checkpoint=lambda:None):
        if body.get("kind")=="python":
            return test_package(body,checkpoint)
        if self.agent.disabled.intersection(body["tools"]) or self.agent.disabled_skills.intersection(body["workflow"]["actions"]):
            raise Denied("技能依赖的工具已停用")
        return self.agent.personal.test(body,self.agent.limits)

    def approve(self,key,expected):
        with self.agent.personal.lock:
            body = self.get(key)
            if expected!=body["revision"] or expected!=revision({k:v for k,v in body.items() if k!="revision"}):
                raise Denied("技能草稿版本已变更")
            if not body.get("ready",True):
                raise Denied("草稿需通过所有审核与隔离测试后才能注册")
            self.test(body)
            skill = self.agent.personal.register(body)
            with self.store.db() as db:
                db.execute("DELETE FROM skill_drafts WHERE id=?",(key,))
            self.store.event(None,"skill_registered",skill["id"])
            return skill

    def invoke(self,skill,value):
        if not skill["enabled"]:
            raise Denied("该技能已停用")
        started = monotonic()
        success = False
        try:
            result = execute(skill["code"],value)
            success = True
            return result
        finally:
            self.agent.personal.record(skill["id"],success,monotonic()-started)
