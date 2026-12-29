"""Load declarative skill descriptions for registered local capabilities."""
from pathlib import Path
import tomllib

from .workspace import Denied, plain
from .policy import sensitive, suspicious

DIRECTORY = Path(__file__).with_suffix("")


def reviewed(value):
    if len(value)>16384 or sensitive(value) or suspicious(value):
        raise Denied("技能清单或说明含未知指令、敏感数据或超出限制")
    return value


def load_skills(tools, builders):
    """Load only front matter. Skill bodies are opened by skill_body on demand."""
    result = {}
    for folder in sorted(DIRECTORY.iterdir()):
        source = folder/"SKILL.md"
        if not source.is_file():
            continue
        for part in (DIRECTORY,folder,source):
            plain(part)
        if source.stat().st_size>65536:
            raise Denied("技能文件超过 64 KiB 限制")
        with source.open(encoding="utf-8") as stream:
            if next(stream, "").strip() != "+++":
                raise ValueError("技能说明缺少元数据")
            header = []
            for line in stream:
                if line.strip()=="+++":
                    break
                header.append(line)
            else:
                raise ValueError(f"技能 {folder.name} 缺少元数据结束标记")
            data = tomllib.loads(reviewed("".join(header)))
        name = folder.name
        keywords = data.get("keywords",[])
        if not isinstance(keywords,list) or any(not isinstance(k,str) or not k.strip() for k in keywords):
            raise ValueError(f"技能 {name} 的关键词须为非空字符串列表")
        if name not in builders or not data["tools"] or any(tool not in tools for tool in data["tools"]):
            raise ValueError(f"技能 {name} 需要已注册的步骤构建器和工具")
        result[name] = {"id":name,"name":data["name"],"tools":data["tools"],
                        "keywords":keywords,"permission":data["permission"],"description":"；".join(tools[t].explanation for t in data["tools"])}
    if set(result)!=set(builders):
        raise ValueError("已注册技能缺少 SKILL.md")
    return result


def skill_body(name):
    if not name.isidentifier():
        raise Denied("无效的系统技能标识")
    source = DIRECTORY/name/"SKILL.md"
    for part in (DIRECTORY,source.parent,source):
        plain(part)
    if source.stat().st_size>65536:
        raise Denied("技能文件超过 64 KiB 限制")
    _, separator, body = source.read_text(encoding="utf-8").removeprefix("+++\n").partition("\n+++\n")
    if not separator:
        raise ValueError("技能说明缺少正文分隔符")
    return reviewed(body.strip())


def authorize(skills, actions, disabled, disabled_tools):
    for action in actions:
        if action not in skills or action in disabled:
            raise Denied("任务所需技能已停用或未注册")
        if all(name in disabled_tools for name in skills[action]["tools"]):
            raise Denied("任务所需工具已停用")
