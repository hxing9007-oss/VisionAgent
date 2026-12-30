"""Workspace grants, Windows path checks and verified file mutations."""
from hashlib import sha256
import os
from pathlib import Path, PureWindowsPath
import re
from tempfile import NamedTemporaryFile
from stat import FILE_ATTRIBUTE_REPARSE_POINT
from unicodedata import normalize

APP = Path(__file__).resolve().parents[2]
MIB = 1024 * 1024
MAX_FILE = 512 * MIB
MAX_FILES = 80
UNSAFE = re.compile(r'[<>:"|?*\x00-\x1f]')
RESERVED = re.compile(r"(?i)^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\.|$)")


class Denied(ValueError):
    pass


def plain(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if path.is_symlink() or getattr(info, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
        raise Denied("工作区不允许链接、目录联接或重解析点")
    if path.is_file() and info.st_nlink > 1:
        raise Denied("不读取含多个硬链接的文件")


def component(part):
    if (not part or part in {".",".."} or part.endswith((".", " ")) or
            UNSAFE.search(part) or RESERVED.match(part) or len(part) > 160):
        raise Denied("文件名或路径段不受支持")
    return part


def snapshot(path,limit=MAX_FILE):
    plain(path)
    if not path.is_file():
        raise Conflict("文件已移动或不存在，请重新生成计划")
    info = path.stat()
    if info.st_size > limit:
        raise Denied(f"文件超过当前工作区限制（{limit//MIB} MiB），可在高级设置调整")
    return f"{info.st_dev:x}:{info.st_ino:x}:{info.st_size:x}:{info.st_mtime_ns:x}:{info.st_ctime_ns:x}"


def fingerprint(path,stop=lambda:None,limit=MAX_FILE):
    before = snapshot(path,limit)
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(MIB):
            stop()
            digest.update(block)
    if snapshot(path,limit) != before:
        raise Conflict("文件在读取期间发生变化")
    return digest.hexdigest()


class Workspace:
    def __init__(self, raw, limit=MAX_FILE):
        self.limit = limit
        raw = os.fspath(raw)
        given = Path(raw)
        if not given.is_absolute() or given.drive.startswith("\\") or ".." in given.parts:
            raise Denied("请选择本机绝对目录")
        for part in given.parts[1:]:
            component(part)
        for parent in [*reversed(given.parents), given]:
            plain(parent)
        if not given.is_dir():
            raise Denied("授权目录不存在")
        self.root = given.resolve(strict=True)
        protected = [APP, Path(os.environ.get("SystemRoot","C:/Windows")).resolve()]
        if any(base.is_relative_to(self.root) or self.root.is_relative_to(base) for base in protected):
            raise Denied("请选择项目目录之外的专用任务文件夹")

    def at(self, relative):
        name = PureWindowsPath(relative)
        if name.anchor or not name.parts:
            raise Denied("工具仅接受工作区相对路径")
        current = self.root
        plain(current)
        for part in name.parts:
            current = current / component(part)
            plain(current)
        if not current.resolve().is_relative_to(self.root):
            raise Denied("路径超出工作区")
        return current

    def list(self):
        result = []
        for p in sorted(self.root.iterdir(), key=lambda item: item.name.casefold()):
            try:
                component(p.name)
                plain(p)
            except Denied:
                continue
            if p.is_file() and not p.name.startswith((".", "~$")):
                result.append({"name":p.name,"bytes":p.stat().st_size,"extension":p.suffix.lower()})
                if len(result)>MAX_FILES:
                    raise Denied("单次任务最多处理 80 个顶层文件")
        return result

    def select(self,names):
        records = {}
        for name in names:
            if any(part.startswith((".", "~$")) for part in PureWindowsPath(name).parts):
                raise Denied("附件不能引用隐藏文件或临时文件")
            path = self.at(name)
            snapshot(path,self.limit)
            relative = path.relative_to(self.root).as_posix()
            records.setdefault(relative.casefold(),{"name":relative,"bytes":path.stat().st_size,
                                                   "extension":path.suffix.lower()})
        return list(records.values())

    def checked(self, name, expected, stop=lambda:None):
        source = self.at(name)
        observed = (snapshot(source,self.limit) if ":" in expected
                    else fingerprint(source,stop,self.limit))
        if observed != expected:
            raise Conflict("源文件在计划生成后有变化")
        return source

    def mkdir(self, name):
        destination = self.at(name)
        destination.mkdir(parents=True, exist_ok=True)
        return self.at(name)

    def destination(self, name):
        path = self.at(name)
        if path.exists():
            raise Conflict("目标文件已存在")
        parent = PureWindowsPath(name).parent
        if parent.parts:
            self.mkdir(str(parent))
        return self.at(name)

    def move(self, source, target, expected, stop=lambda:None):
        src = self.checked(source, expected, stop)
        dst = self.destination(target)
        # Windows rename without replace fails atomically if the destination already exists.
        stop()
        os.rename(src, dst)
        if fingerprint(dst,limit=self.limit) != expected or src.exists():
            raise Conflict("移动后校验失败")
        return expected

    def copy(self, source, target, expected, stop=lambda:None):
        src = self.checked(source, expected, stop)
        dst = self.destination(target)
        temporary = None
        try:
            with src.open("rb") as source_file, NamedTemporaryFile(dir=dst.parent,prefix="visionagent-",delete=False) as result:
                temporary = Path(result.name)
                while block := source_file.read(MIB):
                    stop()
                    result.write(block)
            if fingerprint(temporary,stop,self.limit)!=expected:
                raise Conflict("复制后校验失败")
            stop()
            os.rename(temporary,dst)
            temporary = None
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
        return expected


class Conflict(ValueError):
    pass


def safe_stem(text, fallback):
    name = normalize("NFKC", text).strip()
    name = re.sub(r"[^\w\u4e00-\u9fff .-]+", "", name).strip(" .")[:52].rstrip(" .")
    if not name or RESERVED.match(name):
        return fallback
    return name

def managed_directory(cid):
    if re.fullmatch(r"[0-9a-f]{32}",cid) is None:
        raise Denied("会话目录标识无效")
    local = Path(os.environ.get("LOCALAPPDATA",Path.home()))
    return local/"VisionAgent"/"Attachments"/cid


def managed_workspace(cid,limit):
    directory = managed_directory(cid)
    for parent in [*reversed(directory.parents),directory]:
        plain(parent)
    directory.mkdir(parents=True,exist_ok=True)
    return Workspace(directory,limit)
