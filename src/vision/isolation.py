"""Windows-only runner for the reviewed data-expression subset. No host fallback."""
import ctypes as c
from ctypes import wintypes as w
from contextlib import ExitStack
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
import shutil
from subprocess import list2cmdline
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import uuid4
from zipfile import ZipFile

from .workspace import Denied


class Startup(c.Structure):
    _fields_ = ([(name, w.DWORD if name=="cb" else w.LPWSTR) for name in ("cb","reserved","desktop","title")]
                + [(name,w.DWORD) for name in ("x","y","cx","cy","cols","rows","fill","flags")]
                + [("show",w.WORD),("reserved_size",w.WORD),("buffer",c.c_void_p)]
                + [(name,w.HANDLE) for name in ("stdin","stdout","stderr","attributes")])


class Process(c.Structure):
    _fields_ = [("process",w.HANDLE),("thread",w.HANDLE),("pid",w.DWORD),("tid",w.DWORD)]


class Capabilities(c.Structure):
    _fields_ = [("sid",c.c_void_p),("capabilities",c.c_void_p),("count",w.DWORD),("reserved",w.DWORD)]


def required(flag):
    if not flag:
        raise c.WinError(c.get_last_error())


@lru_cache(maxsize=1)
def library():
    """Only ship the Python modules required by the fixed JSON worker."""
    raw = BytesIO()
    lib = Path(sys.base_prefix)/"Lib"
    files = [lib/(name+".py") for name in (
        "abc","codecs","copyreg","enum","functools","keyword","operator","reprlib","types",
        "warnings","weakref","_weakrefset","_collections_abc","_sitebuiltins","io","stat",
        "genericpath","ntpath","os","posixpath","_py_abc","contextlib","sre_parse")]
    for name in ("encodings","collections","re","json"):
        files.extend((lib/name).glob("*.py"))
    with ZipFile(raw,"w") as package:
        for path in files:
            if path.is_file():
                package.write(path,path.relative_to(lib).as_posix())
    return raw.getvalue()


def runtime(root,sid):
    import win32security as sec
    import ntsecuritycon as acl
    # Only this disposable directory gets a new read/execute ACE, never the project or Python installation.
    mode = sec.DACL_SECURITY_INFORMATION
    info = sec.GetNamedSecurityInfo(str(root),sec.SE_FILE_OBJECT,mode)
    dacl = info.GetSecurityDescriptorDacl()
    dacl.AddAccessAllowedAceEx(sec.ACL_REVISION,3,acl.FILE_GENERIC_READ|acl.FILE_GENERIC_EXECUTE,sid)
    sec.SetNamedSecurityInfo(str(root),sec.SE_FILE_OBJECT,mode,None,None,dacl,None)
    base = Path(sys.base_prefix)
    stem = f"python{sys.version_info.major}{sys.version_info.minor}"
    for name in ("python.exe",stem+".dll","vcruntime140.dll","vcruntime140_1.dll"):
        if (base/name).is_file():
            shutil.copyfile(base/name,root/name)
    (root/"lib.zip").write_bytes(library())
    (root/(stem+"._pth")).write_text("lib.zip\n",encoding="ascii")


def token_check(process,expected_sid):
    import win32security as sec
    adv = c.WinDLL("advapi32",use_last_error=True)
    token = sec.OpenProcessToken(process,0x0008)
    try:
        def info(kind):
            buf = c.create_string_buffer(4096)
            required(adv.GetTokenInformation(w.HANDLE(int(token)),kind,buf,len(buf),c.byref(w.DWORD())))
            return buf
        sid_info = info(31)
        if (w.DWORD.from_buffer(info(29)).value!=1 or w.DWORD.from_buffer(info(30)).value!=0
                or not adv.EqualSid(c.c_void_p.from_buffer(sid_info),expected_sid)):
            raise Denied("未取得预期的无能力 AppContainer 令牌，禁止执行")
    finally:
        token.Close()


def _run(worker,payload):
    import msvcrt
    import win32job as job
    import win32security as sec
    kernel = c.WinDLL("kernel32",use_last_error=True)
    userenv = c.WinDLL("userenv",use_last_error=True)
    adv = c.WinDLL("advapi32",use_last_error=True)
    sid = c.c_void_p()
    with ExitStack() as cleanup:
        name = "VisionAgent.Isolated."+uuid4().hex
        status = userenv.CreateAppContainerProfile(name,name,name,None,0,c.byref(sid))
        if status or not sid.value:
            raise OSError(f"无法分配 AppContainer SID {status:#x}")
        cleanup.callback(userenv.DeleteAppContainerProfile,name)
        cleanup.callback(adv.FreeSid,sid)
        size = adv.GetLengthSid(sid)
        root = Path(cleanup.enter_context(TemporaryDirectory(prefix="va-restricted-")))
        runtime(root,sec.SID(c.string_at(sid,size)))
        files = [cleanup.enter_context(TemporaryFile()) for _ in range(3)]
        files[0].write(payload.encode("ascii"))
        files[0].seek(0)
        handles = (w.HANDLE*3)(*(msvcrt.get_osfhandle(f.fileno()) for f in files))
        attr_bytes = c.c_size_t()
        kernel.InitializeProcThreadAttributeList(None,2,0,c.byref(attr_bytes))
        attributes = c.create_string_buffer(attr_bytes.value)
        required(kernel.InitializeProcThreadAttributeList(attributes,2,0,c.byref(attr_bytes)))
        cleanup.callback(kernel.DeleteProcThreadAttributeList,attributes)
        caps = Capabilities(sid,None,0,0)
        for key,value in ((0x20009,caps),(0x20002,handles)):  # SECURITY_CAPABILITIES and HANDLE_LIST
            required(kernel.UpdateProcThreadAttribute(attributes,0,c.c_size_t(key),c.byref(value),
                                                      c.c_size_t(c.sizeof(value)),None,None))
        startup = Startup()
        startup.cb = c.sizeof(startup)
        startup.flags = 0x100
        startup.stdin,startup.stdout,startup.stderr = handles
        startup.attributes = c.addressof(attributes)
        proc = Process()
        group = job.CreateJobObject(None,name)
        cleanup.callback(group.Close)
        info = job.QueryInformationJobObject(group,job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"].update(ActiveProcessLimit=1,
            LimitFlags=job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS|job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE|
                       job.JOB_OBJECT_LIMIT_PROCESS_MEMORY)
        info["ProcessMemoryLimit"] = 128*1024*1024
        job.SetInformationJobObject(group,job.JobObjectExtendedLimitInformation,info)
        exe = str(root/"python.exe")
        command = c.create_unicode_buffer(list2cmdline([exe,"-I","-S","-B","-X","utf8","-c",worker]))
        win = os.environ.get("SystemRoot","C:\\Windows")
        home = Path.home()
        variables = dict(SystemRoot=win,WINDIR=win,USERPROFILE=str(home),
                         LOCALAPPDATA=os.environ.get("LOCALAPPDATA",str(home/"AppData/Local")),
                         APPDATA=os.environ.get("APPDATA",str(home/"AppData/Roaming")),
                         TEMP=str(root),TMP=str(root))
        env = c.create_unicode_buffer("".join(f"{k}={v}\0" for k,v in sorted(variables.items())))
        try:
            for handle in handles:
                os.set_handle_inheritable(handle,True)
            required(kernel.CreateProcessW(exe,command,None,None,True,0x08080404,env,str(root),
                                           c.byref(startup),c.byref(proc)))
        finally:
            for handle in handles:
                os.set_handle_inheritable(handle,False)
        process,thread = w.HANDLE(proc.process),w.HANDLE(proc.thread)
        cleanup.callback(kernel.CloseHandle,process)
        cleanup.callback(kernel.CloseHandle,thread)
        try:
            job.AssignProcessToJobObject(group,proc.process)
            token_check(proc.process,sid)
            required(kernel.ResumeThread(thread)!=-1)
            if kernel.WaitForSingleObject(process,3000)!=0:
                raise Denied("受限运行超过 3 秒，已终止")
            exit_code = w.DWORD()
            required(kernel.GetExitCodeProcess(process,c.byref(exit_code)))
        finally:
            if kernel.WaitForSingleObject(process,0)!=0:
                kernel.TerminateProcess(process,1)
                kernel.WaitForSingleObject(process,2000)
        files[1].seek(0)
        files[2].seek(0)
        if exit_code.value:
            reason = files[2].read(1500).decode("utf8","replace").strip()
            raise Denied("隔离运行失败："+(reason or f"进程退出 {exit_code.value:#x}"))
        output = files[1].read(16001)
        if len(output)>16000:
            raise Denied("隔离结果超过上限")
        return output


def run_reviewed(worker,payload):
    if sys.platform!="win32":
        raise Denied("缺少 Windows AppContainer，已禁止执行代码技能")
    try:
        return _run(worker,payload)
    except Denied:
        raise
    except Exception as error:
        raise Denied(f"无法建立隔离环境，拒绝执行（{type(error).__name__}）") from error
