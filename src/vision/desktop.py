"""Scoped Windows UI Automation, on-demand window capture and OCR evidence."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from functools import lru_cache
import json
from pathlib import Path
from queue import Queue, Empty
import secrets
import subprocess
import sys
from threading import Lock, RLock, Thread
from time import monotonic, sleep

from PIL import Image

from .form import HELP, INSTRUCTIONS, LABELS, STATUS, SUBMIT, USER, enable_dpi
from .workspace import APP, Denied

GDI = c.windll.gdi32
OCR_LOCK = Lock()
USER.GetWindowTextW.argtypes = [w.HWND,w.LPWSTR,c.c_int]
USER.GetWindowThreadProcessId.argtypes = [w.HWND,c.POINTER(w.DWORD)]
USER.GetWindowRect.argtypes = [w.HWND,c.POINTER(w.RECT)]
USER.IsWindow.argtypes = [w.HWND]
USER.IsIconic.argtypes = [w.HWND]
USER.GetWindowDC.argtypes = [w.HWND]
USER.GetWindowDC.restype = w.HDC
USER.ReleaseDC.argtypes = [w.HWND,w.HDC]
USER.PrintWindow.argtypes = [w.HWND,w.HDC,w.UINT]
USER.SetForegroundWindow.argtypes = [w.HWND]
USER.PostMessageW.argtypes = [w.HWND,w.UINT,w.WPARAM,w.LPARAM]
GDI.CreateCompatibleDC.argtypes = [w.HDC]
GDI.CreateCompatibleDC.restype = w.HDC
GDI.CreateDIBSection.argtypes = [w.HDC,c.c_void_p,w.UINT,c.POINTER(c.c_void_p),w.HANDLE,w.DWORD]
GDI.CreateDIBSection.restype = w.HBITMAP
GDI.SelectObject.argtypes = [w.HDC,w.HGDIOBJ]
GDI.SelectObject.restype = w.HGDIOBJ
GDI.DeleteObject.argtypes = [w.HGDIOBJ]
GDI.DeleteDC.argtypes = [w.HDC]
enable_dpi()


class BitmapHeader(c.Structure):
    _fields_ = [("size",w.DWORD),("width",w.LONG),("height",w.LONG),("planes",w.WORD),
                ("depth",w.WORD),("compression",w.DWORD),("bytes",w.DWORD),
                ("xres",w.LONG),("yres",w.LONG),("colors",w.DWORD),("important",w.DWORD)]


@lru_cache(maxsize=1)
def ocr_engine():
    import rapidocr
    weights = Path(rapidocr.__file__).parent / "models"
    if not all((weights/name).is_file() for name in (
        "ch_PP-OCRv4_det_mobile.onnx","ch_ppocr_mobile_v2.0_cls_mobile.onnx","ch_PP-OCRv4_rec_mobile.onnx"
    )):
        raise ValueError("本地 RapidOCR 权重缺失")
    return rapidocr.RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads":2,
                                     "EngineConfig.onnxruntime.inter_op_num_threads":2})


def ocr(image):
    import cv2
    import numpy as np
    data = np.asarray(image)
    enlarged = image.width<1050
    if enlarged:
        data = cv2.resize(data,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)
    with OCR_LOCK:
        result = ocr_engine()(cv2.cvtColor(data,cv2.COLOR_RGB2BGR),use_cls=True)
    if result.boxes is None:
        return []
    scale = 1.5 if enlarged else 1
    rows = []
    for poly,text,score in zip(result.boxes,result.txts,result.scores):
        x,y = zip(*poly)
        rows.append({"name":str(text)[:180],"role":"text","box":[round(t/scale) for t in (min(x),min(y),max(x),max(y))],
                     "score":float(score),"source":"RapidOCR"})
    return rows


class TestWindow:
    def __init__(self):
        self.lock = RLock()
        self.proc = None
        self.handle = None
        self.token = None

    def open(self):
        with self.lock:
            if self.proc and self.proc.poll() is None and self.handle:
                return self.identity()
            self.token = secrets.token_hex(6)
            executable = Path(sys.executable).with_name("python.exe")
            self.proc = subprocess.Popen([str(executable),"-u","-m","src.vision.form",self.token],
                cwd=APP,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            queue = Queue(maxsize=1)
            Thread(target=lambda:queue.put(self.proc.stdout.readline()),daemon=True).start()
            try:
                data = json.loads(queue.get(timeout=8))
                self.handle,self.pid = data["handle"],data["pid"]
                return self.identity()
            except (Empty,ValueError,KeyError):
                self.close()
                raise ValueError("测试表单无法启动") from None

    def identity(self):
        title = c.create_unicode_buffer(220)
        pid = w.DWORD()
        if (not self.proc or self.proc.poll() is not None or not self.handle or not USER.IsWindow(self.handle)
                or not USER.GetWindowThreadProcessId(self.handle,c.byref(pid)) or pid.value!=self.pid
                or not USER.GetWindowTextW(self.handle,title,len(title))
                or title.value!="VisionAgent Office Form "+self.token):
            raise Denied("测试窗口已关闭或授权失效")
        rect = w.RECT()
        if USER.IsIconic(self.handle) or not USER.GetWindowRect(self.handle,c.byref(rect)):
            raise Denied("请展开测试窗口后再试")
        return {"title":title.value.rsplit(" ",1)[0],"x":rect.left,"y":rect.top,
                "width":rect.right-rect.left,"height":rect.bottom-rect.top,
                "dpi":USER.GetDpiForWindow(self.handle),"pid":self.pid}

    def capture(self):
        with self.lock:
            state = self.identity()
            width,height = state["width"],state["height"]
            if not 0<width*height<=6_000_000:
                raise Denied("窗口截图尺寸超限")
            dc = USER.GetWindowDC(self.handle)
            mem = GDI.CreateCompatibleDC(dc)
            bits = c.c_void_p()
            header = BitmapHeader(c.sizeof(BitmapHeader),width,-height,1,32,0,0,0,0,0,0)
            bitmap = GDI.CreateDIBSection(mem,c.byref(header),0,c.byref(bits),None,0)
            previous = GDI.SelectObject(mem,bitmap) if bitmap else None
            try:
                if not dc or not mem or not bits or not USER.PrintWindow(self.handle,mem,2):
                    raise ValueError("无法获取授权窗口图像")
                raw = c.string_at(bits,width*height*4)
                return Image.frombytes("RGB",(width,height),raw,"raw","BGRX",0,1),state
            finally:
                if previous:
                    GDI.SelectObject(mem,previous)
                if bitmap:
                    GDI.DeleteObject(bitmap)
                if mem:
                    GDI.DeleteDC(mem)
                if dc:
                    USER.ReleaseDC(self.handle,dc)

    @contextmanager
    def automation(self):
        import uiautomation as auto
        state = self.identity()
        with auto.UIAutomationInitializerInThread():
            yield auto.ControlFromHandle(self.handle),state

    def elements(self):
        with self.lock,self.automation() as (window,state):
            entries = []
            known = {str(ident):key for key,(_,ident) in LABELS.items()}
            for child in window.GetChildren():
                rect = child.BoundingRectangle
                key = known.get(child.AutomationId)
                entries.append({"id":key or child.AutomationId,"name":LABELS[key][0] if key else child.Name[:140],
                                "role":child.ControlTypeName,"enabled":bool(child.IsEnabled),
                                "box":[rect.left-state["x"],rect.top-state["y"],rect.right-state["x"],rect.bottom-state["y"]],
                                "source":"UI Automation"})
            return entries

    def layout(self):
        state = self.identity()
        return [[e["id"],e["role"],e["box"],e["enabled"]] for e in self.elements()
                if e["id"] in LABELS or e["id"]==str(SUBMIT)] + [[state["dpi"],state["width"],state["height"],state["pid"],self.token]]

    def fill(self, values, expected_layout, *, stop=lambda:None):
        with self.lock,self.automation() as (window,_):
            if self.layout()!=expected_layout:
                raise Denied("控件布局已变化，需要重新预览")
            submitted = window.ButtonControl(AutomationId=str(SUBMIT),searchDepth=2)
            fields = []
            for key,value in values.items():
                if key not in LABELS:
                    raise Denied("超出授权表单字段")
                _, ident = LABELS[key]
                control = window.EditControl(AutomationId=str(ident),searchDepth=2)
                if not control.Exists(.7) or not control.IsEnabled:
                    raise Denied("输入目标不可用")
                pattern = control.GetValuePattern()
                fields.append((pattern,pattern.Value,value))
            if not submitted.Exists(.7) or not submitted.IsEnabled:
                raise Denied("提交按钮不可用")
            status = window.TextControl(AutomationId=str(STATUS),searchDepth=2)
            previous_status = status.Name if status.Exists(.7) else ""
            try:
                for pattern,_,value in fields:
                    stop()
                    self.identity()
                    pattern.SetValue(value)
                    deadline = monotonic()+1
                    while pattern.Value!=value and monotonic()<deadline:
                        stop()
                        sleep(.04)
                    if pattern.Value!=value:
                        raise ValueError("输入回读不一致")
                stop()
                self.identity()
                submitted.GetInvokePattern().Invoke()
                deadline = monotonic()+4
                while monotonic()<deadline:
                    stop()
                    if status.Exists(.2) and status.Name.startswith("Saved locally ") and status.Name!=previous_status:
                        break
                    sleep(.05)
                else:
                    raise ValueError("测试窗口未确认本次保存")
            except Exception:
                self.identity()
                for pattern,previous,_ in fields:
                    pattern.SetValue(previous)
                raise
            return {"fields":list(values),"verified":len(fields),"saved":True}

    def focus(self):
        with self.lock:
            self.identity()
            return bool(USER.SetForegroundWindow(self.handle))

    def command(self,action):
        with self.lock,self.automation() as (window,_):
            if action=="help":
                USER.SendMessageW(self.handle,0x111,HELP,0)
                status = window.TextControl(AutomationId=str(STATUS),searchDepth=2)
                if not status.Exists(.5) or status.Name!="Help menu selected":
                    raise ValueError("无法验证帮助菜单操作")
                return {"message":status.Name}
            if action=="scroll":
                USER.GetDlgItem.argtypes = [w.HWND,c.c_int]
                USER.GetDlgItem.restype = w.HWND
                target = USER.GetDlgItem(self.handle,INSTRUCTIONS)
                if not target:
                    raise Denied("未找到授权的说明控件")
                before = USER.SendMessageW(target,0x00CE,0,0)
                USER.SendMessageW(target,0x0115,1 if before==0 else 0,0)
                USER.SendMessageW(target,0x0115,1 if before==0 else 0,0)
                after = USER.SendMessageW(target,0x00CE,0,0)
                if before==after:
                    raise ValueError("说明区域未发生滚动")
                return {"message":f"说明区域首行从 {before+1} 变为 {after+1}"}
            raise Denied("未注册的窗口操作")

    def close(self):
        with self.lock:
            proc = self.proc
            if proc and proc.poll() is None:
                try:
                    if self.handle and USER.IsWindow(self.handle):
                        USER.PostMessageW(self.handle,16,0,0)
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=3)
            if proc and proc.stdout:
                proc.stdout.close()
            self.handle = self.proc = self.token = None

def application_names(process_ids, process_name):
    names = {}
    for pid in dict.fromkeys(process_ids):
        name = process_name(pid)
        if name:
            label = Path(name).stem
            names.setdefault(label.casefold(),label)
    return sorted(names.values(),key=str.casefold)


def visible_apps(stop=lambda:None):
    """List same-user applications with visible top-level windows; collect no window titles."""
    import psutil

    process_ids = []
    callback_type = c.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
    USER.EnumWindows.argtypes = [callback_type,w.LPARAM]
    USER.EnumWindows.restype = w.BOOL
    USER.IsWindowVisible.argtypes = [w.HWND]
    dwm = c.windll.dwmapi.DwmGetWindowAttribute
    dwm.argtypes = [w.HWND,w.DWORD,c.c_void_p,w.DWORD]
    account = psutil.Process().username().casefold()

    @callback_type
    def collect(hwnd,_):
        cloak = w.DWORD()
        if USER.IsWindowVisible(hwnd) and not (dwm(hwnd,14,c.byref(cloak),c.sizeof(cloak))==0 and cloak.value):
            pid = w.DWORD()
            USER.GetWindowThreadProcessId(hwnd,c.byref(pid))
            if pid.value:
                process_ids.append(pid.value)
        return True

    if not USER.EnumWindows(collect,0):
        raise OSError("无法枚举当前桌面窗口")

    def get_name(pid):
        stop()
        try:
            item = psutil.Process(pid)
            return item.name() if item.username().casefold()==account else ""
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            return ""

    return application_names(process_ids,get_name)
