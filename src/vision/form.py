"""A Win32 test application with standard accessibility controls."""
import ctypes as c
from ctypes import wintypes as w
import json
import sys

USER = c.windll.user32
KERNEL = c.windll.kernel32
WM_DESTROY, WM_COMMAND, WM_SETFONT = 2, 0x111, 0x30
LRESULT = c.c_ssize_t
PROC = c.WINFUNCTYPE(LRESULT,w.HWND,w.UINT,w.WPARAM,w.LPARAM)
LABELS = {"name":("Full name",1101), "email":("Email address",1102),
          "department":("Department",1103), "notes":("Notes",1104)}
SUBMIT, STATUS, RESET = 1201, 1202, 1203
HELP, INSTRUCTIONS = 1301, 1401

USER.DefWindowProcW.argtypes = [w.HWND,w.UINT,w.WPARAM,w.LPARAM]
USER.DefWindowProcW.restype = LRESULT
USER.CreateWindowExW.argtypes = [w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,c.c_int,c.c_int,c.c_int,c.c_int,
                               w.HWND,w.HMENU,w.HINSTANCE,w.LPVOID]
USER.CreateWindowExW.restype = w.HWND
USER.SendMessageW.argtypes = [w.HWND,w.UINT,w.WPARAM,w.LPARAM]
USER.SendMessageW.restype = LRESULT
USER.GetWindowTextW.argtypes = [w.HWND,w.LPWSTR,c.c_int]
USER.SetWindowTextW.argtypes = [w.HWND,w.LPCWSTR]
KERNEL.GetModuleHandleW.restype = w.HMODULE


class WindowClass(c.Structure):
    _fields_ = [("style",w.UINT),("procedure",PROC),("extra_class",c.c_int),("extra_window",c.c_int),
                ("instance",w.HINSTANCE),("icon",w.HICON),("cursor",w.HANDLE),("background",w.HBRUSH),
                ("menu_name",w.LPCWSTR),("class_name",w.LPCWSTR)]


def enable_dpi():
    try:
        USER.SetProcessDpiAwarenessContext.argtypes = [c.c_void_p]
        USER.SetProcessDpiAwarenessContext(c.c_void_p(-4))
    except AttributeError:
        pass


def run(token):
    enable_dpi()
    instance = KERNEL.GetModuleHandleW(None)
    controls = {}
    submissions = 0

    def text(handle):
        buffer = c.create_unicode_buffer(300)
        USER.GetWindowTextW(handle,buffer,len(buffer))
        return buffer.value

    @PROC
    def procedure(handle,message,word,long):
        nonlocal submissions
        if message==WM_DESTROY:
            USER.PostQuitMessage(0)
            return 0
        if message==WM_COMMAND and (word & 0xffff)==HELP:
            USER.SetWindowTextW(controls["status"],"Help menu selected")
            return 0
        if message==WM_COMMAND and (word & 0xffff) in (SUBMIT,RESET):
            if (word & 0xffff)==RESET:
                for label,_ in LABELS.values():
                    USER.SetWindowTextW(controls[label],"")
                USER.SetWindowTextW(controls["status"],"Ready")
            else:
                valid = bool(text(controls["Full name"]).strip() and "@" in text(controls["Email address"]))
                submissions += 1
                USER.SetWindowTextW(controls["status"],f"Saved locally {submissions}" if valid else "Name and email required")
            return 0
        return USER.DefWindowProcW(handle,message,word,long)

    name = "VisionAgentFixture"
    data = WindowClass(0,procedure,0,0,instance,None,None,6,None,name)
    if not USER.RegisterClassW(c.byref(data)):
        raise OSError("无法注册测试窗体")
    handle = USER.CreateWindowExW(0,name,"VisionAgent Office Form "+token,0x00CA0000,
                                  140,130,630,620,None,None,instance,None)
    if not handle:
        raise OSError("无法创建测试窗体")
    c.windll.gdi32.GetStockObject.restype = w.HGDIOBJ
    font = c.windll.gdi32.GetStockObject(17)

    def control(key,kind,title,style,x,y,width,height,ident=0):
        child = USER.CreateWindowExW(0,kind,title,0x50000000 | style,x,y,width,height,
                                     handle,w.HMENU(ident),instance,None)
        if not child:
            raise OSError("无法创建表单控件")
        USER.SendMessageW(child,WM_SETFONT,font,1)
        controls[key] = child

    control("title","STATIC","Office Intake Form",0,31,29,520,26,1001)
    control("caption","STATIC","Use fictional records for the local VisionAgent demonstration.",0,31,60,540,23,1002)
    for index, (label,ident) in enumerate(LABELS.values()):
        y = 110+index*57
        control("label"+label,"STATIC",label,0,32,y+5,140,30,ident+500)
        control(label,"EDIT","",0x00810080,177,y,379,32,ident)
    control("submit","BUTTON","Save locally",0x10001,176,346,125,36,SUBMIT)
    control("reset","BUTTON","Clear form",0x10000,316,346,120,36,RESET)
    control("status","STATIC","Ready",0,31,414,510,24,STATUS)
    USER.CreateMenu.restype = w.HMENU
    USER.CreatePopupMenu.restype = w.HMENU
    USER.AppendMenuW.argtypes = [w.HMENU,w.UINT,c.c_size_t,w.LPCWSTR]
    USER.SetMenu.argtypes = [w.HWND,w.HMENU]
    menu,help_menu = USER.CreateMenu(),USER.CreatePopupMenu()
    USER.AppendMenuW(help_menu,0,HELP,"Instructions")
    USER.AppendMenuW(menu,0x10,help_menu,"Help")
    USER.SetMenu(handle,menu)
    instructions = "\r\n".join([
        "Office Intake guidance","Use a fictional spreadsheet.", "Select a row after the header.",
        "Review the plan before approving.", "Blank optional fields are accepted.",
        "Saved locally means validation passed.", "Clear form resets all editable fields.",
        "The task monitor records successful steps.", "The source spreadsheet remains in place.",
        "This window stores the current form in memory.", "Restart the test form to clear the current record."
    ])
    control("guide","EDIT",instructions,0x00A10844,31,450,530,75,INSTRUCTIONS)
    USER.ShowWindow(handle,5)
    USER.UpdateWindow(handle)
    print(json.dumps({"handle":handle,"pid":KERNEL.GetCurrentProcessId()}),flush=True)
    message = w.MSG()
    while USER.GetMessageW(c.byref(message),None,0,0)>0:
        if not USER.IsDialogMessageW(handle,c.byref(message)):
            USER.TranslateMessage(c.byref(message))
            USER.DispatchMessageW(c.byref(message))


if __name__=="__main__":
    run(sys.argv[1])
