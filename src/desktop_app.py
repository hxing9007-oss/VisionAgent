"""使用 WebView2 承载本机工作台，窗口退出时回收服务进程。"""
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import subprocess
import sys
from threading import Thread
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.parse import urlencode, urlsplit

from src.vision.workspace import APP as BASE_DIR

OUTPUTS_DIR = BASE_DIR/"outputs"


def backend():
    import uvicorn
    from src.vision.api import make_app

    app = make_app()
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen(16)
        config = uvicorn.Config(app, log_level="warning",
                                access_log=False,proxy_headers=False,limit_concurrency=16,lifespan="on",
                                timeout_graceful_shutdown=3)
        server = uvicorn.Server(config)
        def stop():
            sys.stdin.buffer.read()
            server.should_exit = True
        def announce():
            deadline = monotonic()+30
            while not server.started and not server.should_exit and monotonic()<deadline:
                sleep(.025)
            if server.started:
                print(json.dumps({"base":f"http://127.0.0.1:{listener.getsockname()[1]}",
                                  "key":app.state.token}),flush=True)
        Thread(target=stop,daemon=True).start()
        Thread(target=announce,daemon=True).start()
        server.run(sockets=[listener])


def run():
    os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--disable-extensions"
    import webview
    target = OUTPUTS_DIR/"visionagent"
    target.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=target/"desktop.log",encoding="utf-8",level=logging.WARNING)
    binary = Path(sys.executable).with_name("python.exe")
    with (target/"server.log").open("ab") as log:
        worker = subprocess.Popen([str(binary),"-u","-m","src.desktop_app","--backend"],
            cwd=BASE_DIR,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding="utf-8",
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        ready = Queue(maxsize=1)
        Thread(target=lambda:ready.put(worker.stdout.readline()),daemon=True).start()
        try:
            try:
                state = json.loads(ready.get(timeout=45))
            except (Empty,ValueError) as exc:
                raise RuntimeError("本机后端启动失败，请查看 outputs/visionagent/server.log") from exc
            base = state.pop("base")
            if urlsplit(base).hostname!="127.0.0.1":
                raise RuntimeError("本机服务地址无效")
            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.settings["ALLOW_FILE_URLS"] = False
            webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = False
            class Dialogs:
                def directory(self):
                    if urlsplit(window.get_current_url()).hostname != "127.0.0.1":
                        return None
                    selected = window.create_file_dialog(webview.FileDialog.FOLDER,allow_multiple=False)
                    return selected[0] if selected else None

            window = webview.create_window("VisionAgent | 桌面智能体",base+"/#"+urlencode(state),
                                  width=1360,height=870,min_size=(900,620),background_color="#f5f6fa",js_api=Dialogs())
            def transfer_native_paths(event):
                if urlsplit(window.get_current_url()).netloc != urlsplit(base).netloc:
                    return
                files = [{"name":file.get("name"),"path":file["pywebviewFullPath"]}
                         for file in event.get("dataTransfer",{}).get("files",[])[:50]
                         if file.get("pywebviewFullPath")]
                window.run_js("window.dispatchEvent(new CustomEvent('visionagent-native-drop',{detail:"+
                              json.dumps(files,ensure_ascii=True)+"}));")

            def bind_drop():
                from webview.dom import DOMEventHandler
                if dialogue := window.dom.get_element("#assistant"):
                    dialogue.on("drop",DOMEventHandler(transfer_native_paths,prevent_default=True))

            window.events.loaded += bind_drop
            # Keep the user-data directory alive until the WebView2 controller exits.
            with TemporaryDirectory(prefix="webview-",dir=target,ignore_cleanup_errors=True) as profile:
                webview.start(gui="edgechromium",private_mode=True,storage_path=profile)
        finally:
            worker.stdin.close()
            try:
                worker.wait(timeout=6)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=5)
            worker.stdout.close()


if __name__=="__main__":
    if "--backend" in sys.argv:
        backend()
    else:
        try:
            run()
        except Exception:
            logging.exception("Desktop startup failed")
            if sys.platform=="win32":
                from ctypes import windll
                windll.user32.MessageBoxW(None,
                    "无法启动桌面应用。请检查项目依赖、Edge WebView2 和 outputs/visionagent 中的日志。",
                    "VisionAgent",0x10)
            raise
