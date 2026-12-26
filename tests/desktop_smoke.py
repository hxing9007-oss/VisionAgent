"""Run with python -m tests.desktop_smoke on Windows with Edge WebView2."""
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import traceback

import uvicorn
import webview

from src.vision.api import make_app
from src.vision.engine import Agent
from src.vision.store import Store


def exercise(window):
    def js(script):
        return window.evaluate_js(script)

    def expect(condition):
        start = monotonic()
        while monotonic()-start<15:
            if js("Boolean("+condition+")"):
                return
            sleep(.1)
        raise AssertionError(condition+" / "+str(js("document.getElementById('notice').textContent")))

    def click(selector):
        print("Checking",selector,flush=True)
        expect(f"document.querySelector('{selector}')")
        js(f"document.querySelector('{selector}').click()")

    expect("document.querySelector('#model').value==='auto'")
    click("#collapse")
    click("#collapse")
    click("[data-page=skills]")
    expect("document.querySelectorAll('.skill-row').length===11")
    click(".skill-row summary")
    click(".skill-row button")
    expect("document.querySelector('.skill-row summary').textContent.includes('已停用')")
    click(".skill-row button")
    expect("document.querySelector('.skill-row summary').textContent.includes('已启用')")
    click("[data-page=settings]")
    expect("document.querySelectorAll('#toolList button').length===13")
    click("#textForm details summary")
    expect("document.querySelector('#textForm input[name=first_timeout]').value==='90'")
    expect("document.querySelector('#textForm input[name=timeout]').value==='25'")
    js("document.querySelector('#textForm input[name=first_timeout]').value=125")
    js("document.querySelector('#textForm input[name=timeout]').value=40")
    click("#textForm button.primary")
    expect("document.querySelector('#notice').textContent.includes('模型配置已保存')")
    expect("document.querySelector('#textForm input[name=first_timeout]').value==='125'")
    expect("document.querySelector('#textForm input[name=timeout]').value==='40'")
    click("#settings .page-title button")
    expect("document.documentElement.dataset.theme==='dark'")
    window.resize(920,660)
    click("#settings .page-title button")
    expect("document.documentElement.dataset.theme==='light'")
    click("#advanced summary")
    js("document.querySelectorAll('#limitFields input')[3].value=10240")
    click("#limits button")
    expect("document.querySelector('#notice').textContent.includes('限制已保存')")
    click("#loadSystem")
    expect("document.querySelector('#systemStats').textContent.includes('Python')")
    click("#loadAudit")
    expect("document.querySelector('#audit').childElementCount")
    click("#loadEvaluation")
    click("#runEvaluation")
    expect("document.querySelector('#runEvaluation').disabled")
    expect("!document.querySelector('#runEvaluation').disabled && document.querySelector('#metrics table')")
    click("#emergency")
    expect("document.querySelector('#notice').textContent.includes('已停止')")
    click("#back")
    click("#newChat")
    expect("!document.querySelector('#chatMenu').hidden")
    js("""const transfer=new DataTransfer();
        transfer.items.add(new File(['Chinese test 123'], '样本.txt',{type:'text/plain'}));
        const picker=document.querySelector('#upload');
        picker.files=transfer.files;
        picker.dispatchEvent(new Event('change'));""")
    expect("document.querySelector('.attachment-chip')")
    click(".attachment-open")
    expect("document.querySelector('#dialogPreview').textContent.includes('Chinese test 123')")
    click("button[value=cancel]")
    click(".attachment-remove")
    expect("!document.querySelector('.attachment-chip')")
    js("""const transfer=new DataTransfer();
        transfer.items.add(new File(['drag test'], '拖入.txt',{type:'text/plain'}));
        document.querySelector('#assistant').dispatchEvent(new DragEvent('drop',{dataTransfer:transfer,bubbles:true,cancelable:true}));""")
    expect("document.querySelector('.attachment-chip') && !document.querySelector('.turn')")
    click(".attachment-remove")
    js("""const data=new DataTransfer();
        const canvas=document.createElement('canvas');
        const bytes=Uint8Array.from(atob(canvas.toDataURL().split(',')[1]),c=>c.charCodeAt(0));
        data.items.add(new File([bytes],'截图.png',{type:'image/png'}));
        document.querySelector('#assistant').dispatchEvent(new ClipboardEvent('paste',{clipboardData:data,bubbles:true,cancelable:true}));""")
    expect("document.querySelector('.attachment-chip img') && !document.querySelector('.turn')")
    click(".attachment-remove")
    expect("!document.querySelector('#send').disabled")
    js("document.querySelector('#prompt').value='创建 Word 文档：正文：桌面测试'")
    click("#send")
    expect("document.querySelector('.task button.primary')")
    click(".task button.primary")
    expect("document.querySelector('.artifact')")
    click("#chatMenu")
    click("button[value=rename]")
    expect("!document.querySelector('#dialogInput').hidden")
    js("document.querySelector('#dialogInput').value='桌面回归'")
    click("button[value=confirm]")
    expect("document.querySelector('#title').textContent==='桌面回归'")
    click("#chatMenu")
    click("button[value=delete]")
    expect("document.querySelector('#dialogTitle').textContent.includes('删除会话')")
    click("button[value=confirm]")
    expect("!document.querySelector('.history-row')")
    print("WebView2 controls passed",flush=True)


def main():
    with TemporaryDirectory() as directory, socket.socket() as listener:
        root = Path(directory)
        agent = Agent(Store(root/"data.sqlite3"))
        app = make_app(agent,key="isolated-desktop-test")
        listener.bind(("127.0.0.1",0))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app,log_level="error",timeout_graceful_shutdown=2))
        worker = Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        worker.start()
        window = webview.create_window("VisionAgent 回归测试",
            f"http://127.0.0.1:{listener.getsockname()[1]}/#key=isolated-desktop-test",
            width=1300,height=800,hidden=True)
        errors = []

        def run():
            try:
                exercise(window)
                assert agent.store.preferences()["limits"]["file_mib"]==10240
                saved = agent.store.preferences()["model_text"]
                assert (saved["first_timeout"],saved["timeout"])==(125,40)
            except Exception:
                errors.append(traceback.format_exc())
            finally:
                window.destroy()

        from unittest.mock import patch
        with patch.dict("os.environ",{"LOCALAPPDATA":str(root)}):
            webview.start(run,gui="edgechromium",private_mode=True,storage_path=str(root/"webview"))
        server.should_exit = True
        worker.join(8)
        if errors:
            raise AssertionError(errors[0])


if __name__=="__main__":
    main()
