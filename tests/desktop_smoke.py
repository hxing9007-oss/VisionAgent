"""Run with python -m tests.desktop_smoke on Windows with Edge WebView2."""
from pathlib import Path
import json
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import traceback

import uvicorn
import webview

from src.vision.api import make_app
from src.vision.engine import Agent
from src.vision.store import Store


def exercise(window,agent):
    def js(script):
        return window.evaluate_js(script)

    def expect(condition,seconds=15):
        start = monotonic()
        while monotonic()-start<seconds:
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
    expect(f"document.querySelectorAll('.skill-row').length==={len(agent.skills)}")
    click(".skill-row summary")
    click(".skill-row button")
    expect("document.querySelector('.skill-row summary').textContent.includes('已停用')")
    click(".skill-row button")
    expect("document.querySelector('.skill-row summary').textContent.includes('已启用')")
    click("[data-section=toolSection]")
    expect(f"document.querySelectorAll('#toolList button').length==={len(agent.tools)}")
    click("[data-section=connectorSection]")
    click("#addConnection summary")
    folder=agent.store.path.parent/"mcp-docs"
    folder.mkdir()
    (folder/"sample.txt").write_text("MCP integration 57",encoding="utf8")
    js("document.querySelector('#serverName').value='示例工具';document.querySelector('#serverRoot').value="+json.dumps(str(folder)))
    click("#connectSubmit")
    click("button[value=confirm]")
    expect("document.querySelector('#connections input[value=parse_document]')",50)
    click("#connections input[value=parse_document]")
    click("#connections button.primary")
    click("button[value=confirm]")
    expect("document.querySelector('#connections').textContent.includes('已启用')")
    # Exercise cancellation of an actual SDK handshake; the existing allowlist must survive.
    js("[...document.querySelectorAll('#connections button')].find(b=>b.textContent==='检查连接').click()")
    expect("!document.querySelector('#connectionProgress').hidden && !document.querySelector('#stopConnection').disabled")
    sleep(.3)
    click("#stopConnection")
    expect("document.querySelector('#connectionProgress').hidden && document.querySelector('#notice').textContent.includes('检查已取消')")
    expect("document.querySelector('#connections input[value=parse_document]').checked")
    js("[...document.querySelectorAll('#connections button')].find(b=>b.textContent==='检查连接').click()")
    expect("document.querySelector('#notice').textContent.includes('连接正常')",50)
    expect("document.querySelector('#connections input[value=parse_document]').checked")
    click("[data-page=settings]")
    expect("document.querySelector('#memoryEnabled').checked")
    click("#addMemory")
    js("document.querySelector('#memoryText').value='偏好中文回答'")
    click("button[value=confirm]")
    expect("document.querySelector('#memoryList').textContent.includes('偏好中文回答')")
    click("#memoryList button:first-of-type")
    js("document.querySelector('#memoryText').value='偏好简洁回答'")
    click("button[value=confirm]")
    expect("document.querySelector('#memoryList').textContent.includes('偏好简洁回答')")
    click("#memoryList button.danger")
    click("button[value=confirm]")
    expect("!document.querySelector('#memoryList .entry')")
    click("#textForm details summary")
    expect("document.querySelectorAll('input[name=wait_until_done]:checked').length===6")
    expect("document.querySelector('#textForm input[name=timeout]').disabled")
    click("#textForm input[name=wait_until_done]")
    expect("!document.querySelector('#textForm input[name=timeout]').disabled")
    expect("document.querySelector('#textForm input[name=first_timeout]').value==='90'")
    expect("document.querySelector('#textForm input[name=timeout]').value==='25'")
    js("document.querySelector('#textForm input[name=first_timeout]').value=125")
    js("document.querySelector('#textForm input[name=timeout]').value=40")
    click("#textForm button.primary")
    expect("document.querySelector('#notice').textContent.includes('模型配置已保存')")
    expect("document.querySelector('#textForm input[name=first_timeout]').value==='125'")
    expect("document.querySelector('#textForm input[name=timeout]').value==='40'")
    expect("!document.querySelector('#textForm input[name=wait_until_done]').checked")
    click("#textForm details summary")
    click("#textForm input[name=wait_until_done]")
    click("#textForm button.primary")
    expect("document.querySelector('#notice').textContent.includes('模型配置已保存')")
    expect("document.querySelector('#textForm input[name=wait_until_done]').checked")
    expect("document.querySelector('#textForm input[name=timeout]').disabled")
    # Keep the check in the real request queue so it can be stopped before inference.
    with agent.models.lock:
        click("#textForm .bar button:last-child")
        expect("document.querySelector('#textForm .bar button:last-child').textContent==='停止检查'")
        sleep(.25)
        click("#textForm .bar button:last-child")
        expect("document.querySelector('#notice').textContent.includes('检查已停止')")
        expect("!document.querySelector('#textForm button.primary').disabled")
    click("#settings .page-title button")
    expect("document.documentElement.dataset.theme==='dark'")
    window.resize(920,660)
    expect("document.querySelector('#settings').scrollWidth<=document.querySelector('#settings').clientWidth+1")
    click("#settings .page-title button")
    expect("document.documentElement.dataset.theme==='light'")
    click("#advanced summary")
    js("document.querySelectorAll('#limitFields input')[3].value=10240")
    click("#limits button")
    expect("document.querySelector('#notice').textContent.includes('限制已保存')")
    click("#loadSystem")
    expect("document.querySelector('#systemStats').textContent.includes('Python')")
    click("[data-page=security]")
    click("#loadAudit")
    expect("document.querySelector('#audit').childElementCount")
    click("[data-page=evaluation]")
    click("#loadEvaluation")
    expect("document.querySelector('#evaluationStatus').textContent")
    click("#runEvaluation")
    expect("document.querySelector('#runEvaluation').disabled")
    expect("!document.querySelector('#runEvaluation').disabled && document.querySelector('#metrics table')",120)
    expect("document.querySelector('#metrics').textContent.includes('Recall@3')")
    click("#exportEvaluation")
    js("document.querySelector('#dialogInput').value="+json.dumps(str(folder)))
    click("button[value=confirm]")
    expect("document.querySelector('#notice').textContent.includes('已写入并校验')")
    data=json.loads(next(folder.glob('*.json')).read_text('utf8'))
    assert data["safety"]["protected"]["errors"]==0
    assert data["sample_counts"]["success_rate"]==len(data["workflows"])==3
    assert data["sample_counts"]["verification_rate"]==sum(len(r["steps"]) for r in data["workflows"])==14
    assert data["sample_counts"]["execution_rate"]==7
    assert data["sample_counts"]["tool_accuracy"]==11
    assert all(row["verified"] and row["passed"] for row in data["workflows"])
    click("[data-page=security]")
    expect("document.querySelector('#securityExperiment table')")
    click("#emergency")
    expect("document.querySelector('#notice').textContent.includes('已停止')")
    click("[data-page=knowledge]")
    js("""const transfer=new DataTransfer();
        transfer.items.add(new File(['Yellow River sample 579'], '入库样本.txt',{type:'text/plain'}));
        const picker=document.querySelector('#libraryPicker');
        picker.files=transfer.files;
        picker.dispatchEvent(new Event('change'));""")
    expect("document.querySelector('#documents').textContent.includes('入库样本.txt')",90)
    js("document.querySelector('#lookupText').value='Yellow River';document.querySelector('#lookupMode').value='bm25'")
    click("#lookupSubmit")
    expect("document.querySelector('#lookupResults').textContent.includes('sample 579')")
    click("#askLibrary")
    expect("document.querySelector('#prompt').value.includes('知识库') && !document.querySelector('.turn')")
    click("[data-page=knowledge]")
    click("#documents button.danger")
    click("button[value=confirm]")
    expect("!document.querySelector('#documents .entry')")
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
    expect("document.querySelector('.task details pre')?.textContent==='桌面测试'")
    expect("document.querySelector('.task').textContent.includes('另存新文件')")
    expect("!document.querySelector('.artifact')")
    click(".task button.primary")
    expect("document.querySelector('.artifact')")
    js("document.querySelector('#prompt').value='把上面的内容放到 Word 文档里'")
    click("#send")
    expect("document.querySelector('.turn:last-child .task button.primary')")
    expect("document.querySelector('.turn:last-child .task details .markdown')?.textContent==='桌面测试'")
    click(".turn:last-child .task button.primary")
    expect("document.querySelectorAll('.artifact').length===2")
    js("document.querySelector('#prompt').value='调用 MCP 示例工具.parse_document {\"name\":\"sample.txt\"}'")
    click("#send")
    expect("document.querySelector('.task .preview')?.textContent.includes('sample.txt')")
    click(".task button.primary")
    expect("document.querySelector('#messages').textContent.includes('MCP integration 57')",45)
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


def launcher():
    """Run the unmodified double-click launcher with isolated storage and the installed dependencies."""
    import os
    import shutil
    import sqlite3
    import subprocess

    import psutil
    import win32con
    import win32gui
    import win32process

    source = Path(__file__).resolve().parents[1]
    env = source/".venv"
    with TemporaryDirectory(prefix="visionagent-start-",ignore_cleanup_errors=True) as directory:
        root = Path(directory).resolve()
        shutil.copy2(source/"Start-VisionAgent.cmd",root)
        shutil.copytree(source/"src",root/"src",ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
        for name in ("pyvenv.cfg","Scripts/python.exe","Scripts/pythonw.exe"):
            target = root/".venv"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(env/name,target)
        packages = root/".venv/Lib/site-packages"
        packages.mkdir(parents=True)
        (packages/"dependencies.pth").write_text(
            "import site; site.addsitedir("+ascii(str(env/"Lib/site-packages"))+")\n",encoding="ascii")
        started = monotonic()
        options = os.environ | {"LOCALAPPDATA":directory,"PYTHONDONTWRITEBYTECODE":"1"}
        subprocess.run([os.environ.get("COMSPEC","cmd.exe"),"/d","/c","Start-VisionAgent.cmd"],
            cwd=root,env=options,creationflags=subprocess.CREATE_NO_WINDOW,timeout=15,check=True)
        def processes():
            for process in psutil.process_iter(["name"]):
                if process.info["name"] not in {"pythonw.exe","python.exe"}:
                    continue
                try:
                    if Path(process.cwd()).resolve()==root:
                        yield process
                except (psutil.Error,OSError):
                    continue
        found = []
        def collect(hwnd,pids):
            if win32process.GetWindowThreadProcessId(hwnd)[1] not in pids:
                return
            if win32gui.IsWindowVisible(hwnd) and win32gui.GetWindowText(hwnd)=="VisionAgent | 桌面智能体":
                found.append(hwnd)
        try:
            while not found and monotonic()-started<60:
                sleep(.25)
                win32gui.EnumWindows(collect,{p.pid for p in processes()})
            if not found:
                logs = [p.read_text("utf8",errors="replace")[-550:] for p in (root/"outputs/visionagent").glob("*.log")]
                raise AssertionError("CMD 启动窗口不可见 "+str(logs))
            elapsed = round(monotonic()-started,2)
            sleep(1)
            workers = list(processes())
            assert any("--backend" in p.cmdline() for p in workers)
            db = root/"outputs/visionagent/tasks.sqlite3"
            with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as conn:
                assert conn.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                assert conn.execute("SELECT count(*) FROM chats").fetchone()[0]==0
            conn.close()
            win32gui.PostMessage(found[0],win32con.WM_CLOSE,0,0)
            _,alive = psutil.wait_procs(workers,timeout=20)
            if alive:
                raise AssertionError("关闭窗口后仍有测试进程")
            print(f"CMD / pythonw / backend / WebView2 OK in {elapsed} s, schema {version}, clean exit",flush=True)
        finally:
            # Only processes started inside this random, private test directory are ever closed.
            for process in list(processes()):
                try:
                    process.terminate()
                    process.wait(timeout=4)
                except psutil.NoSuchProcess:
                    pass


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
                exercise(window,agent)
                assert agent.store.preferences()["limits"]["file_mib"]==10240
                saved = agent.store.preferences()["model_text"]
                assert (saved["first_timeout"],saved["timeout"])==(125,40)
                assert saved["wait_until_done"] is True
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
    if sys.argv[1:]==["--launcher"]:
        launcher()
    else:
        main()
