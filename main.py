"""VisionAgent desktop, independent loopback API and reproducible evaluation."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(prog="VisionAgent")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("desktop")
    service = commands.add_parser("serve")
    service.add_argument("--port",type=int,default=8787)
    test = commands.add_parser("evaluate")
    test.add_argument("--vision-model",action="append",default=[])
    test.add_argument("--gui",action="store_true")
    test.add_argument("--text-model")
    demo = commands.add_parser("demo")
    demo.add_argument("directory")
    args = parser.parse_args()
    if args.command=="serve":
        key = os.environ.get("VISIONAGENT_API_KEY","")
        if len(key)<24 or not key.isascii():
            parser.error("VISIONAGENT_API_KEY 须为至少 24 字符的本机密钥")
        import uvicorn
        from src.vision.api import make_app
        uvicorn.run(make_app(key=key),host="127.0.0.1",port=args.port,access_log=False,
                    proxy_headers=False,limit_concurrency=16,timeout_graceful_shutdown=4)
    elif args.command=="evaluate":
        from src.vision.evaluation import main as evaluate
        evaluate(args.gui,args.vision_model,args.text_model)
    elif args.command=="demo":
        from src.vision.evaluation import create_demo
        create_demo(args.directory)
    else:
        from src.desktop_app import run
        run()


if __name__=="__main__":
    main()
