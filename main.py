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
    test.add_argument("--compare-model",action="append",default=[],help="可重复指定待对照的本机文本模型")
    test.add_argument("--embedding-model",default="bge-m3:latest",help="指定本机向量模型，off 表示停用")
    test.add_argument("--output",help="将隔离实验写入指定的新 JSON 文件，不写入项目评测历史")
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
        if (args.compare_model and not args.text_model) or (args.vision_model and not args.gui):
            parser.error("对照文本模型需要 --text-model，视觉定位评测需要 --gui")
        if len(args.compare_model)>3 or len(args.vision_model)>3:
            parser.error("每类最多指定 3 个本机对照模型")
        evaluate(args.gui,args.vision_model,args.text_model,compare_models=args.compare_model,
                 embedding=None if args.embedding_model=="off" else args.embedding_model,output=args.output)
    elif args.command=="demo":
        from src.vision.evaluation import create_demo
        create_demo(args.directory)
    else:
        from src.desktop_app import run
        run()


if __name__=="__main__":
    main()
