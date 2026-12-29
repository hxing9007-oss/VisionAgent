@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -B -c "import cv2, onnxruntime, rapidocr, webview, fastapi, uvicorn, httpx, openpyxl, pypdf, pypdfium2, docx, pptx, uiautomation, psutil, faiss, jsonschema, win32job, win32security; from mcp.client.streamable_http import streamable_http_client; from mcp.server.fastmcp import FastMCP; print('VisionAgent runtime imports OK')"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip check
