@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -c "import cv2, onnxruntime, rapidocr, webview, fastapi, uvicorn, httpx, openpyxl, pypdf, pypdfium2, docx, pptx, uiautomation, psutil; print('VisionAgent runtime imports OK')"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip check
