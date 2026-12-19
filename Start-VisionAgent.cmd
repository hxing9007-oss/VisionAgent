@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" goto missing
if not exist ".venv\Scripts\pythonw.exe" goto console
start "" /b "%~dp0.venv\Scripts\pythonw.exe" -m src.desktop_app
exit /b %errorlevel%
:console
".venv\Scripts\python.exe" -m src.desktop_app
if errorlevel 1 pause
exit /b
:missing
echo Local Python environment missing. Create .venv and install requirements.txt.
pause
exit /b 1
