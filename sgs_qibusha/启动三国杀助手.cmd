@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Missing project Python environment.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -B -m qibusha.assistant %*
