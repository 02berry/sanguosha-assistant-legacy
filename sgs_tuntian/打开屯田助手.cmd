@echo off
chcp 65001 >nul
setlocal
if exist "%~dp0dist\三国杀屯田助手.exe" (
    start "" "%~dp0dist\三国杀屯田助手.exe"
    exit /b 0
)
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo 缺少屯田助手程序，请先运行 build_tuntian.cmd。
    pause
    exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0farm_app.py"
