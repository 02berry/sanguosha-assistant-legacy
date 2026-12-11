@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto :failed
)

".venv\Scripts\python.exe" -m pip install -r requirements-build.txt
if errorlevel 1 goto :failed

".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean tuntian.spec
if errorlevel 1 goto :failed

popd
exit /b 0

:failed
set "farm_exit=%errorlevel%"
popd
exit /b %farm_exit%
