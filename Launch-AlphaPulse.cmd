@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [AlphaPulse] .venv not found. Please create it via Python 3.13 first.
    exit /b 1
)
if "%~1"=="" (
    ".venv\Scripts\python.exe" run.py --serve --open-browser
) else (
    ".venv\Scripts\python.exe" run.py %*
)
exit /b %errorlevel%
