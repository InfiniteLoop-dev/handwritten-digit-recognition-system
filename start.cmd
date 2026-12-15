@echo off
setlocal
cd /d "%~dp0"
set "TF_CPP_MIN_LOG_LEVEL=2"
if not exist ".venv312\Scripts\python.exe" (
    echo Install Python 3.12 and follow README.md to set up .venv312.
    pause
    exit /b 1
)
".venv312\Scripts\python.exe" main.py %*
if errorlevel 1 pause
