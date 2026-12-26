@echo off
cd /d "%~dp0"
echo Processing CT slices. Please wait...
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" demo.py
if errorlevel 1 (
 pause
 exit /b 1
)
start "" "results\index.html"

