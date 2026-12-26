@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
"runtime\python.exe" -X utf8 -B -s "app\app.py" --file "%~1"
if errorlevel 1 pause
