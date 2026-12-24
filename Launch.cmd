@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "MOSS_BOOT="
set "MOSS_ARG="
set "MOSS_FILE=%~1"
if /I "%~1"=="--test" set "MOSS_ARG=--test"
if defined MOSS_ARG set "MOSS_FILE=%~2"
if defined MOSS_APP_PYTHON set "MOSS_BOOT=%MOSS_APP_PYTHON%"
if not defined MOSS_BOOT if defined MOSS_PYTHON set "MOSS_BOOT=%MOSS_PYTHON%"
if defined MOSS_BOOT goto launch
for %%P in (".venv\Scripts\python.exe" "venv\Scripts\python.exe" "..\python_embeded\python.exe" "..\python_embedded\python.exe" "..\ComfyUI_windows_portable\python_embeded\python.exe" "..\ComfyUI\venv\Scripts\python.exe") do if not defined MOSS_BOOT if exist "%%~fP" set "MOSS_BOOT=%%~fP"
if defined MOSS_BOOT goto launch
where.exe py.exe >nul 2>nul
if errorlevel 1 goto pathpython
py.exe -3 -B -c "import sys;sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto pathpython
py.exe -3 -B -s app.py %MOSS_ARG% --file "%MOSS_FILE%"
goto finish
:pathpython
for /f "delims=" %%P in ('where.exe python.exe 2^>nul ^| findstr.exe /I /V "WindowsApps"') do if not defined MOSS_BOOT set "MOSS_BOOT=%%P"
if defined MOSS_BOOT goto launch
if defined MOSS_ARG goto missing
echo Select a Python 3.10 or later interpreter. ComfyUI Portable python_embeded is supported.
powershell.exe -NoProfile -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; $d.Title='MOSS Image Quantizer - choose python.exe (3.10+)'; $d.Filter='Python|python.exe'; if ($d.ShowDialog() -ne 'OK'){exit 1}; $a=@('-B','-s','app.py'); if($env:MOSS_FILE){$a+=@('--file',$env:MOSS_FILE)}; & $d.FileName @a; exit $LASTEXITCODE"
goto finish
:launch
"%MOSS_BOOT%" -B -c "import sys;sys.exit(sys.version_info < (3,10))" >nul 2>nul
if errorlevel 1 goto missing
"%MOSS_BOOT%" -B -s app.py %MOSS_ARG% --file "%MOSS_FILE%"
:finish
set "MOSS_RC=%ERRORLEVEL%"
if not "%MOSS_RC%"=="0" if not defined MOSS_ARG pause
exit /b %MOSS_RC%
:missing
echo Python 3.10 or later is required. Set MOSS_APP_PYTHON to the full path of python.exe.
if not defined MOSS_ARG pause
exit /b 1
