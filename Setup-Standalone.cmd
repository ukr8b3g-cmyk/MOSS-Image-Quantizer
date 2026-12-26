@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if exist ".venv" (
  echo The .venv folder already exists. It will not be changed.
  echo Select .venv\Scripts\python.exe in Environment if it is ready.
  goto failed
)
where.exe py.exe >nul 2>nul
if errorlevel 1 (
  echo Install Python for Windows with the py launcher, or select an existing Python in Launch.cmd.
  goto failed
)
echo This optional setup creates .venv here and downloads CUDA 13.0 PyTorch,
echo comfy-kitchen, safetensors, numpy, packaging and dependencies. Allow several GB.
echo Requires a recent NVIDIA driver. No model files will be downloaded.
choice /C YN /N /M "Create the environment and download packages? [Y/N] "
if errorlevel 2 exit /b 0
if not errorlevel 1 exit /b 1
py.exe -3 -c "import sys;sys.exit(sys.version_info < (3,10))" || goto failed
py.exe -3 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu130 || goto failed
".venv\Scripts\python.exe" -m pip install "comfy-kitchen>=0.2.40" "safetensors>=0.8.0" numpy packaging || goto failed
".venv\Scripts\python.exe" -m pip check || goto failed
".venv\Scripts\python.exe" -B -s -c "from probe_runtime import probe; r=probe('native',''); print(r); raise SystemExit(not (r.get('native') and r.get('cuda') and r.get('low') and r.get('fp8')))" || goto failed
echo Ready. Choose No ComfyUI and .venv\Scripts\python.exe in Environment.
pause
exit /b 0
:failed
echo Setup stopped. Check the messages above. Existing Python installations are unchanged.
pause
exit /b 1
