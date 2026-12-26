@echo off
setlocal
cd /d "%~dp0.."
if not exist "dist\portable" mkdir "dist\portable"
if not defined VSCMD_VER (
  for /f "usebackq tokens=*" %%P in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%P"
)
if not defined VSCMD_VER call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File portable\webview-sdk.ps1 || exit /b 1
set "SDK=dist\portable\sdk\build\native"
echo 101 ICON "assets\\moss.ico">dist\portable\icon.rc
rc /nologo /fo dist\portable\icon.res dist\portable\icon.rc || exit /b 1
cl /nologo /utf-8 /std:c++17 /DUNICODE /D_UNICODE /I"%SDK%\include" /O2 /MT /EHsc /W4 portable\launcher.cpp /Fo:dist\portable\launcher.obj /Fe:dist\portable\launcher.exe dist\portable\icon.res advapi32.lib gdi32.lib user32.lib shell32.lib ole32.lib oleaut32.lib shlwapi.lib version.lib uuid.lib "%SDK%\x64\WebView2LoaderStatic.lib" /link /SUBSYSTEM:WINDOWS
