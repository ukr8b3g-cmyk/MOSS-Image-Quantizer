@echo off
setlocal
pushd "%~dp0.."
powershell.exe -NoLogo -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $root=(Get-Location).Path; $exe=(Get-Item -LiteralPath (Join-Path $root 'Launch.cmd')).FullName; $ico=(Get-Item -LiteralPath (Join-Path $root 'assets\moss.ico')).FullName; $link=Join-Path $root 'MOSS Image Quantizer.lnk'; $shell=New-Object -ComObject WScript.Shell; $s=$shell.CreateShortcut($link); if ((Test-Path -LiteralPath $link) -and ($s.Description -ne 'MOSS Image Quantizer')) {throw 'An unrelated shortcut already exists.'}; $s.TargetPath=$exe; $s.Arguments=''; $s.WorkingDirectory=$root; $s.IconLocation=$ico+',0'; $s.WindowStyle=7; $s.Description='MOSS Image Quantizer'; $s.Save(); Write-Output $link"
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" echo Shortcut creation failed. Launch.cmd is still available.
exit /b %RC%
