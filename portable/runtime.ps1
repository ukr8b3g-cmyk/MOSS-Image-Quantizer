# Build only in a fresh distribution folder. Never install into the caller's Python.
param([Parameter(Mandatory)][ValidateSet('CPU','NVIDIA')]$Variant)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$rt="dist\portable\MOSS-Image-Quantizer-$Variant\runtime"
$zip="dist\portable\python-3.13.17-embed-amd64.zip"
if(Test-Path "$rt\python.exe"){throw 'Use a fresh distribution folder.'}
New-Item -Type Directory -Force -Path $rt | Out-Null
if(!(Test-Path $zip)){
    curl.exe -fSL "https://www.python.org/ftp/python/3.13.17/python-3.13.17-embed-amd64.zip" -o $zip
    if($LASTEXITCODE){throw 'Python download failed'}
}
if((Get-FileHash $zip).Hash -ne '9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38'){throw 'Python SHA256 mismatch'}
Expand-Archive -LiteralPath $zip -DestinationPath $rt
Set-Content "$rt\python313._pth" -Encoding ascii -Value 'python313.zip','.','Lib\site-packages'
$env:UV_HTTP_TIMEOUT='600'
uv --no-config --no-cache pip install --link-mode copy --target "$rt\Lib\site-packages" --only-binary :all: --python-version 3.13 --python-platform windows --index-url https://pypi.org/simple -r "portable\common.txt" -r "portable\$variant.txt"
if($LASTEXITCODE){throw 'Failed to install packages'}
# The wheel console entry points are not used and can contain paths to the build host.
foreach($name in '.lock','bin\f2py.exe','bin\isympy.exe','bin\numpy-config.exe','bin\torchfrtrace.exe','bin\torchrun.exe'){
    $entry=Join-Path "$rt\Lib\site-packages" $name
    if(Test-Path -LiteralPath $entry){Remove-Item -LiteralPath $entry}
}
$crt=Get-Item "$env:ProgramFiles\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" |
    Sort-Object FullName -Descending | Select-Object -First 1
if(!$crt){throw 'Visual Studio 2022 x64 redistributable CRT not found'}
Copy-Item "$($crt.FullName)\msvcp140*.dll","$($crt.FullName)\concrt140.dll" -Destination $rt
