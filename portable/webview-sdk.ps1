# Build-only dependency. Do not install a WebView2 runtime on the build or user PC.
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath("$PSScriptRoot\..\dist\portable")
function Get-SdkChecksum([string]$file) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($file))).Replace('-','') }
    finally { $sha.Dispose() }
}
$version = '1.0.3650.58'
$hash = '911A472128C82AC8BAA0C486C23342CC9DD6E7DC50D754E676726642CA065C60'
$zip = Join-Path $dir 'webview2.zip'
if (!(Test-Path -LiteralPath $zip) -or (Get-SdkChecksum $zip) -ne $hash) {
    curl.exe -fsSL "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/microsoft.web.webview2.$version.nupkg" -o $zip
    if ($LASTEXITCODE -or (Get-SdkChecksum $zip) -ne $hash) { throw 'WebView2 SDK download or checksum failed' }
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
    foreach ($entry in $archive.Entries) {
        if ($entry.FullName -notmatch '^(LICENSE.txt|NOTICE.txt|build/native/include/[\w.]+|build/native/x64/WebView2LoaderStatic.lib)$') { continue }
        $dest = [IO.Path]::Combine($dir,'sdk',$entry.FullName)
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$dest,$true)
    }
} finally { $archive.Dispose() }
