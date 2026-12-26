# MOSS Image Quantizer Portable

[日本語](#日本語) · [Project](../README.md)

## Windows x64 build

Use a clean checkout in a short local path. The build machine needs Python 3.11+ with the Windows launcher, PowerShell, curl, uv, Visual Studio 2022 with the x64 C++ tools, redistributable CRT and the Windows SDK. The app uses its own embedded Python 3.13.17. The native launcher uses the installed Microsoft Edge WebView2 Runtime. The build script verifies the pinned WebView2 SDK archive before linking the static loader. Launch.cmd starts the browser edition.

Run these commands in PowerShell at the repository root.

```powershell
.\portable\build-icon.cmd
.\portable\runtime.ps1
py -3 -B portable\package.py --zip
```

One build produces `MOSS-Image-Quantizer-Portable-Windows-x64.zip` for both CPU and NVIDIA. The runtime must include `vcruntime140_threads.dll` even when the build PC has it installed. The first build downloads several GB. Reuse unchanged runtimes for application-only updates. Use a fresh build directory when changing dependencies. Never use an end user's runtime to build a release.

The builder checks the embedded Python and PyTorch download hashes. The package versions are pinned in [requirements.txt](requirements.txt). Packaging tests the native libraries with CUDA devices hidden and verifies the ZIP CRCs. Find the extracted directories, ZIPs and SHA-256 sidecars in `dist/portable`. Check third-party notices and redistribution terms, including the Visual C++ runtime and NVIDIA libraries, before publishing. The launcher is unsigned.

## 日本語

ビルド用 PC では Python 3.11 以降と py ランチャー、PowerShell、curl、uv、Visual Studio 2022 の C++ x64 ツール・再頒布用 CRT・Windows SDK を使用します。ビルド時に指定版の WebView2 SDK を取得し、SHA-256 を照合してローダーを静的リンクします。利用者用の Python は同梱されます。専用画面にはインストール済みの WebView2 Runtime を使用します。ブラウザー版は Launch.cmd で起動できます。

短いパスの新しい作業フォルダーで、上のコマンドをリポジトリ直下から実行します。CPU と NVIDIA の共通 ZIP を1本作成します。ビルド環境にインストール済みでも、配布用の `runtime` に `vcruntime140_threads.dll` が必要です。初回は数 GB のダウンロードが発生します。

`dist/portable` に展開済みフォルダー、ZIP、SHA-256 が作成されます。アプリ本体だけを変更した場合は実行環境を再利用できます。依存関係を変更するときは新しいビルド先を使用してください。配布前には各ライブラリの再配布条件とライセンス表記を確認してください。起動用 EXE は未署名です。
