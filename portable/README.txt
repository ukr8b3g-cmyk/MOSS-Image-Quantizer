MOSS Image Quantizer Portable  |  Windows x64
https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer

日本語
ZIP 全体を短い書き込み可能なパスに展開し、MOSS Image Quantizer.exe を開きます。
ブラウザーで起動しないときは Launch.cmd で表示されたローカル URL を開きます。
Python、ComfyUI、ctq のインストールは不要です。初回診断中も画面を操作できます。
MOSS-Image 専用です。Base、SFT または互換マージの BF16 ファイルを別途ご用意ください。

起動時に処理環境を自動判定します。CPU では通常の INT8 と FP8 を使えます。
全6形式には CUDA 13.0 対応ドライバーと BF16 対応 NVIDIA GPU が必要です。
標準のキャリブレーションには空き VRAM が最低 11,500 MiB 必要です。
目安は VRAM 16 GB、システムメモリ 32 GB です。
標準の保存先は output です。USB の場合、大きなファイルに対応した NTFS または
exFAT を使用してください。別の保存先を選ぶと記憶し、見つからないときは output に戻ります。
保存中はファイルごとの書き込み済み容量、転送速度、残り時間の目安が表示されます。
「完了」が表示されるまでドライブを取り外さないでください。
右上の電源ボタンで終了してからフォルダー全体を移動します。更新時は新しい版に
data、models、output を引き継ぎます。設定や履歴にはファイル名や外部パスが含まれます。

English
Extract the entire ZIP to a short writable path and open MOSS Image Quantizer.exe.
If the browser does not open, run Launch.cmd and open the displayed local URL.
Python and the built-in prompts are included. ComfyUI and ctq are optional.
Select a MOSS-Image Base, SFT or compatible merged BF16 checkpoint. No weights are included.
The app detects your device at startup. CPU supports standard INT8 and FP8.
All six formats require a CUDA 13.0 compatible driver and a BF16-capable NVIDIA GPU. Allow at least 11,500 MiB free VRAM for standard
calibration. Suggested configuration for calibration is 16 GB VRAM and 32 GB system RAM.
The app remembers an existing destination and falls back to output if it goes missing.
During a save, check the bytes written, write speed and estimated time left for the current file.
Wait for Complete before disconnecting the drive.
Use NTFS or exFAT for large model files. Quit via the power button before moving the folder.
To upgrade, keep data, models and output. Settings and history may contain private paths.
