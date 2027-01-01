MOSS Image Quantizer Portable  |  Windows x64
https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer

日本語
ZIP 全体を短い書き込み可能なパスに展開し、MOSS Image Quantizer.exe を開きます。
専用画面には Microsoft Edge WebView2 Runtime を使います。起動できないときは Launch.cmd でブラウザー版を使えます。
Python、ComfyUI、ctq のインストールは不要です。初回診断中も画面を操作できます。
入力モデルにファイルをドロップし、形式と保存先を選んで「変換開始」を押します。
保存名は形式ごとに編集できます。「自動命名」を押すと、その行だけ入力モデル名と形式から付けた名前に戻ります。
例　moss_image_sft-INT8-HQ.safetensors、moss_image_sft-INT8-Quality.safetensors
完了後は「今回保存」と表示します。再変換する場合は保存名か保存先を変更してください。ファイルを移動した場合は「保存先を再確認」を押してください。
HQ は全168投影に GPTQ 補正を使う本アプリの名称です。画質の順位を示すものではありません。
モデルの形式は moss_format、投影層の精度別の内訳は counts に記録します。INT8 Quality は INT8 が126か所、BF16 が42か所です。
キャリブレーションの設定は「量子化形式 → 詳細設定」で変更できます。
MOSS-Image 専用です。Base、SFT または互換マージの BF16 ファイルを別途ご用意ください。

起動時に処理環境を自動判定します。CPU では INT8 ConvRot と FP8 を使えます。
全6形式には CUDA 13.0 対応ドライバーと BF16 対応 NVIDIA GPU が必要です。
標準のキャリブレーションには空き VRAM が最低 11,500 MiB 必要です。
目安は VRAM 16 GB、システムメモリ 32 GB です。
標準の保存先は output です。USB の場合、大きなファイルに対応した NTFS または
exFAT を使用してください。別の保存先を選ぶと記憶し、見つからないときは output に戻ります。
変換時間は処理開始から最初の保存開始までです。完了画面と実行履歴で確認できます。
保存先は SSD または HDD を推奨します。USB メモリでは時間がかかることがあります。
進行状況の「中止」で現在の変換を止めます。応答がないときは自動で強制停止します。
次の処理を止めるには先に「次から保留」を押します。すべて止めて終了するには右上の × または電源ボタンを押して確認します。
画面が応答しない場合に限り、Ctrl + Shift + Esc でタスク マネージャーを開きます。「詳細」の列見出しを右クリックし、「列の選択」で「コマンド ライン」を表示します。使用中のフォルダーの app\worker.py と対象の実行履歴フォルダーが両方一致する行だけを選び、「タスクの終了」を押します。Python を一括終了しないでください。アプリ本体や待機中の処理は残り、次の変換が始まる場合があります。
中止した処理の一時ファイルは削除し、元モデル・保存済みモデル・履歴を残します。終了後にドライブを取り外してください。
右上の電源ボタンで終了してからフォルダー全体を移動します。更新時は新しい版に
data、models、output を引き継ぎます。設定や履歴にはファイル名や外部パスが含まれます。

English
Extract the entire ZIP to a short writable path and open MOSS Image Quantizer.exe.
The desktop window uses Microsoft Edge WebView2 Runtime. Launch.cmd opens the browser edition if needed.
Python and the built-in prompts are included. ComfyUI and ctq are optional.
Drop the checkpoint onto Input model, choose a format and destination, then click Convert.
Edit the file name for each format. Auto name restores just that row, for example moss_image_sft-INT8-HQ.safetensors.
After saving, change the name or destination to convert again. If you move the file, click Check destination again.
HQ is this app's preset for GPTQ compensation on all 168 projections. It does not guarantee the highest image quality.
Model metadata uses moss_format for the format name and counts for projection precision. INT8 Quality keeps 42 of 168 projections in BF16 and stores 126 in INT8.
Use Formats > Advanced to adjust calibration.
Select a MOSS-Image Base, SFT or compatible merged BF16 checkpoint. No weights are included.
The app detects your device at startup. CPU supports INT8 ConvRot and FP8.
All six formats require a CUDA 13.0 compatible driver and a BF16-capable NVIDIA GPU. Allow at least 11,500 MiB free VRAM for standard
calibration. Suggested configuration for calibration is 16 GB VRAM and 32 GB system RAM.
The app remembers an existing destination and falls back to output if it goes missing.
Completion and history show conversion time up to the first write.
Choose an SSD or hard drive under Destination. USB flash drives may take longer.
Cancel stops the current worker, automatically forcing a stop if needed. Select Hold next first to pause the queue.
Confirm exit via the window close button or power button to stop the worker and discard waiting jobs. Incomplete files are removed.
Only if the UI freezes, press Ctrl + Shift + Esc. In Task Manager → Details, right-click a column header and enable Command line under Select columns. End task only on the row matching both your copy of app\worker.py and the current job folder. Never end all Python processes. The app stays open and queued jobs may start.
Wait for shutdown before unplugging the drive. Inputs, completed files and history are kept.
Use NTFS or exFAT for large model files. Quit via the power button before moving the folder.
To upgrade, keep data, models and output. Settings and history may contain private paths.
