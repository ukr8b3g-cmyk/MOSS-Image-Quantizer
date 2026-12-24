# MOSS Image Quantizer

[概要とベンチマーク](README.md#日本語) · [English guide](README.en.md)

Windows で MOSS-Image の BF16 モデルを量子化するローカルツールです。日本語と英語、ダークとライトを切り替えられます。最初は日本語のダーク表示です。

## 最初の起動

1. 書き込み可能なフォルダーに展開し、`Launch.cmd` をダブルクリックします。既存の Python 3.10 以降を使用します。Portable 版では同梱の `python_embeded\python.exe` も使用できます。モデルファイルを起動アイコンにドロップすることもできます。
2. **実行環境** で、通常の FP8・INT8 だけなら **ComfyUI なし（FP8・INT8）** を選び、処理に使う Python を指定します。HQ、Quality、Balanced、Compact を使う場合は MOSS 対応の ComfyUI とその Python を選びます。
3. **診断して保存** で使える形式を確認し、**完了** を押します。右上の歯車から再設定できます。パッケージは自動で追加・更新しません。信頼できる環境を選んでください。
4. **入力モデル** で BF16 を選び、形式と保存先を指定します。HQ などでは Qwen3.5-9B も確認します。モデルのコピーやシンボリックリンクの作成は不要です。

`launcher\CreateShortcut.cmd` を実行するとフォルダー内に青い起動アイコンを作成します。移動後は作り直してください。終了は右上の電源ボタンから行えます。処理中の ComfyUI や Forge サーバーに接続する必要はありません。

### 接続が切れたとき

タブをバックグラウンドに移しても、アプリ本体との接続を維持します。接続切れの案内が出たら **再接続** を押してください。同じアプリ本体に接続できれば、選択中の入力を保ったまま出力先と容量を再確認します。

アプリ本体が終了していたら `Launch.cmd` を起動し、新しく開いたタブで入力モデルと保存先を確認してください。変換中に接続が切れた場合は、同じ処理を開始する前に **実行履歴** と保存先を確認します。

### ComfyUI が候補にないとき

アプリの周辺、ユーザーフォルダーとその直下のデスクトップ・ドキュメント・ダウンロード、固定ドライブ直下と `AI`、`StableDiffusion`、Stability Matrix の登録ライブラリなど、代表的な場所を調べます。ディスク全体は検索しません。複数あるときはパスと MOSS 対応表示を確認してください。

**手動で指定** から `comfy`、`execution.py`、`folder_paths.py` がある本体を選びます。Portable 版では `ComfyUI` と `python_embeded` が並ぶ親フォルダーも選べます。処理用 Python は Portable 版なら `python_embeded\python.exe`、仮想環境なら `venv\Scripts\python.exe` などです。別の Python が表示された場合は指定し直してください。

ComfyUI がない PC で HQ などを使うには、[Windows 用 Portable 版](https://docs.comfy.org/installation/comfyui_portable_windows) など、MOSS 対応の環境を用意します。キャリブレーションではプロンプトから各層への入力を収集します。ComfyUI サーバーの起動、画像データセット、VAE、画像の生成は不要です。

### ComfyUI なしで CPU 変換する場合

処理用 Python に下表のパッケージが入っていれば、デバイスを **CPU** にして通常の FP8・INT8 を選べます。テキストエンコーダーは不要です。モデル分析だけなら初回設定を後回しにできます。全形式で ctq は不要です。

### 機能ごとの準備

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors。CPU 対応 |
| 通常の INT8 保存 | PyTorch、safetensors、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | MOSS 対応 ComfyUI、NVIDIA GPU、CUDA 版 PyTorch、safetensors、comfy-kitchen、NumPy、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |
| Balanced・Compact | HQ の環境に加え、ComfyUI と comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |

## 使い方

1. **入力モデル** の **参照** または **履歴と検出モデル** から MOSS-Image の BF16 ファイルを選びます。環境を再診断しても入力は切り替わりません。フルパス入力と Launch.cmd へのドロップも使えます。画面にドロップした場合、ブラウザーがパスを隠すため、既知の場所でファイルを特定できなければ選択画面が開きます。モデル全体の転送やコピーは行いません。
2. **量子化形式** を選びます。複数選択の場合はキャリブレーションと共通の変換を再利用します。**プリセット** には形式、Balanced の保護層設定、キャリブレーション条件を保存します。適用しても入力と保存先は変わりません。
3. **保存先** を指定します。フォルダー選択、パス入力、履歴、既定の保存先、入力と同じ場所から選べます。保存名は自動で付きます。先頭部分を MyModel にした場合、INT8 HQ は MyModel-hq.safetensors になります。既存ファイルには上書きしません。
4. **出力の確認** でファイル名と容量を確認し、**変換開始** を押します。複数の処理をキューに追加できます。進捗は全体と現在の工程に分けて表示します。

**実行履歴 → 設定を再利用** では現在の入力ファイルと保存名の先頭部分を維持します。保存先は履歴から復元されるため、開始前に確認してください。

## 形式

| 形式 | 対象 | 容量の目安 |
|---|---|---:|
| FP8 | 168層を E4M3FN、テンソル単位でスケーリング | 5.41 GB |
| INT8 | 行単位 INT8、ConvRot-256、最近傍丸め | 5.41 GB |
| INT8 HQ | 168層を行単位 INT8、ConvRot-256、GPTQ | 5.41 GB |
| INT8 Quality | proj.o 42層を BF16、残り126層を HQ | 5.81 GB |
| W6A8 Balanced | proj.o の12層を BF16、ffn_up_gate を W6A8 g64、残り114層を HQ | 5.03 GB |
| W4A8 Compact | qkv を W6A8 g64、ffn_up_gate を W4A8 g32、残り84層を HQ | 4.14 GB |

42ブロックの qkv、o、ffn_up_gate、ffn_down のみを対象にし、text_embedder などは保持します。通常の INT8 は本ツールの実装です。変換対象は入力キーの接頭辞に合わせます。

HQ はキャリブレーション中の序盤・中盤・終盤から各線形層に入る行を取り、重みと入力に同じ回転を適用します。入力の二次モーメント行列に対角平均の1%を加え、128列ずつ GPTQ で補正します。CUDA Graph を層の形状ごとに再利用します。W6/W4 部分は comfy-kitchen の標準量子化です。NekoPatsu 氏の SafeD008 と同じ結果を保証するものではありません。

### Balanced の保護層

**W6A8 Balanced** を選んだときだけ表示されます。入力ファイルと保存名はそのままで、注意機構の出力（proj.o）のうち BF16 に残す12層を指定できます。同時に選んだほかの形式には影響しません。

![ライトテーマで SFT の保護層を手動指定した例](docs/ui/protection-ja.png)

| 設定 | 12層の決め方 |
|---|---|
| 自動（初期値） | ファイル全体の SHA-256 が登録済みの公式 Base・SFT と一致すれば該当する配分を使用。マージ版や再保存したモデルなど、一致しない場合は感度を測定 |
| Base | ブロック 0–10、12 を固定 |
| SFT | ブロック 0–9、11、12 を固定 |

名前だけ変更した公式ファイルは自動判別できます。感度を測るときは、先頭のキャリブレーション用プロンプトで各 proj.o を個別に INT8 相当に置き換えます。後続ブロックを再計算し、CFG 適用後の予測の相対二乗誤差が大きい順に12層を選びます。手動指定では感度測定を省略します。どの設定でも GPTQ 用のキャリブレーションは行います。

旧版の設定とプリセットは「自動」で開きます。旧版で感度測定をオフにしていたマージモデルに同じ配分を使うには **Base** を選びます。

## 再現性とモデルの識別

- **モデル分析** は、選択中のモデルや別の safetensors の精度を42ブロック × 4種類で表示します。セルを選ぶと容量、ConvRot、グループサイズなどを確認できます。矢印キーでも移動できます。感度は実際に測定した proj.o にだけ表示されます。**モデルを識別** で公式ファイルと照合できます。マージの配合は判別できません。
- 出力には元の BF16 ファイルの SHA-256 と形式を記録します。比較する場合は、入力ファイル、キャリブレーション設定、デバイス、ライブラリの版をそろえてください。環境をまたいだ完全一致は保証しません。

## 実行環境と記録

- GPU は自動選択または個別指定できます。選択した GPU の使用率と空き VRAM を監視します。目安は単純変換で 2,200 MiB、キャリブレーションで 11,500 MiB からです。解像度と抽出行数に応じて増えます。総容量が足りない場合は開始前に通知し、他の処理で空きが足りない場合は待機します。GPU を排他的に確保する機能はありません。
- 起動用 Python は `MOSS_APP_PYTHON`、処理用 Python は `MOSS_PYTHON`、ComfyUI は `MOSS_COMFY`、GPU は `MOSS_GPU` で指定できます。環境変数は起動時に保存済み設定より優先します。通常は画面からの指定で十分です。
- 既定の保存先は `output` です。`preferences.json` に設定、履歴候補、プリセットを保存します。`runs` には実行条件、ログ、変換結果、層の構成などを記録します。個人用のパスやプロンプトが含まれるので、公開時は除外してください。

## テストと配布

`python -B -m unittest discover` は個人のモデルや履歴を使わずに実行できます。PyTorch 等がない場合は演算テストを、一時フォルダーでハードリンクを作成できない場合はハードリンクのテストをスキップします。同一パスの誤指定は常に検証します。Playwright と Chromium がある環境では `node ui_test.cjs` でテスト用の画面を確認できます。起動とテストに新しいモデルのダウンロードは不要です。

配布対象はソース、画面、起動ファイル、`assets`、`launcher`、説明書、テストです。`models`、`runs`、`output`、個人設定、ショートカット、仮想環境は含めないでください。

## References

- [MOSS-Image Dynamic Quant](https://huggingface.co/NekoPatsu/MOSS-Image-Dynamic-Quant)
- [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite)
- [convert_to_quant](https://github.com/silveroxides/convert_to_quant)
