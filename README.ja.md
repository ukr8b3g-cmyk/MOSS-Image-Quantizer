# MOSS Image Quantizer

[概要と変換時間](README.md#日本語) · [English guide](README.en.md)

Windows で MOSS-Image の BF16 モデルを小さなファイルに変換します。公式の Base と SFT のほか、互換性のあるマージモデルにも対応します。標準設定なら全6形式で ComfyUI、ctq、Qwen の追加ダウンロードは不要です。

[ソース版の導入](#最初の起動) · [形式と容量](#形式) · [Balanced の保護層](#balanced-の保護層) · [接続が切れたとき](#接続が切れたとき)

## MOSS Image Quantizer Portable の使い方

**[Windows x64 ポータブル版 v1.2.4 をダウンロード（2.10 GB）](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [リリース情報](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.2.4)

CPU と NVIDIA GPU に共通の ZIP です。Python、PyTorch、標準プロンプトの処理済みデータを同梱しています。別途用意するのは [MOSS-Image の BF16 モデル](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) です。標準設定なら全6形式で ComfyUI、ctq、Qwen の追加インストールは不要です。

![入力モデル、量子化形式、保存先、変換開始を一画面で確認できます](docs/ui/portable-ja.png)

### 初めて使うとき

1. 書き込みできるフォルダーに **ZIP 全体を展開**し、**`MOSS Image Quantizer.exe`** を開きます。専用画面には Microsoft Edge WebView2 Runtime を使います。利用できない場合は `Launch.cmd` でブラウザー版を起動できます。
2. エクスプローラーから **入力モデル** に BF16 ファイルをドロップするか、**参照** で選びます。モデルは普段のフォルダーに置いたままで使えます。
3. **量子化形式** を選びます。初めてなら対応 GPU では **INT8 HQ**、CPU では **INT8 ConvRot** がおすすめです。キャリブレーションの条件は **詳細設定** で別画面に開きます。
4. **保存先** を選びます。**保存名** は形式ごとに編集でき、**自動命名** でその行だけ元の候補に戻せます。右側の **出力の確認** でファイル名を確認します。**変換開始** を押し、**完了** が表示されるまで待ちます。既存ファイルは上書きしません。

変換後、同じ起動中に保存したファイルには **今回保存** と表示します。再変換するには保存名か保存先を変更します。ファイルを移動した場合は **保存先を再確認** を押してください。

既定の保存先は EXE と同じ場所にある `output` です。変更したフォルダーを記憶し、次回見つからなければ `output` に戻ります。保存先は SSD または HDD を推奨します。USB メモリでは時間がかかることがあります。

### CPU と GPU の切り替え

起動時に **自動** で選択します。対応 NVIDIA GPU では全6形式、CPU では INT8 ConvRot と FP8 を使えます。歯車の **実行環境** で CPU や特定の GPU を指定できます。完了画面と実行履歴の [変換時間](README.md#ベンチマーク) は保存時間を除きます。

![CPU で起動した例](docs/ui/cpu-ja.png)

### 中止と終了

- **現在の変換だけを止める**　進行状況の **中止** を押します。保存中は直ちに変換プロセスを停止します。それ以外は処理の区切りで停止し、約2秒応答がなければ強制停止します。待っている間に **強制停止** も選べます。次の変換を始めたくないときは先に **次から保留** を押してください。
- **アプリごと終了する**　専用画面の **×** または右上の電源ボタンを押します。処理中や待機中は確認が出ます。承認すると実行中の変換を停止し、待機ジョブをすべて取り消して終了します。ブラウザー版はタブを閉じる前に電源ボタンを押してください。
- 画面が応答しない場合に限り、Ctrl + Shift + Esc でタスク マネージャーを開きます。「詳細」の列見出しを右クリックし、「列の選択」で「コマンド ライン」を表示します。使用中のフォルダーの app\worker.py と対象の実行履歴フォルダーが両方一致する行だけを選び、「タスクの終了」を押します。Python を一括終了しないでください。アプリ本体や待機中の処理は残り、次の変換が始まる場合があります。
- **中止後のファイル**　書きかけのモデルと処理専用の一時ファイルを削除します。元モデル、すでに保存が完了したファイル、設定、実行履歴は残ります。USB を取り外す前に、後処理とアプリの終了を確認してください。

**USB で持ち運ぶとき**　右上の電源ボタンで終了してから、フォルダーごと移動します。ドライブ文字が変わっても、アプリ内や同じ USB 内のパスは移動先に合わせて復元します。外部の入力ファイルが見つからない場合は、改めて選んでください。大きなモデルを保存する USB には NTFS または exFAT を使います。

**必要スペックの目安**　キャリブレーションを使う4形式には、BF16 対応の NVIDIA GPU（VRAM 16 GB）、CUDA 13.0 対応ドライバー、メインメモリ 32 GB を推奨します。標準設定では最低 11,500 MiB の空き VRAM が必要です。入力とアプリのほかに、出力1本あたり約 4.14～5.81 GB の空き容量を見込んでください。

同じ PC で主要ファイルに変更がなければ、同梱ライブラリの診断成功後24時間は結果を再利用します。**再診断して保存** を押すと改めて診断します。デバイスと標準プロンプトの同梱データは起動ごとに確認します。

標準設定ならセットアップは不要です。独自プロンプトを使う場合のみ、歯車から「再検出」または「手動で指定」で外部の ComfyUI とその Python を選びます。ポータブル版の同梱環境は変更しません。

![統合版で「自動」を選び、全6形式を使える場合の診断結果](docs/ui/environment-ja.png)

## 最初の起動

以下はソース版の手順です。

ZIP を書き込み可能なフォルダーに展開します。起動には Windows、Python 3.10 以降、ブラウザーを使います。自分の環境に合う手順を選んでください。

- **新しく NVIDIA 用の環境を作る**　先に [Setup-Standalone.cmd で専用環境を作ります](#comfyui-なしで全形式を使う)。
- **必要なパッケージが入った Python がある**　そのまま起動できます。[機能ごとの準備](#機能ごとの準備)で必要なものを確認できます。
- **CPU で変換する**　[FP8 と INT8 ConvRot](#comfyui-なしで-cpu-変換する場合) が使えます。モデル分析だけなら初回設定を後回しにできます。

1. `Launch.cmd` をダブルクリックします。初期表示は日本語・ダークです。右上で言語とテーマを変更できます。
2. **実行環境 → 実行方式** で **ComfyUI なし（標準プロンプト）** を選びます。**ComfyUI フォルダー** は空欄で構いません。
3. **処理用 Python** に変換に使う `python.exe` を指定します。専用環境を作った場合は展開先の `.venv\Scripts\python.exe` です。
4. **診断して保存** で目的の形式が表示されたら **完了** を押します。右上の歯車から再設定できます。診断ではパッケージを追加・更新しません。
5. [Base・SFT の BF16](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) または互換性のあるマージモデルを選び、[形式と保存先を指定します](#使い方)。ファイルのコピーやシンボリックリンクの作成は不要です。

独自のプロンプトを使うときは、実行方式で [MOSS 対応の ComfyUI](#comfyui-が候補にないとき) を選び、その Python と Qwen3.5-9B を指定します。起動用には ComfyUI Portable 版の `python_embeded\python.exe` も使えます。

`launcher\CreateShortcut.cmd` を実行するとフォルダー内に青い起動アイコンを作成します。移動後は作り直してください。終了は右上の電源ボタンから行えます。処理中の ComfyUI や Forge サーバーに接続する必要はありません。

### Git での導入と更新

ZIP の代わりに Git を使う場合は、インストール先の親フォルダーで次のコマンドを実行します。

```powershell
git clone https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer.git
Set-Location MOSS-Image-Quantizer
```

初回は上の手順で環境を設定します。更新時はアプリを終了し、通常の `main` ブランチならプロジェクト内で `git pull --ff-only` を実行します。ZIP 版は新しいフォルダーに展開すると、以前の設定や出力を残せます。以前の環境を使う場合は、処理用 Python にそのパスを指定してください。

### 接続が切れたとき

タブをバックグラウンドに移しても、アプリ本体との接続を維持します。接続切れの案内が出たら **再接続** を押してください。同じアプリ本体に接続できれば、選択中の入力を保ったまま出力先と容量を再確認します。

アプリ本体が終了していたら `Launch.cmd` を起動し、新しく開いたタブで入力モデルと保存先を確認してください。変換中に接続が切れた場合は、同じ処理を開始する前に **実行履歴** と保存先を確認します。

### ComfyUI なしで全形式を使う

すでに下表の条件を満たす Python があれば、そのまま指定できます。新規環境では、Windows の Python ランチャー（`py`）と CUDA 13.0 に対応する NVIDIA ドライバーを用意します。起動前に `Setup-Standalone.cmd` を開き、ダウンロード内容を確認して Y を押すと、プロジェクト内に専用の `.venv` を作成し、CUDA 13.0 版 PyTorch、comfy-kitchen 0.2.40 以降、safetensors 0.8.0 以降、NumPy、packaging とその依存パッケージをインストールします。数 GB の通信が発生します。既存の `.venv` は変更しません。処理用 Python は `.venv\Scripts\python.exe` です。

`assets/calibration.safetensors`（約2.34 MB）は、標準の4文と空の文を Qwen3.5-9B INT8 ConvRot で処理した結果です。モデルの重みは含みません。各モデルの層入力は変換時に測定します。以前のプリセットに独自の文章が残っていたら、**量子化形式 → 詳細設定 → 標準の4件に戻す** を押します。

**解像度** はキャリブレーション時の正方形の一辺です。初期値は 512 です。16 の正の倍数を指定してください。量子化後の生成サイズは固定されません。1024 × 1024 は画質比較に使ったサイズです。生成時の推奨値は[公式ガイド](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md)を参照してください。

### ComfyUI が候補にないとき

アプリの周辺、ユーザーフォルダーとその直下のデスクトップ・ドキュメント・ダウンロード、固定ドライブ直下と `AI`、`StableDiffusion`、Stability Matrix の登録ライブラリなど、代表的な場所を調べます。ディスク全体は検索しません。複数あるときはパスと MOSS 対応表示を確認してください。

**手動で指定** から `comfy`、`execution.py`、`folder_paths.py` がある本体を選びます。Portable 版では `ComfyUI` と `python_embeded` が並ぶ親フォルダーも選べます。処理用 Python は Portable 版なら `python_embeded\python.exe`、仮想環境なら `venv\Scripts\python.exe` などです。別の Python が表示された場合は指定し直してください。

独自のプロンプトを使う場合は [Windows 用 Portable 版](https://docs.comfy.org/installation/comfyui_portable_windows) も利用できます。サーバーの起動、画像データセット、VAE、画像生成は不要です。

### ComfyUI なしで CPU 変換する場合

処理用 Python に下表のパッケージが入っていれば、デバイスを **CPU** にして FP8・INT8 ConvRot を選べます。テキストエンコーダーとキャリブレーションは不要です。

### 機能ごとの準備

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors 0.8.0 以降、NumPy。CPU 対応 |
| INT8 ConvRot 保存 | PyTorch、safetensors 0.8.0 以降、NumPy、packaging、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | NVIDIA GPU、BF16 と RMSNorm 対応の CUDA 版 PyTorch、safetensors 0.8.0 以降、NumPy、packaging、ConvRot・RMS AdaLN・split-half RoPE 対応の comfy-kitchen |
| Balanced・Compact | HQ の環境に加え、comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |
| 独自プロンプト | さらに MOSS と選択した形式に対応する ComfyUI、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

## 使い方

1. **入力モデル** の **参照** または **履歴と検出モデル** から MOSS-Image の BF16 ファイルを選びます。環境を再診断しても入力は切り替わりません。フルパス入力と Launch.cmd へのドロップも使えます。デスクトップ版ではドロップしたファイルのパスを Windows から直接受け取ります。ブラウザー版のドロップでは、登録済みのフォルダーや履歴を照合し、特定できない場合はエクスプローラーで選択中の同名ファイルを確認します。場所が分からないときは選択画面が開きます。よく使うフォルダーは歯車の「モデルフォルダー」に登録できます。モデル全体の転送やコピーは行いません。
2. **量子化形式** を選びます。複数選択の場合はキャリブレーションと共通の変換を再利用します。**プリセット** には形式、Balanced の保護層設定、キャリブレーション条件を保存します。適用しても入力と保存先は変わりません。
3. **保存先** を指定します。フォルダー選択、パス入力、履歴、既定の保存先、入力と同じ場所から選べます。**保存名** には入力モデル名と形式が入ります。たとえば、moss_image_sft_bf16.safetensors で INT8 ConvRot を選ぶと、moss_image_sft-INT8-ConvRot になります。形式名を含めて自由に編集できます。拡張子 .safetensors は自動で付きます。複数の形式を選んだ場合は行ごとに別の名前を付けてください。
4. **出力の確認** でファイル名と容量を確認し、**変換開始** を押します。複数の処理をキューに追加できます。進捗は全体と現在の工程に分けて表示します。

**実行履歴 → 設定を再利用** では現在の入力ファイルと形式ごとに編集した保存名を維持します。保存先は履歴から復元されるため、開始前に確認してください。

## 形式

| 形式 | 対象 | 容量の目安 |
|---|---|---:|
| FP8 | 168層を E4M3FN、テンソル単位でスケーリング | 5.41 GB |
| INT8 ConvRot | 行単位 INT8、ConvRot-256、最近傍丸め | 5.41 GB |
| INT8 HQ | 168層を行単位 INT8、ConvRot-256、GPTQ | 5.41 GB |
| INT8 Quality | proj.o 42層を BF16、残り126層を HQ | 5.81 GB |
| W6A8 Balanced | proj.o の12層を BF16、ffn_up_gate を W6A8 g64、残り114層を HQ | 5.03 GB |
| W4A8 Compact | qkv を W6A8 g64、ffn_up_gate を W4A8 g32、残り84層を HQ | 4.14 GB |

42ブロックの qkv、o、ffn_up_gate、ffn_down のみを対象にし、text_embedder などは保持します。INT8 ConvRot は本ツールの実装です。変換対象は入力キーの接頭辞に合わせます。

HQ はキャリブレーション中の序盤・中盤・終盤から各線形層に入る行を取り、重みと入力に同じ回転を適用します。入力の二次モーメント行列に対角平均の1%を加え、128列ずつ GPTQ で補正します。CUDA Graph を層の形状ごとに再利用します。W6/W4 部分は comfy-kitchen の標準量子化です。NekoPatsu 氏の SafeD008 と同じ結果を保証するものではありません。

### Balanced の保護層

**W6A8 Balanced** を選んだときだけ表示されます。入力ファイルと保存名はそのままで、注意機構の出力（proj.o）のうち BF16 に残す12層を指定できます。同時に選んだほかの形式には影響しません。

[標準プロンプトと詳細設定の画面](docs/ui/convert-ja.png) · [Balanced の自動判定の画面](docs/ui/balanced-ja.png)

![ライトテーマで SFT の保護層を手動指定した例](docs/ui/protection-ja.png)

| 設定 | 12層の決め方 |
|---|---|
| 自動（初期値） | ファイル全体の SHA-256 が登録済みの公式 Base・SFT と一致すれば該当する配分を使用。マージ版や再保存したモデルなど、一致しない場合は感度を測定 |
| Base | ブロック 0–10、12 を固定 |
| SFT | ブロック 0–9、11、12 を固定 |

名前だけ変更した公式ファイルは自動判別できます。感度を測るときは、先頭のキャリブレーション用プロンプトで各 proj.o を個別に INT8 相当に置き換えます。後続ブロックを再計算し、CFG 適用後の予測の相対二乗誤差が大きい順に12層を選びます。手動指定では感度測定を省略します。どの設定でも GPTQ 用のキャリブレーションは行います。

旧版の設定とプリセットは「自動」で開きます。旧版で感度測定をオフにしていたマージモデルに同じ配分を使うには **Base** を選びます。

## 再現性とモデルの識別

**HQ はこのアプリのプリセット名です。** 通常の INT8 ConvRot と同じ容量で、全168か所に GPTQ 補正を行います。Quality は同じ補正を126か所に行い、出力投影42か所を BF16 のまま残します。どちらが元画像に近いかはモデルや生成条件によって変わります。

モデル全体の形式は `moss_format`、精度別の投影層の数は `counts` に記録します。INT8 Quality では INT8 が126か所、BF16 が42か所です。INT8 HQ では168か所すべてが INT8 です。v1.2.2 以前の `counts` にある `hq` は層ごとの処理方式です。従来のモデルは `preset` で形式を確認できます。

- **モデル分析** は、選択中のモデルや別の safetensors の精度を42ブロック × 4種類で表示します。セルを選ぶと容量、ConvRot、グループサイズなどを確認できます。矢印キーでも移動できます。感度は実際に測定した proj.o にだけ表示されます。**モデルを識別** で公式ファイルと照合できます。マージの配合は判別できません。
- 出力には元の BF16 ファイルの SHA-256 と形式を記録します。比較する場合は、入力ファイル、キャリブレーション設定、デバイス、ライブラリの版をそろえてください。環境をまたいだ完全一致は保証しません。

## 実行環境と記録

- GPU は自動選択または個別指定できます。選択した GPU の使用率と空き VRAM を監視します。目安は単純変換で 2,200 MiB、キャリブレーションで 11,500 MiB からです。解像度と抽出行数に応じて増えます。総容量が足りない場合は開始前に通知し、他の処理で空きが足りない場合は待機します。GPU を排他的に確保する機能はありません。
- ソース版では起動用 Python は `MOSS_APP_PYTHON`、処理用 Python は `MOSS_PYTHON`、ComfyUI は `MOSS_COMFY`、GPU は `MOSS_GPU` で指定できます。環境変数は起動時に保存済み設定より優先します。通常は画面からの指定で十分です。
- ポータブル版では `data/settings.json` に設定とプリセット、`data/history` に実行履歴を記録します。ソース版では `preferences.json` と `runs` を使います。個人用のパスやプロンプトが含まれるので、公開時は除外してください。

## テストと配布

`python -B -m unittest discover` は個人のモデルや履歴を使わずに実行できます。PyTorch などがない環境では演算テストをスキップします。一時フォルダーでハードリンクを作成できない場合は、ハードリンクのテストをスキップします。同一パスの誤指定は常に検証します。Playwright と Chromium がある環境では `node ui_test.cjs` でテスト用の画面を確認できます。起動とテストに新しいモデルのダウンロードは不要です。

ソース版の配布対象はソース、画面、起動ファイル、`assets`、`launcher`、`portable`、説明書、テストです。`models`、`runs`、`output`、個人設定、ショートカット、仮想環境は含めないでください。

## References

- [MOSS-Image Dynamic Quant](https://huggingface.co/NekoPatsu/MOSS-Image-Dynamic-Quant)
- [HaDeS MOSS Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite)
- [convert_to_quant](https://github.com/silveroxides/convert_to_quant)
