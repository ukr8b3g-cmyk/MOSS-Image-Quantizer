[日本語はこちら](#日本語) · [English guide](README.en.md) · [日本語ガイド](README.ja.md)

# MOSS Image Quantizer

**A portable Windows desktop app for MOSS-Image.** Drop in a Base, SFT or compatible merged BF16 checkpoint and create a smaller `.safetensors` file. The original stays intact. A 10.16 GB official checkpoint becomes about **5.41 GB with INT8 HQ** or **4.14 GB with Compact**.

**[Download Portable v1.2.4 for Windows x64 · 2.10 GB](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [Release notes](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.2.4)

One ZIP for CPU and NVIDIA. Python, PyTorch and the standard calibration prompts are included. You supply the [MOSS-Image BF16 model](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models). With the standard prompts, all six formats work without a separate ComfyUI, ctq or Qwen installation.

[Quick start](#getting-started) · [CPU vs GPU](#benchmarks) · [Formats](#choosing-a-format) · [Image comparisons](#image-comparisons) · [Detailed guide](README.en.md)

![Desktop interface with input, formats, destination and output summary](docs/ui/portable-en.png)

## Getting started

1. Extract the **entire ZIP** to a writable folder. Double-click **`MOSS Image Quantizer.exe`**. Choose English at the top right. The desktop window uses Microsoft Edge WebView2 Runtime. If it is unavailable, `Launch.cmd` opens the browser edition.
2. Drag a BF16 file from Explorer onto **Input model**, or select **Browse**. You can leave the file in your existing model folder.
3. Choose a format. Start with **INT8 HQ** on a compatible NVIDIA GPU or **INT8 ConvRot** on CPU. **Advanced** opens calibration settings in a separate dialog.
4. Choose **Destination**. Edit each **File name** as needed. **Auto name** restores the suggested name for that row. Check the names in **Output summary**. Select **Convert** and wait for **Complete**. Existing files are never overwritten.

The summary marks files saved during the current session as **saved**. Change the name or destination to convert again. After moving a file, click **Check destination again**.

The default folder is `output` next to the EXE. The app remembers your last folder and returns to `output` if that folder is unavailable. An SSD or hard drive is recommended. USB flash drives can take longer.

## Benchmarks

| Device | Available formats | First launch |
|---|---|---|
| CPU | INT8 ConvRot, FP8 | INT8 ConvRot |
| Compatible NVIDIA GPU | All six formats | INT8 HQ |

**Auto** checks the hardware at startup. You can select CPU or a specific GPU in **Environment**. For the four calibration formats, we recommend 16 GB of VRAM, BF16 support, a CUDA 13.0 compatible driver and 32 GB of system RAM. Standard calibration needs at least 11,500 MiB free VRAM. On some GPUs only INT8 and FP8 are available.

**Conversion time** in the completion panel and **History** runs from job start to the first save. This includes initialization, any GPU availability check and calibration when required. It excludes writing the files. When several formats share a run, the time covers the whole batch.

**INT8 ConvRot conversion, excluding save time** · Official MOSS-Image Base BF16 (10.16 GB), same Windows PC and bundled runtime, one run per device. INT8 ConvRot skips calibration.

| Processor | Conversion time |
|---|---:|
| NVIDIA GeForce RTX 5060 Ti (16 GB) | **34.2 s** |
| AMD Ryzen 9 3900X (CPU) | **48.1 s** |

<details>
<summary>See the CPU interface</summary>

![CPU mode with INT8 ConvRot and FP8](docs/ui/cpu-en.png)

</details>

### Choosing a format

| Goal | Format | Estimated file size |
|---|---|---:|
| Start with the format in the [BF16 comparison](#image-comparisons) | **INT8 HQ** · corrects rounding errors with GPTQ | 5.41 GB |
| Keep all 42 attention outputs in BF16 | INT8 Quality | 5.81 GB |
| Keep 12 attention outputs in BF16 and use 6-bit weights for part of the model | W6A8 Balanced | 5.03 GB |
| Get the smallest file by mixing 4, 6 and 8-bit weights | W4A8 Compact | 4.14 GB |
| Export on CPU or skip calibration | FP8 or INT8 ConvRot | 5.41 GB each |

Only **W6A8 Balanced** shows [Balanced layer protection](README.en.md#balanced-layer-protection). Leave **Auto** selected for a renamed file or a merge. The app checks the file contents against the official Base and SFT checkpoints. If neither matches, it measures which 12 outputs change the prediction most. Choose **Base** or **SFT** to reuse a fixed selection. Your input and file name prefix stay unchanged.

### Built-in calibration

For HQ, Quality, Balanced and Compact, the app samples 168 projections using four built-in prompts. No image dataset, VAE or running ComfyUI server is needed. For custom prompts, [configure ComfyUI and Qwen3.5-9B](README.en.md#if-your-comfyui-installation-is-missing).

**Formats → Advanced** lets you adjust the calibration resolution and steps. The default 512 × 512 applies to calibration only. You can generate images at other resolutions with the exported model.

![Calibration settings](docs/ui/convert-en.png)

### Layer analysis

**HQ is a preset name in this app.** It uses GPTQ on all 168 projections at the same size as regular INT8 ConvRot. Quality uses GPTQ on 126 projections and retains all 42 attention outputs in BF16. Which tracks BF16 more closely depends on the checkpoint and generation settings.

Read `moss_format` for the model format and `counts` for the number of projections at each precision. INT8 Quality uses 126 INT8 and 42 BF16 projections. INT8 HQ uses 168 INT8 projections. Through v1.2.2, `hq` in `counts` referred to the method used on individual projections. Use `preset` to identify the format of older models.

![Balanced layer map and per-projection details in English](docs/ui/layers-en.png)

Each column represents one block. This Balanced export retains 12 attention outputs in BF16, uses INT8 for 114 projections and W6A8 for 42. Select a cell for its size and quantization settings. **History → Show layers** opens the saved layer map.

### Stopping, moving and updating the app

- **Cancel** stops the current job. Use **Hold next** first to pause the queue. **Force stop** is available if the worker is slow to respond.
- **×** or the power button closes the app. If jobs are active or queued, confirm to stop them. In the browser edition, use the power button before closing the tab.
- Exit before moving the entire folder. For an upgrade, extract the new ZIP separately, then copy only `data`, `models` and `output` from the old version. Keep the new `runtime`.

[Device setup and recovery](README.en.md) · [Source setup](README.en.md#getting-started) · [Build the desktop app](portable/BUILD.md)

## Image comparisons

These 1024 × 1024 images were generated separately in ComfyUI. The app converts and analyzes checkpoints. The ctq examples use [convert_to_quant](https://github.com/silveroxides/convert_to_quant). The app’s INT8 ConvRot uses its own implementation. Higher PSNR means closer pixel agreement with the BF16 reference for that row.

Select an image to open the original 1024 × 1024 PNG. Each row uses the same prompt and seed. Compare within a row because Base and SFT have different reference images.

#### Teapot and pears · Seed 8532

In the **Base** row, compare the shape of the spout and the knob on the lid across the three images.

> Editorial photograph of a ceramic teapot beside a glass of water and three ripe pears, side light on a wooden table, shallow depth of field.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · Teapot and pears](docs/examples/base/bf16-2.png)](docs/examples/base/bf16-2.png)<br>Reference | [![Base ctq INT8 · Teapot and pears](docs/examples/base/ctq-2.png)](docs/examples/base/ctq-2.png)<br>24.183 dB | [![Base INT8 HQ · Teapot and pears](docs/examples/base/hq-2.png)](docs/examples/base/hq-2.png)<br>28.835 dB |
| **SFT** | [![SFT BF16 · Teapot and pears](docs/examples/sft/bf16-2.png)](docs/examples/sft/bf16-2.png)<br>Reference | [![SFT ctq INT8 · Teapot and pears](docs/examples/sft/ctq-2.png)](docs/examples/sft/ctq-2.png)<br>29.419 dB | [![SFT INT8 HQ · Teapot and pears](docs/examples/sft/hq-2.png)](docs/examples/sft/hq-2.png)<br>34.709 dB |

<details>
<summary>Compare the violinist and BLUE MOON poster</summary>

#### Violinist under maple trees · Seed 8531

> A detailed anime illustration of a young adult violinist in a navy coat playing under orange maple trees, expressive face, afternoon light.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · Violinist under maple trees](docs/examples/base/bf16-1.png)](docs/examples/base/bf16-1.png)<br>Reference | [![Base ctq INT8 · Violinist under maple trees](docs/examples/base/ctq-1.png)](docs/examples/base/ctq-1.png)<br>29.297 dB | [![Base INT8 HQ · Violinist under maple trees](docs/examples/base/hq-1.png)](docs/examples/base/hq-1.png)<br>30.131 dB |
| **SFT** | [![SFT BF16 · Violinist under maple trees](docs/examples/sft/bf16-1.png)](docs/examples/sft/bf16-1.png)<br>Reference | [![SFT ctq INT8 · Violinist under maple trees](docs/examples/sft/ctq-1.png)](docs/examples/sft/ctq-1.png)<br>19.437 dB | [![SFT INT8 HQ · Violinist under maple trees](docs/examples/sft/hq-1.png)](docs/examples/sft/hq-1.png)<br>20.930 dB |

#### BLUE MOON poster · Seed 8533

> Graphic poster for a city cafe, large text "BLUE MOON", a blue porcelain coffee cup, yellow background, elegant lettering.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · BLUE MOON poster](docs/examples/base/bf16-3.png)](docs/examples/base/bf16-3.png)<br>Reference | [![Base ctq INT8 · BLUE MOON poster](docs/examples/base/ctq-3.png)](docs/examples/base/ctq-3.png)<br>19.633 dB | [![Base INT8 HQ · BLUE MOON poster](docs/examples/base/hq-3.png)](docs/examples/base/hq-3.png)<br>21.612 dB |
| **SFT** | [![SFT BF16 · BLUE MOON poster](docs/examples/sft/bf16-3.png)](docs/examples/sft/bf16-3.png)<br>Reference | [![SFT ctq INT8 · BLUE MOON poster](docs/examples/sft/ctq-3.png)](docs/examples/sft/ctq-3.png)<br>25.105 dB | [![SFT INT8 HQ · BLUE MOON poster](docs/examples/sft/hq-3.png)](docs/examples/sft/hq-3.png)<br>26.457 dB |

</details>

---

## 日本語

**MOSS-Image 専用の Windows デスクトップアプリです。** 公式 Base・SFT や互換マージの BF16 モデルを選ぶと、元のファイルを残したまま、小さな `.safetensors` を作れます。公式モデルの約 10.16 GB が、**INT8 HQ で約 5.41 GB、Compact で約 4.14 GB** になります。

**[Windows x64 ポータブル版 v1.2.4 をダウンロード（2.10 GB）](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [リリース情報](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.2.4)

CPU と NVIDIA GPU に共通の ZIP です。Python、PyTorch、標準プロンプトの処理済みデータを同梱しています。別途用意するのは [MOSS-Image の BF16 モデル](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) です。標準設定なら全6形式で ComfyUI、ctq、Qwen の追加インストールは不要です。

[初めて使うとき](#初めて使うとき) · [CPU と GPU の違い](#ベンチマーク) · [形式の選び方](#形式の選び方) · [作例](#生成画像の比較) · [日本語ガイド](README.ja.md)

![入力モデル、量子化形式、保存先、変換開始を一画面で確認できます](docs/ui/portable-ja.png)

### 初めて使うとき

1. 書き込みできるフォルダーに **ZIP 全体を展開**し、**`MOSS Image Quantizer.exe`** を開きます。専用画面には Microsoft Edge WebView2 Runtime を使います。利用できない場合は `Launch.cmd` でブラウザー版を起動できます。
2. エクスプローラーから **入力モデル** に BF16 ファイルをドロップするか、**参照** で選びます。モデルは普段のフォルダーに置いたままで使えます。
3. **量子化形式** を選びます。初めてなら対応 GPU では **INT8 HQ**、CPU では **INT8 ConvRot** がおすすめです。キャリブレーションの条件は **詳細設定** で別画面に開きます。
4. **保存先** を選びます。**保存名** は形式ごとに編集でき、**自動命名** でその行だけ元の候補に戻せます。右側の **出力の確認** でファイル名を確認します。**変換開始** を押し、**完了** が表示されるまで待ちます。既存ファイルは上書きしません。

変換後、同じ起動中に保存したファイルには **今回保存** と表示します。再変換するには保存名か保存先を変更します。ファイルを移動した場合は **保存先を再確認** を押してください。

既定の保存先は EXE と同じ場所にある `output` です。変更したフォルダーを記憶し、次回見つからなければ `output` に戻ります。保存先は SSD または HDD を推奨します。USB メモリでは時間がかかることがあります。

### ベンチマーク

| 処理環境 | 使用できる形式 | 初回の選択 |
|---|---|---|
| CPU | INT8 ConvRot、FP8 | INT8 ConvRot |
| 対応 NVIDIA GPU | 全6形式 | INT8 HQ |

起動時に **自動** で判定します。歯車の **実行環境** から CPU や特定の GPU も指定できます。キャリブレーションを使う4形式の推奨環境は、BF16 対応の NVIDIA GPU（VRAM 16 GB）、CUDA 13.0 対応ドライバー、メインメモリ 32 GB です。標準設定では空き VRAM が最低 11,500 MiB 必要です。GPU の仕様によっては INT8 と FP8 のみ利用できます。

完了画面と **実行履歴** の **変換時間** は、処理開始から最初の保存に入るまでです。環境の初期化、GPU の空き確認、必要に応じてキャリブレーションを含み、ファイルの書き込みは除きます。複数形式を同時に選んだ場合は一括処理の時間です。

**INT8 ConvRot への変換時間（保存時間を除く）**。公式 MOSS-Image Base BF16（10.16 GB）を、同じ Windows PC と同梱環境で各1回変換しました。INT8 ConvRot はキャリブレーションを行いません。

| 使用した機器 | 変換時間 |
|---|---:|
| NVIDIA GeForce RTX 5060 Ti（16 GB） | **34.2 秒** |
| AMD Ryzen 9 3900X（CPU） | **48.1 秒** |

<details>
<summary>CPU で起動した画面を見る</summary>

![CPU で選べる INT8 ConvRot と FP8](docs/ui/cpu-ja.png)

</details>

### 形式の選び方

| 目的 | 形式 | ファイル容量の目安 |
|---|---|---:|
| [作例](#生成画像の比較)と同じ形式で誤差を抑えたい | **INT8 HQ**（GPTQ で補正） | 5.41 GB |
| 注意機構の出力42層をすべて BF16 に残したい | INT8 Quality | 5.81 GB |
| 重要な12層を BF16 に残し、一部を 6bit にして容量を抑えたい | W6A8 Balanced | 5.03 GB |
| 4・6・8bit を組み合わせて最も小さくしたい | W4A8 Compact | 4.14 GB |
| CPU で変換したい、またはキャリブレーションを省きたい | FP8 または INT8 ConvRot | 各 5.41 GB |

**W6A8 Balanced** を選ぶと[保護層の設定](README.ja.md#balanced-の保護層)が表示されます。ファイル名を変えたモデルやマージ版も、まずは **自動** で使えます。中身が公式 Base・SFT と一致しなければ、量子化したときに結果が変わりやすい12層を調べます。残す層を固定したいときだけ **Base** または **SFT** を選びます。入力モデルと保存名は変わりません。

### 内蔵キャリブレーション

HQ・Quality・Balanced・Compact では、標準の4文を使って、変換対象の168か所にどんな値が入るかを測ります。画像データセットや VAE の用意、ComfyUI サーバーの起動は不要です。独自の文章を使う場合は [ComfyUI と Qwen3.5-9B](README.ja.md#comfyui-が候補にないとき) を指定します。

**量子化形式 → 詳細設定** で解像度やステップ数を調整できます。初期値の 512 × 512 はキャリブレーション用です。変換後のモデルで生成できる画像の解像度に、この値による上限はありません。

![詳細設定でキャリブレーションの条件を確認](docs/ui/convert-ja.png)

### モデル分析

**HQ はこのアプリのプリセット名です。** 通常の INT8 ConvRot と同じ容量で、全168か所に GPTQ 補正を行います。Quality は同じ補正を126か所に行い、出力投影42か所を BF16 のまま残します。どちらが元画像に近いかはモデルや生成条件によって変わります。

モデル全体の形式は `moss_format`、精度別の投影層の数は `counts` に記録します。INT8 Quality では INT8 が126か所、BF16 が42か所です。INT8 HQ では168か所すべてが INT8 です。v1.2.2 以前の `counts` にある `hq` は層ごとの処理方式です。従来のモデルは `preset` で形式を確認できます。

![日本語のモデル分析画面。Balanced の精度配分と選択した層の詳細](docs/ui/layers-ja.png)

横の1列が1ブロックです。画面の Balanced では、注意機構の出力12層を BF16 に残し、114層を INT8、42層を W6A8 に変換しています。セルを選ぶと容量や量子化設定が分かります。変換後も **実行履歴 → 層を表示** で確認できます。

### 中止・終了・更新

- 今の処理を止めるには **中止** を押します。次の処理も開始したくない場合は先に **次から保留** を押します。応答が遅いときは **強制停止** も選べます。
- アプリを終了するには **×** または右上の電源ボタンを押します。変換中や待機中の処理があれば、確認のうえ停止します。ブラウザー版はタブを閉じる前に電源ボタンを押してください。
- 別のドライブへ移すときは、終了後にフォルダーごと移動してください。更新時は新しい ZIP を別の場所に展開し、以前の `data`、`models`、`output` だけを引き継ぎます。`runtime` は新版を使います。

[実行環境とトラブル対処](README.ja.md) · [ソース版の導入](README.ja.md#最初の起動) · [デスクトップ版のビルド](portable/BUILD.md#日本語)

### 生成画像の比較

作例は ComfyUI で別途生成した 1024 × 1024 の画像です。このアプリの機能はモデル変換と分析です。比較用の ctq INT8 は [convert_to_quant](https://github.com/silveroxides/convert_to_quant) で作成しました。アプリの INT8 ConvRot は独自実装です。画像下の PSNR は、同じ行の BF16 画像と画素の値が近いほど高くなります。

画像をクリックすると原寸の PNG を開けます。同じ行はプロンプトとシードが共通です。Base と SFT は基準画像が異なるため、それぞれの行で見比べてください。

#### ティーポットと洋梨 · Seed 8532

**Base** の行で、ティーポットの注ぎ口とふたのつまみの形を左から見比べてください。

> Editorial photograph of a ceramic teapot beside a glass of water and three ripe pears, side light on a wooden table, shallow depth of field.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · ティーポットと洋梨](docs/examples/base/bf16-2.png)](docs/examples/base/bf16-2.png)<br>基準 | [![Base ctq INT8 · ティーポットと洋梨](docs/examples/base/ctq-2.png)](docs/examples/base/ctq-2.png)<br>24.183 dB | [![Base INT8 HQ · ティーポットと洋梨](docs/examples/base/hq-2.png)](docs/examples/base/hq-2.png)<br>28.835 dB |
| **SFT** | [![SFT BF16 · ティーポットと洋梨](docs/examples/sft/bf16-2.png)](docs/examples/sft/bf16-2.png)<br>基準 | [![SFT ctq INT8 · ティーポットと洋梨](docs/examples/sft/ctq-2.png)](docs/examples/sft/ctq-2.png)<br>29.419 dB | [![SFT INT8 HQ · ティーポットと洋梨](docs/examples/sft/hq-2.png)](docs/examples/sft/hq-2.png)<br>34.709 dB |

<details>
<summary>紅葉とバイオリン、文字入りポスターも比較する</summary>

#### 紅葉とバイオリン · Seed 8531

> A detailed anime illustration of a young adult violinist in a navy coat playing under orange maple trees, expressive face, afternoon light.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · 紅葉とバイオリン](docs/examples/base/bf16-1.png)](docs/examples/base/bf16-1.png)<br>基準 | [![Base ctq INT8 · 紅葉とバイオリン](docs/examples/base/ctq-1.png)](docs/examples/base/ctq-1.png)<br>29.297 dB | [![Base INT8 HQ · 紅葉とバイオリン](docs/examples/base/hq-1.png)](docs/examples/base/hq-1.png)<br>30.131 dB |
| **SFT** | [![SFT BF16 · 紅葉とバイオリン](docs/examples/sft/bf16-1.png)](docs/examples/sft/bf16-1.png)<br>基準 | [![SFT ctq INT8 · 紅葉とバイオリン](docs/examples/sft/ctq-1.png)](docs/examples/sft/ctq-1.png)<br>19.437 dB | [![SFT INT8 HQ · 紅葉とバイオリン](docs/examples/sft/hq-1.png)](docs/examples/sft/hq-1.png)<br>20.930 dB |

#### 「BLUE MOON」のポスター · Seed 8533

> Graphic poster for a city cafe, large text "BLUE MOON", a blue porcelain coffee cup, yellow background, elegant lettering.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · 「BLUE MOON」のポスター](docs/examples/base/bf16-3.png)](docs/examples/base/bf16-3.png)<br>基準 | [![Base ctq INT8 · 「BLUE MOON」のポスター](docs/examples/base/ctq-3.png)](docs/examples/base/ctq-3.png)<br>19.633 dB | [![Base INT8 HQ · 「BLUE MOON」のポスター](docs/examples/base/hq-3.png)](docs/examples/base/hq-3.png)<br>21.612 dB |
| **SFT** | [![SFT BF16 · 「BLUE MOON」のポスター](docs/examples/sft/bf16-3.png)](docs/examples/sft/bf16-3.png)<br>基準 | [![SFT ctq INT8 · 「BLUE MOON」のポスター](docs/examples/sft/ctq-3.png)](docs/examples/sft/ctq-3.png)<br>25.105 dB | [![SFT INT8 HQ · 「BLUE MOON」のポスター](docs/examples/sft/hq-3.png)](docs/examples/sft/hq-3.png)<br>26.457 dB |

</details>

[ページ上部へ](#moss-image-quantizer) · [詳しい使い方](README.ja.md)
