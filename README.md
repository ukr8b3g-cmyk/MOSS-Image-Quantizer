[日本語はこちら](#日本語) · [English guide](README.en.md) · [日本語ガイド](README.ja.md)

# MOSS Image Quantizer

Quantize MOSS-Image BF16 checkpoints on Windows, including the official Base and SFT files and compatible merges. **INT8 HQ reduces a 10.16 GB checkpoint to about 5.41 GB** and uses samples from that model to correct rounding errors.

**All six formats work without ComfyUI, ctq or a separate Qwen download.** You can export FP8 and standard INT8 on a CPU. The four formats that use calibration require an NVIDIA GPU. The app saves a new `.safetensors` file and leaves the original intact.

[Download ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [Getting started](#getting-started) · [Choosing a format](#choosing-a-format) · [Benchmarks](#benchmarks) · [Image comparisons](#image-comparisons)

![Balanced in Auto mode with the source, destination and estimated output size](docs/ui/convert-en.png)

## Getting started

1. Extract the ZIP to a writable folder. Have a [BF16 Base or SFT checkpoint](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible BF16 merge ready. Model weights are a separate download.
2. If you already have a [compatible Python environment](#requirements), skip to step 3. For a new NVIDIA environment, run [Setup-Standalone.cmd](Setup-Standalone.cmd) once. It needs the Windows Python launcher (`py`) and a CUDA 13.0 compatible driver. Press **Y** to download several GB into a new `.venv`. [Setup details](README.en.md#all-formats-without-comfyui)
3. Open **`Launch.cmd`**. The interface starts in Japanese with a dark theme. Select **English** in the first dialog.
4. In **Environment**, set **Runtime** to **No ComfyUI (built-in prompts)**. Leave **ComfyUI folder** blank. For **Worker Python**, select `.venv\Scripts\python.exe` if you ran setup. Select **Check and save**, check the available formats, then select **Done**.
5. Under **Input model**, select **Browse**. Choose one or more formats and a destination. Check the file names, disk space and free VRAM estimate in **Output summary**, then select **Convert**. Existing files are preserved.

If the tab loses its connection, select **Reconnect**. See [connection recovery](README.en.md#if-the-connection-drops) if the app has closed.

### Choosing a format

| Goal | Format | Estimated file size |
|---|---|---:|
| Start with the format in the [BF16 comparison](#image-comparisons) | **INT8 HQ** · corrects rounding errors with GPTQ | 5.41 GB |
| Keep all 42 attention outputs in BF16 | INT8 Quality | 5.81 GB |
| Keep 12 attention outputs in BF16 and use 6-bit weights for part of the model | W6A8 Balanced | 5.03 GB |
| Get the smallest file by mixing 4, 6 and 8-bit weights | W4A8 Compact | 4.14 GB |
| Export on CPU or skip calibration | FP8 or standard INT8 | 5.41 GB each |

Only **W6A8 Balanced** shows [Balanced layer protection](README.en.md#balanced-layer-protection). Leave **Auto** selected for a renamed file or a merge. The app checks the file contents against the official Base and SFT checkpoints. If neither matches, it measures which 12 outputs change the prediction most. Choose **Base** or **SFT** to reuse a fixed selection. Your input and file name prefix stay unchanged.

### Built-in calibration

For HQ, Quality, Balanced and Compact, the app measures how your model processes four built-in prompts. It samples inputs at 168 projections to correct for quantization error. No image dataset, VAE or running ComfyUI server is required. For your own prompts, select [ComfyUI and Qwen3.5-9B](README.en.md#if-your-comfyui-installation-is-missing).

Keep `assets/calibration.safetensors` (2.34 MB) in place. It contains Qwen embeddings for the four prompts and an empty string. The default 512 × 512 is the calibration size. We used 1024 × 1024 for the image tests. Neither value limits the resolution of images you generate later.

On an RTX 5060 Ti, all 168 sampled input tensors matched the ComfyUI run exactly for Base and SFT at 256 × 256 (one prompt, three steps). Base also matched at the default 512 × 512 (four prompts, 12 steps). The image benchmarks below used ComfyUI.

### Requirements

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support and safetensors. CPU supported |
| Standard INT8 export | PyTorch, safetensors and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | NVIDIA GPU, CUDA PyTorch with BF16 and RMSNorm, safetensors, NumPy and comfy-kitchen with ConvRot, RMS AdaLN and split-half RoPE |
| Balanced and Compact | HQ requirements plus W6A8 support in comfy-kitchen. Compact also requires W4A8 |
| Custom calibration prompts | Also requires MOSS-capable ComfyUI with the selected formats, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

Calibration checks for at least 11,500 MiB of free VRAM. The estimate rises with larger inputs. See the [English guide](README.en.md) for CPU setup, file sizes, GPU selection, repeatability and troubleshooting.

### Layer analysis

![Balanced layer map and per-projection details in English](docs/ui/layers-en.png)

Each column represents one block. This Balanced export retains 12 attention outputs in BF16, uses INT8 for 114 projections and W6A8 for 42. Select a cell for its size and quantization settings. **History → Show layers** opens the saved layer map.

## Benchmarks

These development tests compare images generated with BF16, [convert_to_quant](https://github.com/silveroxides/convert_to_quant) (ctq) INT8 and INT8 HQ. **The times are for image sampling.** The app itself exports models and does not generate images. The ctq column refers to a separately converted checkpoint, distinct from this app’s standard INT8 option.

Across three prompts, **INT8 HQ improved mean PSNR over ctq by 2.49 dB on Base and 2.71 dB on SFT**. Median sampling times differed by less than 0.05 seconds. This sample does not establish a speed advantage. Higher PSNR and lower MAE mean closer agreement with the corresponding BF16 image. Check the lettering and fine details in the [examples](#image-comparisons).

| Model | Format | Median sampling | Peak VRAM | Mean PSNR ↑ | Mean MAE ↓ |
|---|---|---:|---:|---:|---:|
| Base | BF16 | 76.949 s | 9.854 GiB | — | — |
| Base | ctq INT8 | 31.300 s | 5.336 GiB | 24.371 dB | 6.718 |
| Base | INT8 HQ | 31.348 s | 5.336 GiB | 26.859 dB | 4.441 |
| SFT | BF16 | 76.477 s | 9.854 GiB | — | — |
| SFT | ctq INT8 | 32.137 s | 5.336 GiB | 24.654 dB | 6.838 |
| SFT | INT8 HQ | 32.114 s | 5.336 GiB | 27.365 dB | 5.036 |

- **Hardware and software** — RTX 5060 Ti 16 GB, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.45. The ctq 1.3.0 control used CPU, row-wise INT8, ConvRot-256, `--simple` and `--optimizer original`.
- **Generation** — 1024 × 1024, 32 steps, Euler / simple, CFG 4, seeds 8531–8533, Qwen3.5-9B INT8 ConvRot and FLUX.2 VAE. These image benchmarks used the ComfyUI backend. HQ used four separate calibration prompts at 512 × 512, 12 steps and 64 rows.
- **Measurements** — One image per prompt and format after a two-step warm-up. Times exclude conversion, loading, text encoding, VAE decoding and saving. VRAM is the highest PyTorch allocation. We computed PSNR and MAE on decoded RGB values before rounding to 8-bit PNG. MAE is on a 0–255 scale. No GPU contention was detected.
- **Separate compatibility check** — We exported FP8 and standard INT8 on CPU without ComfyUI or ctq. We also verified all four calibrated exports on a merged checkpoint with ComfyUI imports blocked and no text encoder or VAE using one prompt, 256 × 256 and three calibration steps. These export checks are separate from the benchmark.

## Image comparisons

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

[ダウンロード（ZIP）](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [初めて使うとき](#初めて使うとき) · [形式の選び方](#形式の選び方) · [操作ガイド](README.ja.md) · [ベンチマーク](#ベンチマーク) · [生成画像の比較](#生成画像の比較) · [English](#moss-image-quantizer)

MOSS-Image の公式 Base・SFT や、自分でマージした互換モデルを Windows で量子化できます。**INT8 HQ なら約 10.16 GB の BF16 モデルが約 5.41 GB** になります。変換時にモデルの動きを調べ、数値を丸めるときの誤差を補正します。

**標準設定なら全6形式で ComfyUI も ctq も不要です。Qwen を別途ダウンロードする必要もありません。** FP8 と通常の INT8 は CPU でも変換できます。残りの4形式には NVIDIA GPU が必要です。変換結果は別の `.safetensors` ファイルに保存し、元のモデルはそのまま残します。

![日本語の量子化画面。Balanced の自動設定、入力モデル、保存先と出力容量](docs/ui/convert-ja.png)

### 初めて使うとき

1. ZIP を書き込み可能なフォルダーに展開します。[公式 Base・SFT の BF16](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) または互換性のある BF16 のマージモデルを用意してください。モデル本体は同梱していません。
2. [必要な環境](#必要な環境)がそろっていれば手順3に進みます。NVIDIA 用の環境を新しく作る場合は、Windows の Python ランチャー（`py`）と CUDA 13.0 対応ドライバーを用意します。[Setup-Standalone.cmd](Setup-Standalone.cmd) を開いて **Y** を押すと、数 GB のパッケージをダウンロードして専用の `.venv` を作ります。[セットアップの詳細](README.ja.md#comfyui-なしで全形式を使う)
3. **`Launch.cmd`** をダブルクリックします。初期表示は日本語・ダークです。
4. **実行環境** の **実行方式** で **ComfyUI なし（標準プロンプト）** を選びます。**ComfyUI フォルダー** は空欄で構いません。手順2で環境を作った場合は、**処理用 Python** に `.venv\Scripts\python.exe` を指定します。**診断して保存** で使える形式を確認し、**完了** を押します。
5. **入力モデル** の **参照** からファイルを選び、形式と保存先を指定します。右側の **出力の確認** でファイル名、空き容量、必要な空き VRAM を確認して **変換開始** を押します。複数の形式をまとめて選べます。既存ファイルは上書きしません。

接続が切れたら **再接続** を押します。アプリ本体が終了している場合は[復旧手順](README.ja.md#接続が切れたとき)をご覧ください。

### 形式の選び方

| 目的 | 形式 | ファイル容量の目安 |
|---|---|---:|
| [作例](#生成画像の比較)と同じ形式で誤差を抑えたい | **INT8 HQ**（GPTQ で補正） | 5.41 GB |
| 注意機構の出力42層をすべて BF16 に残したい | INT8 Quality | 5.81 GB |
| 重要な12層を BF16 に残し、一部を 6bit にして容量を抑えたい | W6A8 Balanced | 5.03 GB |
| 4・6・8bit を組み合わせて最も小さくしたい | W4A8 Compact | 4.14 GB |
| CPU で変換したい、またはキャリブレーションを省きたい | FP8 または通常の INT8 | 各 5.41 GB |

**W6A8 Balanced** を選ぶと[保護層の設定](README.ja.md#balanced-の保護層)が表示されます。ファイル名を変えたモデルやマージ版も、まずは **自動** で使えます。中身が公式 Base・SFT と一致しなければ、量子化したときに結果が変わりやすい12層を調べます。残す層を固定したいときだけ **Base** または **SFT** を選びます。入力モデルと保存名は変わりません。

### 内蔵キャリブレーション

HQ・Quality・Balanced・Compact では、標準の4つのプロンプトでモデルを動かし、変換対象の168か所にどんな値が入るかを測ります。これがキャリブレーションです。画像データセットや VAE の用意、ComfyUI サーバーの起動は不要です。独自のプロンプトを使う場合は [ComfyUI と Qwen3.5-9B](README.ja.md#comfyui-が候補にないとき) を指定します。

`assets/calibration.safetensors`（約 2.34 MB）には、標準の4文と空の文を Qwen で処理した結果が入っています。削除せずにお使いください。既定の 512 × 512 はキャリブレーション用、1024 × 1024 は作例の生成に使ったサイズです。どちらも生成解像度の上限ではありません。

RTX 5060 Ti で公式 Base・SFT を検証し、256 × 256（1文、3ステップ）で抽出した168か所の層入力が ComfyUI 経由の結果とすべて一致しました。Base は既定の512 × 512（4文、12ステップ）でも一致しました。下の画質ベンチマークは ComfyUI 経由の測定結果です。

### 必要な環境

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors。CPU 対応 |
| 通常の INT8 保存 | PyTorch、safetensors、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | NVIDIA GPU、BF16 と RMSNorm 対応の CUDA 版 PyTorch、safetensors、NumPy、ConvRot・RMS AdaLN・split-half RoPE 対応の comfy-kitchen |
| Balanced・Compact | HQ の環境に加え、comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |
| 独自プロンプト | さらに MOSS と選択した形式に対応する ComfyUI、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

キャリブレーションでは、空き VRAM が最低 11,500 MiB あるかを確認します。必要量は解像度などに応じて増えます。各形式の容量、GPU の選択、再現性の確認方法は[操作ガイド](README.ja.md)をご覧ください。

### モデル分析

![日本語のモデル分析画面。Balanced の精度配分と選択した層の詳細](docs/ui/layers-ja.png)

横の1列が1ブロックです。画面の Balanced では、注意機構の出力12層を BF16 に残し、114層を INT8、42層を W6A8 に変換しています。セルを選ぶと容量や量子化設定が分かります。変換後も **実行履歴 → 層を表示** で確認できます。

### ベンチマーク

**表の秒数は画像生成時のサンプリング時間です。** このツールの機能はモデルの変換と分析です。比較画像は開発時に ComfyUI で生成しました。比較用の ctq INT8 は [convert_to_quant](https://github.com/silveroxides/convert_to_quant) で別途作成しており、画面で選べる通常の INT8 とは区別しています。

3題の平均で、**INT8 HQ の PSNR は ctq より Base で 2.49 dB、SFT で 2.71 dB 高く**なりました。サンプリング時間の中央値の差はどちらも 0.05 秒未満です。この結果から速度の優劣は判断できません。PSNR が高く MAE が低いほど、元の BF16 で生成した画像に近いことを示します。文字や細部の違いは[作例](#生成画像の比較)で確認できます。

| モデル | 形式 | サンプリング時間の中央値 | ピーク VRAM | 平均 PSNR ↑ | 平均 MAE ↓ |
|---|---|---:|---:|---:|---:|
| Base | BF16 | 76.949 s | 9.854 GiB | — | — |
| Base | ctq INT8 | 31.300 s | 5.336 GiB | 24.371 dB | 6.718 |
| Base | INT8 HQ | 31.348 s | 5.336 GiB | 26.859 dB | 4.441 |
| SFT | BF16 | 76.477 s | 9.854 GiB | — | — |
| SFT | ctq INT8 | 32.137 s | 5.336 GiB | 24.654 dB | 6.838 |
| SFT | INT8 HQ | 32.114 s | 5.336 GiB | 27.365 dB | 5.036 |

- **測定環境**　RTX 5060 Ti 16 GB、PyTorch 2.14.1+cu130、comfy-kitchen 0.2.45。比較用の ctq 1.3.0 は CPU で行単位 INT8、ConvRot-256、`--simple`、`--optimizer original` を使用しました。
- **生成条件**　1024 × 1024、32ステップ、Euler / simple、CFG 4、シード 8531～8533、Qwen3.5-9B INT8 ConvRot、FLUX.2 VAE。画像比較は ComfyUI 経由の結果です。HQ のキャリブレーションには別の4題を使い、512 × 512、12ステップ、64行で実行しました。
- **集計方法**　各モデルを2ステップでウォームアップし、各形式で1題につき1枚生成しました。時間はサンプリングのみで、変換・読み込み・テキスト処理・VAE 復号・保存を除きます。VRAM は PyTorch の最大割り当て量です。PSNR と MAE は PNG 保存用に8ビットに丸める前の RGB 値で計算しました。MAE は 0～255 換算です。GPU 競合の検出は0件でした。
- **ctq なしの動作確認**　通常の FP8・INT8 は ComfyUI なしで CPU 変換し、残りの4形式はマージ版で ComfyUI の読み込みを禁止し、テキストエンコーダーと VAE なしで変換・保存を確認しました。後者はプロンプト1件、256 × 256、3ステップのキャリブレーションで、上表の測定とは別の試験です。

### 生成画像の比較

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
