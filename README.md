[日本語はこちら](#日本語) · [English guide](README.en.md) · [日本語ガイド](README.ja.md)

# MOSS Image Quantizer

Quantize MOSS-Image BF16 checkpoints on Windows and inspect the precision of all 168 projections.

**All six formats work without ctq.** FP8 and standard INT8 run on CPU without ComfyUI. INT8 HQ, Quality, Balanced and Compact use a local ComfyUI installation for calibration. No server, VAE or image generation is required.

[Download ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [Getting started](#getting-started) · [Benchmarks](#benchmarks) · [Image comparisons](#image-comparisons)

![Balanced in Auto mode with the source, destination and estimated output size](docs/ui/convert-en.png)

Pick a source, check one or more formats and choose a destination. The summary shows the output names, disk space and estimated free VRAM before you start.

Selecting **W6A8 Balanced** reveals [Balanced layer protection](README.en.md#balanced-layer-protection). **Auto** checks the file’s SHA-256 against the official Base and SFT references. For other files, including merges, it measures sensitivity to choose the 12 layers to keep in BF16. **Base** and **SFT** apply a fixed layer selection to the current file. Your input and file name prefix stay unchanged.

## Getting started

1. Extract the ZIP into a writable folder and double-click **`Launch.cmd`**. Select **English** in the first dialog. The default is Japanese with a dark theme.
2. In **Environment**, select **No ComfyUI (FP8 and INT8)** or a detected installation. If your installation is missing, use **Choose manually** to specify the ComfyUI folder and its Python interpreter. Select **Check and save** to see the available formats.
3. Select a [Base or SFT BF16 file](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible merged checkpoint. Use **Browse** to select files anywhere. The repository contains no model weights.
4. Choose the formats and destination. Check the file names and free space in **Output summary**, then select **Convert**. Existing files are preserved.

If the tab loses its connection, select **Reconnect**. See [connection recovery](README.en.md#if-the-connection-drops) if the app has closed.

### Requirements

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support and safetensors. CPU supported |
| Standard INT8 export | PyTorch, safetensors and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | MOSS-capable ComfyUI, NVIDIA GPU, CUDA PyTorch, safetensors, comfy-kitchen, NumPy, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |
| Balanced and Compact | HQ requirements and W6A8 support in ComfyUI and comfy-kitchen. Compact also requires W4A8 |

The app uses existing packages and does not install them. Calibration checks for at least 11,500 MiB of free VRAM. The estimate rises with larger inputs. See the [English guide](README.en.md) for CPU setup, file sizes, GPU selection, repeatability and troubleshooting.

### Layer analysis

![Balanced layer map and per-projection details in English](docs/ui/layers-en.png)

Each column represents one block. This Balanced export retains 12 attention outputs in BF16, uses INT8 for 114 projections and W6A8 for 42. Select a cell for its size and quantization settings. **History → Show layers** opens the saved layer map.

## Benchmarks

The following measurements and images come from development tests. [convert_to_quant](https://github.com/silveroxides/convert_to_quant) was used to build a separate INT8 reference.

On these three prompts, **INT8 HQ improved mean PSNR over ctq by 2.49 dB on Base and 2.71 dB on SFT**. Median sampling times differed by less than 0.05 seconds. This small sample does not establish a speed advantage. Higher PSNR and lower MAE indicate closer agreement with the corresponding BF16 image. Check the lettering and fine details yourself below.

| Model | Format | Median sampling | Peak VRAM | Mean PSNR ↑ | Mean MAE ↓ |
|---|---|---:|---:|---:|---:|
| Base | BF16 | 76.949 s | 9.854 GiB | — | — |
| Base | ctq INT8 | 31.300 s | 5.336 GiB | 24.371 dB | 6.718 |
| Base | INT8 HQ | 31.348 s | 5.336 GiB | 26.859 dB | 4.441 |
| SFT | BF16 | 76.477 s | 9.854 GiB | — | — |
| SFT | ctq INT8 | 32.137 s | 5.336 GiB | 24.654 dB | 6.838 |
| SFT | INT8 HQ | 32.114 s | 5.336 GiB | 27.365 dB | 5.036 |

- **Hardware and software** — RTX 5060 Ti 16 GB, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.45. The ctq 1.3.0 control used CPU, row-wise INT8, ConvRot-256, `--simple` and `--optimizer original`.
- **Generation** — 1024 × 1024, 32 steps, Euler / simple, CFG 4, seeds 8531–8533, Qwen3.5-9B INT8 ConvRot and FLUX.2 VAE. HQ used four separate calibration prompts at 512 × 512, 12 steps and 64 rows.
- **Measurements** — One image per prompt and format after a two-step warm-up. Times exclude conversion, loading, text encoding, VAE decoding and saving. VRAM is the highest PyTorch allocation. PSNR uses decoded RGB values and MAE uses a 0–255 scale. No GPU contention was detected.
- **Separate compatibility check** — We exported FP8 and standard INT8 on CPU without ComfyUI or ctq. We also exported all four calibrated formats without a VAE using one prompt, 256 × 256 and three calibration steps. These export checks are separate from the benchmark.

## Image comparisons

Select an image to open the original 1024 × 1024 PNG. Each row uses the same prompt and seed. Compare within a row because Base and SFT have different reference images.

#### Violinist under maple trees · Seed 8531

> A detailed anime illustration of a young adult violinist in a navy coat playing under orange maple trees, expressive face, afternoon light.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · Violinist under maple trees](docs/examples/base/bf16-1.png)](docs/examples/base/bf16-1.png)<br>Reference | [![Base ctq INT8 · Violinist under maple trees](docs/examples/base/ctq-1.png)](docs/examples/base/ctq-1.png)<br>29.297 dB | [![Base INT8 HQ · Violinist under maple trees](docs/examples/base/hq-1.png)](docs/examples/base/hq-1.png)<br>30.131 dB |
| **SFT** | [![SFT BF16 · Violinist under maple trees](docs/examples/sft/bf16-1.png)](docs/examples/sft/bf16-1.png)<br>Reference | [![SFT ctq INT8 · Violinist under maple trees](docs/examples/sft/ctq-1.png)](docs/examples/sft/ctq-1.png)<br>19.437 dB | [![SFT INT8 HQ · Violinist under maple trees](docs/examples/sft/hq-1.png)](docs/examples/sft/hq-1.png)<br>20.930 dB |

<details>
<summary>Compare the still life and poster</summary>

#### Teapot and pears · Seed 8532

> Editorial photograph of a ceramic teapot beside a glass of water and three ripe pears, side light on a wooden table, shallow depth of field.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · Teapot and pears](docs/examples/base/bf16-2.png)](docs/examples/base/bf16-2.png)<br>Reference | [![Base ctq INT8 · Teapot and pears](docs/examples/base/ctq-2.png)](docs/examples/base/ctq-2.png)<br>24.183 dB | [![Base INT8 HQ · Teapot and pears](docs/examples/base/hq-2.png)](docs/examples/base/hq-2.png)<br>28.835 dB |
| **SFT** | [![SFT BF16 · Teapot and pears](docs/examples/sft/bf16-2.png)](docs/examples/sft/bf16-2.png)<br>Reference | [![SFT ctq INT8 · Teapot and pears](docs/examples/sft/ctq-2.png)](docs/examples/sft/ctq-2.png)<br>29.419 dB | [![SFT INT8 HQ · Teapot and pears](docs/examples/sft/hq-2.png)](docs/examples/sft/hq-2.png)<br>34.709 dB |

#### BLUE MOON poster · Seed 8533

> Graphic poster for a city cafe, large text "BLUE MOON", a blue porcelain coffee cup, yellow background, elegant lettering.

| Model | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · BLUE MOON poster](docs/examples/base/bf16-3.png)](docs/examples/base/bf16-3.png)<br>Reference | [![Base ctq INT8 · BLUE MOON poster](docs/examples/base/ctq-3.png)](docs/examples/base/ctq-3.png)<br>19.633 dB | [![Base INT8 HQ · BLUE MOON poster](docs/examples/base/hq-3.png)](docs/examples/base/hq-3.png)<br>21.612 dB |
| **SFT** | [![SFT BF16 · BLUE MOON poster](docs/examples/sft/bf16-3.png)](docs/examples/sft/bf16-3.png)<br>Reference | [![SFT ctq INT8 · BLUE MOON poster](docs/examples/sft/ctq-3.png)](docs/examples/sft/ctq-3.png)<br>25.105 dB | [![SFT INT8 HQ · BLUE MOON poster](docs/examples/sft/hq-3.png)](docs/examples/sft/hq-3.png)<br>26.457 dB |

</details>

---

## 日本語

[ダウンロード（ZIP）](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [操作ガイド](README.ja.md) · [ベンチマーク](#ベンチマーク) · [生成画像の比較](#生成画像の比較) · [English](#moss-image-quantizer)

MOSS-Image の BF16 モデルを FP8、INT8、混合精度に変換する Windows 用ツールです。モデル分析では、168層の精度と容量を確認できます。

**6形式すべてで ctq は不要です。** 通常の FP8 と INT8 は ComfyUI なしで CPU 変換できます。INT8 HQ、Quality、Balanced、Compact はキャリブレーションに ComfyUI 本体を使います。サーバーの起動、VAE、画像生成は不要です。

![日本語の量子化画面。Balanced の自動設定、入力モデル、保存先と出力容量](docs/ui/convert-ja.png)

上から入力モデル、量子化形式、保存先の順に選びます。右側の「出力の確認」には、保存名、必要な空き容量、空き VRAM の目安が表示されます。

**W6A8 Balanced** を選んだときだけ、[Balanced の保護層](README.ja.md#balanced-の保護層)を指定できます。**自動** は SHA-256 で公式 Base・SFT を判別し、マージ版などは感度を測って BF16 に残す12層を決めます。**Base** と **SFT** は、選択中のモデルにそれぞれの固定配分を適用します。入力ファイルと保存名は変わりません。

### 初めて使うとき

1. ZIP を書き込み可能なフォルダーに展開し、**`Launch.cmd`** をダブルクリックします。初期表示は日本語・ダークです。
2. **実行環境** で **ComfyUI なし（FP8・INT8）** または検出された環境を選びます。候補にない場合は **手動で指定** から ComfyUI 本体と対応する Python を選びます。**診断して保存** で使える形式を確認できます。
3. [Base または SFT の BF16](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models)、あるいは互換性のあるマージモデルを選びます。**参照** から任意の場所を指定できます。モデルは同梱していません。
4. 形式と保存先を選び、**出力の確認** でファイル名と空き容量を確認して **変換開始** を押します。既存ファイルは上書きしません。

接続が切れた場合は **再接続** を押します。アプリ本体が終了している場合は[復旧手順](README.ja.md#接続が切れたとき)をご覧ください。

### 必要な環境

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors。CPU 対応 |
| 通常の INT8 保存 | PyTorch、safetensors、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | MOSS 対応 ComfyUI、NVIDIA GPU、CUDA 版 PyTorch、safetensors、comfy-kitchen、NumPy、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |
| Balanced・Compact | HQ の環境に加え、ComfyUI と comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |

パッケージの自動インストールは行いません。キャリブレーションでは、空き VRAM が最低 11,500 MiB あるかを確認します。必要量は解像度などに応じて増えます。各形式の容量、GPU の選択、再現性の確認方法は[操作ガイド](README.ja.md)をご覧ください。

### モデル分析

![日本語のモデル分析画面。Balanced の精度配分と選択した層の詳細](docs/ui/layers-ja.png)

横の1列が1ブロックです。画面の Balanced では、注意機構の出力12層を BF16 に残し、114層を INT8、42層を W6A8 に変換しています。セルを選ぶと容量や量子化設定が分かります。変換後も **実行履歴 → 層を表示** で確認できます。

### ベンチマーク

以下の数値と画像は開発時の検証結果です。比較用の INT8 は [convert_to_quant](https://github.com/silveroxides/convert_to_quant) で別途作成しました。

今回の3題では、**INT8 HQ の平均 PSNR が ctq より Base で 2.49 dB、SFT で 2.71 dB 高く**なりました。生成時間の中央値の差はどちらも 0.05 秒未満で、この結果から速度の優劣は判断できません。PSNR が高く MAE が低いほど元の BF16 に近い結果です。文字や細部の再現は作例でも確認してください。

| モデル | 形式 | 生成時間の中央値 | ピーク VRAM | 平均 PSNR ↑ | 平均 MAE ↓ |
|---|---|---:|---:|---:|---:|
| Base | BF16 | 76.949 s | 9.854 GiB | — | — |
| Base | ctq INT8 | 31.300 s | 5.336 GiB | 24.371 dB | 6.718 |
| Base | INT8 HQ | 31.348 s | 5.336 GiB | 26.859 dB | 4.441 |
| SFT | BF16 | 76.477 s | 9.854 GiB | — | — |
| SFT | ctq INT8 | 32.137 s | 5.336 GiB | 24.654 dB | 6.838 |
| SFT | INT8 HQ | 32.114 s | 5.336 GiB | 27.365 dB | 5.036 |

- **測定環境**　RTX 5060 Ti 16 GB、PyTorch 2.14.1+cu130、comfy-kitchen 0.2.45。比較用の ctq 1.3.0 は CPU で行単位 INT8、ConvRot-256、`--simple`、`--optimizer original` を使用しました。
- **生成条件**　1024 × 1024、32ステップ、Euler / simple、CFG 4、シード 8531～8533、Qwen3.5-9B INT8 ConvRot、FLUX.2 VAE。HQ のキャリブレーションには別の4題を使い、512 × 512、12ステップ、64行で実行しました。
- **集計方法**　各モデルを2ステップでウォームアップし、各形式で1題につき1枚生成しました。時間はサンプリングのみで、変換・読み込み・テキスト処理・VAE 復号・保存を除きます。VRAM は PyTorch の最大割り当て量です。PSNR は復号後の RGB、MAE は 0～255 換算で測定しました。GPU 競合の検出は0件でした。
- **ctq なしの動作確認**　通常の FP8・INT8 は ComfyUI なしで CPU 変換し、残りの4形式は VAE なしで変換・保存を確認しました。後者はプロンプト1件、256 × 256、3ステップのキャリブレーションで、上表の測定とは別の試験です。

### 生成画像の比較

画像をクリックすると原寸の PNG を開けます。同じ行はプロンプトとシードが共通です。Base と SFT は基準画像が異なるため、それぞれの行で見比べてください。

#### 紅葉とバイオリン · Seed 8531

> A detailed anime illustration of a young adult violinist in a navy coat playing under orange maple trees, expressive face, afternoon light.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · 紅葉とバイオリン](docs/examples/base/bf16-1.png)](docs/examples/base/bf16-1.png)<br>基準 | [![Base ctq INT8 · 紅葉とバイオリン](docs/examples/base/ctq-1.png)](docs/examples/base/ctq-1.png)<br>29.297 dB | [![Base INT8 HQ · 紅葉とバイオリン](docs/examples/base/hq-1.png)](docs/examples/base/hq-1.png)<br>30.131 dB |
| **SFT** | [![SFT BF16 · 紅葉とバイオリン](docs/examples/sft/bf16-1.png)](docs/examples/sft/bf16-1.png)<br>基準 | [![SFT ctq INT8 · 紅葉とバイオリン](docs/examples/sft/ctq-1.png)](docs/examples/sft/ctq-1.png)<br>19.437 dB | [![SFT INT8 HQ · 紅葉とバイオリン](docs/examples/sft/hq-1.png)](docs/examples/sft/hq-1.png)<br>20.930 dB |

<details>
<summary>静物写真と文字入りポスターも比較する</summary>

#### ティーポットと洋梨 · Seed 8532

> Editorial photograph of a ceramic teapot beside a glass of water and three ripe pears, side light on a wooden table, shallow depth of field.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · ティーポットと洋梨](docs/examples/base/bf16-2.png)](docs/examples/base/bf16-2.png)<br>基準 | [![Base ctq INT8 · ティーポットと洋梨](docs/examples/base/ctq-2.png)](docs/examples/base/ctq-2.png)<br>24.183 dB | [![Base INT8 HQ · ティーポットと洋梨](docs/examples/base/hq-2.png)](docs/examples/base/hq-2.png)<br>28.835 dB |
| **SFT** | [![SFT BF16 · ティーポットと洋梨](docs/examples/sft/bf16-2.png)](docs/examples/sft/bf16-2.png)<br>基準 | [![SFT ctq INT8 · ティーポットと洋梨](docs/examples/sft/ctq-2.png)](docs/examples/sft/ctq-2.png)<br>29.419 dB | [![SFT INT8 HQ · ティーポットと洋梨](docs/examples/sft/hq-2.png)](docs/examples/sft/hq-2.png)<br>34.709 dB |

#### 「BLUE MOON」のポスター · Seed 8533

> Graphic poster for a city cafe, large text "BLUE MOON", a blue porcelain coffee cup, yellow background, elegant lettering.

| モデル | BF16 | ctq INT8 | INT8 HQ |
|---|:---:|:---:|:---:|
| **Base** | [![Base BF16 · 「BLUE MOON」のポスター](docs/examples/base/bf16-3.png)](docs/examples/base/bf16-3.png)<br>基準 | [![Base ctq INT8 · 「BLUE MOON」のポスター](docs/examples/base/ctq-3.png)](docs/examples/base/ctq-3.png)<br>19.633 dB | [![Base INT8 HQ · 「BLUE MOON」のポスター](docs/examples/base/hq-3.png)](docs/examples/base/hq-3.png)<br>21.612 dB |
| **SFT** | [![SFT BF16 · 「BLUE MOON」のポスター](docs/examples/sft/bf16-3.png)](docs/examples/sft/bf16-3.png)<br>基準 | [![SFT ctq INT8 · 「BLUE MOON」のポスター](docs/examples/sft/ctq-3.png)](docs/examples/sft/ctq-3.png)<br>25.105 dB | [![SFT INT8 HQ · 「BLUE MOON」のポスター](docs/examples/sft/hq-3.png)](docs/examples/sft/hq-3.png)<br>26.457 dB |

</details>

[ページ上部へ](#moss-image-quantizer) · [詳しい使い方](README.ja.md)
