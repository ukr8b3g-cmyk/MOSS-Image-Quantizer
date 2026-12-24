[日本語はこちら](#日本語) · [English guide](README.en.md) · [日本語ガイド](README.ja.md)

# MOSS Image Quantizer

Convert MOSS-Image BF16 checkpoints to FP8, INT8 or mixed precision on Windows. Compare images against the original, measure sampling time and VRAM, and inspect the precision of all 168 projections.

**ctq is optional.** The application runs in a local browser window. You can export FP8 and standard INT8 on the CPU without ComfyUI. Calibrated formats and image generation use an existing ComfyUI installation in a separate process. You can leave its server closed.

[Download ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [Getting started](#getting-started) · [Benchmarks](#benchmarks) · [Image comparisons](#image-comparisons)

![English conversion screen with the six formats, destination and output estimate](docs/ui/convert-en.png)

Pick a source, check one or more formats and choose a destination. The summary shows the output names, disk space and estimated free VRAM before you start.

## Getting started

1. Extract the ZIP into a writable folder and double-click **`Launch.cmd`**. Select **English** in the first dialog. The default is Japanese with a dark theme.
2. In **Environment**, select a trusted Python installation. For calibration or image generation, select the matching ComfyUI folder and Python. Portable, venv and Stability Matrix installations can be detected. Choose **Check and save** to see which formats are available.
3. Select a [Base or SFT BF16 file](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible merged checkpoint. Use **Browse** to select files anywhere. The repository contains no model weights.
4. Use **Convert & save** to keep the weights, **Save & compare** to also generate a report, or **Compare only** to discard newly created comparison weights. Existing files are preserved. Choose **Metrics only** to skip saving preview images.

To reproduce the three-column comparison below, select **INT8 HQ** and enable **Include ctq INT8 in comparison**. Configure [convert_to_quant](https://github.com/silveroxides/convert_to_quant) or select a compatible existing reference. Leave this option off for a direct BF16 comparison.

### Requirements

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support and safetensors. CPU supported |
| Standard INT8 export | PyTorch, safetensors and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | MOSS-capable ComfyUI, NVIDIA GPU, CUDA PyTorch, safetensors, comfy-kitchen, NumPy, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |
| Balanced and Compact | HQ requirements and W6A8 support in ComfyUI and comfy-kitchen. Compact also requires W4A8 |
| Image comparisons | HQ requirements, [FLUX.2 VAE](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/vae), Windows GPU counters and the selected formats |

The app uses existing packages and does not install them. Calibration and comparison check for at least 11,500 MiB of free VRAM. The estimate rises with larger inputs. See the [English guide](README.en.md) for CPU setup, file sizes, GPU selection, repeatability and troubleshooting.

### Layer analysis

![Balanced layer map and per-projection details in English](docs/ui/layers-en.png)

Each column represents one block. This Balanced export retains 12 attention outputs in BF16, uses INT8 for 114 projections and W6A8 for 42. Select a cell for its size and quantization settings. **History → Show layers** also works after temporary weights are deleted. For merges, enable sensitivity measurement to choose the 12 protected outputs from calibration data.

## Benchmarks

On these three prompts, **INT8 HQ improved mean PSNR over ctq by 2.49 dB on Base and 2.71 dB on SFT**. Median sampling times differed by less than 0.05 seconds. This small sample does not establish a speed advantage. Higher PSNR and lower MAE indicate closer agreement with the corresponding BF16 image. Check the lettering and fine details yourself below.

| Model | Format | Median sampling | Peak VRAM | Mean PSNR ↑ | Mean MAE ↓ |
|---|---|---:|---:|---:|---:|
| Base | BF16 | 76.949 s | 9.854 GiB | — | — |
| Base | ctq INT8 | 31.300 s | 5.336 GiB | 24.371 dB | 6.718 |
| Base | INT8 HQ | 31.348 s | 5.336 GiB | 26.859 dB | 4.441 |
| SFT | BF16 | 76.477 s | 9.854 GiB | — | — |
| SFT | ctq INT8 | 32.137 s | 5.336 GiB | 24.654 dB | 6.838 |
| SFT | INT8 HQ | 32.114 s | 5.336 GiB | 27.365 dB | 5.036 |

- **Hardware and software** — RTX 5060 Ti 16 GB, PyTorch 2.14.1+cu130, comfy-kitchen 0.2.45. The optional ctq 1.3.0 control used CPU, row-wise INT8, ConvRot-256, `--simple` and `--optimizer original`.
- **Generation** — 1024 × 1024, 32 steps, Euler / simple, CFG 4, seeds 8531–8533, Qwen3.5-9B INT8 ConvRot and FLUX.2 VAE. HQ used four separate calibration prompts at 512 × 512, 12 steps and 64 rows.
- **Measurements** — One image per prompt and format after a two-step warm-up. Times exclude conversion, loading, text encoding, VAE decoding and saving. VRAM is the highest PyTorch allocation. PSNR uses decoded RGB values and MAE uses a 0–255 scale. No GPU contention was detected.
- **Separate compatibility check** — All six formats were converted and compared against Base BF16 without ctq at 256 × 256 and three steps. Those numbers are excluded from the benchmark.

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

MOSS-Image の BF16 モデルを FP8、INT8、混合精度に変換する Windows 用ツールです。元の BF16 と生成画像を見比べ、生成時間や VRAM 使用量、168層の精度を確認できます。

**6形式の変換と BF16 との比較に ctq は不要です。** ローカルのブラウザーで操作します。通常の FP8 と INT8 は ComfyUI なしで CPU 変換できます。キャリブレーションや画像生成には既存の ComfyUI 環境を使います。ComfyUI サーバーを起動する必要はありません。

![日本語の変換画面。量子化形式、保存先、出力容量を確認できます](docs/ui/convert-ja.png)

上から入力モデル、量子化形式、保存先の順に選びます。右側の「出力の確認」には、保存名、必要な空き容量、空き VRAM の目安が表示されます。

### 初めて使うとき

1. ZIP を書き込み可能なフォルダーに展開し、**`Launch.cmd`** をダブルクリックします。初期表示は日本語・ダークです。
2. **実行環境** で Python を選びます。キャリブレーションや画像生成を行う場合は、ComfyUI 本体と対応する Python を指定します。Portable 版、venv、Stability Matrix は自動検出の対象です。**診断して保存** で使える形式を確認できます。
3. [Base または SFT の BF16](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models)、あるいは互換性のあるマージモデルを選びます。**参照** から任意の場所を指定できます。モデルは同梱していません。
4. モデルを残す場合は **変換して保存**、レポートも必要なら **変換＋比較** を選びます。**比較のみ** では今回作成した一時モデルを終了時に削除し、既存のファイルは保持します。画像を保存せず数値だけ残すには **計測データのみ** を選びます。

下の3列の比較を試す場合は、**INT8 HQ** を選び、**比較に ctq INT8 を追加** をオンにします。[convert_to_quant](https://github.com/silveroxides/convert_to_quant) を指定するか、対応する既存の比較用 INT8 ファイルを選びます。元の BF16 と直接比較する場合はオフのままで使えます。

### 必要な環境

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors。CPU 対応 |
| 通常の INT8 保存 | PyTorch、safetensors、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | MOSS 対応 ComfyUI、NVIDIA GPU、CUDA 版 PyTorch、safetensors、comfy-kitchen、NumPy、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |
| Balanced・Compact | HQ の環境に加え、ComfyUI と comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |
| 画像比較 | HQ の環境、[FLUX.2 VAE](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/vae)、Windows の GPU 負荷カウンター、選択した形式への対応 |

パッケージの自動インストールは行いません。キャリブレーションと画像比較では、空き VRAM が最低 11,500 MiB あるかを確認します。必要量は解像度などに応じて増えます。各形式の容量、GPU の選択、再現性の確認方法は[操作ガイド](README.ja.md)をご覧ください。

### モデル分析

![日本語のモデル分析画面。Balanced の精度配分と選択した層の詳細](docs/ui/layers-ja.png)

横の1列が1ブロックです。画面の Balanced では、注意機構の出力12層を BF16 に残し、114層を INT8、42層を W6A8 に変換しています。セルを選ぶと容量や量子化設定が分かります。一時モデルを削除した後も **実行履歴 → 層を表示** で確認できます。マージモデルでは、感度の自動測定を有効にすると、入力に応じて保護する12層を選べます。

### ベンチマーク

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
- **ctq なしの動作確認**　別途、公式 Base で6形式すべての変換と BF16 との比較を確認しました。256 × 256、3ステップの短縮試験のため、上表の集計から除いています。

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
