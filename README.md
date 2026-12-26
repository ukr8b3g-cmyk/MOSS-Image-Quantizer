[日本語はこちら](#日本語) · [English guide](README.en.md) · [日本語ガイド](README.ja.md)

# MOSS Image Quantizer

Convert a **10.16 GB MOSS-Image BF16** checkpoint to **5.41 GB with INT8 HQ** or **4.14 GB with Compact**. Choose the file where it is, select a format and save a separate `.safetensors` file. Supports Base, SFT and compatible merges.

**The Windows portable app includes Python.** The built-in prompts work without ComfyUI, ctq or a separate Qwen download.

[Getting started](#getting-started) · [Choosing a format](#choosing-a-format) · [Benchmarks](#benchmarks) · [Image comparisons](#image-comparisons)

## MOSS Image Quantizer Portable

**[Download Portable v1.1.0 for Windows x64 · 2.10 GB](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.1.0/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.1.0/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [Release notes](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.1.0)

One ZIP works on both CPU and NVIDIA PCs. Extract the entire archive (3.33 GB). Python and PyTorch are included. [Build from source](portable/BUILD.md) · [Source ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip)

At startup, **Auto** checks the available hardware. A compatible NVIDIA GPU enables all six formats and selects **INT8 HQ** on first use. If CUDA is unavailable, Auto uses the CPU with **INT8** selected by default and **FP8** also available. A GPU with insufficient VRAM or no BF16 support may also be limited to these two formats. Both CPU formats work without an NVIDIA driver. You can explicitly choose CPU in **Environment**. If you move to another PC and your selected GPU is missing, the app uses Auto for that session.

**Upgrading from a separate CPU or NVIDIA build?** Close the app, extract to a new folder and bring over only `data`, `models` and `output`. Keep the new `runtime` folder intact.

The `app` folder is about 2.63 MB, including 2.34 MB of built-in prompt data. Most of the package is Python, PyTorch and supporting libraries. Model weights are separate. Sizes use decimal MB and GB.

## Getting started

1. Extract the entire ZIP to a short, writable path. Open **`MOSS Image Quantizer.exe`**. Choose **English** in the top right. The app checks its environment in the background. If the browser stays closed, run `Launch.cmd` and open the local URL it prints.
2. Under **Input model → Browse**, select a [MOSS-Image Base or SFT BF16 checkpoint](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible merge. The file can stay where it is. Files in `models` also appear as suggestions.
3. Select a format and check **Destination**. The default is `output` beside the launcher. The app remembers an existing folder as soon as you choose it or confirm its path. If it is missing next time, the app returns to `output`.
4. Check the file name and free space under **Output summary**, then select **Convert**. The app keeps the original and refuses to overwrite an existing file.

**Saving.** The lower progress bar tracks the current file. Check the amount written, write speed and estimated time left below the file name. Wait for **Complete** before disconnecting the drive.

![Portable on an NVIDIA GPU with a Base model, INT8 HQ and the default output folder](docs/ui/portable-en.png)

<details>
<summary>See the CPU screen with standard INT8 and FP8</summary>

![See the CPU screen with standard INT8 and FP8](docs/ui/cpu-en.png)

</details>

*Example screen using sample paths, storage and GPU readings. See [benchmarks](#benchmarks) for measured results.*

**Moving the app.** Quit with the power button and move the whole folder. Paths inside the package follow it. Other folders on the same USB volume also follow a drive-letter change. If an external input is missing, select it again. Use NTFS or exFAT for large checkpoints.

**Hardware.** For the four calibration formats, we recommend a BF16-capable NVIDIA GPU with 16 GB VRAM, a CUDA 13.0 compatible driver and 32 GB system RAM. Default calibration checks for at least 11,500 MiB of free VRAM. Allow 4.14–5.81 GB per output in addition to the input and application.

**Prefer your own Python?** See [source setup](README.en.md#getting-started) or [Setup-Standalone.cmd](Setup-Standalone.cmd). If the connection drops, follow the [recovery steps](README.en.md#if-the-connection-drops).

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

Keep `assets/calibration.safetensors` (under `app` in Portable) (2.34 MB) in place. It contains Qwen embeddings for the four prompts and an empty string. The default 512 × 512 is the calibration size. We used 1024 × 1024 for the image tests. Neither value limits the resolution of images you generate later.

On an RTX 5060 Ti, all 168 sampled input tensors matched the ComfyUI run exactly for Base and SFT at 256 × 256 (one prompt, three steps). Base also matched at the default 512 × 512 (four prompts, 12 steps). The image benchmarks below used ComfyUI.

### Requirements

Portable includes the Python packages for built-in prompts. Use this table when setting up the source edition.

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support, NumPy and safetensors 0.8.0 or later. CPU supported |
| Standard INT8 export | PyTorch, safetensors 0.8.0 or later, NumPy, packaging and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | NVIDIA GPU, CUDA PyTorch with BF16 and RMSNorm, safetensors 0.8.0 or later, NumPy, packaging and comfy-kitchen with ConvRot, RMS AdaLN and split-half RoPE |
| Balanced and Compact | HQ requirements plus W6A8 support in comfy-kitchen. Compact also requires W4A8 |
| Custom calibration prompts | Also requires MOSS-capable ComfyUI with the selected formats, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

Calibration checks for at least 11,500 MiB of free VRAM. The estimate rises with larger inputs. See the [English guide](README.en.md) for CPU setup, file sizes, GPU selection, repeatability and troubleshooting.

### Layer analysis

![Balanced layer map and per-projection details in English](docs/ui/layers-en.png)

Each column represents one block. This Balanced export retains 12 attention outputs in BF16, uses INT8 for 114 projections and W6A8 for 42. Select a cell for its size and quantization settings. **History → Show layers** opens the saved layer map.

## Benchmarks

**CPU verification with 16 GB of system RAM.** In Windows Sandbox with the virtual GPU disabled and no NVIDIA driver, the unified build converted the official Base BF16 to standard INT8 and FP8. We verified all 715 tensors in each file. For both formats, the tensor data matched between separate runs and a single run with both formats selected.

### USB conversion test

We ran **v1.1.0** from a SanDisk Ultra USB drive (NTFS) with **Auto** selected. The official Base BF16 file (10.16 GB) stayed on the internal drive. Both exports went to the USB drive’s `output` folder and were 5.41 GB each. We used the bundled Python, with no ComfyUI, ctq or external text encoder.

| Detected device | Format | Start to first write | Save and finish | Total |
|---|---|---:|---:|---:|
| RTX 5060 Ti (16 GB) | INT8 HQ | 1 min 31 s | 8 min 57 s | **10 min 28 s** |
| CPU (GPU hidden from the app) | Standard INT8 | 48 s | 8 min 50 s | **9 min 38 s** |

Each row is one run. HQ calibrated on four built-in prompts at 512 × 512, 12 steps each and 64 sampled rows. Standard INT8 skips calibration. **The two runs measure different workloads.** USB writes took most of the time. You can keep the app on USB and choose an internal SSD as the destination.

We read all 715 tensors from each file and checked ConvRot-256 and the scales for all 168 quantized projections. The HQ tensor data matched the v1.0.0 NVIDIA export for the same input and settings. Auto selected the GPU again after we restored GPU visibility and restarted with default settings.

### Image sampling and fidelity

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

**MOSS-Image 専用の量子化アプリです。** 公式 Base・SFT や互換マージモデルの BF16 ファイルを選び、容量を抑えた別の `.safetensors` ファイルを作れます。公式モデル約 10.16 GB なら **INT8 HQ で約 5.41 GB、Compact で約 4.14 GB** が目安です。

**ポータブル版は Python 同梱です。** 標準設定なら ComfyUI、ctq、Qwen も用意する必要がありません。

[初めて使うとき](#初めて使うとき) · [形式の選び方](#形式の選び方) · [操作ガイド](README.ja.md) · [ベンチマーク](#ベンチマーク) · [生成画像の比較](#生成画像の比較) · [English](#moss-image-quantizer)

### MOSS Image Quantizer Portable の使い方

**[Windows x64 統合版 v1.1.0 をダウンロード（2.10 GB）](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.1.0/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.1.0/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [リリース情報](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.1.0)

CPU でも NVIDIA GPU でも同じ ZIP を使います。展開後は約 3.33 GB で、Python と PyTorch を同梱しています。[ポータブル版の作成方法](portable/BUILD.md) · [ソース版 ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip)

初期設定の **自動** では、起動時に使えるデバイスを調べます。対応 NVIDIA GPU があれば全6形式が使え、初回は **INT8 HQ** が選ばれます。CUDA が使えない場合は CPU に切り替わり、初回は **通常の INT8** が選ばれます。**FP8** も使えます。GPU があっても、VRAM 容量や BF16 対応状況によってはこの2形式に限られます。CPU での変換に NVIDIA ドライバーは不要です。歯車の「実行環境」から CPU に固定することもできます。別の PC で前回指定した GPU が見つからない場合は、その起動中だけ自動に戻ります。

**旧 CPU 版・NVIDIA 版からの更新**　アプリを終了し、新しいフォルダーに展開し、以前の `data`、`models`、`output` だけを引き継いでください。`runtime` は新しいものをそのまま使います。

アプリ本体の `app` フォルダーは、標準プロンプトのデータ約 2.34 MB を含めて約 2.63 MB です。パッケージの大部分は同梱の Python や PyTorch などが占めています。モデルは別途ご用意ください。容量は十進表記です。

### 初めて使うとき

1. 書き込み可能なフォルダーに ZIP 全体を展開し、**`MOSS Image Quantizer.exe`** を開きます。ブラウザーに量子化画面が開き、環境診断が始まります。画面が開かない場合は `Launch.cmd` を実行し、表示された URL を開いてください。
2. **入力モデル → 参照** で [MOSS-Image の Base・SFT の BF16 ファイル](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) または互換マージモデルを選びます。ファイルは今の場所に置いたままで構いません。`models` に置くと選択候補にも表示されます。
3. **量子化形式** を選び、**保存先** を確認します。初期設定は起動ファイルの隣の `output` です。別のフォルダーを選ぶか、既存のフォルダーのパスを入力して確定すると、その場で記憶します。次回起動時に見つからなければ `output` に戻ります。
4. 右側の **出力の確認** でファイル名と空き容量を確かめて、**変換開始** を押します。元のモデルは残り、同名ファイルも上書きしません。

**保存中の画面**　下のバーで、いま保存しているファイルの進み具合が分かります。ファイル名の下には、書き込み済みの容量、転送速度、残り時間の目安が表示されます。ドライブを取り外す前に「完了」の表示を確認してください。

![NVIDIA GPU を使用して Base を選び、INT8 HQ の出力容量と保存先を確認する画面](docs/ui/portable-ja.png)

<details>
<summary>CPU で起動した画面を見る（通常の INT8 と FP8）</summary>

![CPU で起動した画面を見る（通常の INT8 と FP8）](docs/ui/cpu-ja.png)

</details>

*画面のパス、空き容量、GPU の数値は説明用の例です。実測値は[ベンチマーク](#ベンチマーク)に掲載しています。*

**USB で持ち運ぶとき**　右上の電源ボタンで終了してから、フォルダーごと移動します。ドライブ文字が変わっても、アプリ内や同じ USB 内のパスは移動先に合わせて復元します。外部の入力ファイルが見つからない場合は、改めて選んでください。大きなモデルを保存する USB には NTFS または exFAT を使います。

**必要スペックの目安**　キャリブレーションを使う4形式には、BF16 対応の NVIDIA GPU（VRAM 16 GB）、CUDA 13.0 対応ドライバー、メインメモリ 32 GB を推奨します。標準設定では最低 11,500 MiB の空き VRAM が必要です。入力とアプリのほかに、出力1本あたり約 4.14～5.81 GB の空き容量を見込んでください。

**既存の Python を使う場合**　[ソース版の導入手順](README.ja.md#最初の起動)と [Setup-Standalone.cmd](Setup-Standalone.cmd) をご覧ください。接続が切れた場合は[復旧手順](README.ja.md#接続が切れたとき)を参照してください。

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

`assets/calibration.safetensors`（ポータブル版は `app` 内、約 2.34 MB）には、標準の4文と空の文を Qwen で処理した結果が入っています。削除せずにお使いください。既定の 512 × 512 はキャリブレーション用、1024 × 1024 は作例の生成に使ったサイズです。どちらも生成解像度の上限ではありません。

RTX 5060 Ti で公式 Base・SFT を検証し、256 × 256（1文、3ステップ）で抽出した168か所の層入力が ComfyUI 経由の結果とすべて一致しました。Base は既定の512 × 512（4文、12ステップ）でも一致しました。下の画質ベンチマークは ComfyUI 経由の測定結果です。

### 必要な環境

ポータブル版には標準設定で使う Python パッケージを同梱しています。ソース版を準備するときは、次の表を参考にしてください。

| 操作 | 必要なもの |
|---|---|
| 起動・履歴・モデル分析 | Windows、Python 3.10 以降、ブラウザー |
| FP8 保存 | E4M3FN 対応 PyTorch、safetensors 0.8.0 以降、NumPy。CPU 対応 |
| 通常の INT8 保存 | PyTorch、safetensors 0.8.0 以降、NumPy、packaging、行単位 INT8 と ConvRot に対応した comfy-kitchen。CPU 対応 |
| INT8 HQ・Quality | NVIDIA GPU、BF16 と RMSNorm 対応の CUDA 版 PyTorch、safetensors 0.8.0 以降、NumPy、packaging、ConvRot・RMS AdaLN・split-half RoPE 対応の comfy-kitchen |
| Balanced・Compact | HQ の環境に加え、comfy-kitchen の W6A8 対応。Compact では W4A8 対応も必要 |
| 独自プロンプト | さらに MOSS と選択した形式に対応する ComfyUI、Pillow、[Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

キャリブレーションでは、空き VRAM が最低 11,500 MiB あるかを確認します。必要量は解像度などに応じて増えます。各形式の容量、GPU の選択、再現性の確認方法は[操作ガイド](README.ja.md)をご覧ください。

### モデル分析

![日本語のモデル分析画面。Balanced の精度配分と選択した層の詳細](docs/ui/layers-ja.png)

横の1列が1ブロックです。画面の Balanced では、注意機構の出力12層を BF16 に残し、114層を INT8、42層を W6A8 に変換しています。セルを選ぶと容量や量子化設定が分かります。変換後も **実行履歴 → 層を表示** で確認できます。

### ベンチマーク

**メインメモリ 16 GB での CPU 動作確認**　仮想 GPU を無効にした Windows Sandbox で、NVIDIA ドライバーがない状態から統合版を起動し、公式 Base の BF16 を通常の INT8 と FP8 に変換しました。各ファイルの全715テンソルを読み戻し、1形式ずつ変換した場合と2形式をまとめて変換した場合で、重みのデータが一致しました。

#### USB での変換テスト

**v1.1.0** を USB メモリ（SanDisk Ultra、NTFS）に展開し、デバイスを **自動** にして起動しました。公式 Base の BF16（10.16 GB）は内蔵ドライブに置き、USB 内の `output` に保存しました。出力はどちらも約 5.41 GB です。同梱の Python を使い、ComfyUI、ctq、外部のテキストエンコーダーは使っていません。

| 自動判定の結果 | 形式 | 変換開始から保存開始まで | 保存開始から完了まで | 合計 |
|---|---|---:|---:|---:|
| RTX 5060 Ti（16 GB） | INT8 HQ | 1 分 31 秒 | 8 分 57 秒 | **10 分 28 秒** |
| CPU（アプリから GPU を非表示） | 通常の INT8 | 48 秒 | 8 分 50 秒 | **9 分 38 秒** |

各1回の実測です。HQ は標準の4文を 512 × 512、各12ステップ、抽出64行でキャリブレーションします。通常の INT8 はこの処理を省くため、**この表から CPU と GPU の速度差は判断できません。** 今回はどちらも USB への保存に約9分かかりました。アプリを USB から起動したまま、保存先に内蔵 SSD を選ぶこともできます。

保存後は両方のファイルから全715テンソルを読み戻し、量子化した168か所の ConvRot-256 とスケール値を確認しました。HQ の全テンソルの内容は、同じ入力と設定で作成した v1.0.0 NVIDIA 版の結果と一致しました。GPU を再び使える状態にして初期設定で起動すると、GPU と INT8 HQ が選ばれることも確認しました。

#### 画像生成の速さと元画像への近さ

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
