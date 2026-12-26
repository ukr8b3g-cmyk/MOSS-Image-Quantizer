# MOSS Image Quantizer

[Overview and benchmarks](README.md) · [日本語ガイド](README.ja.md)

Convert MOSS-Image BF16 checkpoints on Windows, including compatible merges. With the built-in prompts, all six formats work without ComfyUI, ctq or a separate Qwen download.

[Download ZIP](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/archive/refs/heads/main.zip) · [Formats and sizes](#formats-and-output) · [Balanced layer protection](#balanced-layer-protection) · [Connection recovery](#if-the-connection-drops)

## Getting started

Extract the ZIP to a writable folder. You need Windows, Python 3.10 or later and a browser.

- **New NVIDIA environment** · Start with [Setup-Standalone.cmd](#all-formats-without-comfyui).
- **Existing Python environment** · Check the [packages for your format](#requirements) and launch the app directly.
- **CPU only** · Choose [FP8 or standard INT8](#cpu-export-without-comfyui). You can skip setup entirely for model analysis.

1. Double-click `Launch.cmd`. The app starts in Japanese with a dark theme. Select **English** in the first dialog. The toolbar also lets you change languages and themes.
2. In **Environment → Runtime**, choose **No ComfyUI (built-in prompts)**. Leave **ComfyUI folder** blank.
3. For **Worker Python**, select the interpreter that has your conversion packages. After standalone setup, this is `.venv\Scripts\python.exe` in the project folder.
4. Select **Check and save**, confirm your format is listed, then select **Done**. The gear button reopens settings. Diagnostics do not install or update packages.
5. Select a [Base or SFT BF16 checkpoint](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible merge. Choose [formats and a destination](#formats-and-output). You can select files in place without copying them or creating symbolic links. Check **Output summary** and select **Convert**.

![Diagnostics with all six formats enabled using the built-in engine and an example worker Python path](docs/ui/environment-en.png)

The example shows the dialog after a successful check. For custom prompts, select a [MOSS-capable ComfyUI installation](#if-your-comfyui-installation-is-missing), its Python and Qwen3.5-9B. ComfyUI Portable's `python_embeded\python.exe` can also launch the app.

Run `launcher\CreateShortcut.cmd` to create an icon in the project folder. Recreate the shortcut after moving the folder. You can drop a checkpoint onto the shortcut and use the power button in the top right to exit.

### Installing and updating with Git

To use Git instead of the ZIP, open PowerShell in the parent folder where you want the project.

```powershell
git clone https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer.git
Set-Location MOSS-Image-Quantizer
```

Follow the setup steps above. To update a standard checkout tracking `main`, close the app and run `git pull --ff-only` in the project folder. For ZIP updates, extract the new version to a separate folder to keep your previous settings and outputs intact. You can point **Worker Python** to the previous environment.

### If the connection drops

The browser tab stays connected to the local app in the background. If a connection warning appears, select **Reconnect**. When the same session responds, the tab keeps your input and checks the output settings again.

If the app has stopped, run `Launch.cmd` and use the newly opened tab. Confirm the input and destination. Check **History** and the destination folder before starting the same conversion again.

### All formats without ComfyUI

Choose an existing Python that meets the requirements below or run `Setup-Standalone.cmd` before launching. The optional setup needs the Windows Python launcher (`py`) and an NVIDIA driver compatible with CUDA 13.0. Confirm with **Y** to download several GB into a new project-local `.venv`. Setup installs CUDA 13.0 PyTorch, comfy-kitchen 0.2.40 or later, safetensors, NumPy and their dependencies. An existing folder is left untouched. Select `.venv\Scripts\python.exe` as the worker.

`assets/calibration.safetensors` (2.34 MB) contains Qwen3.5-9B INT8 ConvRot embeddings of the four built-in prompts and an empty string. It contains no model weights. The worker measures activations on each input checkpoint. If a preset contains custom text, select **Calibration and advanced settings → Restore four built-in prompts**.

**Resolution** controls the square calibration input. Use a positive multiple of 16, default 512. The exported checkpoint does not lock generation to this size. The benchmark used 1024 × 1024. See the [official guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) for generation recommendations.

### If your ComfyUI installation is missing

The app checks common locations near the application, your home folder, Desktop, Documents, Downloads, the root of each local fixed drive, its AI and StableDiffusion folders, and Stability Matrix libraries. It does not scan entire disks. If several installations appear, check the path and MOSS support.

Use **Choose manually** to point to the folder containing `comfy`, `execution.py` and `folder_paths.py`. For Portable, you can also select the parent containing `ComfyUI` and `python_embeded`. Check the detected Python. Common paths include `python_embeded\python.exe` and `venv\Scripts\python.exe`. You can specify a different interpreter.

For custom prompts you can use [ComfyUI Portable](https://docs.comfy.org/installation/comfyui_portable_windows). No server, image dataset, VAE or image generation is required.

### CPU export without ComfyUI

Use **No ComfyUI (built-in prompts)** with a Python environment containing the packages below. Select **CPU**, then **Check and save**. Standard FP8 and INT8 need only the BF16 checkpoint. You can skip setup for model analysis.

## Requirements

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support and safetensors. CPU supported |
| Standard INT8 export | PyTorch, safetensors and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | NVIDIA GPU, CUDA PyTorch with BF16 and RMSNorm, safetensors, NumPy and comfy-kitchen with ConvRot, RMS AdaLN and split-half RoPE |
| Balanced and Compact | HQ requirements plus W6A8 support in comfy-kitchen. Compact also requires W4A8 |
| Custom calibration prompts | Also requires MOSS-capable ComfyUI with the selected formats, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

Tested locally on Windows with an RTX 5060 Ti 16 GB, ComfyUI 0.50.0 and Portable 0.44.0, and comfy-kitchen 0.2.45 and 0.2.40. Diagnostics check available features. Driver compatibility and available memory still depend on the machine.

An existing ComfyUI or Forge server can stay running. The app uses a separate local process. The device setting accepts automatic selection, a specific NVIDIA GPU or CPU. Automatic selection favors total VRAM. Jobs wait for the selected card to be idle. The free-memory estimate starts at 2,200 MiB for simple export and 11,500 MiB for calibration, with adjustments for resolution and calibration rows. The app cannot reserve a GPU exclusively.

Optional startup overrides are `MOSS_APP_PYTHON`, `MOSS_COMFY`, `MOSS_PYTHON` and `MOSS_GPU`. They take precedence over saved values at launch.

## Formats and output

| Format | Projection allocation | Estimated size |
|---|---|---:|
| FP8 | E4M3FN with per-tensor scaling | 5.41 GB |
| INT8 | Row-wise INT8 with ConvRot-256 | 5.41 GB |
| INT8 HQ | INT8 with ConvRot-256 and GPTQ | 5.41 GB |
| INT8 Quality | 42 BF16 attention outputs and 126 HQ projections | 5.81 GB |
| W6A8 Balanced | 12 BF16 attention outputs, W6A8 up/gate and 114 HQ projections | 5.03 GB |
| W4A8 Compact | W6A8 QKV, W4A8 up/gate and 84 HQ projections | 4.14 GB |

Only the 168 projections in the 42 MOSS blocks are converted. The text embedder is preserved. The ordinary INT8 format uses the app's implementation. Use **Browse** or **Recent and detected** to select the input. Checking the environment again preserves your selection.

The default destination is `output`. Existing files are never overwritten. Multiple formats share calibration and common projection conversions. Presets include the Balanced profile and preserve the input and destination. **History → Reuse settings** keeps the current input and file name prefix, but can restore a different destination.

### Balanced layer protection

Only **W6A8 Balanced** shows these controls. They select the 12 attention outputs kept in BF16. The input file, output prefix and other formats stay unchanged.

![Manual SFT layer protection in the light theme](docs/ui/protection-en.png)

| Setting | Selection |
|---|---|
| Auto (default) | Match the full SHA-256 of official Base or SFT, even after renaming. For other files, including merges, measure the sensitivity of all 42 outputs using the first calibration prompt and protect the top 12. |
| Base | Protect blocks 0–10 and 12. |
| SFT | Protect blocks 0–9, 11 and 12. |

Manual selection skips sensitivity testing. All three settings still require GPTQ calibration. Older settings and presets open in Auto. Select Base to reproduce the earlier fixed allocation for a merge with sensitivity testing disabled.

## Reproducibility

- Source SHA-256 is stored in converted files. **Analysis → Identify model** reads the entire file. Only exact matches are identified as the known Base or SFT. A different serialization also produces a different digest. The tool cannot reconstruct merge ratios or confirm the authenticity of third-party metadata.
- Keep the same source, calibration settings, backend and package versions when comparing exports. Exact agreement across different hardware and software versions is not guaranteed.

## Records and testing

Settings, recent paths and presets are in `preferences.json`. Each folder in `runs` contains local job records such as settings, logs, conversion results and layer maps. These can contain private paths and prompts.

Run `python -B -m unittest discover` without personal models or run history. Numerical tests are skipped if their packages are unavailable. If the temporary directory does not support hard links, only the hard-link test is skipped. The same-path check always runs. With Playwright and Chromium installed, run `node ui_test.cjs`. Do not distribute private model folders, outputs, history, settings, shortcuts or environments.
