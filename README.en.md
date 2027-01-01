# MOSS Image Quantizer

[Overview and conversion times](README.md) · [日本語ガイド](README.ja.md)

Convert MOSS-Image BF16 checkpoints on Windows, including compatible merges. With the built-in prompts, all six formats work without ComfyUI, ctq or a separate Qwen download.

[Source setup](#getting-started) · [Formats](#formats-and-output) · [Balanced](#balanced-layer-protection) · [Connection recovery](#if-the-connection-drops)

## MOSS Image Quantizer Portable

**[Download Portable v1.2.4 for Windows x64 · 2.10 GB](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip)** · [SHA-256](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/download/v1.2.4/MOSS-Image-Quantizer-Portable-Windows-x64.zip.sha256) · [Release notes](https://github.com/ukr8b3g-cmyk/MOSS-Image-Quantizer/releases/tag/v1.2.4)

One ZIP for CPU and NVIDIA. Python, PyTorch and the standard calibration prompts are included. You supply the [MOSS-Image BF16 model](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models). With the standard prompts, all six formats work without a separate ComfyUI, ctq or Qwen installation.

![Desktop interface with input, formats, destination and output summary](docs/ui/portable-en.png)

### Quick start

1. Extract the **entire ZIP** to a writable folder. Double-click **`MOSS Image Quantizer.exe`**. Choose English at the top right. The desktop window uses Microsoft Edge WebView2 Runtime. If it is unavailable, `Launch.cmd` opens the browser edition.
2. Drag a BF16 file from Explorer onto **Input model**, or select **Browse**. You can leave the file in your existing model folder.
3. Choose a format. Start with **INT8 HQ** on a compatible NVIDIA GPU or **INT8 ConvRot** on CPU. **Advanced** opens calibration settings in a separate dialog.
4. Choose **Destination**. Edit each **File name** as needed. **Auto name** restores the suggested name for that row. Check the names in **Output summary**. Select **Convert** and wait for **Complete**. Existing files are never overwritten.

The summary marks files saved during the current session as **saved**. Change the name or destination to convert again. After moving a file, click **Check destination again**.

The default folder is `output` next to the EXE. The app remembers your last folder and returns to `output` if that folder is unavailable. An SSD or hard drive is recommended. USB flash drives can take longer.

### CPU and GPU selection

**Auto** picks the device on startup. Compatible NVIDIA GPUs support all six formats. CPU supports INT8 ConvRot and FP8. Use **Environment** to choose a specific GPU or CPU. [Conversion time](README.md#benchmarks) on completion and in History excludes save time.

![CPU interface](docs/ui/cpu-en.png)

### Stop and exit

- **Stop the current job.** Select **Cancel** under Progress. During saving, the worker stops immediately. Otherwise the app first requests a clean stop, then forces the worker to stop after about two seconds if needed. **Force stop** is available while waiting. Select **Hold next** first to keep the next queued job from starting.
- **Exit the app.** Use **×** on the desktop window or the power button at the top right. With active or queued work, confirm to stop the current worker, remove all waiting jobs and exit. Closing the browser tab alone does not stop conversion.
- Only if the UI freezes, press Ctrl + Shift + Esc. In Task Manager → Details, right-click a column header and enable Command line under Select columns. End task only on the row matching both your copy of app\worker.py and the current job folder. Never end all Python processes. The app stays open and queued jobs may start.
- **After cancellation.** The app removes incomplete output and temporary files for that job. The input, completed files, settings and history remain. Wait for cleanup and exit before unplugging a USB drive.

**Moving the app.** Quit with the power button and move the whole folder. Paths inside the package follow it. Other folders on the same USB volume also follow a drive-letter change. If an external input is missing, select it again. Use NTFS or exFAT for large checkpoints.

**Hardware.** For the four calibration formats, we recommend a BF16-capable NVIDIA GPU with 16 GB VRAM, a CUDA 13.0 compatible driver and 32 GB system RAM. Default calibration checks for at least 11,500 MiB of free VRAM. Allow 4.14–5.81 GB per output in addition to the input and application.

On the same PC, a successful bundled library check is reused for up to 24 hours if the monitored files are unchanged. **Check and save again** runs a fresh check. Devices and built-in prompt data are checked on each launch.

For custom prompts only, open Environment and select **Scan again** or **Choose manually** to select an external ComfyUI installation with its own Python. This leaves the portable runtime unchanged.

![Portable diagnostics with Auto selected and all six formats available](docs/ui/environment-en.png)

## Getting started

The following instructions apply to the source edition.

Extract the ZIP to a writable folder. You need Windows, Python 3.10 or later and a browser.

- **New NVIDIA environment** · Start with [Setup-Standalone.cmd](#all-formats-without-comfyui).
- **Existing Python environment** · Check the [packages for your format](#requirements) and launch the app directly.
- **CPU only** · Choose [FP8 or INT8 ConvRot](#cpu-export-without-comfyui). You can skip setup entirely for model analysis.

1. Double-click `Launch.cmd`. The app starts in Japanese with a dark theme. Select **English** in the first dialog. The toolbar also lets you change languages and themes.
2. In **Environment → Runtime**, choose **No ComfyUI (built-in prompts)**. Leave **ComfyUI folder** blank.
3. For **Worker Python**, select the interpreter that has your conversion packages. After standalone setup, this is `.venv\Scripts\python.exe` in the project folder.
4. Select **Check and save**, confirm your format is listed, then select **Done**. The gear button reopens settings. Diagnostics do not install or update packages.
5. Select a [Base or SFT BF16 checkpoint](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/diffusion_models) or a compatible merge. Choose [formats and a destination](#formats-and-output). You can select files in place without copying them or creating symbolic links. Check **Output summary** and select **Convert**.

For custom prompts, select a [MOSS-capable ComfyUI installation](#if-your-comfyui-installation-is-missing), its Python and Qwen3.5-9B. ComfyUI Portable's `python_embeded\python.exe` can also launch the app.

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

Choose an existing Python that meets the requirements below or run `Setup-Standalone.cmd` before launching. The optional setup needs the Windows Python launcher (`py`) and an NVIDIA driver compatible with CUDA 13.0. Confirm with **Y** to download several GB into a new project-local `.venv`. Setup installs CUDA 13.0 PyTorch, comfy-kitchen 0.2.40 or later, safetensors 0.8.0 or later, NumPy, packaging and their dependencies. An existing folder is left untouched. Select `.venv\Scripts\python.exe` as the worker.

`assets/calibration.safetensors` (2.34 MB) contains Qwen3.5-9B INT8 ConvRot embeddings of the four built-in prompts and an empty string. It contains no model weights. The worker measures activations on each input checkpoint. If a preset contains custom text, select **Formats → Advanced → Restore four built-in prompts**.

**Resolution** controls the square calibration input. Use a positive multiple of 16, default 512. The exported checkpoint does not lock generation to this size. The benchmark used 1024 × 1024. See the [official guide](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) for generation recommendations.

### If your ComfyUI installation is missing

The app checks common locations near the application, your home folder, Desktop, Documents, Downloads, the root of each local fixed drive, its AI and StableDiffusion folders, and Stability Matrix libraries. It does not scan entire disks. If several installations appear, check the path and MOSS support.

Use **Choose manually** to point to the folder containing `comfy`, `execution.py` and `folder_paths.py`. For Portable, you can also select the parent containing `ComfyUI` and `python_embeded`. Check the detected Python. Common paths include `python_embeded\python.exe` and `venv\Scripts\python.exe`. You can specify a different interpreter.

For custom prompts you can use [ComfyUI Portable](https://docs.comfy.org/installation/comfyui_portable_windows). No server, image dataset, VAE or image generation is required.

### CPU export without ComfyUI

Use **No ComfyUI (built-in prompts)** with a Python environment containing the packages below. Select **CPU**, then **Check and save**. FP8 and INT8 ConvRot need only the BF16 checkpoint. You can skip setup for model analysis.

## Requirements

| Task | What you need |
|---|---|
| Launch, history and model analysis | Windows, Python 3.10+ and a browser |
| FP8 export | PyTorch with E4M3FN support, NumPy and safetensors 0.8.0 or later. CPU supported |
| INT8 ConvRot export | PyTorch, safetensors 0.8.0 or later, NumPy, packaging and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | NVIDIA GPU, CUDA PyTorch with BF16 and RMSNorm, safetensors 0.8.0 or later, NumPy, packaging and comfy-kitchen with ConvRot, RMS AdaLN and split-half RoPE |
| Balanced and Compact | HQ requirements plus W6A8 support in comfy-kitchen. Compact also requires W4A8 |
| Custom calibration prompts | Also requires MOSS-capable ComfyUI with the selected formats, Pillow and [Qwen3.5-9B](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main/text_encoders) |

Tested locally on Windows with an RTX 5060 Ti 16 GB, ComfyUI 0.50.0 and Portable 0.44.0, and comfy-kitchen 0.2.45 and 0.2.40. Diagnostics check available features. Driver compatibility and available memory still depend on the machine.

An existing ComfyUI or Forge server can stay running. The app uses a separate local process. The device setting accepts automatic selection, a specific NVIDIA GPU or CPU. Automatic selection favors total VRAM. Jobs wait for the selected card to be idle. The free-memory estimate starts at 2,200 MiB for simple export and 11,500 MiB for calibration, with adjustments for resolution and calibration rows. The app cannot reserve a GPU exclusively.

Source edition startup overrides are `MOSS_APP_PYTHON`, `MOSS_COMFY`, `MOSS_PYTHON` and `MOSS_GPU`. They take precedence over saved values at launch.

## Formats and output

The desktop window reads the path of a dropped file directly from Windows. The browser edition checks known folders and recent locations. If needed, it checks same-name files selected in Windows Explorer. If it cannot identify the file, use the picker. You can register a frequently used folder in **Environment**.

| Format | Projection allocation | Estimated size |
|---|---|---:|
| FP8 | E4M3FN with per-tensor scaling | 5.41 GB |
| INT8 ConvRot | Row-wise INT8 with ConvRot-256 | 5.41 GB |
| INT8 HQ | INT8 with ConvRot-256 and GPTQ | 5.41 GB |
| INT8 Quality | 42 BF16 attention outputs and 126 HQ projections | 5.81 GB |
| W6A8 Balanced | 12 BF16 attention outputs, W6A8 up/gate and 114 HQ projections | 5.03 GB |
| W4A8 Compact | W6A8 QKV, W4A8 up/gate and 84 HQ projections | 4.14 GB |

Only the 168 projections in the 42 MOSS blocks are converted. The text embedder is preserved. The INT8 ConvRot format uses the app's implementation. Use **Browse** or **Recent and detected** to select the input. Checking the environment again preserves your selection.

For example, moss_image_sft_bf16.safetensors becomes moss_image_sft-INT8-ConvRot.safetensors with INT8 ConvRot. You can edit the entire name, including the format. The extension is added automatically. Use a different name for each format.

The default destination is `output`. Existing files are never overwritten. Multiple formats share calibration and common projection conversions. Presets include the Balanced profile and preserve the input and destination. **History → Reuse settings** keeps the current input and edited file names, but can restore a different destination.

### Balanced layer protection

Only **W6A8 Balanced** shows these controls. They select the 12 attention outputs kept in BF16. The input file, file names and other formats stay unchanged.

[Built-in prompts and calibration settings](docs/ui/convert-en.png) · [Automatic Balanced layer protection](docs/ui/balanced-en.png)

![Manual SFT layer protection in the light theme](docs/ui/protection-en.png)

| Setting | Selection |
|---|---|
| Auto (default) | Match the full SHA-256 of official Base or SFT, even after renaming. For other files, including merges, measure the sensitivity of all 42 outputs using the first calibration prompt and protect the top 12. |
| Base | Protect blocks 0–10 and 12. |
| SFT | Protect blocks 0–9, 11 and 12. |

Manual selection skips sensitivity testing. All three settings still require GPTQ calibration. Older settings and presets open in Auto. Select Base to reproduce the earlier fixed allocation for a merge with sensitivity testing disabled.

## Reproducibility

**HQ is a preset name in this app.** It uses GPTQ on all 168 projections at the same size as regular INT8 ConvRot. Quality uses GPTQ on 126 projections and retains all 42 attention outputs in BF16. Which tracks BF16 more closely depends on the checkpoint and generation settings.

Read `moss_format` for the model format and `counts` for the number of projections at each precision. INT8 Quality uses 126 INT8 and 42 BF16 projections. INT8 HQ uses 168 INT8 projections. Through v1.2.2, `hq` in `counts` referred to the method used on individual projections. Use `preset` to identify the format of older models.

- Source SHA-256 is stored in converted files. **Analysis → Identify model** reads the entire file. Only exact matches are identified as the known Base or SFT. A different serialization also produces a different digest. The tool cannot reconstruct merge ratios or confirm the authenticity of third-party metadata.
- Keep the same source, calibration settings, backend and package versions when comparing exports. Exact agreement across different hardware and software versions is not guaranteed.

## Records and testing

Portable stores preferences and presets in `data/settings.json` and job records in `data/history`. The source edition uses `preferences.json` and `runs`. These files can contain private paths and prompts.

Run `python -B -m unittest discover` without personal models or run history. Numerical tests are skipped if their packages are unavailable. If the temporary directory does not support hard links, only the hard-link test is skipped. The same-path check always runs. With Playwright and Chromium installed, run `node ui_test.cjs`. Do not distribute private model folders, outputs, history, settings, shortcuts or environments.
