# MOSS Image Quantizer

[Overview and benchmarks](README.md) · [日本語ガイド](README.ja.md)

A local Windows application for converting MOSS-Image BF16 checkpoints. All six formats work without ctq. The interface starts in Japanese with a dark theme. Select English in the first dialog or the top-right menu. Light mode is available from the toolbar.

## Getting started

For a new environment, start with [All formats without ComfyUI](#all-formats-without-comfyui).

1. Extract the project to a writable folder and open `Launch.cmd`. Use an existing Python 3.10 or later. ComfyUI Portable's `python_embeded\python.exe` can also launch the app. To create an icon in the project folder, run `launcher\CreateShortcut.cmd`. Recreate the shortcut after moving the folder.
2. In **Environment**, choose **No ComfyUI (built-in prompts)** and the worker Python. For custom prompts, choose a MOSS-capable ComfyUI installation and its Python.
3. Select **Check and save**, review the available formats and select **Done**. The gear button reopens settings. The app does not install packages.
4. Select a BF16 file, one or more formats and a destination. For calibration through ComfyUI, check the Qwen3.5-9B path. Check the file names and space estimate in **Output summary**, then select **Convert**. You can select files in place without copying them or creating symbolic links.

### If the connection drops

The browser tab stays connected to the local app in the background. If a connection warning appears, select **Reconnect**. When the same session responds, the tab keeps your input and checks the output settings again.

If the app has stopped, run `Launch.cmd` and use the newly opened tab. Confirm the input and destination. Check **History** and the destination folder before starting the same conversion again.

### All formats without ComfyUI

Choose an existing Python that meets the requirements below or run `Setup-Standalone.cmd` before launching. The optional setup needs the Windows Python launcher (`py`) and an NVIDIA driver compatible with CUDA 13.0. Confirm with Y to download several GB of packages into a new project-local `.venv`. An existing folder is left untouched. Select `.venv\Scripts\python.exe` as the worker.

`assets/calibration.safetensors` (2.34 MB) contains Qwen3.5-9B INT8 ConvRot embeddings of the four built-in prompts and an empty string. It contains no model weights. The worker measures activations on each input checkpoint. Select **Restore four built-in prompts** in advanced settings if a previous preset contains custom text.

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
