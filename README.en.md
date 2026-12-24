# MOSS Image Quantizer

[Overview and benchmarks](README.md) · [日本語ガイド](README.ja.md)

A local Windows application for converting MOSS-Image BF16 checkpoints and comparing the results with BF16. All six exports and the default comparison work without ctq. The interface starts in Japanese with a dark theme. Select English in the first dialog or the top-right menu. Light mode is available from the toolbar.

## Getting started

1. Extract the project to a writable folder and open `Launch.cmd`. Use an existing Python 3.10 or later. ComfyUI Portable's `python_embeded\python.exe` can also launch the app. To create an icon in the project folder, run `launcher\CreateShortcut.cmd`. Recreate the shortcut after moving the folder.
2. In **Environment**, choose the ComfyUI installation you normally use. For CPU-only FP8 or INT8 export you can clear the ComfyUI path and choose a Python environment with the packages below. If it is missing, browse to the folder containing `comfy` and select the matching `python.exe`. Discovery checks common Portable, venv, .venv and Stability Matrix locations.
3. Under **ctq and model folder**, optionally select `ctq.exe` or the Python where ctq is installed. A models folder adds search locations. All model files can also be selected individually, with no need to create symlinks or copy weights.
4. Choose **Check and save**, review the available formats, then select **Done**. Choose trusted local Python environments. Diagnostics do not install packages or load model weights. The copy button omits paths and GPU identifiers. The gear button reopens settings.
5. Select a BF16 file, formats and destination. Choose **Convert & save**, **Save & compare** or **Compare only**. Review the required space before starting. Use the power button to exit.

### CPU export without ComfyUI

Clear the ComfyUI and ctq paths. Select the `python.exe` of an environment containing the packages listed below. Set the device to **CPU**, choose **Check and save**, then **Convert & save** and FP8 or INT8. Only the BF16 checkpoint is needed. You can also skip first-time setup to inspect a model without loading any weights.

## Requirements

| Operation | Requirements |
|---|---|
| Analysis and history | Launcher Python and a browser |
| FP8 export | Worker Python with PyTorch supporting E4M3FN and safetensors. CPU supported |
| INT8 export | PyTorch, safetensors and comfy-kitchen with row-wise INT8 and ConvRot. CPU supported |
| INT8 HQ and Quality | MOSS-capable ComfyUI, CUDA PyTorch, NVIDIA GPU, compatible comfy-kitchen, NumPy, Pillow and Qwen3.5-9B |
| Balanced and Compact | HQ requirements plus W6A8 support in both ComfyUI and comfy-kitchen. Compact also requires W4A8 |
| Comparison | HQ requirements, FLUX.2 VAE and Windows GPU counters |
| Optional ctq INT8 comparison | Comparison requirements plus ctq or an explicitly selected compatible INT8 reference |

Tested locally on Windows with an RTX 5060 Ti 16 GB, ComfyUI 0.50.0 and Portable 0.44.0, comfy-kitchen 0.2.45 and 0.2.40, and ctq 1.3.0. Diagnostics check available features. Driver compatibility and available memory still depend on the machine.

An existing ComfyUI or Forge server can stay running. The app uses a separate local process. The device setting accepts automatic selection, a specific NVIDIA GPU or CPU. Automatic selection favors total VRAM. Jobs wait for the selected card to be idle. The free-memory estimate starts at 2,200 MiB for simple export and 11,500 MiB for calibration or comparison, with adjustments for resolution and calibration rows. A busy device cannot be reserved exclusively. Detected interference stops sampling or invalidates timings.

Optional startup overrides are `MOSS_APP_PYTHON`, `MOSS_COMFY`, `MOSS_PYTHON`, `MOSS_CTQ` and `MOSS_GPU`. They take precedence over saved values at launch.

## Formats and output

| Format | Projection allocation | Estimated size |
|---|---|---:|
| FP8 | E4M3FN with per-tensor scaling | 5.41 GB |
| INT8 | Row-wise INT8 with ConvRot-256 | 5.41 GB |
| INT8 HQ | INT8 with ConvRot-256 and GPTQ | 5.41 GB |
| INT8 Quality | 42 BF16 attention outputs and 126 HQ projections | 5.81 GB |
| W6A8 Balanced | 12 BF16 attention outputs, W6A8 up/gate and 114 HQ projections | 5.03 GB |
| W4A8 Compact | W6A8 QKV, W4A8 up/gate and 84 HQ projections | 4.14 GB |

Only the 168 projections in the 42 MOSS blocks are converted. The text embedder is preserved. The ordinary INT8 format uses the app's implementation. The optional ctq control is built separately. Balanced can estimate sensitivity for each attention output using the first calibration prompt. This is recommended for merges. With the scan disabled, only the exact known SFT reference uses the SFT allocation. Other files use the Base allocation.

The default destination is `output`. Existing files are never overwritten. **Compare only** creates temporary weights unless reuse is selected. By default, the app compares the selected formats against BF16. To include a third-party baseline, enable **Include ctq INT8 in comparison**. Under **Prompts, VAE and reference settings**, select an existing compatible INT8 file or leave the field blank to build a temporary reference with ctq. Only temporary weights created and registered by the current job are deleted on normal completion, cancellation or a handled error. Existing files and saved outputs remain untouched. A forced shutdown or a locked file can leave a temporary folder behind. Check the run log before removing anything.

## Reproducibility

- The generation and ctq conversion seeds are independent and default to 8531. ctq uses row-wise INT8, ConvRot-256, `--simple` and `--optimizer original`, with up to eight CPU threads. CPU and CUDA can round differently. Keep the same backend when comparing runs.
- Repeating inference reloads the same weights 1, 2, 3 or 5 times. Run separate jobs to test rebuilding ctq. The report shows median warm sampling time per scene, peak PyTorch allocation across trials and first-trial quality and previews. Expand the report for individual measurements. **Metrics only** writes no preview images.
- **Prioritize reproducibility** opts into deterministic PyTorch algorithms for calibration and inference after creating the ctq control. This can affect both speed and results. Unsupported operations can raise errors. Comparisons use the previous successful run with matching inputs, generation settings and execution mode. Equality across different hardware or software versions is not guaranteed.
- Source SHA-256 is stored in converted files. **Analysis → Identify model** reads the entire file. Only exact matches are identified as the known Base or SFT. A different serialization also produces a different digest. The tool cannot reconstruct merge ratios or confirm the authenticity of third-party metadata.
- Legacy or external files without a source digest require an explicit, one-run override after a preliminary check. A known mismatch, a wrong layout or an app-generated HQ file in the reference field is rejected even with the override.
- PSNR and MAE use decoded RGB pixels. MAE is scaled to 0–255. Cosine similarity uses the final latent. When the BF16 reference changes, these scores can move even when the candidate outputs match. Review the warning and rerun using the same settings.

## Records and testing

Settings, recent paths and presets are in `preferences.json`. Each folder in `runs` contains job settings and logs. For comparisons, `verification.json` records inputs and software, `hashes.json` contains per-tensor digests, and `results.json` records stage digests and individual measurements. `report.html` is an offline viewer. Keep its PNGs alongside it if previews were enabled. Local records can contain private paths and prompts.

Run `python -B -m unittest discover` without personal models or run history. Numerical tests are skipped if their packages are unavailable. If the temporary directory does not support hard links, only the hard-link test is skipped. The same-path check always runs. With Playwright and Chromium installed, run `node ui_test.cjs`. Do not distribute private model folders, outputs, history, settings, shortcuts or environments.
