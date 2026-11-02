# AMD ROCm-LS Demo Application

*GPU-accelerated Life Sciences workflows on AMD Instinct — interactive Dash showcase*

**ROCm-LS 26.08** · [ROCm-LS GitHub](https://github.com/ROCm-LS) · Apache 2.0

---

## What This Is

An interactive web application that demonstrates AMD ROCm-accelerated libraries for
life-sciences workloads. Each product tab runs live benchmarks on the attached GPU and
displays side-by-side results against a CPU baseline.

This release tracks the **ROCm-LS 26.08** component set:

| Tab | ROCm-LS 26.08 component | Status |
|-----|---------|--------|
| hipCIM | hipCIM **26.06.00** (GA) — GPU biomedical image I/O + processing | ✅ Transform pipeline + WSI selector + metadata + tissue finder + rocJPEG + Albumentations A/B |
| MONAI | MONAI on ROCm **1.6.0** (GA) — medical imaging AI | ✅ Training + Inference + **Model Zoo** subtabs |
| MONAILabel | MONAILabel **0.8.5** (EA) — AI-assisted annotation server | ✅ Server status + ROCm GPU telemetry + capabilities |
| minimap2 | *Not a 26.08 component* — genomic alignment | 🧪 Binary-only **beta** preview (separate effort) |

**MONAI Model Zoo 26.08 (EA)** ships as a MONAI subtab: five inference-validated bundles
(vista3d, swin_unetr_btcv, wholeBody_ct, spleen_deepedit, pancreas_dints) with AMD ROCm overlays.

**Live GPU sidebar:** rocm-smi telemetry polling every 3 s — power, temperature, VRAM, sparkline.

---

## Quick Start

### 1. Clone and set up a virtual environment

```bash
git clone https://github.com/ROCm-LS/examples
cd examples
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Python dependencies

**Step 1 — always required** (UI layer, no GPU packages):
```bash
pip install -r requirements/base.txt
```

**Step 2 — choose one based on your environment:**

```bash
# AMD GPU node with ROCm 7.15 / 10.0 — ROCm-LS 26.08 target (MI355X, MI350X, MI325X, MI300X)
pip install -r requirements/rocm-7.15.0.txt

# AMD GPU node with ROCm 7.2 (previous release stack)
pip install -r requirements/rocm-7.2.txt

# AMD GPU node with ROCm 7.0.2
pip install -r requirements/rocm-7.0.2.txt

# CPU-only (login node, local dev, CI — no GPU inference)
pip install -r requirements/cpu.txt
```

> **26.08 wheels (preview):** the ROCm-LS 26.08 stack (hipCIM 26.06.00, MONAI 1.6.0,
> CuPy 14.1.1) is built for **Python 3.12** against the ROCm 7.15/10.0 preview. Until the
> public `pypi.amd.com/rocm-7.15.0` and `download.pytorch.org/whl/rocm7.15` indexes are
> live, use `requirements/rocm-7.2.txt` for a working GPU install. See the header of
> `requirements/rocm-7.15.0.txt` for details.

> **Note:** `torch` is deliberately absent from `requirements/base.txt`. The ROCm
> requirements files embed both `--index-url` (PyTorch ROCm wheel server) and
> `--extra-index-url` (AMD PyPI), so no extra flags are needed on the command line.

### 3. Run the app

```bash
source .venv/bin/activate
python app.py          # development server, hot-reload on :8501
```

Open **http://localhost:8501** in your browser.

For production (no hot-reload):
```bash
gunicorn -b 0.0.0.0:8501 app:server
```

---

## System Requirements

| Component | ROCm-LS 26.08 |
|-----------|---------|
| GPU | AMD Instinct MI355X / MI350X (gfx950), MI325X / MI300X (gfx942) |
| ROCm | 7.15 / 10.0 |
| Python | 3.12 |
| RAM | 32 GB system RAM recommended |
| OS | Ubuntu 24.04 |

The UI loads and all tabs render without a GPU. Only live inference and benchmark
callbacks require GPU packages — they display a graceful "not installed" message otherwise.

---

## Docker

```bash
# Build (auto-detects ROCm version from the base image)
docker build --no-cache -t rocm-ls-examples .

# Run with full AMD GPU access
docker run \
  --cap-add=SYS_PTRACE --ipc=host --shm-size=64GB \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --network=host \
  rocm-ls-examples
```

The Dockerfile auto-installs the ROCm wheel set matching the base image's own ROCm version
(`requirements/rocm-<version>.txt`). The default public base is `rocm/dev-ubuntu-24.04:7.2-complete`;
pass `--build-arg BASE_IMAGE=<ROCm 7.15/10.0 image>` to target the 26.08 stack once that image is
available. The app runs on port **8501** via `supervisord` (auto-restarts on failure).

---

## Tab User Guide

### hipCIM — GPU-Accelerated Imaging

**What it does:** Runs a configurable sequence of image transforms on a whole-slide image
tile (or a synthetic tile if no WSI is available), measuring GPU vs CPU time for each step.

**How to use:**
1. In the **Transform Pipeline** panel on the left, tick the transforms you want to run.
   Available transforms:
   - Stain Separation (H&E/DAB HED color space)
   - Gabor Filter (texture detection)
   - Sobel Edges
   - Binary Dilation
   - Remove Small Objects
   - Rotation
   - Affine Warp
2. Set the **Tile Size** with the slider (128 – 512 px).
3. Click **▶ Run Pipeline**.

**Results panel:**
- **Summary row** — GPU speedup ×, GPU total ms, CPU total ms, op count, data fidelity badge.
- **Tile Grid** — extracted tile with 4×4 grid overlay.
- **Transform Strip** — original tile → output of each selected transform.
- **GPU vs CPU Timing** — grouped bar chart, one pair per transform; speedup annotation in green.

**Data fidelity badge:**
| Badge | Meaning |
|-------|---------|
| 🟢 Full WSI | WSI file found on the configured shared filesystem (`$ROCMLS_SCRATCH_ROOT`) |
| 🟡 Demo Data | WSI file found in `sample_images/camelyon/` |
| 🟠 Synthetic | No WSI available — auto-generated tile used |

> **GPU packages required for live GPU timing.** Without `amd-hipcim` / `amd-cupy` installed,
> CPU timing is still shown and the pipeline runs in CPU-only mode.

#### rocjpeg Decode Benchmark

The tab also includes a standalone JPEG decode throughput benchmark that surfaces rocjpeg as a
distinct ROCm-LS library.

**How to use:**
1. Set **Batch (tiles)** — number of JPEG tiles to decode per run (16 / 32 / 48 / 64).
2. Click **▶ Run Decode Benchmark**.

**Results:**
- **Peak tiles/second** and **GPU Speedup** metric badges.
- **tiles/second vs batch size** grouped bar chart — CPU (Pillow) vs GPU (rocjpeg/AMD ROCm).
- **MB/s vs batch size** grouped bar chart — decode data throughput at each batch size.

> **rocjpeg requires hipCIM.** Without GPU packages installed, only the CPU (Pillow) columns
> are shown. The benchmark still runs and measures CPU decode throughput.

#### Albumentations A/B Comparison

Side-by-side timing of five standard image augmentations: the same operation applied via
Albumentations (CPU) and the equivalent hipCIM/CuPy kernel (GPU).

**Augmentations benchmarked:** Horizontal Flip · Gaussian Blur · Rotate (±30°) · Brightness/Contrast · Coarse Dropout

**How to use:**
1. Set **Tile size** (128 – 512 px).
2. Click **▶ Run A/B Benchmark**.

**Results:**
- **Avg GPU Speedup** and **Peak GPU Speedup** badges.
- Horizontal grouped bar chart — ms per image, one bar pair per augmentation; speedup annotation in green.

---

### MONAI — Medical AI Inference

**What it does:** Runs inference with pre-trained models for two clinical tasks. No training
is needed — models load from bundled weights.

#### Spleen CT Segmentation

Uses a **3D UNet** with MONAI's `SlidingWindowInferer` (roi_size 96³) on a NIfTI volume.

**How to use:**
1. Select the **Inference** sub-tab under MONAI.
2. Under **Spleen CT Segmentation**, click **▶ Run Inference**.
3. Results show:
   - **4-panel visualization** — CT slice, normalised, segmentation probability, overlay.
   - **Timing bar** — model load time vs inference time.
   - **Metrics row** — Dice score, inference time, volume, device.

#### Pathology Tumor Detection

Uses a **ResNet18** (TorchVisionFCModel) on 224×224 WSI patch tiles.

**How to use:**
1. Select the **Inference** sub-tab under MONAI.
2. Under **Pathology Tumor Detection**, choose a **Batch Size** (1–32) and click **▶ Run Inference**.
3. Results show:
   - **Probability heatmap** — tile grid coloured by tumour probability.
   - **Batch sweep chart** — tiles/second at each batch size.
   - **Top detections table** — 10 highest-probability tiles.
   - **Metrics row** — AUC, throughput, device, data fidelity.

**Data sources (automatic fallback):**
1. `$ROCMLS_SCRATCH_ROOT/demo/data/` — full research data (optional shared filesystem)
2. `demo/data/` — bundled demo samples
3. Synthetic numpy arrays — always works, used when no data is present

> **GPU packages required.** Without `amd-monai` / `torch` (ROCm build) installed, a
> "not installed" message is shown. Install `requirements/rocm-7.15.0.txt` to enable.

---

### minimap2 — Genomic Sequence Alignment

**What it does:** Benchmarks AMD's GPU-accelerated fork of minimap2 against the upstream
CPU baseline across three alignment presets.

**How to use:**
1. Select the **minimap2** tab.
2. Choose an **Alignment Preset** (map-hifi, map-pb, map-ont).
3. Choose a **Mode** — CPU thread counts (1/16/32/64) or GPU modes (gpu_chain, gpu_align).
4. Click **▶ Run Benchmark**.

**Results panels:**
- **Algorithm explainer cards** — visual explanation of the chaining and alignment stages.
- **Chain dot plot** — seed anchor visualization.
- **Identity histogram** — per-read alignment identity distribution.
- **Timing breakdown** — wall time by pipeline stage.
- **Coverage pileup** — genome-browser view of a 10 kbp reference window: coverage depth area chart (top) and per-read horizontal bars colored by strand (bottom). Uses live PAF output after a benchmark run; shows synthetic data before the first run.
- **Reference CI numbers** — AMD MI300X / ROCm 7.15 reference values from nightly CI.

> **minimap2 binary required.** The benchmark runner calls the minimap2 binary as a
> subprocess. If not installed, the tab shows reference CI numbers only.

---

## Dataset Preparation

### Pathology tumor detection (Camelyon)

```bash
# Download from AWS Open Data Registry: https://registry.opendata.aws/camelyon/
# Place these files in sample_images/camelyon/:
#   tumor_001.tif, tumor_101.tif

# For inference, also copy to:
cp sample_images/camelyon/tumor_001.tif demo/data/pathology_tumor_detection/
```

### Spleen CT segmentation (MSD Task09)

```bash
mkdir -p demo/data/spleen_ct_segmentation/
wget -qO- https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar | \
    tar -xf - --strip-components=2 --wildcards \
    -C demo/data/spleen_ct_segmentation/ 'Task09_Spleen/imagesTs/spleen_*.nii.gz'
```

### hipCIM test WSI data

```bash
./run_amd download_testdata
```

> **Without datasets:** Every tab falls back gracefully to demo or synthetic data so the
> UI is always fully functional.

---

## Architecture

```
app.py                      ← Dash entry point (python app.py or gunicorn app:server)
VERSION                     ← Current version string
requirements/
├── base.txt                ← GPU-vendor-neutral: dash, plotly, numpy, nibabel, …
├── rocm-7.15.0.txt         ← ROCm 7.15/10.0 — ROCm-LS 26.08 (hipCIM 26.06.00, MONAI 1.6.0, CuPy 14.1.1)
├── rocm-7.2.txt            ← ROCm 7.2: torch (ROCm wheel) + amd-cupy, amd-hipcim, amd-monai
├── rocm-7.0.2.txt          ← ROCm 7.0.2
└── cpu.txt                 ← CPU-only torch (no AMD/NVIDIA GPU packages)
assets/
├── style.css               ← AMD brand design system
└── brand/                  ← logos, hardware shots, hero images
components/
├── branding.py             ← AMD color constants, GPU_ARCH_MAP, GPU_IMAGE_MAP
└── gpu_sidebar.py          ← Live GPU telemetry sidebar (rocm-smi + psutil fallback)
products/
├── hipcim/
│   ├── pipeline_runner.py  ← Transform compute (GPU + CPU dual path, fallback chain)
│   ├── pipeline_viz.py     ← Plotly figure builders (speedup bar, thumbnail strip, grid)
│   └── pipeline_layout.py  ← Dash layout + callbacks
├── monai/
│   ├── inference_runner.py ← MONAI inference compute (spleen CT + pathology)
│   ├── inference_viz.py    ← Plotly figure builders (4-panel, heatmap, batch sweep)
│   ├── inference_layout.py ← Dash layout + callbacks
│   ├── training_*.py       ← Live training subtab (runner / viz / layout)
│   └── model_zoo_*.py      ← Model Zoo subtab: 5 validated bundles (runner / viz / layout)
├── monailabel/
│   ├── runner.py           ← MONAILabel server connection + /gpu telemetry probe
│   ├── viz.py              ← Status / capability figure builders
│   └── layout.py           ← Dash layout + callbacks
└── minimap2/               ← binary-only beta preview (not a 26.08 component)
    ├── benchmark.py        ← Subprocess runner, GPU pre-warm, PAF parser
    ├── viz.py              ← Chart builders (explainer, dot plot, histogram, timing)
    ├── layout.py           ← Dash layout + callbacks
    └── reference_benchmarks.json  ← AMD CI numbers (MI300X, ROCm 7.15)
Dockerfile                  ← ROCm base image (auto-selects requirements/rocm-<version>.txt)
supervisord.conf            ← Keeps app alive in Docker
```

### Design principles

- **Three-file pattern per product:** `*_runner.py` (compute, no UI), `*_viz.py` (Plotly,
  no I/O), `*_layout.py` (Dash layout + callbacks). Heavy GPU imports (`torch`, `cupy`,
  `monai`) are inside function bodies — the UI always loads.
- **Fallback chain:** every compute path tries `/scratch` → `demo/data/` → synthetic. A
  fidelity badge in the results tells users which source was used.
- **Live GPU sidebar:** `dcc.Store` + `dcc.Interval` pattern; rocm-smi JSON polled every 3 s;
  psutil fallback on CPU-only nodes.

---

## Extending the Demo

### Add a new ROCm-LS product

1. Create `products/{name}/` with `*_runner.py`, `*_viz.py`, `*_layout.py`.
2. Add a `dcc.Tab` to `build_tab_bar()` in `app.py`.
3. Add a branch to `render_tab()` and call `register_{name}_callbacks(app)` at startup.

### Add a MONAI Model Zoo bundle

1. Add an entry to `BUNDLES` in `products/monai/model_zoo_runner.py` (bundle name, task,
   representative architecture, ROI, output channels, ROCm overlay, reference key).
2. Add a matching reference entry (`mz_<key>`) to `products/monai/reference_benchmarks.json`.
3. Optionally add a `monai_bundle` download entry to `_DL_CATALOG` in
   `products/monai/data_manager.py` so real weights can be staged.

### Add hipCIM transforms

1. Add GPU + CPU paths to `products/hipcim/pipeline_runner.py` — add to `TRANSFORM_CATALOG`
   and `_TRANSFORM_FNS`.
2. Add a Plotly/Dash visualisation in `pipeline_viz.py` if needed.
3. The checklist in `pipeline_layout.py` populates automatically from `TRANSFORM_CATALOG`.

---

## Known Limitations

| # | Area | Description |
|---|------|-------------|
| 1 | ROCm-LS 26.08 wheels | hipCIM 26.06.00 / MONAI 1.6.0 / CuPy 14.1.1 are built for the ROCm 7.15/10.0 preview; the public `pypi.amd.com/rocm-7.15.0` and `download.pytorch.org/whl/rocm7.15` indexes are not live yet. Use `requirements/rocm-7.2.txt` for a working GPU install until then (see `requirements/rocm-7.15.0.txt`). |
| 2 | MONAI Model Zoo / MONAILabel | Early Access. Model Zoo runs real bundle weights when staged on the node, else a synthetic fallback; MONAILabel is a live-connection panel to an external MONAILabel server. |
| 3 | All tabs | No CI/CD pipeline (`.github/workflows/` does not exist yet) |

---

## References

| Resource | Link |
|----------|------|
| ROCm-LS documentation | https://rocm.docs.amd.com/projects/rocm-ls/en/latest/ |
| hipCIM (ROCm-LS) | https://github.com/ROCm-LS/hipCIM |
| MONAI (ROCm-LS) | https://github.com/ROCm-LS/monai |
| ROCm-LS GitHub org | https://github.com/ROCm-LS |
| AMD Instinct GPUs | https://www.amd.com/en/products/accelerators/instinct.html |

---

## Contributors

Soumitra Chatterjee · Anik Chaudhuri · Chandan Sharma · Prateek Chokse

Support: ROCm-LSsupport@amd.com

## License

Copyright (C) 2025–2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the [Apache License, Version 2.0](LICENSE).
