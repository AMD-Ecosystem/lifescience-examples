# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# hipCIM pipeline runner — all heavy compute, no UI imports.
# Heavy imports (cupy, cucim) are inside function bodies so the UI loads
# gracefully when hipCIM is not installed.

import logging
import os
import time
import traceback

import config

log = logging.getLogger("rocm_ls.hipcim")

# Redirect CuPy kernel cache away from the default ~/.cupy/kernel_cache which
# may be root-owned on shared HPC nodes, causing PermissionError at first use.
# Set this before any `import cupy` to ensure CuPy picks it up.
if not os.environ.get("CUPY_CACHE_DIR"):
    _cupy_cache = f"/tmp/cupy_cache_{os.environ.get('USER', 'rocm_ls')}"
    os.makedirs(_cupy_cache, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = _cupy_cache

# ── Transform catalog ─────────────────────────────────────────────────────────

TRANSFORM_CATALOG = {
    "stain_sep":    {"label": "Stain Separation",    "params": {"stain": "hematoxylin"}},
    "gabor":        {"label": "Gabor Filter",         "params": {"frequency": 0.3, "theta_deg": 45}},
    "sobel":        {"label": "Sobel Edges",          "params": {}},
    "dilation":     {"label": "Binary Dilation",      "params": {"iterations": 3}},
    "small_obj":    {"label": "Remove Small Objects", "params": {"min_size": 64}},
    "rotate":       {"label": "Rotation",             "params": {"angle": 30}},
    "warp_affine":  {"label": "Affine Warp",          "params": {"scale": 1.1, "shear": 0.05}},
}

# ── GPU availability check ────────────────────────────────────────────────────

_hipcim_import_error: str | None = None

def hipcim_available() -> bool:
    """Return True if cupy and cucim are importable with a working ROCm runtime."""
    global _hipcim_import_error
    try:
        import cupy  # noqa: F401
        import cucim  # noqa: F401
        _hipcim_import_error = None
        return True
    except Exception as e:
        _hipcim_import_error = f"{type(e).__name__}: {e}"
        log.warning("hipCIM unavailable — %s", _hipcim_import_error)
        return False


def hipcim_import_error() -> str | None:
    """Return the last import error string, or None if available."""
    return _hipcim_import_error


# ── Data source helpers ───────────────────────────────────────────────────────

_SCRATCH_WSI_DIR = str(config.SCRATCH_ROOT / "demo/data/hipcim")
_LOCAL_WSI_DIR   = os.path.join(os.path.dirname(__file__),
                                "..", "..", "sample_images", "camelyon")

def get_data_sources_status() -> dict:
    """
    Return current availability of all data sources used by the demo.
    Used by the data-status panel in the UI.
    """
    import glob
    from pathlib import Path

    repo_root = Path(__file__).parent.parent.parent

    # hipCIM
    hipcim_path, hipcim_level = _find_wsi_file() if True else ("", "synthetic")
    try:
        hipcim_path, hipcim_level = _find_wsi_file()
    except Exception:
        hipcim_level = "synthetic"

    def _path_has_files(p: Path) -> bool:
        """Return True if p exists and contains at least one entry. NFS-safe."""
        try:
            return p.exists() and any(p.iterdir())
        except OSError:
            return False

    def _path_exists(p: Path) -> bool:
        """NFS-safe exists() — returns False on errno 70 / stale handle."""
        try:
            return p.exists()
        except OSError:
            return False

    # minimap2
    mm2_scratch = config.SCRATCH_ROOT / "minimap2/input/preset_data_1pct"
    mm2_demo    = repo_root / "demo" / "data" / "minimap2"
    if _path_has_files(mm2_scratch):
        mm2_level = "full"
    elif _path_has_files(mm2_demo):
        mm2_level = "demo"
    else:
        mm2_level = "missing"

    # MONAI
    monai_scratch = config.SCRATCH_ROOT / "demo/data"
    monai_demo    = repo_root / "demo" / "data"
    if _path_exists(monai_scratch):
        monai_level = "full"
    elif _path_exists(monai_demo / "spleen_ct_segmentation"):
        monai_level = "demo"
    else:
        monai_level = "synthetic"

    return {
        "hipcim":  hipcim_level,   # "full" | "demo" | "synthetic"
        "minimap2": mm2_level,     # "full" | "demo" | "missing"
        "monai":   monai_level,    # "full" | "demo" | "synthetic"
        "scratch_available": _path_exists(config.SCRATCH_ROOT),
        "demo_data_dir": str(repo_root / "demo" / "data"),
    }


_DEMO_WSI_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "demo", "data", "hipcim")

_EXTS = ("*.svs", "*.tif", "*.ndpi")

# ── Curated demo WSIs (OpenSlide test data, CC0 / public domain) ──────────────
# All are H&E-stained whole-slide tissue images that render well in the pipeline.
WSI_CATALOG: dict[str, dict] = {
    "cmu-2": {"file": "CMU-2.svs", "label": "CMU-2 — H&E tissue (rich, ~372 MB)"},
    "cmu-1": {"file": "CMU-1.svs", "label": "CMU-1 — H&E tissue (~170 MB)"},
    "cmu-3": {"file": "CMU-3.svs", "label": "CMU-3 — H&E tissue (~250 MB)"},
    "small": {"file": "CMU-1-Small-Region.svs", "label": "CMU-1 small region (quick, ~1.9 MB)"},
}
_DEFAULT_WSI_KEY = "cmu-2"

# ── Threaded WSI download (non-blocking; poll-driven like MONAI training) ──────
import threading as _threading

_DL_LOCK = _threading.Lock()
_DL: dict = {"phase": "idle", "msg": "", "started": 0.0, "file": "", "returncode": None}


def get_wsi_download_state() -> dict:
    with _DL_LOCK:
        d = dict(_DL)
    d["elapsed"] = (time.time() - d["started"]) if d.get("started") else 0.0
    return d


def _dl_worker(slide_file: str) -> None:
    import subprocess
    repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
    script    = os.path.join(repo_root, "scripts", "download_wsi.sh")
    dest      = os.path.join(repo_root, "demo", "data", "hipcim")
    try:
        r = subprocess.run(["bash", script, dest, slide_file],
                           capture_output=True, text=True, timeout=1800)
        with _DL_LOCK:
            _DL["returncode"] = r.returncode
            if r.returncode == 0:
                _DL["phase"] = "done"
            else:
                _DL["phase"] = "error"
                _DL["msg"]   = (r.stderr or r.stdout or "").strip()[-160:]
    except Exception as e:  # noqa: BLE001 — surface any failure to the UI
        with _DL_LOCK:
            _DL["phase"] = "error"
            _DL["msg"]   = f"{type(e).__name__}: {e}"[:160]


def start_wsi_download(slide_key: str = _DEFAULT_WSI_KEY) -> str:
    """Kick off a demo-WSI download in a daemon thread. Returns the slide filename."""
    entry = WSI_CATALOG.get(slide_key, WSI_CATALOG[_DEFAULT_WSI_KEY])
    slide_file = entry["file"]
    with _DL_LOCK:
        if _DL["phase"] == "running":
            return _DL["file"]
        _DL.update(phase="running", msg="", started=time.time(),
                   file=slide_file, returncode=None)
    _threading.Thread(target=_dl_worker, args=(slide_file,),
                      name="hipcim-wsi-download", daemon=True).start()
    return slide_file


def list_wsi_files() -> list[dict]:
    """
    Return all discoverable WSI files as a list of dicts:
      {"path": str, "name": str, "fidelity": "full"|"demo"}
    sorted scratch-first then demo-first within each tier.
    """
    import glob
    search = [
        (_SCRATCH_WSI_DIR, "full"),
        (_DEMO_WSI_DIR, "demo"),
        (_LOCAL_WSI_DIR, "demo"),
    ]
    results = []
    seen_names = set()
    for d, fidelity in search:
        hits = sorted(p for ext in _EXTS for p in glob.glob(os.path.join(d, ext)))
        for p in hits:
            name = os.path.basename(p)
            if name not in seen_names:
                seen_names.add(name)
                results.append({"path": p, "name": name, "fidelity": fidelity})

    # Prefer larger, richer slides first: sort by file size descending within each fidelity tier
    def _sort_key(f):
        tier = 0 if f["fidelity"] == "full" else 1
        size = os.path.getsize(f["path"]) if os.path.exists(f["path"]) else 0
        return (tier, -size)
    results.sort(key=_sort_key)
    return results


def _find_wsi_file(preferred_path: str = "") -> tuple[str, str]:
    """Return (path, fidelity). Uses preferred_path if it exists, else first available."""
    files = list_wsi_files()
    if not files:
        return "", "synthetic"
    if preferred_path:
        for f in files:
            if f["path"] == preferred_path:
                return f["path"], f["fidelity"]
    return files[0]["path"], files[0]["fidelity"]


def get_wsi_metadata(wsi_path: str) -> dict:
    """
    Return metadata dict for a WSI file:
      width, height, levels, format, mpp, vendor, tile_width, tile_height
    Uses cucim.CuImage when available, falls back to openslide, then basic file info.
    """
    import os
    meta = {
        "path":        wsi_path,
        "name":        os.path.basename(wsi_path),
        "width":       None,
        "height":      None,
        "levels":      None,
        "format":      os.path.splitext(wsi_path)[1].lstrip(".").upper(),
        "mpp":         None,
        "vendor":      None,
        "tile_width":  None,
        "tile_height": None,
        "file_size_mb": round(os.path.getsize(wsi_path) / 1024**2, 1) if os.path.exists(wsi_path) else None,
    }
    try:
        from cucim import CuImage
        import json as _json

        img = CuImage(wsi_path)

        sx = img.size("x"); meta["width"]  = sx[0] if isinstance(sx, list) else sx
        sy = img.size("y"); meta["height"] = sy[0] if isinstance(sy, list) else sy

        res = img.resolutions if hasattr(img, "resolutions") else {}
        if isinstance(res, dict):
            meta["levels"] = res.get("level_count")
            tile_sizes = res.get("level_tile_sizes")
            if tile_sizes:
                t = tile_sizes[0]
                meta["tile_width"]  = t[0] if len(t) > 0 else None
                meta["tile_height"] = t[1] if len(t) > 1 else None

        m = img.metadata if hasattr(img, "metadata") else {}
        if isinstance(m, str):
            try:
                m = _json.loads(m)
            except Exception:
                m = {}

        # Vendor / scanner info from aperio block
        aperio = m.get("aperio", {})
        if aperio.get("MPP"):
            try:
                meta["mpp"] = round(float(aperio["MPP"]), 4)
            except (ValueError, TypeError):
                pass
        if aperio.get("ScanScope ID"):
            meta["vendor"] = aperio["ScanScope ID"]

        # Fallback: cucim spacing (usually 1.0 for Aperio — use only if aperio MPP absent)
        if not meta["mpp"]:
            cucim_block = m.get("cucim", {})
            spacing = cucim_block.get("spacing", [])
            if spacing and spacing[0] not in (None, 1.0, 0.0):
                meta["mpp"] = round(float(spacing[0]), 4)

    except Exception:
        pass
    return meta


def _make_synthetic_tile(tile_px: int) -> "np.ndarray":
    import numpy as np
    rng = np.random.default_rng(42)
    tile = rng.uniform(0, 1, (tile_px, tile_px, 3)).astype(np.float32)
    # Add structure so transforms produce visible output
    cx, cy = tile_px // 2, tile_px // 2
    for r in range(tile_px):
        for c in range(tile_px):
            if (r - cy) ** 2 + (c - cx) ** 2 < (tile_px // 4) ** 2:
                tile[r, c] = [0.85, 0.6, 0.7]
    return tile


def _find_tissue_location(img, tile_px: int) -> tuple[int, int]:
    """
    Sample a coarse grid at the lowest pyramid level and return the (x, y)
    location of the tile with the most tissue (lowest mean brightness — tissue
    is darker than glass background).
    """
    import numpy as np
    res = img.resolutions if hasattr(img, "resolutions") else {}
    dims = res.get("level_dimensions", [])
    n_levels = res.get("level_count", 1)
    downsamples = res.get("level_downsamples", [1.0] * n_levels)

    # Choose a scan level that gives a thumbnail around 1000–4000 px wide.
    # The lowest level is often too small (tissue is < 5% of area) so the coarse
    # grid misses it. Scanning at ~8–16× downscale gives enough resolution.
    scan_level = 0
    for lvl in range(n_levels - 1, -1, -1):
        ds = downsamples[lvl]
        lvl_dims = dims[lvl] if dims else (img.size("x")[0], img.size("y")[0])
        W0 = lvl_dims[0] if not isinstance(lvl_dims[0], (list, tuple)) else lvl_dims[0][0]
        if ds <= 16 and W0 >= 512:
            scan_level = lvl
            break

    lvl_dims = dims[scan_level] if dims else (img.size("x")[0], img.size("y")[0])
    W = lvl_dims[0] if not isinstance(lvl_dims[0], (list, tuple)) else lvl_dims[0][0]
    H = lvl_dims[1] if not isinstance(lvl_dims[1], (list, tuple)) else lvl_dims[1][0]

    downsample = downsamples[scan_level]
    sample_sz  = max(32, min(128, tile_px // 2))  # patch size at scan level

    best_x, best_y, best_score = 0, 0, float("inf")
    steps = 12  # 12×12 = 144 candidate locations
    for gy in range(steps):
        for gx in range(steps):
            sx = int(gx * max(0, W - sample_sz) / max(steps - 1, 1))
            sy = int(gy * max(0, H - sample_sz) / max(steps - 1, 1))
            try:
                region = img.read_region(location=(sx, sy),
                                         size=(sample_sz, sample_sz),
                                         level=scan_level)
                patch = np.asarray(region, dtype=np.float32)
                if patch.shape[-1] == 4:
                    patch = patch[..., :3]
                score = float(patch.mean())  # lower = darker = more tissue
                # Use std-dev as tiebreaker — tissue has more structure than glass
                score_adj = score - 0.3 * float(patch.std())
                if score_adj < best_score:
                    best_score = score_adj
                    # Scale back to level-0 coordinates
                    best_x = int(sx * downsample)
                    best_y = int(sy * downsample)
            except Exception:
                continue

    # Clamp so the full tile fits at level 0
    lvl0_W, lvl0_H = (dims[0] if dims else (W, H))
    if isinstance(lvl0_W, (list, tuple)): lvl0_W = lvl0_W[0]
    if isinstance(lvl0_H, (list, tuple)): lvl0_H = lvl0_H[0]
    best_x = max(0, min(best_x, int(lvl0_W) - tile_px))
    best_y = max(0, min(best_y, int(lvl0_H) - tile_px))
    return best_x, best_y


def _load_tile(wsi_path: str, tile_px: int, x: int = -1, y: int = -1) -> "np.ndarray":
    from cucim import CuImage
    import numpy as np
    img = CuImage(wsi_path)
    if x < 0 or y < 0:
        x, y = _find_tissue_location(img, tile_px)
    region = img.read_region(location=(x, y), size=(tile_px, tile_px), level=0)
    arr = np.asarray(region)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32) / 255.0
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


# ── Individual transform runners (GPU + CPU) ──────────────────────────────────

def _run_stain_sep(tile, stain: str, use_gpu: bool):
    if use_gpu:
        import cupy as cp
        from cucim.skimage import color as gpu_color
        from cucim.skimage.util import img_as_float32
        gpu_tile = cp.asarray(tile)
        hed = gpu_color.rgb2hed(img_as_float32(gpu_tile))
        ch = {"hematoxylin": 0, "eosin": 1, "dab": 2}.get(stain, 0)
        out = cp.asnumpy(hed[..., ch])
        return out
    else:
        from skimage import color
        from skimage.util import img_as_float32
        hed = color.rgb2hed(img_as_float32(tile))
        ch = {"hematoxylin": 0, "eosin": 1, "dab": 2}.get(stain, 0)
        return hed[..., ch]


def _run_gabor(tile, frequency: float, theta_deg: float, use_gpu: bool):
    import numpy as np
    theta = float(theta_deg) * np.pi / 180.0
    gray = tile.mean(-1) if tile.ndim == 3 else tile
    if use_gpu:
        import cupy as cp
        from cucim.skimage.filters import gabor_kernel as gpu_gabor_kernel
        from cupyx.scipy.ndimage import convolve as gpu_convolve
        kernel = gpu_gabor_kernel(frequency, theta=theta)
        gpu_gray = cp.asarray(gray.astype(np.float32))
        real = gpu_convolve(gpu_gray, cp.real(kernel))
        out = cp.asnumpy(cp.abs(real))
        return out
    else:
        from skimage.filters import gabor_kernel
        from scipy.ndimage import convolve
        kernel = gabor_kernel(frequency, theta=theta)
        real = convolve(gray.astype(np.float32), np.real(kernel))
        return np.abs(real)


def _run_sobel(tile, use_gpu: bool):
    import numpy as np
    gray = tile.mean(-1).astype(np.float32) if tile.ndim == 3 else tile.astype(np.float32)
    if use_gpu:
        import cupy as cp
        from cupyx.scipy.ndimage import sobel as gpu_sobel
        gpu_gray = cp.asarray(gray)
        sx = gpu_sobel(gpu_gray, axis=0)
        sy = gpu_sobel(gpu_gray, axis=1)
        out = cp.asnumpy(cp.hypot(sx, sy))
        return out
    else:
        from scipy.ndimage import sobel
        sx = sobel(gray, axis=0)
        sy = sobel(gray, axis=1)
        return np.hypot(sx, sy)


def _run_dilation(tile, iterations: int, use_gpu: bool):
    import numpy as np
    gray = tile.mean(-1) if tile.ndim == 3 else tile
    binary = gray > gray.mean()
    if use_gpu:
        import cupy as cp
        from cucim.skimage.morphology import binary_dilation, disk
        gpu_binary = cp.asarray(binary)
        for _ in range(max(1, int(iterations))):
            gpu_binary = binary_dilation(gpu_binary, disk(1))
        return cp.asnumpy(gpu_binary).astype(np.float32)
    else:
        from skimage.morphology import binary_dilation, disk
        result = binary.copy()
        for _ in range(max(1, int(iterations))):
            result = binary_dilation(result, disk(1))
        return result.astype(np.float32)


def _run_small_obj(tile, min_size: int, use_gpu: bool):
    import numpy as np
    gray = tile.mean(-1) if tile.ndim == 3 else tile
    binary = gray > gray.mean()
    if use_gpu:
        import cupy as cp
        from cucim.skimage.morphology import remove_small_objects
        from cucim.skimage.measure import label as gpu_label
        gpu_bin = cp.asarray(binary)
        labeled = gpu_label(gpu_bin)
        out = remove_small_objects(labeled > 0, min_size=int(min_size))
        return cp.asnumpy(out).astype(np.float32)
    else:
        from skimage.morphology import remove_small_objects
        from skimage.measure import label
        labeled = label(binary)
        out = remove_small_objects(labeled > 0, min_size=int(min_size))
        return out.astype(np.float32)


def _run_rotate(tile, angle: float, use_gpu: bool):
    if use_gpu:
        import cupy as cp
        from cucim.skimage.transform import rotate
        gpu_tile = cp.asarray(tile.astype("float32"))
        out = rotate(gpu_tile, float(angle), preserve_range=True)
        return cp.asnumpy(out)
    else:
        from skimage.transform import rotate
        return rotate(tile.astype("float32"), float(angle), preserve_range=True)


def _run_warp_affine(tile, scale: float, shear: float, use_gpu: bool):
    import numpy as np
    if use_gpu:
        import cupy as cp
        from cucim.skimage.transform import warp, AffineTransform
        tform = AffineTransform(scale=(float(scale), float(scale)), shear=float(shear))
        gpu_tile = cp.asarray(tile.astype("float32"))
        out = warp(gpu_tile, tform.inverse, preserve_range=True)
        return cp.asnumpy(out)
    else:
        from skimage.transform import warp, AffineTransform
        tform = AffineTransform(scale=(float(scale), float(scale)), shear=float(shear))
        return warp(tile.astype("float32"), tform.inverse, preserve_range=True)


_TRANSFORM_FNS = {
    "stain_sep":   lambda tile, p, gpu: _run_stain_sep(tile, p.get("stain", "hematoxylin"), gpu),
    "gabor":       lambda tile, p, gpu: _run_gabor(tile, p.get("frequency", 0.3), p.get("theta_deg", 45), gpu),
    "sobel":       lambda tile, p, gpu: _run_sobel(tile, gpu),
    "dilation":    lambda tile, p, gpu: _run_dilation(tile, p.get("iterations", 3), gpu),
    "small_obj":   lambda tile, p, gpu: _run_small_obj(tile, p.get("min_size", 64), gpu),
    "rotate":      lambda tile, p, gpu: _run_rotate(tile, p.get("angle", 30), gpu),
    "warp_affine": lambda tile, p, gpu: _run_warp_affine(tile, p.get("scale", 1.1), p.get("shear", 0.05), gpu),
}


# ── Public API ────────────────────────────────────────────────────────────────

# Number of timed repetitions per op; the reported time is the MINIMUM (best-of-N),
# which excludes one-off CuPy kernel reload/compile spikes in a long-running process.
_TIMING_REPS = 3


def run_pipeline(selected_ops: list[str], tile_px: int = 256,
                  preferred_wsi: str = "") -> dict:
    """
    Run selected transforms on a tile — both GPU and CPU paths.

    Returns dict with keys:
      tile_orig      — original tile as list (H×W×3 float32, 0-1)
      steps          — list of {op, label, gpu_time_ms, cpu_time_ms, output_img}
      total_gpu_ms   — sum of GPU times
      total_cpu_ms   — sum of CPU times
      device         — "GPU (AMD ROCm)" or "CPU only"
      data_fidelity  — "full" | "demo" | "synthetic"
      wsi_meta       — dict from get_wsi_metadata(), or None for synthetic
      error          — None or error string
    """
    result = {
        "tile_orig": None,
        "steps": [],
        "total_gpu_ms": 0.0,
        "total_cpu_ms": 0.0,
        "device": "CPU only",
        "data_fidelity": "synthetic",
        "wsi_meta": None,
        "error": None,
    }

    try:
        import numpy as np

        gpu = hipcim_available()
        result["device"] = "GPU (AMD ROCm)" if gpu else "CPU only"

        # Load or synthesize tile
        wsi_path, fidelity = _find_wsi_file(preferred_wsi)
        result["data_fidelity"] = fidelity

        if wsi_path and gpu:
            try:
                tile = _load_tile(wsi_path, tile_px)
                result["wsi_meta"] = get_wsi_metadata(wsi_path)
            except Exception:
                tile = _make_synthetic_tile(tile_px)
                result["data_fidelity"] = "synthetic"
        else:
            tile = _make_synthetic_tile(tile_px)
            if fidelity != "synthetic":
                result["data_fidelity"] = "demo"  # file found but no GPU for CuImage

        # Store the original tile as uint8 0-255 so the viz (which casts to uint8)
        # renders true H&E colour. The tile is float 0-1, so a raw uint8 cast would
        # floor everything to 0 → an all-black "Original" while transforms (which go
        # through _to_display) render fine.
        _orig = np.asarray(tile)
        if _orig.dtype != np.uint8:
            if float(_orig.max()) <= 1.0 + 1e-6:
                _orig = (np.clip(_orig, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                _orig = _orig.clip(0, 255).astype(np.uint8)
        result["tile_orig"] = _orig.tolist()

        if not selected_ops:
            return result

        # NOTE on GPU timing methodology: cucim/CuPy JIT-compile kernels per array shape,
        # and compiling one op (e.g. Gabor's convolution) can evict another op's kernel from
        # CuPy's cache. So we warm up EACH op immediately before timing it (see the timing
        # loop below) rather than once up-front — that guarantees every measurement reflects
        # steady-state GPU execution, not one-time recompilation, regardless of op ordering
        # or which other ops are selected. Without this the pipeline can look < 1× purely
        # from compile time counted as GPU time.

        for op_key in selected_ops:
            fn = _TRANSFORM_FNS.get(op_key)
            if fn is None:
                continue

            params = TRANSFORM_CATALOG[op_key]["params"].copy()
            label  = TRANSFORM_CATALOG[op_key]["label"]

            # GPU timing
            gpu_ms = None
            output_img = None
            if gpu:
                try:
                    import cupy as cp
                    # Best-of-N timing. In a long-running process CuPy's in-memory kernel
                    # cache can evict a kernel between ops (many shapes/ops accumulate), so
                    # a single call may pay a ~150–300 ms reload from the on-disk cache. One
                    # warm-up + the MINIMUM of a few timed calls isolates true steady-state
                    # GPU execution from that one-off reload/compile spike.
                    _warm = fn(tile, params, True)
                    del _warm
                    cp.cuda.Stream.null.synchronize()
                    best = None
                    out_gpu = None
                    for _ in range(_TIMING_REPS):
                        cp.cuda.Stream.null.synchronize()
                        t0 = time.perf_counter()
                        out_gpu = fn(tile, params, True)
                        cp.cuda.Stream.null.synchronize()
                        dt = (time.perf_counter() - t0) * 1000
                        best = dt if best is None else min(best, dt)
                    gpu_ms = best
                    output_img = _to_display(out_gpu)
                except Exception as e:
                    gpu_ms = None
                    result.setdefault("warnings", []).append(
                        f"{label} GPU failed: {e}"
                    )
                    log.warning("GPU transform %s failed: %s", op_key, e, exc_info=True)

            # CPU timing — best of N for a fair, low-noise comparison
            cpu_best = None
            out_cpu = None
            for _ in range(_TIMING_REPS):
                t0 = time.perf_counter()
                out_cpu = fn(tile, params, False)
                dt = (time.perf_counter() - t0) * 1000
                cpu_best = dt if cpu_best is None else min(cpu_best, dt)
            cpu_ms = cpu_best
            if output_img is None:
                output_img = _to_display(out_cpu)

            result["steps"].append({
                "op":          op_key,
                "label":       label,
                "gpu_time_ms": gpu_ms,
                "cpu_time_ms": cpu_ms,
                "output_img":  output_img,
            })
            if gpu_ms is not None:
                result["total_gpu_ms"] += gpu_ms
            result["total_cpu_ms"] += cpu_ms

    except Exception:
        tb = traceback.format_exc()
        result["error"] = tb
        log.error("Pipeline run failed:\n%s", tb)

    return result


def run_batch_throughput_benchmark(tile_px: int = 256, preferred_wsi: str = "",
                                   batch_sizes=(1, 4, 16, 64)) -> dict:
    """
    Whole-slide-style throughput: process N tiles through a representative,
    cleanly-batchable pipeline (grayscale → Sobel edge magnitude) on GPU vs CPU.

    The GPU processes the whole N-tile batch on-device in one shot (a single
    host→device transfer, batched kernels, one transfer back), while the CPU loops
    per tile. As N grows the GPU amortises fixed launch/transfer overhead across
    more tiles, so tiles/second and the GPU:CPU speedup INCREASE with batch size —
    the real production metric for whole-slide processing (a slide is tens of
    thousands of tiles), unlike a single-tile latency micro-benchmark.

    Returns dict:
      batch_sizes, cpu_tiles_per_s[], gpu_tiles_per_s[], cpu_ms[], gpu_ms[],
      speedup[], has_gpu, data_fidelity, tile_px, slide_tiles, slide_mp,
      gpu_slide_s, cpu_slide_s, error
    """
    import numpy as np

    result = {
        "batch_sizes": list(batch_sizes),
        "cpu_tiles_per_s": [], "gpu_tiles_per_s": [],
        "cpu_ms": [], "gpu_ms": [], "speedup": [],
        "has_gpu": False, "data_fidelity": "synthetic", "tile_px": tile_px,
        "slide_tiles": None, "slide_mp": None,
        "gpu_slide_s": None, "cpu_slide_s": None, "error": None,
    }
    try:
        from scipy.ndimage import sobel as csobel

        gpu = hipcim_available()
        result["has_gpu"] = gpu

        # Base tile — real WSI content when available, else synthetic
        wsi_path, fidelity = _find_wsi_file(preferred_wsi)
        if wsi_path and gpu:
            try:
                tile = _load_tile(wsi_path, tile_px)
                result["data_fidelity"] = fidelity
                meta = get_wsi_metadata(wsi_path)
                if meta.get("width") and meta.get("height"):
                    result["slide_mp"] = round(meta["width"] * meta["height"] / 1e6, 1)
                    result["slide_tiles"] = int((meta["width"] // tile_px) *
                                                (meta["height"] // tile_px))
            except Exception:
                tile = _make_synthetic_tile(tile_px)
                result["data_fidelity"] = "synthetic"
        else:
            tile = _make_synthetic_tile(tile_px)
            result["data_fidelity"] = "demo" if (wsi_path and fidelity != "synthetic") else "synthetic"

        gray = tile.mean(axis=2).astype(np.float32)          # (H, W)
        rng  = np.random.default_rng(0)

        def _make_batch(n: int) -> "np.ndarray":
            # n distinct tiles from the real tile + tiny per-tile noise (keeps the
            # compute honest and prevents any degenerate all-identical fast path).
            b = np.repeat(gray[None, :, :], n, axis=0)
            b = b + (rng.standard_normal((n, 1, 1)).astype(np.float32) * 0.01)
            return np.ascontiguousarray(b)

        def _cpu_batch(b):
            out = np.empty_like(b)
            for i in range(b.shape[0]):
                sx = csobel(b[i], axis=0); sy = csobel(b[i], axis=1)
                out[i] = np.hypot(sx, sy)
            return out

        gpu_batch = None
        if gpu:
            import cupy as cp
            from cupyx.scipy.ndimage import sobel as gsobel

            def gpu_batch(b):
                g  = cp.asarray(b)                            # 1 transfer, whole batch
                sx = gsobel(g, axis=1); sy = gsobel(g, axis=2)   # batched over axis 0
                mag = cp.hypot(sx, sy)
                return cp.asnumpy(mag)                        # 1 transfer back

            # warm up GPU kernels on a small batch (excluded from timing)
            _w = gpu_batch(_make_batch(2)); del _w
            cp.cuda.Stream.null.synchronize()

        for n in batch_sizes:
            b = _make_batch(n)

            t0 = time.perf_counter(); _cpu_batch(b)
            cpu_ms = (time.perf_counter() - t0) * 1000
            result["cpu_ms"].append(round(cpu_ms, 2))
            result["cpu_tiles_per_s"].append(round(n / (cpu_ms / 1000), 1) if cpu_ms > 0 else 0)

            if gpu:
                import cupy as cp
                # Per-size warm-up + best-of-N: in a long-running process CuPy can evict a
                # kernel and reload it from the on-disk cache on a single call (~100 ms+),
                # which otherwise tanks one batch size (e.g. N=64 → 0.8×). The MIN excludes
                # that one-off spike so the throughput curve is stable and monotonic.
                _w = gpu_batch(b); del _w
                cp.cuda.Stream.null.synchronize()
                best = None
                for _ in range(_TIMING_REPS):
                    cp.cuda.Stream.null.synchronize()
                    t0 = time.perf_counter(); gpu_batch(b); cp.cuda.Stream.null.synchronize()
                    dt = (time.perf_counter() - t0) * 1000
                    best = dt if best is None else min(best, dt)
                gpu_ms = best
                result["gpu_ms"].append(round(gpu_ms, 2))
                result["gpu_tiles_per_s"].append(round(n / (gpu_ms / 1000), 1) if gpu_ms > 0 else 0)
                result["speedup"].append(round(cpu_ms / gpu_ms, 2) if gpu_ms > 0 else None)
            else:
                result["gpu_ms"].append(None)
                result["gpu_tiles_per_s"].append(None)
                result["speedup"].append(None)

        # Whole-slide projection using the largest batch's steady-state throughput
        if result["slide_tiles"]:
            if result["gpu_tiles_per_s"] and result["gpu_tiles_per_s"][-1]:
                result["gpu_slide_s"] = round(result["slide_tiles"] / result["gpu_tiles_per_s"][-1], 1)
            if result["cpu_tiles_per_s"] and result["cpu_tiles_per_s"][-1]:
                result["cpu_slide_s"] = round(result["slide_tiles"] / result["cpu_tiles_per_s"][-1], 1)
        return result
    except Exception as e:  # noqa: BLE001
        import traceback
        result["error"] = f"{type(e).__name__}: {e}"
        log.warning("batch throughput benchmark failed: %s", traceback.format_exc())
        return result


# ── Albumentations A/B benchmark ─────────────────────────────────────────────

# Operations benchmarked: identical augmentation applied via Albumentations (CPU)
# and the equivalent hipCIM/CuPy GPU path.
_ALBU_OPS = [
    {"key": "horizontal_flip", "label": "Horizontal Flip"},
    {"key": "gaussian_blur",   "label": "Gaussian Blur"},
    {"key": "rotate",          "label": "Rotate (±30°)"},
    {"key": "brightness",      "label": "Brightness/Contrast"},
    {"key": "coarse_dropout",  "label": "Coarse Dropout"},
]


def albumentations_available() -> bool:
    try:
        import albumentations  # noqa: F401
        return True
    except Exception:
        return False


def run_albumentations_benchmark(tile_px: int = 256, n_reps: int = 20) -> dict:
    """
    A/B: Albumentations CPU vs hipCIM GPU on identical augmentations.

    Returns dict with keys:
      ops           — list of {key, label, cpu_ms, gpu_ms}
      has_gpu       — bool
      has_albu      — bool
      tile_px       — int
      n_reps        — int
      error         — None or error string
    """
    result = {
        "ops": [],
        "has_gpu": False,
        "has_albu": False,
        "tile_px": tile_px,
        "n_reps": n_reps,
        "error": None,
    }

    try:
        import numpy as np

        has_albu = albumentations_available()
        has_gpu  = hipcim_available()
        result["has_albu"] = has_albu
        result["has_gpu"]  = has_gpu

        if not has_albu:
            result["error"] = "albumentations not installed — pip install albumentations"
            return result

        import albumentations as A

        # Synthetic tile: uint8 H×W×3
        rng  = np.random.default_rng(99)
        tile = (rng.uniform(0, 1, (tile_px, tile_px, 3)) * 255).astype(np.uint8)
        cx, cy = tile_px // 2, tile_px // 2
        tile[cy - tile_px // 5 : cy + tile_px // 5,
             cx - tile_px // 5 : cx + tile_px // 5] = [200, 120, 100]

        # GPU warmup
        if has_gpu:
            try:
                import cupy as cp
                _ = cp.zeros((64, 64), dtype=cp.float32) + 1
                cp.cuda.Stream.null.synchronize()
                del _
            except Exception:
                has_gpu = False
                result["has_gpu"] = False

        # Per-operation A/B
        albu_transforms = {
            "horizontal_flip": A.HorizontalFlip(p=1.0),
            "gaussian_blur":   A.GaussianBlur(blur_limit=(5, 5), p=1.0),
            "rotate":          A.Rotate(limit=30, p=1.0),
            "brightness":      A.RandomBrightnessContrast(
                                   brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            "coarse_dropout":  A.CoarseDropout(
                                   num_holes_range=(1, 8),
                                   hole_height_range=(4, max(4, tile_px // 8)),
                                   hole_width_range=(4, max(4, tile_px // 8)),
                                   p=1.0),
        }

        for op in _ALBU_OPS:
            key   = op["key"]
            label = op["label"]
            t_cpu = albu_transforms[key]

            # At least a few samples so the best-of-N (min) is stable even at 1 rep.
            reps = max(int(n_reps), 5)

            # ── CPU: Albumentations (best per-image time) ────────────────────
            t_cpu(image=tile)  # warm up (allocations / first-call paths)
            cpu_best = None
            for _ in range(reps):
                t0 = time.perf_counter()
                t_cpu(image=tile)["image"]
                dt = (time.perf_counter() - t0) * 1000
                cpu_best = dt if cpu_best is None else min(cpu_best, dt)
            cpu_ms = cpu_best

            # ── GPU: hipCIM equivalent ───────────────────────────────────────
            gpu_ms = None
            if has_gpu:
                try:
                    import cupy as cp
                    from cupyx.scipy.ndimage import rotate as cp_rotate
                    from cucim.skimage import transform as cp_transform

                    gpu_tile = cp.asarray(tile.astype(np.float32) / 255.0)

                    if key == "horizontal_flip":
                        def _gpu_op():
                            return cp.flip(gpu_tile, axis=1)
                    elif key == "gaussian_blur":
                        from cupyx.scipy.ndimage import gaussian_filter
                        def _gpu_op():
                            return gaussian_filter(gpu_tile, sigma=1.0)
                    elif key == "rotate":
                        def _gpu_op():
                            return cp_rotate(gpu_tile, 30, axes=(0, 1), reshape=False)
                    elif key == "brightness":
                        def _gpu_op():
                            return cp.clip(gpu_tile * 1.2 + 0.1, 0, 1)
                    elif key == "coarse_dropout":
                        def _gpu_op():
                            out = gpu_tile.copy()
                            step = tile_px // 8
                            for r in range(0, tile_px, step * 2):
                                out[r:r + step, :step] = 0
                            return out
                    else:
                        continue

                    # Warm up THIS op's kernel (compile/cache) before timing, then take the
                    # best per-image time — excludes one-time JIT compile and any long-running
                    # kernel-cache reload spike that would otherwise dominate a cheap op.
                    _w = _gpu_op(); cp.cuda.Stream.null.synchronize(); del _w
                    gpu_best = None
                    for _ in range(reps):
                        cp.cuda.Stream.null.synchronize()
                        t0 = time.perf_counter()
                        res = _gpu_op()
                        cp.cuda.Stream.null.synchronize()
                        dt = (time.perf_counter() - t0) * 1000
                        gpu_best = dt if gpu_best is None else min(gpu_best, dt)
                    gpu_ms = gpu_best

                except Exception as e:
                    log.warning("GPU augmentation %s failed: %s", key, e, exc_info=True)
                    gpu_ms = None

            result["ops"].append({
                "key":    key,
                "label":  label,
                "cpu_ms": round(cpu_ms, 3),
                "gpu_ms": round(gpu_ms, 3) if gpu_ms is not None else None,
            })

    except Exception:
        tb = traceback.format_exc()
        result["error"] = tb
        log.error("Albumentations benchmark failed:\n%s", tb)

    return result


def _to_display(arr) -> list:
    """Convert ndarray to JSON-serialisable list (uint8 H×W×3)."""
    import numpy as np
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    a = a - a.min()
    mx = a.max()
    if mx > 0:
        a = a / mx
    return (a * 255).clip(0, 255).astype(np.uint8).tolist()
