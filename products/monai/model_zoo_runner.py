# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI Model Zoo runner — pure computation, no UI imports (AMD Life Science 26.08).

Runs inference for the five AMD Life Science 26.08 inference-validated MONAI Bundle
models. Each bundle ships an AMD ROCm overlay (inference_rocm.json / .yaml)
applying channels-last 3D memory format, BF16 autocast, and device-aware
checkpoint loading — without modifying model weights.

Tiered execution (mirrors products/monai/foundation_runner.py + data_manager):
  1. real bundle    — a downloaded MONAI bundle dir with real weights is present
                      → build the bundle's network, load weights, run inference
  2. real weights   — a bare model.pt checkpoint is present → load (strict=False)
  3. synthetic      — no weights → representative network on a synthetic volume

model_zoo_viz.py and model_zoo_layout.py stay I/O-free / UI-only.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable

import config

import numpy as np

log = logging.getLogger(__name__)

# ── Paths (shared with data_manager.py tiering) ──────────────────────────────
_SCRATCH_MODELS = config.SCRATCH_ROOT / "demo/models"
_ZOO_DIR        = Path("demo/model_zoo_models")          # monai.bundle download dest
_LOCAL_MODELS   = Path("demo/custom_trained")
_REF_JSON       = Path(__file__).parent / "reference_benchmarks.json"
# Precomputed, colored, per-bundle segmentation overlays (real weights, real preprocessing),
# generated OFFLINE by model_zoo_precompute.py. The live run measures real latency on-GPU;
# the picture shown is this bundle's own precomputed output — see products/monai/MODEL_ZOO.md.
_OVERLAY_DIR    = Path("demo/model_zoo_overlays")


def load_precomputed_overlay(bundle_key: str) -> dict | None:
    """Return the cached overlay payload for a bundle, or None if not precomputed.

    Payload keys: ct_url/overlay_url (paths under /assets, current format) or the legacy
    ct_png/overlay_png (inlined base64), plus n_structures (int), slice_desc (str),
    ct_name (str), built_at (iso), source ("real_bundle"|...).
    Never fabricated — absence just means the demo falls back to the grayscale CT slice.
    """
    import json
    f = _OVERLAY_DIR / f"{bundle_key}.json"
    try:
        if f.is_file():
            data = json.loads(f.read_text())
            # Accept either form: URL-referenced assets (current) or inlined base64 (older
            # payloads still on a node that has not been regenerated).
            if data.get("ok") and (data.get("overlay_url") or data.get("overlay_png")):
                return data
    except Exception as exc:                                      # noqa: BLE001
        log.warning("Model Zoo overlay load failed [%s]: %s", bundle_key, exc)
    return None


# ── Bundle registry ───────────────────────────────────────────────────────────
# Each entry describes the AMD Life Science 26.08 validated bundle plus the representative
# network used for the live/synthetic tier and the reference-benchmark key.
BUNDLES: dict[str, dict] = {
    "vista3d": {
        "bundle":   "vista3d",
        "title":    "VISTA-3D — Multi-Organ Segmentation",
        "task":     "Foundation CT segmentation, 130+ anatomical structures",
        "arch":     "swin_unetr",
        "out_channels": 132,
        "roi":      (96, 96, 96),
        "promptable": True,   # VISTA-3D needs point/class prompts — a plain forward is
                              # meaningless (~0.3 ms), so time the representative proxy instead
        "ref_key":  "mz_vista3d",
        "overlay":  ["channels-last 3D", "BF16 AMP", "device-aware ckpt"],
    },
    "swin_unetr_btcv": {
        "bundle":   "swin_unetr_btcv_segmentation",
        "title":    "Swin UNETR — 13-Organ Abdominal CT (BTCV)",
        "task":     "Multi-organ abdominal CT segmentation",
        "arch":     "swin_unetr",
        "out_channels": 14,
        "roi":      (96, 96, 96),
        "ref_key":  "mz_swin_unetr_btcv",
        "overlay":  ["channels-last 3D", "BF16 AMP", "SwinUNETR SDPA"],
    },
    "wholebody_ct": {
        "bundle":   "wholeBody_ct_segmentation",
        "title":    "SegResNet — Whole-Body CT (104 structures)",
        "task":     "Whole-body CT structure segmentation",
        "arch":     "segresnet",
        "out_channels": 105,
        "roi":      (96, 96, 96),
        "ref_key":  "mz_wholebody_ct",
        "overlay":  ["channels-last 3D", "BF16 AMP", "device-aware ckpt"],
    },
    "spleen_deepedit": {
        "bundle":   "spleen_deepedit_annotation",
        "title":    "DeepEdit — Interactive Spleen Segmentation",
        "task":     "Interactive/auto spleen segmentation (DynUNet)",
        "arch":     "dynunet",
        "in_channels": 3,          # image + 2 click channels (DeepEdit)
        "out_channels": 2,
        "roi":      (128, 128, 128),
        "ref_key":  "mz_spleen_deepedit",
        "overlay":  ["channels-last 3D", "BF16 AMP", "DynUNet GEMM ConvTranspose3d"],
    },
    "pancreas_dints": {
        "bundle":   "pancreas_ct_dints_segmentation",
        "title":    "DiNTS — Pancreas & Tumor Segmentation",
        "task":     "Pancreas + tumor CT segmentation (searched architecture)",
        "arch":     "unet",        # DiNTS is NAS-derived; UNet proxy for the live tier
        "out_channels": 3,
        "roi":      (96, 96, 96),
        "ref_key":  "mz_pancreas_dints",
        "overlay":  ["channels-last 3D", "BF16 AMP", "device-aware ckpt"],
    },
}


def _load_reference() -> dict:
    try:
        return json.loads(_REF_JSON.read_text())
    except Exception:
        return {}


def _resolve_bundle(cfg: dict) -> tuple[str, Path | None]:
    """
    Tiered lookup. Returns (fidelity, weights_path):
      fidelity ∈ {"full", "demo", "synthetic"}.
    """
    name = cfg["bundle"]
    candidates = [
        ("full", _SCRATCH_MODELS / name / "models" / "model.pt"),
        ("full", _ZOO_DIR / name / "models" / "model.pt"),
        ("demo", _LOCAL_MODELS / name / "models" / "model.pt"),
    ]
    for fidelity, p in candidates:
        if p.exists():
            return fidelity, p
    return "synthetic", None


def _device_str(device) -> str:
    return "GPU (ROCm)" if str(device) != "cpu" else "CPU"


# ── Real-weight download (monai.bundle.download → HuggingFace/monaihosting) ────
_MZDL_LOCK = threading.Lock()
# Warm caches for the repeat-click path. Both hold eval-only, never-mutated objects that
# are identical run to run, so reusing them is safe and removes ~485 ms of the ~600 ms a
# warm click used to spend rebuilding state it already had. Bounded by the bundle count.
_MODEL_CACHE: dict[str, tuple] = {}          # bundle_key       -> (model, used_bundle_net)
_CT_CACHE:    dict[tuple, tuple] = {}        # (roi, in_channels) -> (volume, ct_name)

# Cap the model cache. Retaining every bundle's network is what the cache was originally
# for, but with all five bundles carrying real weights that is five large 3-D nets held at
# once — enough to get the container OOM-killed (exit 137) on a RAM-constrained node, which
# is exactly what happened while warming spleen_deepedit on a box with ~4 GB free.
# Rebuilding an evicted network costs ~150 ms (measured), while MIOpen's compiled kernels
# are cached per-process and survive eviction, so the expensive part of warming is kept.
_MODEL_CACHE_MAX = int(os.environ.get("ROCMLS_MZ_MODEL_CACHE", "2") or 2)


def _cache_model(bundle_key: str, entry: tuple) -> None:
    """Insert into the model cache, evicting oldest-first to stay within the cap."""
    _MODEL_CACHE[bundle_key] = entry
    while len(_MODEL_CACHE) > max(1, _MODEL_CACHE_MAX):
        oldest = next(iter(_MODEL_CACHE))
        _MODEL_CACHE.pop(oldest, None)
        log.debug("Model Zoo: evicted cached network [%s]", oldest)
    _free_memory()


def _free_memory() -> None:
    """Release freed tensors promptly — matters on nodes with little headroom."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                            # noqa: BLE001
        pass

_MZDL: dict = {"phase": "idle", "key": "", "bundle": "", "msg": "", "started": 0.0}


def bundle_weights_present(bundle_key: str) -> bool:
    """True if real/demo weights for this bundle are already on disk."""
    cfg = BUNDLES.get(bundle_key)
    if not cfg:
        return False
    fidelity, _ = _resolve_bundle(cfg)
    return fidelity in ("full", "demo")


def get_bundle_download_state() -> dict:
    with _MZDL_LOCK:
        d = dict(_MZDL)
    d["elapsed"] = (time.time() - d["started"]) if d.get("started") else 0.0
    return d


def _mzdl_worker(bundle_key: str, bundle_name: str) -> None:
    try:
        from monai.bundle import download
        _ZOO_DIR.mkdir(parents=True, exist_ok=True)
        download(name=bundle_name, bundle_dir=str(_ZOO_DIR), progress=False)
        with _MZDL_LOCK:
            _MZDL["phase"] = "done"
    except Exception as e:  # noqa: BLE001 — surface any failure to the UI
        with _MZDL_LOCK:
            _MZDL["phase"] = "error"
            _MZDL["msg"] = f"{type(e).__name__}: {e}"[:200]


def start_bundle_download(bundle_key: str) -> str:
    """Download a bundle's real weights in a daemon thread. Returns the bundle name."""
    cfg = BUNDLES.get(bundle_key)
    if not cfg:
        return ""
    with _MZDL_LOCK:
        if _MZDL["phase"] == "running":
            return _MZDL["bundle"]
        _MZDL.update(phase="running", key=bundle_key, bundle=cfg["bundle"],
                     msg="", started=time.time())
    threading.Thread(target=_mzdl_worker, args=(bundle_key, cfg["bundle"]),
                     name="mz-bundle-download", daemon=True).start()
    return cfg["bundle"]


def _build_network(cfg: dict, device):
    """Construct the representative MONAI network for a bundle's live/synthetic tier."""
    arch = cfg["arch"]
    in_ch = cfg.get("in_channels", 1)
    out_ch = cfg["out_channels"]
    if arch == "swin_unetr":
        from monai.networks.nets import SwinUNETR
        # MONAI >= 1.5/1.6 removed the `img_size` argument (size is inferred); older
        # MONAI still requires it. Try the current signature first, then fall back.
        try:
            return SwinUNETR(in_channels=in_ch, out_channels=out_ch, feature_size=48,
                             use_checkpoint=False, spatial_dims=3).to(device)
        except TypeError:
            return SwinUNETR(img_size=cfg["roi"], in_channels=in_ch, out_channels=out_ch,
                             feature_size=48, use_checkpoint=False).to(device)
    if arch == "segresnet":
        from monai.networks.nets import SegResNet
        return SegResNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch,
                         init_filters=16, blocks_down=(1, 2, 2, 4),
                         blocks_up=(1, 1, 1)).to(device)
    if arch == "dynunet":
        from monai.networks.nets import DynUNet
        return DynUNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch,
                       kernel_size=(3, 3, 3, 3), strides=(1, 2, 2, 2),
                       upsample_kernel_size=(2, 2, 2), res_block=True).to(device)
    # default: plain 3D UNet (DiNTS proxy)
    from monai.networks.nets import UNet
    return UNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
                num_res_units=2, norm="batch").to(device)


def _build_bundle_network(cfg: dict, device):
    """
    Instantiate the bundle's EXACT network from its downloaded monai.bundle config and
    load the full checkpoint (strict) → real inference. Returns (net, True) on success,
    else (None, False) so the caller falls back to the representative proxy network.
    """
    import torch
    name = cfg["bundle"]
    for base in (_SCRATCH_MODELS / name, _ZOO_DIR / name):
        cfgdir   = base / "configs"
        model_pt = base / "models" / "model.pt"
        if not (cfgdir.exists() and model_pt.exists()):
            continue
        inf = next((cfgdir / c for c in ("inference.json", "inference.yaml", "inference.yml")
                    if (cfgdir / c).exists()), None)
        if inf is None:
            continue
        try:
            from monai.bundle import ConfigParser
            parser = ConfigParser()
            parser.read_config(str(inf))
            meta = cfgdir / "metadata.json"
            if meta.exists():
                parser.read_meta(str(meta))
            net = None
            for netkey in ("network_def", "network"):
                try:
                    net = parser.get_parsed_content(netkey, instantiate=True)
                except Exception as e:
                    # Model-zoo bundles were authored for older MONAI; SwinUNETR dropped
                    # the `img_size` arg in 1.5/1.6. Strip it from the config node and retry.
                    if "img_size" in str(e):
                        try:
                            node = parser[netkey]
                            if isinstance(node, dict):
                                node.pop("img_size", None)
                                parser[netkey] = node
                                net = parser.get_parsed_content(netkey, instantiate=True)
                        except Exception:
                            net = None
                    else:
                        net = None
                if net is not None:
                    break
            if net is None:
                continue
            net = net.to(device)
            ckpt  = torch.load(str(model_pt), map_location=device)
            state = ckpt
            if isinstance(ckpt, dict):
                state = ckpt.get("model") or ckpt.get("state_dict") or ckpt
            net.load_state_dict(state, strict=True)
            net.eval()
            log.info("Model Zoo [%s]: using real bundle network from %s", name, inf)
            return net, True
        except Exception as e:  # noqa: BLE001
            log.warning("Model Zoo [%s] real bundle-net build failed: %s", name, e)
            continue
    return None, False


def _load_sample_ct(roi, in_ch: int, device):
    """
    Load a real CT volume (MSD Spleen imagesTr) resampled to `roi`, windowed to an
    abdominal CT range, as a (1, in_ch, *roi) tensor — so inference produces a real
    segmentation rather than static from a random volume. Extra input channels (e.g.
    DeepEdit click channels) are zero-filled. Returns (tensor, filename) or (None, None)
    when no sample CT is available (caller falls back to a synthetic volume).
    """
    import torch
    cands = [
        Path("demo/data/msd_spleen/imagesTr"),
        Path("demo/data/msd_spleen/imagesTs"),
        Path("demo/data/spleen_ct_segmentation"),
    ]
    ct = None
    for d in cands:
        try:
            if not d.exists():
                continue
            for f in sorted(d.glob("spleen_*.nii.gz")):
                if f.name.startswith("._"):        # skip macOS AppleDouble sidecars
                    continue
                ct = f
                break
        except OSError:
            continue
        if ct is not None:
            break
    if ct is None:
        return None, None
    try:
        from monai.transforms import (Compose, LoadImage, EnsureChannelFirst,
                                       ScaleIntensityRange, Resize)
        tfm = Compose([
            LoadImage(image_only=True),
            EnsureChannelFirst(),
            ScaleIntensityRange(a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
            Resize(spatial_size=roi),
        ])
        vol = tfm(str(ct))                          # (1, *roi)
        vol = torch.as_tensor(np.ascontiguousarray(np.asarray(vol))).float()
        if in_ch > 1:                                # zero-fill extra channels (DeepEdit clicks)
            pad = torch.zeros((in_ch - 1, *roi), dtype=vol.dtype)
            vol = torch.cat([vol, pad], dim=0)
        return vol.unsqueeze(0).to(device), ct.name
    except Exception as e:  # noqa: BLE001
        log.warning("Model Zoo sample-CT load failed (%s): %s", ct, e)
        return None, None


def run_bundle(
    bundle_key: str,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict:
    """
    Run inference for one Model Zoo bundle. Uniform result dict (matches
    foundation_runner): {timing, metrics, device, data_fidelity, result_data,
    reference, overlay, bundle, error}.
    """
    import torch

    def _cb(msg, pct=0.0):
        if progress_cb:
            progress_cb(msg, pct)

    cfg = BUNDLES.get(bundle_key)
    if cfg is None:
        return {"error": f"Unknown bundle: {bundle_key}"}

    # Per-stage wall-clock, surfaced in the UI so the gap between the GPU number and the
    # wall-clock a viewer perceives is explained rather than left to guesswork.
    steps: list[dict] = []

    def _step(name: str, seconds: float, detail: str = "") -> None:
        steps.append({"name": name, "seconds": round(seconds, 4), "detail": detail})

    _cb("Detecting device…", 0.02)
    t_dev   = time.perf_counter()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_str = _device_str(device)
    ref     = _load_reference().get(cfg["ref_key"], {})
    fidelity, weights = _resolve_bundle(cfg)
    t_start = time.perf_counter()
    _step("Detect GPU", t_start - t_dev, dev_str)

    _cb(f"Building {cfg['title']} network…", 0.12)
    t_load = time.perf_counter()
    # Rebuilding the network and re-reading the checkpoint on every click is identical work
    # each time (~135 ms) and was the second-largest slice of the wait. The model is
    # eval-only and never mutated, so it is safe to keep on the GPU between runs.
    cached_model = _MODEL_CACHE.get(bundle_key)
    try:
        if cached_model is not None:
            model, used_bundle_net = cached_model
        else:
            # Prefer the EXACT bundle network + full weights (real segmentation) when a
            # downloaded bundle is present; else the representative proxy (synthetic tier).
            model, used_bundle_net = (None, False)
            if fidelity in ("full", "demo") and not cfg.get("promptable"):
                model, used_bundle_net = _build_bundle_network(cfg, device)
        if cached_model is None and model is None:
            model = _build_network(cfg, device)
            used_bundle_net = False
            if weights is not None:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ckpt = torch.load(str(weights), map_location=device)
                state = ckpt.get("state_dict") or ckpt.get("model") or ckpt \
                    if isinstance(ckpt, dict) else ckpt
                try:
                    model.load_state_dict(state, strict=False)
                except Exception as exc:
                    log.warning("Model Zoo [%s] partial weight load: %s", bundle_key, exc)
        # ROCm overlay: channels-last 3D memory format (BF16 AMP applied at call).
        try:
            model = model.to(memory_format=torch.channels_last_3d)
        except Exception:
            pass
        model.eval()
        if cached_model is None:
            _cache_model(bundle_key, (model, used_bundle_net))
    except Exception as exc:
        return {"error": f"{cfg['title']} build failed: {exc}"}
    model_load_s = time.perf_counter() - t_load
    _step("Build network + load weights", model_load_s,
          ("cached · " if cached_model is not None else "")
          + ("bundle network" if used_bundle_net else "representative net"))

    # ── Inference via MONAI SlidingWindowInferer on a synthetic/real volume ────
    _cb(f"Running inference on {dev_str}…", 0.45)
    in_ch = cfg.get("in_channels", 1)
    roi   = cfg["roi"]
    t_prep = time.perf_counter()
    # Re-reading and re-resampling the same NIfTI on every click cost ~350 ms — the single
    # largest slice of the wait — and always produced the identical tensor. Cache it per
    # (roi, channels); inference only reads it. Keyed on shape, so bundles that share a
    # ROI share the prepared volume.
    ck = (roi, in_ch)
    cached_ct = _CT_CACHE.get(ck)
    if cached_ct is not None:
        vol, ct_name = cached_ct
        real_input = ct_name is not None
    else:
        vol, ct_name = _load_sample_ct(roi, in_ch, device)
        real_input = vol is not None
        if not real_input:
            vol = torch.randn(1, in_ch, *roi, device=device)
        try:
            vol = vol.to(memory_format=torch.channels_last_3d)
        except Exception:
            pass
        _CT_CACHE[ck] = (vol, ct_name)
    _step("Prepare CT volume", time.perf_counter() - t_prep,
          ("cached · " if cached_ct is not None else "")
          + f"resample to {'×'.join(str(r) for r in roi)}")

    t_gpu = time.perf_counter()
    try:
        from monai.inferers import SlidingWindowInferer
        inferer = SlidingWindowInferer(roi_size=roi, sw_batch_size=1, overlap=0.25)
        use_amp = device.type == "cuda"

        def _infer():
            with torch.no_grad():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        return inferer(vol, model)
                return inferer(vol, model)

        # Warm up: the FIRST forward on ROCm compiles/autotunes MIOpen kernels (can take
        # several seconds). Exclude that one-time cost so the reported latency reflects
        # steady-state inference, not kernel compilation.
        out = _infer()
        if device.type == "cuda":
            torch.cuda.synchronize()
        # Timed: best of a few runs (min) to exclude jitter / one-off spikes.
        inference_s = None
        for _ in range(3):
            t_inf = time.perf_counter()
            out = _infer()
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t_inf
            inference_s = dt if inference_s is None else min(inference_s, dt)
    except Exception as exc:
        return {"error": f"{cfg['title']} inference failed: {exc}"}
    _step("GPU inference (best of 3)", time.perf_counter() - t_gpu,
          f"fastest pass {inference_s * 1000:.1f} ms")

    t_post = time.perf_counter()
    out_f     = out.float()
    # Predicted label map (argmax over classes) → a real multi-organ segmentation slice
    # when running on real CT + real weights, instead of a single-channel logit heatmap.
    label_vol = out_f.argmax(dim=1)[0].cpu().numpy()             # (D, H, W) integer labels
    seg_slice = label_vol[roi[0] // 2].astype(float).tolist()    # mid-axial label slice
    # A segmentation is "meaningful" only with the real bundle network AND a non-trivial
    # foreground fraction; generic preprocessing on a downsampled volume can yield a
    # near-empty map, which we should not present as a real result.
    seg_frac = float((label_vol > 0).mean())
    # Deferred: a clean live segmentation needs each bundle's own preprocessing (spacing/
    # orientation/foreground) + full-res sliding window (slow/heavy). Until then we show the
    # real input-CT slice + latency and never present a low-quality segmentation.
    seg_meaningful = False and bool(used_bundle_net and seg_frac > 0.03)
    # Also expose the input CT mid-axial slice (real anatomy) for context.
    in_slice  = vol[0, 0].float().cpu().numpy()[roi[0] // 2].astype(float).tolist()
    voxels    = int(np.prod(roi))
    vox_per_s = voxels / max(inference_s, 1e-9)
    total_s   = time.perf_counter() - t_start
    _cb("Complete.", 1.0)

    # Precomputed, high-quality colored overlay for this bundle (real weights + the bundle's
    # own preprocessing, generated offline). Live latency above is measured now; this is the
    # bundle's own representative output. Falls back to the grayscale CT slice if absent.
    _step("Post-process (argmax → labels)", time.perf_counter() - t_post,
          f"{cfg['out_channels']} classes")
    t_ovl   = time.perf_counter()
    overlay = load_precomputed_overlay(bundle_key)
    _step("Load segmentation overlay", time.perf_counter() - t_ovl,
          "cached image" if overlay else "none")

    return {
        "timing":  {"model_load_s": model_load_s, "inference_s": inference_s,
                    "total_s": total_s},
        "steps":   steps,
        "metrics": {"latency_ms": inference_s * 1000, "voxels_per_sec": vox_per_s,
                    "output_classes": cfg["out_channels"]},
        "device":        dev_str,
        "data_fidelity": fidelity,
        "result_data":   {"seg_slice": seg_slice, "input_slice": in_slice,
                          "real_input": real_input, "ct_name": ct_name,
                          "real_seg": used_bundle_net, "seg_meaningful": seg_meaningful,
                          "overlay_png":  (overlay or {}).get("overlay_png"),
                          "ct_png":       (overlay or {}).get("ct_png"),
                          "overlay_url":  (overlay or {}).get("overlay_url"),
                          "ct_url":       (overlay or {}).get("ct_url"),
                          "n_predicted":  (overlay or {}).get("n_predicted"),
                          "n_structures": (overlay or {}).get("n_structures"),
                          "slice_desc":   (overlay or {}).get("slice_desc"),
                          "legend":       (overlay or {}).get("legend"),
                          "filmstrip":    (overlay or {}).get("filmstrip"),
                          "overlay_source": (overlay or {}).get("source")},
        "reference":     ref,
        "overlay":       cfg["overlay"],
        "bundle":        cfg["bundle"],
        "error":         None,
    }
