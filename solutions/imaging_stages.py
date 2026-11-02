# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
LIVE stage implementations for Solution 2 (Medical Imaging, radiology leg). No UI imports.

Each function is one card in the pipeline. They call the SAME runner functions the product
tabs call -- ``model_zoo_runner.run_bundle``, ``monailabel.runner.run_auto_seg`` -- so a lit
card is evidence that the real code path ran on the real GPU.

HONESTY RULES, because this is the surface a customer reads:
  * Every number shown is measured in the call that produced it. Nothing is interpolated.
  * ``note`` carries the caveat when a stage could not do the full thing (no server, no
    weights, format outside a library's GPU path). A caveat on the card beats a silent
    downgrade -- a demo that quietly shows synthetic output is how you lose the room.
  * NO VENDOR COMPARISONS. This surface is public; competitive numbers need legal
    clearance. Nothing is quoted from reference_benchmarks.json or any other document --
    only what the run in front of the viewer just measured. GPU vs CPU on the same
    machine is the one comparison that is fair game.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

LogFn = Callable[[str], None]

#: hipCIM's GPU decode path covers the tiled WSI formats (SVS/TIFF). A NIfTI CT volume is
#: not one of them, so the radiology leg loads it through MONAI/nibabel and the card says
#: so. The pathology leg is where hipCIM does the decoding -- see ``PATHOLOGY_NOTE``.
_NIFTI_BACKEND_NOTE = (
    "NIfTI is decoded by MONAI/nibabel, then moved to GPU. hipCIM's GPU decode path "
    "covers the tiled WSI formats (SVS/TIFF) — it is exercised in the pathology leg."
)


def _usable(paths) -> list[Path]:
    """Real NIfTI volumes only, sorted.

    The MSD archives were packed on macOS, so every volume has an AppleDouble
    resource-fork sibling (``._spleen_10.nii.gz``) that matches a ``*.nii.gz`` glob and
    sorts BEFORE the real file. Picking one gives nibabel a 4 KB non-gzip blob and the
    stage dies with "is not a gzip file" on a node that has 41 perfectly good volumes.
    The size floor also catches truncated downloads.
    """
    out = []
    for p in paths or []:
        p = Path(p)
        if p.name.startswith("._") or p.name.startswith("."):
            continue
        try:
            if p.stat().st_size < 64 * 1024:      # a real CT volume is megabytes
                continue
        except OSError:
            continue
        out.append(p)
    return sorted(out)


#: Open dataset this pillar runs on, and the data_manager catalog key that fetches it.
DATASET_DL_KEY = "spleen_data"


def dataset_status() -> dict:
    """Is the CT study set on this node, and if not, can we fetch it?

    Drives the input card: a node without the data should offer to download it rather
    than fail at stage 1 with a path the viewer cannot act on. Everything here is cheap
    (a glob and a dict read) because the renderer calls it on every tick.
    """
    from products.monai import data_manager

    files = _usable((data_manager.check_spleen_inference_data() or {}).get("files"))
    if not files:
        train = data_manager.check_spleen_train_data()
        if train.get("image_dir"):
            files = _usable(Path(train["image_dir"]).glob("*.nii.gz"))

    entry = data_manager._DL_CATALOG.get(DATASET_DL_KEY, {})
    try:
        dl = data_manager.get_download_state(DATASET_DL_KEY) or {}
    except Exception:                                             # noqa: BLE001
        dl = {}

    return {
        "present": bool(files),
        "n": len(files),
        "dl_key": DATASET_DL_KEY,
        "label": entry.get("label", "MSD Task09_Spleen"),
        "size": entry.get("size", ""),
        "license": entry.get("license", ""),
        "citation": entry.get("citation", ""),
        "status": dl.get("status", "idle"),
        "progress": dl.get("progress_pct", 0),
        "detail": dl.get("detail", ""),
        "error": dl.get("error", ""),
    }


def _img_src(value: str | None) -> str | None:
    """Normalise an image to something ``html.Img(src=...)`` can actually render.

    The runners are inconsistent: MONAILabel's ``_to_png`` returns RAW base64 with no
    data-URI prefix, while the Model Zoo returns a ``/assets/...`` URL. Handing raw
    base64 straight to an <img> renders nothing and fails silently, which is half of
    why the outcome card had no picture.
    """
    if not value:
        return None
    v = str(value)
    if v.startswith(("data:", "/", "http://", "https://")):
        return v
    return f"data:image/png;base64,{v}"


def _dev() -> tuple[str, bool]:
    """(device string, is_gpu). Never raises -- the UI renders without a GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0), True
        return "CPU", False
    except Exception:                                             # noqa: BLE001
        return "CPU (torch unavailable)", False


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — image I/O
# ─────────────────────────────────────────────────────────────────────────────

def stage_io(ctx: dict, emit: LogFn) -> dict:
    """Locate and decode the CT volume; report its real geometry."""
    from products.monai import data_manager

    emit("Locating a CT volume…")
    # Three sources, in order of preference. The dedicated inference dir
    # (demo/data/spleen_ct_segmentation) is often ABSENT on a real demo node — the
    # volumes arrive as the MSD Spleen study set under demo/data/msd_spleen instead,
    # which is what check_spleen_train_data() resolves. Looking only at the first
    # source is why this stage failed instantly on a node that had 41 usable volumes.
    info = data_manager.check_spleen_inference_data()
    files, tier = _usable(info.get("files")), info.get("tier", "none")

    if not files:
        train = data_manager.check_spleen_train_data()
        img_dir = train.get("image_dir")
        if img_dir:
            files = _usable(Path(img_dir).glob("*.nii.gz"))
            tier = f"{train.get('tier')}:msd_spleen"

    if not files:
        try:
            from products.monailabel import runner as _ml
            files = _usable(v["path"] for v in (_ml.list_volumes(limit=20) or [])
                            if v.get("path"))
            tier = "monailabel"
        except Exception:                                         # noqa: BLE001
            pass

    if not files:
        raise RuntimeError(
            "no CT volume found — expected demo/data/spleen_ct_segmentation/*.nii.gz or "
            "demo/data/msd_spleen/imagesTr/*.nii.gz; run setup.sh to fetch the MSD "
            "Spleen study set")

    chosen = ctx["options"].get("volume")
    path = next((p for p in files if str(p) == str(chosen)), files[0])
    ctx["volume_path"] = str(path)
    emit(f"Using {path.name}  (tier: {tier}, {len(files)} volumes available)")

    import nibabel as nib
    t0 = time.perf_counter()
    img = nib.load(str(path))
    arr = img.get_fdata(dtype="float32")        # the actual decode
    t_read = (time.perf_counter() - t0) * 1000

    zooms = tuple(round(float(z), 2) for z in img.header.get_zooms()[:3])
    mb = arr.nbytes / (1024 * 1024)
    emit(f"Decoded {arr.shape} voxels, spacing {zooms} mm, {mb:.0f} MB in {t_read:.0f} ms")

    dev, is_gpu = _dev()
    t_up = 0.0
    if is_gpu:
        import torch
        t1 = time.perf_counter()
        gt = torch.from_numpy(arr).to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        t_up = (time.perf_counter() - t1) * 1000
        emit(f"Host→GPU upload: {mb:.0f} MB in {t_up:.0f} ms "
             f"({mb / max(t_up, 0.001) * 1000 / 1024:.1f} GB/s) → {dev}")
        del gt
        torch.cuda.empty_cache()
    else:
        emit("No GPU visible — staying on CPU (the UI renders either way)")

    ctx["volume_shape"] = tuple(int(s) for s in arr.shape)
    ctx["volume_zooms"] = zooms
    ctx["volume_mb"] = mb

    # What the DATA is (dimensions, spacing, size) describes the INPUT, not hipCIM's
    # work -- it belongs on the input card. This card keeps only what hipCIM actually
    # did: decode and move it to the GPU, and how fast.
    rate = (mb / max(t_up, 0.001)) / 1024 * 1000     # GB/s
    return {
        "headline": f"decoded + on GPU in {t_read + t_up:.0f} ms",
        "t_ms": round(t_read + t_up, 1),
        "metrics": [
            {"label": "Decode", "value": f"{t_read:.0f} ms"},
            {"label": "→ GPU", "value": f"{t_up:.0f} ms" if is_gpu else "n/a"},
            {"label": "Transfer", "value": f"{rate:.1f} GB/s" if is_gpu else "n/a"},
            # Named here so save_replay() can stamp the recording with the actual GPU and
            # the REPLAY badge can read "Recorded (AMD Instinct MI350X)".
            {"label": "GPU", "value": dev},
        ],
        "note": _NIFTI_BACKEND_NOTE,
        # Rendered on the input card at the head of the chain.
        "input_info": {
            "name": path.name,
            "detail": f"{arr.shape[0]}×{arr.shape[1]}×{arr.shape[2]} voxels · {mb:.0f} MB",
            "sub": f"{zooms[0]}×{zooms[1]}×{zooms[2]} mm spacing · {len(files)} studies available",
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — MONAI transforms
# ─────────────────────────────────────────────────────────────────────────────

def stage_transforms(ctx: dict, emit: LogFn) -> dict:
    """Run the real MONAI preprocessing chain and report the geometry change.

    The transform list and its parameters are the ones the training/inference code uses --
    RAS + 1.5/1.5/2.0 mm. Getting this wrong is the classic silent failure -- the
    preprocessing geometry must match everywhere -- so the card shows the before/after
    explicitly.
    """
    path = ctx.get("volume_path")
    if not path:
        raise RuntimeError("stage_transforms ran without a volume — stage order is wrong")

    emit("Importing MONAI transforms…")
    from monai.data import MetaTensor                              # noqa: F401
    from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged,
                                  Orientationd, ScaleIntensityRanged, Spacingd)
    # set_track_meta lives in monai.data as of 1.6.0 (it was re-exported from monai.utils
    # in older releases). Import defensively so this stage works across both.
    try:
        from monai.data import set_track_meta
    except ImportError:                                           # pragma: no cover
        from monai.utils import set_track_meta

    # MUST be on: with tracking off, Orientationd and Spacingd become silent no-ops.
    set_track_meta(True)

    dev, is_gpu = _dev()
    pixdim = (1.5, 1.5, 2.0)
    chain = Compose([
        LoadImaged(keys="image"),
        EnsureChannelFirstd(keys="image"),
        Orientationd(keys="image", axcodes="RAS"),
        Spacingd(keys="image", pixdim=pixdim, mode="bilinear"),
        ScaleIntensityRanged(keys="image", a_min=-57.0, a_max=164.0,
                             b_min=0.0, b_max=1.0, clip=True),
        EnsureTyped(keys="image", device="cuda" if is_gpu else "cpu"),
    ])
    for label in ("LoadImaged", "EnsureChannelFirstd", "Orientationd → RAS",
                  f"Spacingd → {pixdim[0]}×{pixdim[1]}×{pixdim[2]} mm",
                  "ScaleIntensityRanged  HU[-57,164] → [0,1]",
                  f"EnsureTyped → {'GPU' if is_gpu else 'CPU'}"):
        emit(f"  · {label}")

    t0 = time.perf_counter()
    out = chain({"image": path})
    if is_gpu:
        import torch
        torch.cuda.synchronize()
    t_ms = (time.perf_counter() - t0) * 1000

    before = ctx.get("volume_shape") or ()
    after = tuple(int(s) for s in out["image"].shape[1:])
    ctx["resampled_shape"] = after
    emit(f"Resampled {before} → {after} in {t_ms:.0f} ms on {dev}")
    emit("Intensities clipped to the window the published weights were trained on")

    return {
        "headline": f"{'×'.join(map(str, before))} → {'×'.join(map(str, after))} @ 1.5 mm RAS",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Transforms", "value": "6"},
            {"label": "Orientation", "value": "RAS"},
            {"label": "Resampled to", "value": "1.5×1.5×2.0 mm"},
            {"label": "Elapsed", "value": f"{t_ms:.0f} ms"},
        ],
        "note": ("Resampling to the geometry the published weights were trained at is what "
                 "makes a warm start work at all — at native spacing the same weights "
                 "score Dice 0.0."),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Model Zoo bundle inference
# ─────────────────────────────────────────────────────────────────────────────

def stage_inference(ctx: dict, emit: LogFn) -> dict:
    """Run a real Model Zoo bundle through the shared runner."""
    from products.monai import model_zoo_runner

    # Default to a bundle whose number MEANS something. vista3d is promptable: without
    # point/class prompts a plain forward pass is ~17 ms of nothing, and the runner times
    # a representative proxy instead — a headline of "vista3d · 17 ms" reads to a customer
    # as a real multi-organ segmentation and is not one. swin_unetr_btcv runs the exact
    # published bundle network on real weights, so its latency is a defensible claim.
    bundle = ctx["options"].get("bundle", "swin_unetr_btcv")
    emit(f"Running bundle '{bundle}' with the ROCm overlay…")

    seen: set[str] = set()

    def _progress(msg: str, _pct: float = 0.0) -> None:
        if msg not in seen:                 # the runner repeats messages; keep the log clean
            seen.add(msg)
            emit(f"  · {msg}")

    res = model_zoo_runner.run_bundle(bundle, progress_cb=_progress) or {}
    if res.get("error"):
        raise RuntimeError(res["error"])

    timing = res.get("timing", {})
    metrics = res.get("metrics", {})
    rdata = res.get("result_data", {})
    fidelity = res.get("data_fidelity", "unknown")
    device = res.get("device", "unknown")

    lat = float(metrics.get("latency_ms") or 0.0)
    emit(f"Inference {lat:.0f} ms on {device} "
         f"(model load {float(timing.get('model_load_s') or 0) * 1000:.0f} ms)")

    out_metrics = [
        {"label": "Inference", "value": f"{lat:.0f} ms"},
        {"label": "Device", "value": device},
        {"label": "Classes", "value": str(metrics.get("output_classes", "—"))},
        {"label": "Weights", "value": "real" if fidelity == "full" else fidelity},
    ]

    # NO VENDOR COMPARISON. This surface is public and any competitive number needs legal
    # clearance, so nothing is quoted from reference_benchmarks.json or any other document
    # -- the only figures shown are the ones this run just measured. The overlay the bundle
    # applied is named instead, which is the AMD-specific thing worth pointing at.
    headline = f"{bundle} · {lat:.0f} ms on {device}"
    overlay = res.get("overlay") or []
    if overlay:
        emit(f"ROCm overlay applied: {', '.join(str(o) for o in overlay)}")

    note = ""
    if fidelity != "full":
        note = (f"Bundle weights are '{fidelity}', not the full published checkpoint — "
                "download the bundle on this node for a representative number.")
    elif not rdata.get("real_seg"):
        note = "Ran the representative network, not the exact bundle network."

    ctx["segmentation_image"] = _img_src(rdata.get("overlay_url")
                                        or rdata.get("overlay_png"))
    ctx["n_structures"] = rdata.get("n_structures")
    ctx["bundle_used"] = bundle

    return {
        "headline": headline,
        "t_ms": round(float(timing.get("total_s") or 0) * 1000, 1) or round(lat, 1),
        "metrics": out_metrics,
        "note": note,
        "image": ctx["segmentation_image"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — MONAILabel, clinician in the loop
# ─────────────────────────────────────────────────────────────────────────────

def stage_monailabel(ctx: dict, emit: LogFn) -> dict:
    """Round-trip the volume through a live MONAILabel server, if one is reachable.

    A missing server is NOT an error -- the pipeline's outcome already exists without it.
    The card reports 'skipped' with the reason, which is the honest thing to show.
    """
    import config
    from products.monailabel import runner as ml

    host = config.MONAILABEL_HOST
    emit(f"Probing MONAILabel at {host} …")
    info = ml.probe_server(host, timeout=config.MONAILABEL_TIMEOUT) or {}

    # probe_server reports "reachable", NOT "ok" -- checking the wrong key made this
    # stage report "no annotation server" on a node whose server was answering /info/
    # in 1 ms. Only run_auto_seg below uses "ok".
    if not info.get("reachable"):
        reason = info.get("error") or "server not reachable"
        emit(f"No server: {reason}")
        ctx["outcome"] = _outcome(ctx, clinician_loop=False)
        return {
            "status": "skipped",
            "headline": "No annotation server on this node",
            "metrics": [{"label": "Host", "value": host}],
            "note": (f"{reason}. The segmentation above is complete without this stage; "
                     "start the server with scripts/start_monailabel.sh to demonstrate "
                     "the clinician-correction loop."),
        }

    # probe_server already returns the model list; ml.list_models() expects the RAW
    # /info/ payload and blows up on this one ('list' object has no attribute 'items').
    models = info.get("models") or []

    def _name(m) -> str:
        return m.get("name", "") if isinstance(m, dict) else str(m)

    names = [n for n in (_name(m) for m in models) if n]
    # Pick an AUTO-segmentation model. The server also advertises interactive/scribble
    # methods (GMM+GraphCut, Histogram+GraphCut) and promptable ones (sam_2d, sam_3d);
    # those need user scribbles or prompts and fail on a plain /infer call. Taking
    # names[0] grabbed GMM+GraphCut and killed the stage.
    _AUTO_PREFERRED = ("deepedit_seg", "segmentation", "deepedit")
    _INTERACTIVE = ("graphcut", "sam_", "scribble")
    auto = [n for n in names if not any(tok in n.lower() for tok in _INTERACTIVE)]
    model = (ctx["options"].get("ml_model")
             or next((p for p in _AUTO_PREFERRED if p in names), None)
             or (auto[0] if auto else "deepedit_seg"))
    emit(f"Server up — {len(names)} models available; running auto-segmentation '{model}'")

    # Pass the model's {name: index} map so the per-structure breakdown reads "liver",
    # not "label 4". Without it the runner can only report raw indices -- and note the
    # server's /infer output is re-indexed 1..N rather than using the /info/ indices,
    # which is why the mapping has to come from the model entry, not be assumed.
    labels = None
    try:
        entry = ((info.get("info") or {}).get("models") or {}).get(model) or {}
        labels = entry.get("labels") or None
    except Exception:                                             # noqa: BLE001
        labels = None

    t0 = time.perf_counter()
    res = ml.run_auto_seg(host, model=model, volume=ctx.get("volume_path"),
                          labels=labels) or {}
    t_ms = (time.perf_counter() - t0) * 1000
    if not res.get("ok"):
        raise RuntimeError(res.get("error") or "auto-segmentation failed")

    n_struct = int(res.get("n_structures") or 0)
    counts = res.get("organ_counts") or []
    emit(f"Auto-segmentation returned {n_struct} structures in {t_ms:.0f} ms "
         f"on {res.get('ct_name', '?')}")
    for s in counts[:5]:
        emit(f"  · {s.get('name', '?')}: {s.get('voxels', 0):,} voxels")

    ctx["outcome_image"] = _img_src(res.get("overlay_png"))
    ctx["outcome"] = _outcome(ctx, clinician_loop=True, structures=n_struct)
    gpu = info.get("gpu") or {}
    return {
        "headline": f"{n_struct} structures in {t_ms / 1000:.1f} s",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Model", "value": model},
            {"label": "Structures", "value": str(n_struct)},
            {"label": "Round trip", "value": f"{t_ms / 1000:.1f} s"},
            {"label": "Server GPU", "value": gpu.get("name") or gpu.get("device") or "—"},
        ],
        "image": _img_src(res.get("overlay_png")),
        "note": ("Served to 3D Slicer / OHIF / QuPath, a clinician corrects this mask and "
                 "submits it — the correction becomes training data for the next revision."),
    }


def _outcome(ctx: dict, clinician_loop: bool, structures: int | None = None) -> dict:
    shape = ctx.get("resampled_shape") or ctx.get("volume_shape") or ()
    # Prefer the overlay MONAILabel rendered from THIS run's returned label map over the
    # Model Zoo bundle's precomputed asset. The precomputed overlays are a separate
    # download (demo/model_zoo_overlays/) and are simply absent on a fresh node, which
    # left the outcome card with no picture at all; the MONAILabel one is generated live
    # and is the actual end of the chain.
    return {
        "image": ctx.get("outcome_image") or ctx.get("segmentation_image"),
        "shape": "×".join(map(str, shape)) if shape else "—",
        "bundle": ctx.get("bundle_used", "—"),
        "structures": structures if structures is not None else ctx.get("n_structures"),
        "clinician_loop": clinician_loop,
    }


#: (stage_key, callable) in pipeline order — keys MUST match registry.IMAGING.stages.
LIVE_STAGES: list[tuple[str, Any]] = [
    ("hipcim",      stage_io),
    ("monai",       stage_transforms),
    ("model_zoo",   stage_inference),
    ("monailabel",  stage_monailabel),
]
