# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI data availability checker and model-weight downloader.

Multi-tier resolution (highest fidelity first):
  scratch  → $ROCMLS_SCRATCH_ROOT/demo/  (optional shared filesystem; unset by default)
  local    → demo/  (in-repo: test images for inference, CSV for pathology)
  download → fetched from public URLs (spleen model weights only)
  synthetic → always available (training_runner fallback)

Public API
----------
check_availability(model_key)           → AvailInfo dict
start_download(dl_key)                  → bool (False if already running / unknown key)
get_download_state(dl_key)              → dict
is_downloading(dl_key)                  → bool
"""

from __future__ import annotations

import io
import logging
import shutil
import tarfile
import threading
import urllib.request
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import config

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

_SCRATCH_DATA   = config.SCRATCH_ROOT / "demo/data"
_SCRATCH_MODELS = config.SCRATCH_ROOT / "demo/models"
_LOCAL_DATA     = Path("demo/data")
_LOCAL_MODELS   = Path("demo/custom_trained")
_MODEL_ZOO_DIR  = Path("demo/model_zoo_models")   # MONAI Model Zoo bundle downloads

# Destination directories for downloaded training datasets.
# Deliberately separate from the root-owned demo/data/spleen_ct_segmentation/
# (which holds inference test images staged by setup.sh / root).
_SPLEEN_TRAIN_DIR   = _LOCAL_DATA / "msd_spleen"
_PANCREAS_TRAIN_DIR = _LOCAL_DATA / "msd_pancreas"
_COLON_TRAIN_DIR    = _LOCAL_DATA / "msd_colon"
_PCAM_TRAIN_DIR     = _LOCAL_DATA / "pathology_tumor_detection" / "pcam"
_NCT_TRAIN_DIR      = _LOCAL_DATA / "pathology_tumor_detection" / "nct_crc"
_LC25K_TRAIN_DIR    = _LOCAL_DATA / "pathology_tumor_detection" / "lc25000"

# ── Download catalogue ────────────────────────────────────────────────────────

_MSD_BASE = "https://msd-for-monai.s3-us-west-2.amazonaws.com"

# Spleen CT model from MONAI Model Zoo (public, Apache-2.0)
_SPLEEN_MODEL_ZIP_URL = (
    "https://github.com/Project-MONAI/model-zoo/releases/download/"
    "hosting_storage_v1/spleen_ct_segmentation_v0.3.2.zip"
)
_SPLEEN_MODEL_MEMBER = "spleen_ct_segmentation/models/model.pt"
_SPLEEN_MODEL_DEST   = _LOCAL_MODELS / "spleen_ct_segmentation" / "models" / "model.pt"

_DL_CATALOG: dict[str, dict[str, Any]] = {
    # ── Model weights ──────────────────────────────────────────────────────────
    "spleen_model": {
        "label":   "Spleen CT model weights (~170 MB)",
        "url":     _SPLEEN_MODEL_ZIP_URL,
        "member":  _SPLEEN_MODEL_MEMBER,
        "dest":    _SPLEEN_MODEL_DEST,
        "kind":    "zip_member",
        "model_key": "spleen_ct_seg",
    },

    # ── Spleen CT training datasets ────────────────────────────────────────────
    "spleen_data": {
        "label":    "MSD Task09_Spleen  (41 labeled CT volumes)",
        "size":     "~1.5 GB",
        "url":      f"{_MSD_BASE}/Task09_Spleen.tar",
        "dest":     _SPLEEN_TRAIN_DIR,
        "kind":     "msd_tar",
        "task":     "Task09_Spleen",
        "n_train":  41,
        "license":  "CC BY-SA 4.0",
        "citation": "Medical Segmentation Decathlon · Antonelli et al. 2022",
        "note":     "Public AWS S3 · direct HTTP",
        "model_key": "spleen_ct_seg",
    },
    "pancreas_data": {
        "label":    "MSD Task07_Pancreas  (420 labeled CT volumes)",
        "size":     "~11.4 GB",
        "url":      f"{_MSD_BASE}/Task07_Pancreas.tar",
        "dest":     _PANCREAS_TRAIN_DIR,
        "kind":     "msd_tar",
        "task":     "Task07_Pancreas",
        "n_train":  420,
        "license":  "CC BY-SA 4.0",
        "citation": "Medical Segmentation Decathlon · Antonelli et al. 2022",
        "note":     "Public AWS S3 · direct HTTP",
        "model_key": "spleen_ct_seg",
    },
    "colon_data": {
        "label":    "MSD Task10_Colon  (190 labeled CT volumes)",
        "size":     "~5.8 GB",
        "url":      f"{_MSD_BASE}/Task10_Colon.tar",
        "dest":     _COLON_TRAIN_DIR,
        "kind":     "msd_tar",
        "task":     "Task10_Colon",
        "n_train":  190,
        "license":  "CC BY-SA 4.0",
        "citation": "Medical Segmentation Decathlon · Antonelli et al. 2022",
        "note":     "Public AWS S3 · direct HTTP",
        "model_key": "spleen_ct_seg",
    },

    # ── Pathology training datasets ────────────────────────────────────────────
    "pcam_data": {
        "label":    "PatchCamelyon validation split  (32 768 × 96×96 patches)",
        "size":     "~806 MB",
        "urls":     {
            "x": ("https://zenodo.org/records/2546921/files/"
                  "camelyonpatch_level_2_split_valid_x.h5.gz?download=1"),
            "y": ("https://zenodo.org/records/2546921/files/"
                  "camelyonpatch_level_2_split_valid_y.h5.gz?download=1"),
        },
        "dest":     _PCAM_TRAIN_DIR,
        "kind":     "pcam_hdf5",
        "n_train":  32768,
        "license":  "CC0",
        "citation": "Veeling et al. 2018, MICCAI · Zenodo 2546921",
        "note":     "Camelyon16 H&E patches · binary tumor/normal",
        "model_key": "pathology_tumor_detection",
    },
    "nct_data": {
        "label":    "NCT-CRC-HE-7K validation set  (7 180 × 224×224 patches)",
        "size":     "~763 MB",
        "url":      "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip",
        "dest":     _NCT_TRAIN_DIR,
        "kind":     "nct_zip",
        "n_train":  7180,
        "license":  "CC BY 4.0",
        "citation": "Kather et al. 2019, Nature Medicine · Zenodo 1214456",
        "note":     "Colorectal H&E patches · 9 classes, collapsed to TUM vs. other",
        "model_key": "pathology_tumor_detection",
    },
    "lc25k_data": {
        "label":    "LC25000  (25 000 lung & colon patches)",
        "size":     "~886 MB",
        "url":      "https://zenodo.org/records/14998042/files/LC25000.zip",
        "dest":     _LC25K_TRAIN_DIR,
        "kind":     "lc25k_zip",
        "n_train":  25000,
        "license":  "CC BY 4.0",
        "citation": "Borkowski et al. 2019 · Zenodo 14998042",
        "note":     "5-class lung/colon patches · collapsed to cancer vs. benign",
        "model_key": "pathology_tumor_detection",
    },

    # ── MONAI Model Zoo bundles (AMD Life Science 26.08, EA) ────────────────────────────
    # Downloaded via `python -m monai.bundle download` into demo/model_zoo_models/.
    # The Model Zoo runner (model_zoo_runner.py) resolves weights from scratch →
    # this dir → demo/custom_trained, falling back to synthetic when absent.
    "mz_vista3d": {
        "label":     "VISTA-3D bundle (multi-organ, 130+ structures)",
        "size":      "~1.2 GB",
        "bundle":    "vista3d",
        "dest":      _MODEL_ZOO_DIR / "vista3d",
        "kind":      "monai_bundle",
        "license":   "Apache 2.0 (bundle) · per-dataset licenses apply",
        "citation":  "MONAI Model Zoo · Project-MONAI/model-zoo",
        "note":      "ROCm overlay: inference_rocm.json",
        "model_key": "vista3d",
    },
    "mz_swin_unetr_btcv": {
        "label":     "Swin UNETR BTCV bundle (13-organ CT)",
        "size":      "~350 MB",
        "bundle":    "swin_unetr_btcv_segmentation",
        "dest":      _MODEL_ZOO_DIR / "swin_unetr_btcv_segmentation",
        "kind":      "monai_bundle",
        "license":   "Apache 2.0 (bundle) · per-dataset licenses apply",
        "citation":  "MONAI Model Zoo · Project-MONAI/model-zoo",
        "note":      "ROCm overlay: inference_rocm.json",
        "model_key": "swin_unetr_btcv",
    },
    "mz_wholebody_ct": {
        "label":     "SegResNet whole-body CT bundle (104 structures)",
        "size":      "~400 MB",
        "bundle":    "wholeBody_ct_segmentation",
        "dest":      _MODEL_ZOO_DIR / "wholeBody_ct_segmentation",
        "kind":      "monai_bundle",
        "license":   "Apache 2.0 (bundle) · per-dataset licenses apply",
        "citation":  "MONAI Model Zoo · Project-MONAI/model-zoo",
        "note":      "ROCm overlay: inference_rocm.json",
        "model_key": "wholebody_ct",
    },
    "mz_spleen_deepedit": {
        "label":     "DeepEdit spleen bundle (interactive)",
        "size":      "~120 MB",
        "bundle":    "spleen_deepedit_annotation",
        "dest":      _MODEL_ZOO_DIR / "spleen_deepedit_annotation",
        "kind":      "monai_bundle",
        "license":   "Apache 2.0 (bundle) · per-dataset licenses apply",
        "citation":  "MONAI Model Zoo · Project-MONAI/model-zoo",
        "note":      "ROCm overlay: inference_rocm.json",
        "model_key": "spleen_deepedit",
    },
    "mz_pancreas_dints": {
        "label":     "DiNTS pancreas + tumor bundle",
        "size":      "~300 MB",
        "bundle":    "pancreas_ct_dints_segmentation",
        "dest":      _MODEL_ZOO_DIR / "pancreas_ct_dints_segmentation",
        "kind":      "monai_bundle",
        "license":   "Apache 2.0 (bundle) · per-dataset licenses apply",
        "citation":  "MONAI Model Zoo · Project-MONAI/model-zoo",
        "note":      "ROCm overlay: inference_rocm.json",
        "model_key": "pancreas_dints",
    },
}

# ── Thread-safe download state ────────────────────────────────────────────────

_dl_locks:  dict[str, threading.Lock] = {k: threading.Lock() for k in _DL_CATALOG}
_dl_states: dict[str, dict]           = {
    k: {"status": "idle", "progress_pct": 0, "detail": "", "error": ""}
    for k in _DL_CATALOG
}


def _dl_set(key: str, **kwargs: Any) -> None:
    with _dl_locks[key]:
        _dl_states[key].update(kwargs)


def get_download_state(dl_key: str) -> dict:
    with _dl_locks[dl_key]:
        return deepcopy(_dl_states[dl_key])


def is_downloading(dl_key: str) -> bool:
    with _dl_locks[dl_key]:
        return _dl_states[dl_key]["status"] == "running"


def start_download(dl_key: str) -> bool:
    if dl_key not in _DL_CATALOG:
        return False
    if is_downloading(dl_key):
        return False
    _dl_set(dl_key, status="running", progress_pct=0, detail="Starting…", error="")
    threading.Thread(
        target=_do_download, args=(dl_key,),
        daemon=True, name=f"monai-dl-{dl_key}",
    ).start()
    return True


def _do_download(dl_key: str) -> None:
    entry = _DL_CATALOG[dl_key]
    kind: str = entry["kind"]
    try:
        if kind == "zip_member":
            _dl_zip_member(dl_key, entry)
        elif kind == "msd_tar":
            _dl_msd_tar(dl_key, entry)
        elif kind == "pcam_hdf5":
            _dl_pcam(dl_key, entry)
        elif kind == "nct_zip":
            _dl_nct_zip(dl_key, entry)
        elif kind == "lc25k_zip":
            _dl_lc25k_zip(dl_key, entry)
        elif kind == "monai_bundle":
            _dl_monai_bundle(dl_key, entry)
        else:
            raise ValueError(f"Unknown download kind: {kind}")
        log.info("MONAI data download complete: %s", dl_key)
    except Exception as exc:
        _dl_set(dl_key, status="error", error=str(exc),
                detail=f"Download failed: {exc}")
        log.error("MONAI data download failed [%s]: %s", dl_key, exc)


def _stream_url(dl_key: str, url: str, dest: Path, label: str, pct_start: int = 0,
                pct_end: int = 95) -> None:
    """Stream url to dest file, updating progress state.  Atomic (.part rename)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    _dl_set(dl_key, detail=f"Connecting: {label}…")
    req = urllib.request.Request(url, headers={"User-Agent": "rocm-ls-demo/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 512 * 1024  # 512 KB
            with open(part, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    mb = downloaded / (1024 * 1024)
                    if total > 0:
                        frac = downloaded / total
                        pct  = int(pct_start + frac * (pct_end - pct_start))
                        _dl_set(dl_key, progress_pct=pct,
                                detail=f"{label}: {mb:.0f} / {total/1024/1024:.0f} MB")
                    else:
                        _dl_set(dl_key, detail=f"{label}: {mb:.0f} MB")
        part.rename(dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise


def _dl_monai_bundle(dl_key: str, entry: dict) -> None:
    """
    Download a MONAI Model Zoo bundle via `python -m monai.bundle download`.

    Bundles are fetched into demo/model_zoo_models/<bundle>/. The Model Zoo runner
    resolves <bundle>/models/model.pt from there. Requires the `monai` package;
    on failure the runner still falls back to synthetic inference.
    """
    import subprocess
    import sys

    bundle: str = entry["bundle"]
    dest: Path  = entry["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    _dl_set(dl_key, detail=f"Downloading MONAI bundle '{bundle}'…", progress_pct=5)
    cmd = [
        sys.executable, "-m", "monai.bundle", "download",
        "--name", bundle,
        "--bundle_dir", str(dest.parent),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError(f"monai.bundle download failed: {' | '.join(tail)}")
    _dl_set(dl_key, status="ready", progress_pct=100,
            detail=f"Bundle '{bundle}' ready at {dest}")


def _dl_zip_member(dl_key: str, entry: dict) -> None:
    """Download a zip archive and extract a single member (used for model weights)."""
    dest: Path   = entry["dest"]
    url: str     = entry["url"]
    member: str  = entry["member"]
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    _dl_set(dl_key, detail=f"Downloading {entry['label']}…")
    req = urllib.request.Request(url, headers={"User-Agent": "rocm-ls-demo/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 256 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            buf.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                mb  = downloaded / (1024 * 1024)
                _dl_set(dl_key, progress_pct=pct,
                        detail=f"Downloading… {mb:.0f} / {total/1024/1024:.0f} MB")

    _dl_set(dl_key, progress_pct=95, detail="Extracting model weights…")
    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        with zf.open(member) as src, open(part, "wb") as dst:
            dst.write(src.read())

    part.rename(dest)
    _dl_set(dl_key, status="done", progress_pct=100,
            detail=f"Saved to {dest}")


def _dl_msd_tar(dl_key: str, entry: dict) -> None:
    """
    Download an MSD tar archive and extract it (generic for Task07/09/10).

    The tar contains:  Task09_Spleen/imagesTr/*.nii.gz
                       Task09_Spleen/labelsTr/*.nii.gz  etc.

    We strip the leading task-name directory so files land directly in dest_dir:
        dest_dir/imagesTr/*.nii.gz
        dest_dir/labelsTr/*.nii.gz
    """
    dest_dir: Path = entry["dest"]
    task: str      = entry["task"]
    url: str       = entry["url"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    tar_path = dest_dir / "_download.tar"
    _stream_url(dl_key, url, tar_path, task, pct_start=0, pct_end=80)

    _dl_set(dl_key, progress_pct=80, detail="Extracting archive (this may take a few minutes)…")
    try:
        with tarfile.open(tar_path) as tf:
            members = tf.getmembers()
            total   = len(members)
            for i, m in enumerate(members):
                parts = Path(m.name).parts
                if len(parts) > 1:
                    m.name = str(Path(*parts[1:]))
                tf.extract(m, path=dest_dir)
                if i % 10 == 0:
                    pct = 80 + int(i / total * 18)
                    _dl_set(dl_key, progress_pct=pct,
                            detail=f"Extracting: {i}/{total} files…")
    finally:
        tar_path.unlink(missing_ok=True)

    n_vols = len(list((dest_dir / "imagesTr").glob("*.nii.gz")))
    _dl_set(dl_key, status="done", progress_pct=100,
            detail=f"{task} extracted to {dest_dir} ({n_vols} training volumes)")


def _dl_nct_zip(dl_key: str, entry: dict) -> None:
    """
    Download NCT-CRC-HE-7K validation set (CRC-VAL-HE-7K.zip).

    Zip structure: CRC-VAL-HE-7K/<CLASS>/<img>.tif  (9 tissue classes, 224×224)
    We extract into dest_dir preserving the class-folder structure:
        dest_dir/ADI/*.tif  dest_dir/TUM/*.tif  …
    A binary labels.csv is written mapping TUM→1, all others→0.
    """
    dest_dir: Path = entry["dest"]
    url: str       = entry["url"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dest_dir / "_download.zip"
    _stream_url(dl_key, url, zip_path, "NCT-CRC-HE-7K", pct_start=0, pct_end=85)

    _dl_set(dl_key, progress_pct=85, detail="Extracting NCT-CRC-HE-7K…")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names  = zf.namelist()
            total  = len(names)
            for i, name in enumerate(names):
                # Strip leading "CRC-VAL-HE-7K/" prefix
                parts = Path(name).parts
                if len(parts) < 2:
                    continue
                rel = Path(*parts[1:])
                out = dest_dir / rel
                if name.endswith("/"):
                    out.mkdir(parents=True, exist_ok=True)
                else:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(name) as src, open(out, "wb") as dst:
                        dst.write(src.read())
                if i % 50 == 0:
                    pct = 85 + int(i / total * 12)
                    _dl_set(dl_key, progress_pct=pct,
                            detail=f"Extracting: {i}/{total} files…")
    finally:
        zip_path.unlink(missing_ok=True)

    # Write binary labels.csv: TUM=1, others=0
    import csv
    tumor_class = "TUM"
    rows = []
    for cls_dir in sorted(dest_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = 1 if cls_dir.name == tumor_class else 0
        for img in sorted(cls_dir.glob("*.tif")):
            rows.append((str(img.relative_to(dest_dir)), label))
    csv_path = dest_dir / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)

    n_patches = len(rows)
    _dl_set(dl_key, status="done", progress_pct=100,
            detail=f"NCT-CRC-HE-7K extracted: {n_patches} patches  (TUM vs. other)")


def _dl_lc25k_zip(dl_key: str, entry: dict) -> None:
    """
    Download LC25000 patch dataset (LC25000.zip).

    Zip structure: LC25000/<class_folder>/<img>.jpeg  (5 classes, 768×768)
    Classes: colon_aca, colon_n, lung_aca, lung_n, lung_scc
    Binary mapping: colon_aca / lung_aca / lung_scc = cancer (1); colon_n / lung_n = benign (0)
    We extract into dest_dir and write labels.csv with binary labels.
    """
    dest_dir: Path = entry["dest"]
    url: str       = entry["url"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dest_dir / "_download.zip"
    _stream_url(dl_key, url, zip_path, "LC25000", pct_start=0, pct_end=85)

    _dl_set(dl_key, progress_pct=85, detail="Extracting LC25000…")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            total = len(names)
            for i, name in enumerate(names):
                parts = Path(name).parts
                if len(parts) < 2:
                    continue
                # Zip may have single-level "LC25000/class/img" or flat "class/img"
                # Normalise: strip any leading "LC25000/" directory
                rel = Path(*parts[1:]) if parts[0].lower() in ("lc25000", "lc25k") else Path(*parts)
                out = dest_dir / rel
                if name.endswith("/"):
                    out.mkdir(parents=True, exist_ok=True)
                else:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(name) as src, open(out, "wb") as dst:
                        dst.write(src.read())
                if i % 100 == 0:
                    pct = 85 + int(i / total * 12)
                    _dl_set(dl_key, progress_pct=pct,
                            detail=f"Extracting: {i}/{total} files…")
    finally:
        zip_path.unlink(missing_ok=True)

    # Write binary labels.csv
    import csv
    _CANCER_CLASSES = {"colon_aca", "lung_aca", "lung_scc"}
    rows = []
    for cls_dir in sorted(dest_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = 1 if cls_dir.name in _CANCER_CLASSES else 0
        for img in sorted(cls_dir.glob("*.jpeg")):
            rows.append((str(img.relative_to(dest_dir)), label))
    csv_path = dest_dir / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)

    n_patches = len(rows)
    _dl_set(dl_key, status="done", progress_pct=100,
            detail=f"LC25000 extracted: {n_patches} patches  (cancer vs. benign)")


def _dl_pcam(dl_key: str, entry: dict) -> None:
    """
    Download PatchCamelyon validation split (gzipped HDF5 x + y files).

    Files land as:
        dest_dir/valid_x.h5.gz  (806 MB, ~32 768 × 96×96×3 uint8 patches)
        dest_dir/valid_y.h5.gz  (3 KB,  binary labels)
    """
    dest_dir: Path = entry["dest"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    x_dest = dest_dir / "valid_x.h5.gz"
    y_dest = dest_dir / "valid_y.h5.gz"

    if not x_dest.exists():
        _stream_url(dl_key, entry["urls"]["x"], x_dest,
                    "PCam images", pct_start=0, pct_end=92)
    else:
        _dl_set(dl_key, progress_pct=92, detail="Images already present, fetching labels…")

    if not y_dest.exists():
        _stream_url(dl_key, entry["urls"]["y"], y_dest,
                    "PCam labels", pct_start=92, pct_end=98)

    _dl_set(dl_key, status="done", progress_pct=100,
            detail=f"PatchCamelyon validation split saved to {dest_dir}")


# ── Availability checks ───────────────────────────────────────────────────────

def _find_nii(directory: Path) -> list[Path]:
    """Return sorted list of .nii.gz files in a directory."""
    if not directory.is_dir():
        return []
    return sorted(directory.glob("*.nii.gz"))


def check_spleen_inference_data() -> dict:
    """
    Return info about spleen CT inference input files.

    Tier precedence: scratch → local_demo → none
    """
    for tier, data_dir in [
        ("scratch", _SCRATCH_DATA / "spleen_ct_segmentation"),
        ("local",   _LOCAL_DATA   / "spleen_ct_segmentation"),
    ]:
        files = _find_nii(data_dir)
        if files:
            return {"tier": tier, "files": files, "dir": data_dir, "n": len(files)}
    return {"tier": "none", "files": [], "dir": None, "n": 0}


def check_spleen_model() -> dict:
    """
    Return info about spleen CT model weights.

    Tier precedence: scratch → local_custom → downloadable
    """
    for tier, model_path in [
        ("scratch", _SCRATCH_MODELS / "spleen_ct_segmentation" / "models" / "model.pt"),
        ("local",   _LOCAL_MODELS   / "spleen_ct_segmentation" / "models" / "model.pt"),
    ]:
        if model_path.is_file() and model_path.stat().st_size > 1_000_000:
            return {"tier": tier, "path": model_path}
    return {"tier": "download", "path": None}


def check_spleen_train_data() -> dict:
    """
    Return info about spleen CT labeled training data (imagesTr + labelsTr).

    Tier precedence: scratch → local_downloaded (demo/data/spleen_ct_segmentation/) → synthetic
    """
    for tier, base_dir in [
        ("scratch", _SCRATCH_DATA / "spleen_ct_segmentation"),
        ("local",   _SPLEEN_TRAIN_DIR),           # demo/data/msd_spleen (downloaded)
        ("local",   _LOCAL_DATA / "spleen_ct_segmentation"),  # legacy path if present
    ]:
        img_dir = base_dir / "imagesTr"
        lbl_dir = base_dir / "labelsTr"
        imgs = _find_nii(img_dir)
        lbls = _find_nii(lbl_dir)
        if imgs and lbls and len(imgs) == len(lbls):
            return {
                "tier": tier,
                "n_pairs": len(imgs),
                "image_dir": img_dir,
                "label_dir": lbl_dir,
            }
    return {"tier": "synthetic", "n_pairs": 0, "image_dir": None, "label_dir": None}


def check_spleen_data_download() -> dict:
    """Return download state for the spleen training data."""
    img_dir = _SPLEEN_TRAIN_DIR / "imagesTr"
    lbl_dir = _SPLEEN_TRAIN_DIR / "labelsTr"
    imgs = _find_nii(img_dir)
    lbls = _find_nii(lbl_dir)
    if imgs and lbls and len(imgs) == len(lbls):
        return {"present": True, "n_pairs": len(imgs)}
    return {"present": False, "n_pairs": 0}


def check_pathol_inference_data() -> dict:
    """
    Return info about pathology inference input (WSI tile).

    Tier precedence: scratch → local_demo → none
    """
    for tier, data_dir in [
        ("scratch", _SCRATCH_DATA / "pathology_tumor_detection"),
        ("local",   _LOCAL_DATA   / "pathology_tumor_detection"),
    ]:
        tif_files = list(data_dir.glob("*.tif")) if data_dir.is_dir() else []
        if tif_files:
            return {"tier": tier, "files": tif_files, "dir": data_dir, "n": len(tif_files)}
    return {"tier": "none", "files": [], "dir": None, "n": 0}


def check_pathol_train_data() -> dict:
    """
    Return info about pathology labeled training data.

    Tier precedence:
      scratch → local WSI CSV+tiles → PCam HDF5 (downloaded) → synthetic
    """
    for tier, data_dir in [
        ("scratch", _SCRATCH_DATA / "pathology_tumor_detection"),
        ("local",   _LOCAL_DATA   / "pathology_tumor_detection"),
    ]:
        csv  = data_dir / "training.csv"
        tifs = list(data_dir.glob("*.tif")) if data_dir.is_dir() else []
        if csv.is_file() and tifs:
            return {"tier": tier, "csv": csv, "tif_files": tifs, "dir": data_dir,
                    "source": "wsi_csv"}

    # Downloaded PCam HDF5 split
    pcam_x = _PCAM_TRAIN_DIR / "valid_x.h5.gz"
    pcam_y = _PCAM_TRAIN_DIR / "valid_y.h5.gz"
    if pcam_x.is_file() and pcam_y.is_file():
        return {"tier": "local", "csv": None, "tif_files": [], "dir": _PCAM_TRAIN_DIR,
                "source": "pcam_hdf5", "n_patches": 32768}

    # Downloaded NCT-CRC-HE-7K
    nct_csv = _NCT_TRAIN_DIR / "labels.csv"
    if nct_csv.is_file():
        n = max(0, sum(1 for _ in open(nct_csv)) - 1)
        return {"tier": "local", "csv": nct_csv, "tif_files": [], "dir": _NCT_TRAIN_DIR,
                "source": "nct", "n_patches": n}

    # Downloaded LC25000
    lc25k_csv = _LC25K_TRAIN_DIR / "labels.csv"
    if lc25k_csv.is_file():
        n = max(0, sum(1 for _ in open(lc25k_csv)) - 1)
        return {"tier": "local", "csv": lc25k_csv, "tif_files": [], "dir": _LC25K_TRAIN_DIR,
                "source": "lc25k", "n_patches": n}

    return {"tier": "synthetic", "csv": None, "tif_files": [], "dir": None,
            "source": "synthetic"}


def check_pcam_data_download() -> dict:
    """Return download state for the PCam pathology training data."""
    pcam_x = _PCAM_TRAIN_DIR / "valid_x.h5.gz"
    pcam_y = _PCAM_TRAIN_DIR / "valid_y.h5.gz"
    if pcam_x.is_file() and pcam_y.is_file():
        return {"present": True, "n_patches": 32768}
    return {"present": False, "n_patches": 0}


def check_pancreas_data_download() -> dict:
    """Return download state for the MSD pancreas training data."""
    img_dir = _PANCREAS_TRAIN_DIR / "imagesTr"
    lbl_dir = _PANCREAS_TRAIN_DIR / "labelsTr"
    imgs = _find_nii(img_dir)
    lbls = _find_nii(lbl_dir)
    if imgs and lbls and len(imgs) == len(lbls):
        return {"present": True, "n_pairs": len(imgs)}
    return {"present": False, "n_pairs": 0}


def check_colon_data_download() -> dict:
    """Return download state for the MSD colon training data."""
    img_dir = _COLON_TRAIN_DIR / "imagesTr"
    lbl_dir = _COLON_TRAIN_DIR / "labelsTr"
    imgs = _find_nii(img_dir)
    lbls = _find_nii(lbl_dir)
    if imgs and lbls and len(imgs) == len(lbls):
        return {"present": True, "n_pairs": len(imgs)}
    return {"present": False, "n_pairs": 0}


def check_nct_data_download() -> dict:
    """Return download state for the NCT-CRC-HE-7K validation data."""
    csv_path = _NCT_TRAIN_DIR / "labels.csv"
    if csv_path.is_file():
        n = sum(1 for _ in open(csv_path)) - 1  # minus header
        return {"present": True, "n_patches": max(n, 0)}
    tum_dir = _NCT_TRAIN_DIR / "TUM"
    if tum_dir.is_dir():
        n = len(list(tum_dir.glob("*.tif")))
        return {"present": bool(n), "n_patches": n}
    return {"present": False, "n_patches": 0}


def check_lc25k_data_download() -> dict:
    """Return download state for the LC25000 data."""
    csv_path = _LC25K_TRAIN_DIR / "labels.csv"
    if csv_path.is_file():
        n = sum(1 for _ in open(csv_path)) - 1
        return {"present": True, "n_patches": max(n, 0)}
    colon_aca = _LC25K_TRAIN_DIR / "colon_aca"
    if colon_aca.is_dir():
        n = len(list(_LC25K_TRAIN_DIR.glob("*/*.jpeg")))
        return {"present": bool(n), "n_patches": n}
    return {"present": False, "n_patches": 0}


def check_availability(model_key: str) -> dict:
    """
    High-level availability summary for a model_key used in inference or training.

    Returns a dict with:
      inference_data  : dict from check_*_inference_data()
      model           : dict from check_*_model()   (spleen only)
      train_data      : dict from check_*_train_data()
      overall_tier    : "scratch" | "local" | "download" | "synthetic"
    """
    if model_key in ("spleen", "spleen_ct_seg"):
        inf   = check_spleen_inference_data()
        model = check_spleen_model()
        train = check_spleen_train_data()
        tiers = {inf["tier"], model["tier"], train["tier"]}
        if "scratch" in tiers:
            overall = "scratch"
        elif "local" in tiers or "download" in tiers:
            overall = "local"
        else:
            overall = "synthetic"
        return {
            "inference_data": inf,
            "model":          model,
            "train_data":     train,
            "overall_tier":   overall,
        }

    if model_key in ("pathol", "pathology_tumor_detection"):
        inf   = check_pathol_inference_data()
        train = check_pathol_train_data()
        tiers = {inf["tier"], train["tier"]}
        if "scratch" in tiers:
            overall = "scratch"
        elif "local" in tiers:
            overall = "local"
        else:
            overall = "synthetic"
        return {
            "inference_data": inf,
            "model":          {"tier": "bundled"},
            "train_data":     train,
            "overall_tier":   overall,
        }

    # Foundation models — no local data needed (synthetic only)
    return {
        "inference_data": {"tier": "synthetic"},
        "model":          {"tier": "synthetic"},
        "train_data":     {"tier": "synthetic"},
        "overall_tier":   "synthetic",
    }
