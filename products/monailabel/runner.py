# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAILabel server probe — pure I/O, no UI imports (AMD Life Science 26.08, EA).

MONAILabel 0.8.5 is the first AMD ROCm-enabled release of Project MONAI's
active-learning annotation server. This module probes a (possibly remote)
MONAILabel server for its capabilities and — new in 0.8.5 — ROCm GPU telemetry
via the /gpu endpoint. The demo tab renders whatever this returns; when no server
is reachable it shows launch instructions instead.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

log = logging.getLogger(__name__)


def _get_json(url: str, timeout: float) -> dict | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rocm-ls-demo/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError,
            ValueError, OSError) as exc:
        log.debug("MONAILabel probe %s failed: %s", url, exc)
        return None


def _get_text(url: str, timeout: float) -> str | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rocm-ls-demo/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", "replace").strip()
            return txt or None
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        log.debug("MONAILabel probe %s failed: %s", url, exc)
        return None


def probe_server(host: str, timeout: float = 2.5) -> dict:
    """
    Probe a MONAILabel server. Returns:
      {
        reachable:  bool,
        host:       str,
        info:       dict | None,   # /info/ payload (name, version, models, …)
        gpu:        dict | None,   # /gpu/ payload (ROCm GPU memory map, 0.8.5+)
        models:     list[str],
        error:      str | None,
      }
    """
    host = (host or "").rstrip("/")
    result = {"reachable": False, "host": host, "info": None, "gpu": None,
              "models": [], "error": None}
    if not host:
        result["error"] = "No MONAILABEL host configured."
        return result

    info = _get_json(f"{host}/info/", timeout)
    if info is None:
        result["error"] = f"No MONAILabel server reachable at {host}"
        return result

    result["reachable"] = True
    result["info"] = info
    models = info.get("models", {})
    result["models"] = sorted(models.keys()) if isinstance(models, dict) else list(models or [])

    # ROCm-aware GPU telemetry (AMD port). Newer builds return a rocm-smi text dump at
    # /logs/gpu; older ones exposed a JSON map at /gpu. Tolerate absence.
    gpu = _get_json(f"{host}/gpu/", timeout) or _get_json(f"{host}/gpu", timeout)
    if not gpu:
        smi = _get_text(f"{host}/logs/gpu", timeout)
        if smi:
            gpu = {"raw_smi": smi}
    result["gpu"] = gpu
    return result


# ── Input volumes: the studies the server can segment ────────────────────────

# Where uploads land. Kept off the repo tree and bounded (see save_upload) because the
# demo node's /app filesystem runs close to full.
_ALL_ORGANS = "__all__"          # sentinel for the 'All structures' choice
UPLOAD_DIR = "/app/demo/data/uploads"
_MAX_UPLOAD_BYTES = 300 * 1024 * 1024        # a chest/abdomen CT .nii.gz is ~10-60 MB
_KEEP_UPLOADS = 5                            # newest N retained; older ones pruned

_STUDY_DIRS = (
    "/app/demo/data/msd_spleen/imagesTr", "demo/data/msd_spleen/imagesTr",
    "/app/demo/data/msd_spleen/imagesTs", "demo/data/msd_spleen/imagesTs",
    "/app/demo/data/msd_spleen",          "demo/data/msd_spleen",
)


def _nii_files(d: str) -> list[str]:
    import glob
    import os
    out = []
    for pat in ("*.nii.gz", "*.nii"):
        out += [f for f in glob.glob(os.path.join(d, pat))
                # macOS AppleDouble sidecars look like volumes to glob but are 4 KB of junk
                if not os.path.basename(f).startswith("._")]
    return out


def list_volumes(limit: int = 60) -> list[dict]:
    """Input volumes the user can pick, uploads first then the bundled study set.

    Returns [{"path", "name", "label", "source"}]. Deduplicated by basename so the same
    file reached through two mount paths appears once.
    """
    import os
    seen: set[str] = set()
    out: list[dict] = []

    for f in sorted(_nii_files(UPLOAD_DIR), key=lambda p: -os.path.getmtime(p)):
        base = os.path.basename(f)
        if base in seen:
            continue
        seen.add(base)
        out.append({"path": f, "name": base, "source": "upload",
                    "label": f"⬆ {base}  (uploaded)"})

    for d in _STUDY_DIRS:
        if not os.path.isdir(d):
            continue
        tag = "imagesTs" if d.rstrip("/").endswith("imagesTs") else "imagesTr"
        for f in sorted(_nii_files(d)):
            base = os.path.basename(f)
            if base in seen:
                continue
            seen.add(base)
            mb = os.path.getsize(f) / 1e6
            out.append({"path": f, "name": base, "source": "msd_spleen",
                        "label": f"{base}  ·  MSD Spleen / {tag}  ·  {mb:.0f} MB"})
        if len(out) >= limit:
            break
    return out[:limit]


def default_volume() -> str | None:
    vols = list_volumes()
    return vols[0]["path"] if vols else None


def save_upload(filename: str, contents: str) -> dict:
    """Persist a dcc.Upload payload ("data:…;base64,…") as a .nii/.nii.gz study.

    Rejects anything that is not NIfTI, or larger than _MAX_UPLOAD_BYTES — the demo node's
    /app is ~99% full, so an unbounded upload would take the whole app down with it.
    """
    import base64
    import os
    import re

    name = os.path.basename(filename or "").strip()
    if not re.search(r"\.nii(\.gz)?$", name, re.I):
        return {"ok": False, "error": f"{name or 'file'} is not a NIfTI volume "
                                      "(.nii or .nii.gz)."}
    try:
        payload = contents.split(",", 1)[1] if "," in contents else contents
        raw = base64.b64decode(payload)
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"could not decode upload: {exc}"}
    if len(raw) > _MAX_UPLOAD_BYTES:
        return {"ok": False, "error": f"{name} is {len(raw)/1e6:.0f} MB — the limit is "
                                      f"{_MAX_UPLOAD_BYTES/1e6:.0f} MB."}

    try:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        # Sanitise: keep the basename only, no traversal.
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        dest = os.path.join(UPLOAD_DIR, safe)
        with open(dest, "wb") as fh:
            fh.write(raw)
    except OSError as exc:
        return {"ok": False, "error": f"could not save upload: {exc}"}

    # Validate it actually parses as a volume before offering it for inference, so a
    # corrupt file fails here with a clear message rather than deep inside the server.
    try:
        import nibabel as nib
        shape = tuple(int(x) for x in nib.load(dest).shape)
        if len(shape) < 3:
            raise ValueError(f"expected a 3D volume, got shape {shape}")
    except Exception as exc:                                     # noqa: BLE001
        try:
            os.unlink(dest)
        except OSError:
            pass
        return {"ok": False, "error": f"{name} is not a readable 3D NIfTI volume: {exc}"}

    _prune_uploads()
    return {"ok": True, "path": dest, "name": safe, "shape": shape,
            "size_mb": round(len(raw) / 1e6, 1)}


def _prune_uploads() -> None:
    """Keep only the newest _KEEP_UPLOADS uploads — /app has little headroom."""
    import os
    try:
        files = sorted(_nii_files(UPLOAD_DIR), key=lambda p: -os.path.getmtime(p))
        for stale in files[_KEEP_UPLOADS:]:
            try:
                os.unlink(stale)
                log.info("pruned old upload %s", stale)
            except OSError:
                pass
    except OSError:
        pass


# ── Models the server exposes, split by how they can be driven ───────────────

# MONAILabel model types and what each needs. Only the first two can be driven by a
# single click; the rest need per-voxel prompts (clicks/scribbles) that belong in a
# viewer like OHIF, not in a one-button demo panel. They are still listed so the breadth
# of the server is visible — just not pretended to be one-click.
_ONE_CLICK_TYPES = ("segmentation", "deepedit")
_TYPE_NOTE = {
    "segmentation": "one-click auto-segmentation",
    "deepedit":     "auto-seg, refinable with clicks",
    "deepgrow":     "needs click prompts — drive from OHIF",
    "scribbles":    "needs scribbles — drive from OHIF",
}


def list_models(info: dict | None) -> list[dict]:
    """Flatten /info/ models into [{key, type, dim, labels, one_click, note}]."""
    models = (info or {}).get("models") or {}
    out = []
    for key, meta in models.items():
        if not isinstance(meta, dict):
            continue
        mtype = str(meta.get("type") or "")
        labels = meta.get("labels") or {}
        if isinstance(labels, list):                 # some apps return a bare list
            labels = {n: i + 1 for i, n in enumerate(labels)}
        out.append({
            "key": key,
            "type": mtype,
            "dim": meta.get("dimension"),
            "labels": {k: int(v) for k, v in labels.items() if str(v).isdigit()},
            "one_click": mtype in _ONE_CLICK_TYPES,
            "note": _TYPE_NOTE.get(mtype, mtype or "interactive"),
            "description": str(meta.get("description") or ""),
        })
    # Order: pure auto-segmentation first (it needs nothing but a volume, so it is the
    # right default), then the other one-click model, then the prompt-driven ones.
    _rank = {"segmentation": 0, "deepedit": 1}
    out.sort(key=lambda m: (not m["one_click"], _rank.get(m["type"], 9), m["key"].lower()))
    return out


# ── Live auto-segmentation (calls the server's /infer, renders the result) ─────

_PALETTE = None


def _palette():
    global _PALETTE
    if _PALETTE is not None:
        return _PALETTE
    import colorsys
    import numpy as np
    pal = np.zeros((256, 3), dtype=np.uint8)
    h = 0.11
    for i in range(1, 256):
        h = (h + 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.62 + 0.18 * ((i * 7) % 3) / 2.0,
                                      0.88 - 0.16 * ((i * 5) % 2))
        pal[i] = (int(r * 255), int(g * 255), int(b * 255))
    _PALETTE = pal
    return pal


def _to_png(arr_rgb, size=512, smooth=False):
    import io, base64
    from PIL import Image
    im = Image.fromarray(arr_rgb, mode="RGB").resize(
        (size, size), Image.BICUBIC if smooth else Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _gray_rgb(sl):
    import numpy as np
    a = sl.astype("float32"); a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
    g = (a * 255).astype("uint8")
    return np.stack([g, g, g], -1)


def _overlay_rgb(ct_sl, lab_sl, alpha=0.5):
    import numpy as np
    base = _gray_rgb(ct_sl).astype("float32")
    pal = _palette()
    color = pal[np.clip(lab_sl.astype(int), 0, 255)].astype("float32")
    mask = (lab_sl > 0)[..., None]
    return np.where(mask, (1 - alpha) * base + alpha * color, base).astype("uint8")


def _output_index_map(labels: dict, present: list[int]) -> dict[int, str]:
    """Map the label indices in a returned segmentation back to structure names.

    This is NOT simply ``/info/``'s ``{name: index}`` inverted. MONAILabel's radiology app
    re-indexes its inference output sequentially — the network emits one channel per label
    in label order, so the written volume uses 1..N regardless of the dataset indices the
    model was trained with. For the deepedit models here, /info/ reports
    ``{spleen:1, right kidney:2, left kidney:3, liver:6, stomach:7, aorta:8, IVC:9}``
    while the returned volume contains 1..7. Trusting /info/ makes "Liver" (6) select what
    is actually the aorta.

    Verified against ground truth rather than assumed: for spleen_10, returned index 1
    scores Dice 0.897 against the MSD Spleen label (53,184 voxels vs 53,071), and index 4
    holds 507k voxels — the liver, at sequential position 4.

    Both conventions are handled: if every index present is a valid /info/ index we use
    that map, otherwise we fall back to sequential order. Where the two agree the answer
    is the same either way.
    """
    non_bg = {k: int(v) for k, v in (labels or {}).items() if int(v) != 0}
    if not non_bg:
        return {v: f"label {v}" for v in present}
    info_map = {v: k for k, v in non_bg.items()}
    if present and set(present) <= set(info_map):
        return {v: info_map[v] for v in present}
    ordered = [k for k, _ in sorted(non_bg.items(), key=lambda kv: kv[1])]
    seq_map = {i + 1: name for i, name in enumerate(ordered)}
    return {v: seq_map.get(v, f"label {v}") for v in present}


def run_auto_seg(host: str, model: str = "deepedit_seg", timeout: float = 120.0,
                 volume: str | None = None, organ: str | None = None,
                 labels: dict | None = None) -> dict:
    """POST an abdominal CT to the server's auto-seg model; render the result.

    Everything here is a REAL round-trip to the connected MONAILabel server on the GPU —
    no fabricated numbers.

    ``volume`` is a path from :func:`list_volumes` (defaults to the first available).
    ``organ`` restricts the overlay to one structure; ``labels`` is that model's
    ``{name: index}`` map from /info/. The server always returns the full multi-organ
    label map — the restriction is applied here, after inference, so the per-organ voxel
    counts reported alongside it are measured from the same returned volume.
    """
    import os
    import time
    import numpy as np

    img = volume if (volume and os.path.isfile(volume)) else default_volume()
    if not img:
        return {"ok": False, "error": "no CT volume available — upload a .nii.gz or "
                                      "run setup.sh to fetch the MSD Spleen study set"}

    try:
        import nibabel as nib
        import requests
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"missing dependency: {exc}"}

    t0 = time.perf_counter()
    try:
        with open(img, "rb") as fh:
            resp = requests.post(
                f"{host}/infer/{model}", params={"output": "image"},
                files={"file": (os.path.basename(img), fh, "application/octet-stream")},
                data={"params": "{}"}, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"inference request failed: {exc}"}
    time_ms = (time.perf_counter() - t0) * 1000.0

    import tempfile
    try:
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tf:
            tf.write(resp.content); seg_path = tf.name
        seg = np.asarray(nib.load(seg_path).get_fdata())
        ct  = np.asarray(nib.load(img).get_fdata())
        os.unlink(seg_path)
    except Exception as exc:                                     # noqa: BLE001
        return {"ok": False, "error": f"could not parse segmentation: {exc}"}

    if seg.shape != ct.shape:                                    # align if the server resampled
        z = min(seg.shape[-1], ct.shape[-1])
        seg, ct = seg[..., :z], ct[..., :z]

    labels = labels or {}
    present = [int(v) for v in np.unique(seg) if int(v) != 0]
    idx_to_name = _output_index_map(labels, present)

    # Voxel count per structure, measured on the volume the server actually returned.
    organ_counts = [{"name": idx_to_name.get(v, f"label {v}"), "index": v,
                     "voxels": int((seg == v).sum())} for v in present]
    organ_counts.sort(key=lambda d: -d["voxels"])

    # Organ focus: keep only the chosen structure in the label map used for the overlay.
    focus_idx = None
    focus_note = None
    if organ and organ != _ALL_ORGANS:
        name_to_idx = {v: k for k, v in idx_to_name.items()}
        focus_idx = name_to_idx.get(organ)
        if focus_idx is None and organ in labels:
            # The organ is a label of this model but absent from the returned volume.
            focus_idx = -1
        if focus_idx is None:
            focus_note = f"'{organ}' is not a label of {model} — showing all structures."
        elif int(focus_idx) < 0 or int(focus_idx) not in present:
            focus_note = (f"{model} found no {organ} in this volume — showing all "
                          f"{len(present)} structures it did find.")
            focus_idx = None
        else:
            seg = np.where(seg == int(focus_idx), seg, 0)

    # Pick the axial slice with the most to show: most distinct labels normally, or the
    # largest cross-section of the focused organ when one is selected.
    span = range(max(1, ct.shape[-1] // 12), ct.shape[-1] - ct.shape[-1] // 12,
                 max(1, ct.shape[-1] // 60))
    def _score(k):
        sl = seg[..., k]
        return int((sl > 0).sum()) if focus_idx else len(np.unique(sl[sl > 0]))
    best_idx = max(span, key=_score, default=ct.shape[-1] // 2)
    if _score(best_idx) == 0:
        best_idx = ct.shape[-1] // 2

    ct_sl  = np.rot90(ct[..., best_idx])
    lab_sl = np.rot90(seg[..., best_idx])
    n_struct = len(present) if not focus_idx else 1

    return {
        "ok": True, "model": model, "time_ms": round(time_ms, 1),
        "n_structures": n_struct, "ct_name": os.path.basename(img),
        "organ": organ or _ALL_ORGANS, "organ_note": focus_note,
        "organ_counts": organ_counts[:8],
        "slice_idx": int(best_idx), "n_slices": int(ct.shape[-1]),
        "ct_png": _to_png(_gray_rgb(ct_sl), 512, smooth=True),
        "overlay_png": _to_png(_overlay_rgb(ct_sl, lab_sl), 512, smooth=False),
        "error": None,
    }
