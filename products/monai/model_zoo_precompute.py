# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Offline precompute of Model Zoo segmentation overlays — AMD Life Science 26.08.

WHY THIS EXISTS
---------------
The live Model Zoo tab measures *real* inference latency on-GPU at click time, but a
clean, clinically-plausible segmentation needs each bundle's OWN preprocessing
(spacing / orientation / intensity window) plus a full-resolution sliding-window pass —
too slow and too fragile to run live in a demo. So we run each validated bundle ONCE,
here, offline, with its real weights and its own inference config, and cache a colored,
labeled overlay PNG per bundle. The live tab loads that PNG (see
`model_zoo_runner.load_precomputed_overlay`) and shows it beside the real latency.

Nothing here is fabricated: every overlay is a real forward pass of the real bundle
network on a real CT volume. If a bundle can't be run cleanly (e.g. VISTA-3D is
prompt-driven), it is SKIPPED — the live tab then falls back to the grayscale CT slice
for that bundle. We never show one model's output under another model's name.

USAGE (run on a GPU node with the bundles downloaded — see MODEL_ZOO.md)
-----------------------------------------------------------------------
    python -m products.monai.model_zoo_precompute            # all bundles
    python -m products.monai.model_zoo_precompute vista3d    # one/some bundles
    python -m products.monai.model_zoo_precompute --ct demo/data/msd_spleen/imagesTr/spleen_10.nii.gz

Writes:  demo/model_zoo_overlays/<bundle_key>.json  (base64 PNGs + metadata)

ADDING A NEW BUNDLE: see products/monai/MODEL_ZOO.md § "Adding a bundle".
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from products.monai.model_zoo_runner import BUNDLES, _ZOO_DIR, _OVERLAY_DIR, _resolve_bundle

log = logging.getLogger("model_zoo_precompute")

# ── Anatomical color scheme ───────────────────────────────────────────────────
# Colors are assigned by STRUCTURE NAME, not by label id, so every organ family reads
# the way a clinician expects (liver warm tan, spleen plum, lungs steel blue, bone ivory,
# arteries red, veins blue). A golden-angle HSV ramp keyed on id — the previous scheme —
# produced neon purple/lime/magenta and a rainbow spine, which reads as a CS demo rather
# than a medical image. Matched loosely to the TotalSegmentator / 3D Slicer conventions
# that radiologists already know.
_ANATOMY: list[tuple[tuple[str, ...], tuple[int, int, int]]] = [
    # (name substrings, RGB) — first match wins, so put specific before generic.
    (("liver",),                       (198, 136,  84)),   # warm tan
    (("spleen",),                      (150,  92, 164)),   # plum
    (("kidney", "kideny"),             (186,  88,  78)),   # brick
    (("adrenal",),                     (214, 190, 110)),
    (("gallbladder",),                 ( 94, 176, 126)),   # bile green
    (("pancreas",),                    (226, 186, 112)),
    (("stomach",),                     (206, 154,  98)),
    (("duodenum", "small_bowel", "colon", "intestine"), (196, 162, 120)),
    (("esophagus",),                   (192, 150, 188)),
    (("urinary_bladder", "bladder"),   (222, 210, 128)),
    (("prostate", "uterus"),           (196, 150, 160)),
    (("aorta", "artery", "iliac_arter"), (196,  62,  62)),  # arterial red
    (("vena_cava", "portal", "vein", "iliac_vena"), ( 74, 114, 196)),  # venous blue
    (("heart", "atrium", "ventricle", "myocardium"), (204,  96, 106)),
    (("pulmonary",),                   (150,  96, 170)),
    (("lung",),                        (122, 172, 212)),   # steel blue
    (("trachea", "airway", "bronch"),  (138, 196, 206)),
    (("thyroid",),                     (214, 156, 128)),
    (("brain",),                       (222, 198, 196)),
    (("spinal_cord",),                 (232, 214, 128)),
    (("vertebrae", "sacrum", "rib", "hip", "femur", "humerus",
      "scapula", "clavicula", "sternum", "skull", "costal"), (228, 223, 208)),  # bone ivory
    (("iliopsoas", "gluteus", "autochthon", "muscle"), (178, 110, 110)),  # muscle
]

# Subtle per-member variation inside a family (e.g. vertebrae T9…L5, ribs) so neighbouring
# structures stay distinguishable without leaving the family's color identity.
_FAMILY_SHADE = (0.86, 0.94, 1.0, 1.07, 1.14)


def _muted_fallback(i: int) -> tuple[int, int, int]:
    """Desaturated, well-spaced color for ids with no name match (never neon)."""
    import colorsys
    h = (0.08 + 0.61803398875 * i) % 1.0
    s = 0.42 + 0.10 * (i % 3)          # low saturation keeps it clinical
    v = 0.72 + 0.10 * (i % 2)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _build_palette(names: dict[int, str] | None = None, n: int = 256) -> np.ndarray:
    """LUT (n,3) mapping label id → anatomical color, using the bundle's channel_def names."""
    names = names or {}
    pal = np.zeros((n, 3), dtype=np.uint8)
    fam_seen: dict[int, int] = {}
    for i in range(1, n):
        nm = str(names.get(i, "")).lower()
        rgb = None
        for fi, (keys, base) in enumerate(_ANATOMY):
            if any(k in nm for k in keys):
                k = fam_seen.get(fi, 0)
                fam_seen[fi] = k + 1
                f = _FAMILY_SHADE[k % len(_FAMILY_SHADE)]
                rgb = tuple(int(np.clip(c * f, 0, 255)) for c in base)
                break
        pal[i] = rgb if rgb is not None else _muted_fallback(i)
    return pal


# Default LUT (no names) — callers rebuild it per-bundle once channel_def is known.
_PALETTE = _build_palette()


def _ct_pool() -> list[Path]:
    """All usable CT volumes, sorted (skips macOS AppleDouble sidecars)."""
    for d in (Path("demo/data/msd_spleen/imagesTr"),
              Path("demo/data/msd_spleen/imagesTs"),
              Path("demo/data/spleen_ct_segmentation")):
        if d.is_dir():
            vols = [f for f in sorted(d.glob("spleen_*.nii.gz"))
                    if not f.name.startswith("._")]
            if vols:
                return vols
    return []


def _find_ct(explicit: str | None, bundle_key: str = "") -> Path | None:
    """Pick the CT to segment — a DIFFERENT patient per bundle.

    Every bundle used to precompute against the first volume in the directory, so the tab
    showed the same anatomy under five different model names and the bundles read as
    near-identical. The dataset has ~40 volumes, so each bundle gets its own patient:
    visually distinct, and still honest (all are MSD Spleen CTs). Deterministic, so a
    re-run of the precompute reproduces the same picture for a given bundle.
    """
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    vols = _ct_pool()
    if not vols:
        return None
    if not bundle_key:
        return vols[0]
    idx = sum(ord(c) for c in bundle_key) % len(vols)
    return vols[idx]


def _bundle_root(cfg: dict) -> Path | None:
    root = _ZOO_DIR / cfg["bundle"]
    return root if (root / "configs").is_dir() else None


@contextlib.contextmanager
def _torch_load_weights_only_off():
    """Make bare ``torch.load(...)`` inside bundle configs behave pre-torch-2.6.

    torch 2.6 flipped ``torch.load``'s ``weights_only`` default to True. Model-zoo bundles
    authored before that call it bare — DiNTS evaluates
    ``$torch.load(__local_refs['arch_ckpt_path'], ...)`` to fetch its SEARCHED ARCHITECTURE
    (a pickled dict of arch codes, not tensors), which now raises and surfaces only as
    "Failed to evaluate ConfigExpression". These files ship inside the bundle we just
    downloaded from the model zoo, so loading them full-fidelity is the intended behaviour.
    Scoped to bundle parsing and restored immediately.
    """
    import torch
    orig = torch.load

    def _patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig(*args, **kwargs)

    torch.load = _patched
    try:
        yield
    finally:
        torch.load = orig


def _load_network(parser, root: Path, device):
    """Instantiate the bundle network and load model.pt (strict=False).

    Handles the MONAI 1.6 SwinUNETR change (``img_size`` removed) by dropping that
    key from the config node and retrying, mirroring the live runner's behavior.
    """
    import torch
    parser["device"] = f"$torch.device('{device.type}')"
    net, last = None, None
    for key in ("network_def", "network"):
        try:
            net = parser.get_parsed_content(key, instantiate=True)
            break
        except Exception as exc:                                 # noqa: BLE001
            last = exc
            if "img_size" in str(exc):
                try:
                    node = parser[key]
                    if isinstance(node, dict) and "img_size" in node:
                        node.pop("img_size", None)
                        parser[key] = node
                        net = parser.get_parsed_content(key, instantiate=True)
                        break
                except Exception as exc2:                        # noqa: BLE001
                    last = exc2
    if net is None:
        raise RuntimeError(f"network build failed: {last}")
    net = net.to(device)
    for ck in ("models/model.pt", "models/model.ts"):
        f = root / ck
        if f.is_file():
            sd = torch.load(str(f), map_location=device, weights_only=False)
            if isinstance(sd, dict):
                sd = sd.get("state_dict") or sd.get("model") or sd
            try:
                net.load_state_dict(sd, strict=False)
            except Exception as exc:                             # noqa: BLE001
                log.warning("  partial weight load: %s", exc)
            break
    net.eval()
    return net


def _preprocess(parser, ct_path: Path):
    """Run the bundle's own preprocessing Compose on a single CT → (C,H,W,D) tensor."""
    pre, last = None, None
    for key in ("preprocessing", "pre_transforms", "preprocessing_transforms",
                "validate#preprocessing"):
        try:
            pre = parser.get_parsed_content(key)
            break
        except Exception as exc:                                 # noqa: BLE001
            last = exc
    if pre is None:
        raise RuntimeError(f"preprocessing build failed: {last}")
    # Some bundles (DeepEdit) express `preprocessing` as a Compose over concatenated
    # sub-lists; when that expression fails to resolve we fall through to a key like
    # `preprocessing_transforms`, which is a plain LIST of transforms rather than a
    # callable — calling it raised "'list' object is not callable". Wrap it.
    if isinstance(pre, (list, tuple)):
        from monai.transforms import Compose
        pre = Compose(list(pre))
    data = pre({"image": str(ct_path)})
    img = data["image"] if isinstance(data, dict) else data
    return img


def _infer_bundle(cfg: dict, ct_path: Path, device):
    """Real bundle inference via ConfigParser. Returns (ct_vol_np, label_vol_np)."""
    import torch
    from monai.bundle import ConfigParser

    root = _bundle_root(cfg)
    if root is None:
        raise RuntimeError("bundle not downloaded")
    conf = None
    for c in ("configs/inference.json", "configs/inference.yaml"):
        if (root / c).is_file():
            conf = root / c
            break
    if conf is None:
        raise RuntimeError("no inference config in bundle")

    # Bundles may reference their OWN python (DeepEdit's preprocessing uses
    # `scripts.transforms.OrientationGuidanceMultipleLabelDeepEditd`). Without the bundle
    # root on sys.path those classes fail to resolve, the full `preprocessing` Compose
    # silently falls back to a partial transform list — skipping the resize and the
    # guidance setup — and the network then sees a wrongly-shaped volume and emits noise.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    parser = ConfigParser()
    parser.read_config(str(conf))
    for meta in ("configs/metadata.json",):
        if (root / meta).is_file():
            try:
                parser.read_meta(str(root / meta))
            except Exception:                                    # noqa: BLE001
                pass
    parser["bundle_root"] = str(root)

    with _torch_load_weights_only_off():
        net = _load_network(parser, root, device)
    img = _preprocess(parser, ct_path)                            # (C,H,W,D)
    img_t = torch.as_tensor(np.asarray(img)).float()
    if img_t.ndim == 3:
        img_t = img_t.unsqueeze(0)
    # DeepEdit takes image + 2 click channels (positive/negative user clicks). Running it
    # with zero-filled click channels is its AUTOMATIC mode — exactly what the live runner
    # does in _load_sample_ct. Without this the forward pass dies with
    # "expected input[1, 1, …] to have 3 channels, but got 1".
    want_ch = int(cfg.get("in_channels", 1) or 1)
    if img_t.shape[0] < want_ch:
        pad = torch.zeros((want_ch - img_t.shape[0], *img_t.shape[1:]), dtype=img_t.dtype)
        img_t = torch.cat([img_t, pad], dim=0)
    x = img_t.unsqueeze(0).to(device)                            # (1,C,H,W,D)

    from monai.inferers import SlidingWindowInferer
    inferer = None
    try:
        inferer = parser.get_parsed_content("inferer")
    except Exception:                                            # noqa: BLE001
        pass
    # Force patch-based inference unless the bundle already asks for it. A SimpleInferer
    # pushes the WHOLE volume through the net, and DeepEdit's DynUNet then fails on a
    # 512×512×104 input ("Expected size 14 but got size 13") because the depth does not
    # survive its downsample/upsample ladder. Sliding windows keep the net on roi-sized
    # patches, which is what it was trained on.
    if not isinstance(inferer, SlidingWindowInferer):
        inferer = SlidingWindowInferer(roi_size=cfg["roi"], sw_batch_size=1, overlap=0.25)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = inferer(x, net)
        else:
            out = inferer(x, net)
    out = out.float()
    label = out.argmax(dim=1)[0].cpu().numpy()                   # (H,W,D) int labels
    ct = img_t[0].cpu().numpy()                                  # first channel (H,W,D)
    return ct, label


# Open-vocabulary bundles predict 100+ classes, including every rib, costal cartilage and
# wall muscle. Drawing all of them buries the anatomy under contours. For those we render a
# curated set of major organs and state the full predicted count alongside, so nothing is
# hidden, just prioritised.
#
# Curating by NAME rather than by volume: the largest structures by voxel count are the
# body-wall ones (costal cartilages, autochthon muscles, subcutaneous tissue), which are
# fragmented and produce exactly the confetti we are trying to avoid. These are the organs
# a clinician would actually name on an abdominal CT.
_MAJOR_ORGANS = (
    "liver", "spleen", "kidney", "lung", "heart", "stomach", "pancreas", "aorta",
    "gallbladder", "esophagus", "duodenum", "small bowel", "colon", "bladder",
    "vena cava", "portal vein", "adrenal", "trachea", "prostate", "uterus",
)
_CURATE_ORGANS: set[str] = set()


def _clean_labels(ct: np.ndarray, label: np.ndarray, min_voxels: int = 400,
                  names: dict | None = None, curate: bool = False) -> np.ndarray:
    """Drop predictions outside the patient, and speckle-sized structures.

    Open-vocabulary models (VISTA-3D in automatic "everything" mode) score every voxel,
    including air and the scanner table, so the raw map is peppered with tiny spurious
    structures across the whole field of view. Rendered, that confetti buries the real
    anatomy and reads as a broken test rather than a segmentation.

    This removes only things that cannot be anatomy: labels outside the body, and
    structures too small to be a real organ. It never invents or relabels anything.
    """
    try:
        from scipy import ndimage
    except Exception:                                            # noqa: BLE001
        return label

    lo, hi = _window(ct)
    body = ct > (lo + 0.12 * (hi - lo))                          # everything denser than air
    body = ndimage.binary_closing(body, iterations=2)
    cc, n = ndimage.label(body)
    if n > 1:                                                    # keep the patient, drop table/bore
        sizes = ndimage.sum(body, cc, range(1, n + 1))
        body = cc == (int(np.argmax(sizes)) + 1)
    body = ndimage.binary_fill_holes(body)
    body = ndimage.binary_dilation(body, iterations=2)           # don't clip skin/edges

    out = np.where(body, label, 0).astype(label.dtype)
    ids, counts = np.unique(out[out > 0], return_counts=True)
    keep = {int(i) for i, c in zip(ids, counts) if c >= min_voxels}
    if curate and names:
        major = {lid for lid in keep
                 if any(k in str(names.get(lid, "")).lower() for k in _MAJOR_ORGANS)}
        if len(major) >= 5:                    # only if curation leaves a real scene
            keep = major
    out[~np.isin(out, list(keep) or [-1])] = 0
    before, after = len(np.unique(label[label > 0])), len(keep)
    log.info("  cleaned: %d → %d structures (body mask, <%d-voxel speckle%s)",
             before, after, min_voxels, ", major organs only" if curate else "")
    return out


def _best_slice(label: np.ndarray):
    """Pick the (axis, index) that makes the best hero image: most structures, then most
    of them actually visible.

    Ranking on distinct-label-count ALONE breaks down for single-organ bundles (DeepEdit
    segments only spleen, DiNTS only pancreas): every slice containing the organ scores 1,
    so the first one scanned wins and the organ shows up as a few stray pixels. Area is the
    tie-break, so those bundles land where the organ is largest and the result reads as a
    segmentation instead of a speck.
    """
    # Axes 1 and 2 only (coronal / axial). Axis 0 is sagittal here, which cuts along the
    # body wall and yields an unreadable hero image even when the segmentation is good.
    best = (1, label.shape[1] // 2, -1, -1.0)
    for axis in (1, 2):
        n = label.shape[axis]
        # scan a subset for speed, keep the richest
        for idx in range(n // 6, n - n // 6, max(1, n // 40)):
            sl = np.take(label, idx, axis=axis)
            fg = sl > 0
            distinct = int(len(np.unique(sl[fg])))
            area = float(fg.mean())
            if (distinct, area) > (best[2], best[3]):
                best = (axis, idx, distinct, area)
    return best[0], best[1], best[2]


def _b64_png(arr_rgb: np.ndarray) -> str:
    """Encode an already-sized RGB array as base64 PNG (no resampling)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr_rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# Rendered overlays are written here as ordinary files and referenced by URL, instead of
# being inlined as base64 in every callback response. They are identical on every run, so
# inlining them re-sent ~600 KB per click; on the demo link (~250 KB/s over VPN) that was
# ~2.5 s of dead time per run with the GPU idle. As /assets files the browser caches them
# after the first view and later runs transfer only the numbers.
_ASSET_SUBDIR = Path("assets/model_zoo")


def _write_asset(arr_rgb: np.ndarray, name: str, quality: int = 88) -> str:
    """Write an RGB array to assets/model_zoo/<name>.jpg → returns its Dash URL path.

    JPEG, not PNG: these are photographic CT renders, where PNG is a poor fit (the hero
    pair alone was 350 KB as PNG vs ~45 KB as high-quality JPEG).
    """
    from PIL import Image
    out_dir = Path(__file__).resolve().parents[2] / _ASSET_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = out_dir / f"{name}.jpg"
    Image.fromarray(arr_rgb, mode="RGB").save(fn, format="JPEG", quality=quality,
                                              optimize=True, progressive=True)
    return f"/{_ASSET_SUBDIR.as_posix()}/{fn.name}"


def _to_png_b64(arr_rgb: np.ndarray, size: int = 512, smooth: bool = False) -> str:
    from PIL import Image
    im = Image.fromarray(arr_rgb, mode="RGB")
    # square, upscaled for a crisp demo tile — bicubic for CT, nearest for label overlays
    im = im.resize((size, size), Image.BICUBIC if smooth else Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _label_names(cfg: dict) -> dict:
    """id → organ name from the bundle's metadata channel_def (empty if unavailable)."""
    import json
    root = _bundle_root(cfg)
    if root is None:
        return {}
    meta = root / "configs" / "metadata.json"
    if not meta.is_file():
        return {}
    try:
        d = json.loads(meta.read_text())
        cd = (d.get("network_data_format", {}).get("outputs", {})
              .get("pred", {}).get("channel_def", {}))
        return {int(k): str(v) for k, v in cd.items()}
    except Exception:                                            # noqa: BLE001
        return {}


def _filmstrip(ct: np.ndarray, label: np.ndarray, axis: int, k: int = 3,
               win: tuple[float, float] | None = None,
               lut: np.ndarray | None = None, key: str = "") -> list:
    """k overlay thumbnails spread across the volume (low/mid/high) for a 3-slice montage.

    Picks evenly-spaced positions among slices that actually contain foreground, so the
    filmstrip shows organ coverage through the volume rather than empty end-slices.
    """
    n = label.shape[axis]
    fg = [i for i in range(n // 8, n - n // 8)
          if np.count_nonzero(np.take(label, i, axis=axis)) > 0]
    if not fg:
        return []
    picks = sorted({fg[int(t * (len(fg) - 1))] for t in np.linspace(0.15, 0.85, k)})
    strip = []
    for idx in picks:
        cs = np.rot90(np.take(ct, idx, axis=axis))
        ls = np.rot90(np.take(label, idx, axis=axis))
        n_here = int(len(np.unique(ls[ls > 0])))
        # Already rendered at the target size (and windowed against the whole volume, so
        # every frame shares one brightness) — no second resize.
        img = _overlay_rgb(cs, ls, win=win, size=300, lut=lut)
        entry = {"label": f"slice {idx} · {n_here} structures"}
        if key:
            entry["url"] = _write_asset(img, f"{key}_fs{len(strip)}", quality=86)
        else:
            entry["png"] = _b64_png(img)
        strip.append(entry)
    return strip


def _build_legend(lab_slice: np.ndarray, names: dict, top: int = 20,
                  lut: np.ndarray | None = None) -> list:
    """Organs present in the slice, largest first → [{name, rgb, id}] for the color legend.

    Colors MUST come from the same LUT used to render the overlay, or the legend swatches
    would not match the picture.
    """
    pal = _PALETTE if lut is None else lut
    ids, counts = np.unique(lab_slice[lab_slice > 0], return_counts=True)
    order = np.argsort(counts)[::-1]
    out = []
    for i in order[:top]:
        lid = int(ids[i])
        name = names.get(lid, f"structure {lid}")
        rgb = pal[min(lid, len(pal) - 1)]
        out.append({"id": lid, "name": name,
                    "rgb": f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"})
    return out


def _window(vol: np.ndarray) -> tuple[float, float]:
    """Robust display window for a CT volume, computed ONCE and reused for every slice.

    Per-slice min/max (the previous behavior) made each thumbnail normalize to its own
    extremes, so the filmstrip frames came out at visibly different brightness and a
    single bright voxel flattened the whole image. Percentiles ignore those outliers.
    """
    a = vol[np.isfinite(vol)]
    if a.size == 0:
        return 0.0, 1.0
    # Keep the top end near the true max: a tight upper percentile (99) lands *inside* soft
    # tissue on an abdominal CT, so everything above it saturates and the body washes out
    # to near-white. 99.9 trims only stray hot voxels while leaving bone at the top of the
    # ramp, which preserves the mid-grey tissue contrast radiologists read.
    lo, hi = np.percentile(a, (0.5, 99.9))
    if hi - lo < 1e-6:
        lo, hi = float(a.min()), float(a.max())
    return float(lo), float(max(hi, lo + 1e-6))


def _gray_u8(ct_slice: np.ndarray, win: tuple[float, float] | None = None) -> np.ndarray:
    lo, hi = win if win else _window(ct_slice)
    a = (ct_slice.astype(np.float32) - lo) / (hi - lo)
    return (np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)


def _grayscale_rgb(ct_slice: np.ndarray, win: tuple[float, float] | None = None) -> np.ndarray:
    g = _gray_u8(ct_slice, win)
    return np.stack([g, g, g], axis=-1)


def _upscale(arr: np.ndarray, size: int, nearest: bool) -> np.ndarray:
    """Resize a 2-D array; NEAREST for label maps (hard edges), BICUBIC for CT."""
    from PIL import Image
    if nearest:
        im = Image.fromarray(arr.astype(np.int32), mode="I")
        return np.asarray(im.resize((size, size), Image.NEAREST)).astype(np.int32)
    im = Image.fromarray(arr.astype(np.uint8), mode="L")
    return np.asarray(im.resize((size, size), Image.BICUBIC)).astype(np.float32)


def _upscale_rgb(arr_rgb: np.ndarray, size: int) -> np.ndarray:
    """Bicubic-resize an RGB image to size×size (used for the grayscale CT tile)."""
    from PIL import Image
    im = Image.fromarray(arr_rgb, mode="RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(im)


def _overlay_rgb(ct_slice: np.ndarray, lab_slice: np.ndarray, alpha: float = 0.32,
                 win: tuple[float, float] | None = None, size: int = 512,
                 lut: np.ndarray | None = None, contour: int = 2) -> np.ndarray:
    """CT with a translucent segmentation fill PLUS a crisp full-color boundary.

    A flat 50% fill (the previous behavior) hid the anatomy underneath, so the organ read
    as a colored blob rather than a segmentation of a real CT. Clinical viewers instead
    use a light fill so tissue texture stays visible, with a hard contour that makes the
    boundary — the thing the model actually predicted — unmistakable.

    Compositing happens AFTER upscaling: the CT is resampled bicubic and the label map
    nearest, so the anatomy is smooth while organ edges stay hard (previously the whole
    composite was nearest-upscaled, which left the CT blocky and aliased).
    """
    pal   = _PALETTE if lut is None else lut
    base  = _upscale(_gray_u8(ct_slice, win), size, nearest=False)
    base  = np.stack([base, base, base], axis=-1)
    lab   = _upscale(lab_slice, size, nearest=True)
    color = pal[np.clip(lab, 0, len(pal) - 1)].astype(np.float32)
    mask  = lab > 0

    out = base.copy()
    out[mask] = (1.0 - alpha) * base[mask] + alpha * color[mask]

    # Boundary = any pixel whose label differs from a 4-neighbour; dilate for visibility.
    edge = np.zeros_like(mask)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= lab != np.roll(lab, shift=(dy, dx), axis=(0, 1))
    edge &= mask
    for _ in range(max(0, contour - 1)):
        grown = edge.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grown |= np.roll(edge, shift=(dy, dx), axis=(0, 1))
        edge = grown & mask
    out[edge] = color[edge]
    return out.astype(np.uint8)


def _infer_vista3d(cfg: dict, ct_path: Path, device):
    """VISTA-3D automatic 'everything' segmentation via the bundle's own Vista3dInferer.

    VISTA-3D is prompt-driven; automatic mode passes its `everything_labels` class list as
    `class_vector` (no point prompts). Returns (ct_vol_np, label_vol_np) or raises.
    """
    import sys
    import torch
    from monai.bundle import ConfigParser

    root = _bundle_root(cfg)
    if root is None:
        raise RuntimeError("vista3d bundle not downloaded")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))                            # for scripts.inferer

    parser = ConfigParser()
    parser.read_config(str(root / "configs" / "inference.json"))
    parser["bundle_root"] = str(root)
    parser["device"] = f"$torch.device('{device.type}')"

    with _torch_load_weights_only_off():
        net = _load_network(parser, root, device)
    pre = parser.get_parsed_content("preprocessing")
    everything = parser.get_parsed_content("everything_labels")   # list[int]
    inferer = parser.get_parsed_content("inferer")               # Vista3dInferer

    data = pre({"image": str(ct_path)})
    img = data["image"] if isinstance(data, dict) else data
    img_t = (img.detach().float().cpu() if torch.is_tensor(img)
             else torch.as_tensor(np.asarray(img)).float())
    if img_t.ndim == 3:
        img_t = img_t.unsqueeze(0)
    x = img_t.unsqueeze(0).to(device)                            # (1,1,H,W,D)
    class_vector = torch.tensor(everything, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
               if device.type == "cuda" else _nullctx())
        with ctx:
            out = inferer(x, net, point_coords=None, point_labels=None,
                          class_vector=class_vector)
    # VISTA's inferer may return a tensor or a (logits, ...) tuple; normalize to a CPU tensor.
    if isinstance(out, (tuple, list)):
        out = out[0]
    out_t = out.detach().to("cpu").float() if torch.is_tensor(out) else torch.as_tensor(out).float()
    arr = np.squeeze(out_t.numpy())
    ev = np.asarray(everything)
    if arr.ndim == 4:                                            # (classes,H,W,D)
        # VISTA-3D emits INDEPENDENT per-class logits (each channel its own sigmoid mask),
        # not a softmax over mutually-exclusive classes. A bare argmax therefore assigns a
        # class to EVERY voxel — including air and the scanner table — because some channel
        # always wins, even when all are negative. That is what produced a label map
        # peppered with spurious structures across the whole field of view.
        # Correct decode: a voxel is background unless at least one class is positive
        # (logit > 0 ⇔ sigmoid > 0.5); among positives, take the strongest.
        idxmap  = arr.argmax(axis=0)
        any_pos = (arr > 0).any(axis=0)
        label   = np.where(any_pos, ev[np.clip(idxmap, 0, len(ev) - 1)], 0)
    elif arr.ndim == 3:
        # Single-channel output: VISTA auto mode returns a label map directly.
        label = np.rint(arr).astype(int)
    else:
        raise RuntimeError(f"unexpected VISTA output shape {arr.shape}")
    ct = img_t[0].cpu().numpy()
    return ct, label


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


def precompute_bundle(bundle_key: str, ct_path: Path) -> dict:
    import torch
    cfg = BUNDLES[bundle_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("[%s] %s — inferring on %s", bundle_key, cfg["title"], device.type)

    fidelity, _ = _resolve_bundle(cfg)
    if fidelity not in ("full", "demo"):
        log.info("  SKIP: weights not present (fidelity=%s)", fidelity)
        return {"ok": False, "reason": "no_weights", "bundle": cfg["bundle"]}

    t0 = time.perf_counter()
    if bundle_key == "vista3d":
        ct, label = _infer_vista3d(cfg, ct_path, device)         # auto 'everything' mode
    elif cfg.get("promptable"):
        log.info("  SKIP: %s is prompt-driven (no clean auto-seg) → grayscale fallback",
                 bundle_key)
        return {"ok": False, "reason": "promptable", "bundle": cfg["bundle"]}
    else:
        ct, label = _infer_bundle(cfg, ct_path, device)
    n_predicted = int(len(np.unique(label[label > 0])))
    label = _clean_labels(ct, label, names=_label_names(cfg),
                          curate=bundle_key in _CURATE_ORGANS)
    axis, idx, distinct = _best_slice(label)
    ct_sl  = np.take(ct, idx, axis=axis)
    lab_sl = np.take(label, idx, axis=axis)
    # Orient for display (radiological convention: flip rows).
    ct_sl  = np.rot90(ct_sl)
    lab_sl = np.rot90(lab_sl)

    names  = _label_names(cfg)
    # Name-aware anatomical LUT + one display window for the whole volume, shared by the
    # hero overlay and every filmstrip frame so colors and brightness are consistent.
    lut    = _build_palette(names)
    win    = _window(ct)
    legend = _build_legend(lab_sl, names, lut=lut)
    strip  = _filmstrip(ct, label, axis, win=win, lut=lut, key=bundle_key)

    payload = {
        "ok": True,
        "source": "real_bundle",
        "bundle": cfg["bundle"],
        # Written to /assets and referenced by URL (browser-cached) rather than inlined.
        "ct_url": _write_asset(
            _upscale_rgb(_grayscale_rgb(ct_sl, win), 640), f"{bundle_key}_ct"),
        "overlay_url": _write_asset(
            _overlay_rgb(ct_sl, lab_sl, win=win, size=640, lut=lut), f"{bundle_key}_seg"),
        "n_structures": int(distinct),
        # Full count the model predicted across the volume, before body-masking / the
        # display cap — so the UI can say "showing the N largest of M" instead of quietly
        # dropping structures.
        "n_predicted": n_predicted,
        "curated": bundle_key in _CURATE_ORGANS,
        "legend": legend,                                        # [{id,name,rgb}] top organs
        "filmstrip": strip,                                      # [{png,label}] across-volume
        "slice_desc": f"cross-section · slice {idx}",
        "ct_name": ct_path.name,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "infer_s": round(time.perf_counter() - t0, 2),
    }
    log.info("  OK: %d structures (best slice axis=%d idx=%d) in %.1fs — top: %s",
             distinct, axis, idx, payload["infer_s"],
             ", ".join(x["name"] for x in legend[:6]))
    return payload


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    keys = [a for a in argv if not a.startswith("--")]
    ct_arg = None
    if "--ct" in argv:
        ct_arg = argv[argv.index("--ct") + 1]
    if _find_ct(ct_arg) is None:
        log.error("No CT volume found. Pass --ct <file.nii.gz> or place MSD Spleen data "
                  "under demo/data/msd_spleen/imagesTr/. See MODEL_ZOO.md.")
        return 2
    if ct_arg:
        log.info("Using CT (explicit, same for every bundle): %s", _find_ct(ct_arg))
    else:
        log.info("Using a different CT per bundle (%d volumes available)", len(_ct_pool()))

    targets = keys or list(BUNDLES.keys())
    _OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for k in targets:
        if k not in BUNDLES:
            log.warning("Unknown bundle key: %s (known: %s)", k, ", ".join(BUNDLES))
            continue
        try:
            ct_path = _find_ct(ct_arg, k)
            log.info("[%s] CT: %s", k, ct_path.name)
            payload = precompute_bundle(k, ct_path)
        except Exception as exc:                                 # noqa: BLE001
            log.exception("[%s] precompute FAILED: %s", k, exc)
            payload = {"ok": False, "reason": f"error: {exc}", "bundle": BUNDLES[k]["bundle"]}
        (_OVERLAY_DIR / f"{k}.json").write_text(json.dumps(payload))
        n_ok += int(bool(payload.get("ok")))
    log.info("Done — %d/%d bundles produced a colored overlay. Cache: %s",
             n_ok, len(targets), _OVERLAY_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
