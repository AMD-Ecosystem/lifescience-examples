#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Stage foundation model weights to the demo model directory.

Run this once on a machine with internet access before the demo.
Each model is downloaded only if not already present (idempotent).

Usage:
    python scripts/stage_foundation_models.py [--dest /path/to/models]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Stage into the shared filesystem when one is configured, otherwise into the
# in-repo demo/ tree. Either way --dest overrides it.
_SCRATCH = os.environ.get("ROCMLS_SCRATCH_ROOT", "").strip()
_DEFAULT_DEST = Path(_SCRATCH) / "demo/models" if _SCRATCH else Path("demo/models")


def _print(msg: str, ok: bool = True):
    tag = "✓" if ok else "✗"
    print(f"  {tag}  {msg}", flush=True)


def stage_yolo(dest: Path) -> bool:
    """YOLOv8n — ~6 MB from Ultralytics GitHub releases."""
    out = dest / "yolo" / "yolov8n.pt"
    if out.exists():
        _print(f"YOLO yolov8n.pt already present ({out.stat().st_size // 1024} KB)")
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    print("  Downloading YOLOv8n weights (~6 MB)…", flush=True)
    try:
        import urllib.request
        url = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt"
        urllib.request.urlretrieve(url, out)
        _print(f"YOLO yolov8n.pt saved to {out} ({out.stat().st_size // 1024} KB)")
        return True
    except Exception as exc:
        _print(f"YOLO download failed: {exc}", ok=False)
        return False


def stage_dinov2(dest: Path) -> bool:
    """DINOv2 ViT-B/14 — ~330 MB from Facebook Research via torch.hub."""
    out = dest / "dinov2" / "dinov2_vitb14.pth"
    if out.exists():
        _print(f"DINOv2 already present ({out.stat().st_size // (1024*1024)} MB)")
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    print("  Downloading DINOv2 ViT-B/14 (~330 MB via torch.hub)…", flush=True)
    try:
        import torch
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True)
        torch.save(model.state_dict(), out)
        _print(f"DINOv2 saved to {out} ({out.stat().st_size // (1024*1024)} MB)")
        return True
    except Exception as exc:
        _print(f"DINOv2 download failed: {exc}", ok=False)
        return False


def stage_swinunetr(dest: Path) -> bool:
    """SwinUNETR — ~60 MB from MONAI model zoo (brain tumour pretrained)."""
    out = dest / "swinunetr" / "model.pt"
    if out.exists():
        _print(f"SwinUNETR already present ({out.stat().st_size // (1024*1024)} MB)")
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    print("  Downloading SwinUNETR pretrained weights (~60 MB)…", flush=True)
    try:
        import urllib.request
        # MONAI model zoo — brain tumour segmentation (publicly available)
        url = (
            "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/"
            "0.8.1/model_swinvit.pt"
        )
        urllib.request.urlretrieve(url, out)
        _print(f"SwinUNETR saved to {out} ({out.stat().st_size // (1024*1024)} MB)")
        return True
    except Exception as exc:
        _print(f"SwinUNETR download failed: {exc}", ok=False)
        return False


def stage_vista3d(dest: Path) -> bool:
    """Vista3D — reuse SwinUNETR weights as stand-in for demo."""
    out = dest / "vista3d" / "model.pt"
    swin_src = dest / "swinunetr" / "model.pt"
    if out.exists():
        _print(f"Vista3D already present ({out.stat().st_size // (1024*1024)} MB)")
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    if swin_src.exists():
        import shutil
        shutil.copy2(swin_src, out)
        _print(f"Vista3D: copied SwinUNETR weights as stand-in → {out}")
        return True
    _print("Vista3D: SwinUNETR not yet staged; run again after SwinUNETR download", ok=False)
    return False


def main():
    parser = argparse.ArgumentParser(description="Stage foundation model weights")
    parser.add_argument("--dest", type=Path, default=_DEFAULT_DEST,
                        help="Destination directory (default: %(default)s)")
    args = parser.parse_args()

    dest: Path = args.dest
    print(f"\nStaging foundation model weights to: {dest}\n")

    results = {}
    for name, fn in [
        ("YOLOv8n",     stage_yolo),
        ("DINOv2",      stage_dinov2),
        ("SwinUNETR",   stage_swinunetr),
        ("Vista3D",     stage_vista3d),
    ]:
        print(f"\n[{name}]")
        t0 = time.perf_counter()
        ok = fn(dest)
        results[name] = ok
        print(f"  ({time.perf_counter() - t0:.1f}s)")

    print("\n─── Summary ──────────────────────────────────")
    all_ok = True
    for name, ok in results.items():
        tag = "✓" if ok else "✗"
        print(f"  {tag}  {name}")
        all_ok = all_ok and ok

    print()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
