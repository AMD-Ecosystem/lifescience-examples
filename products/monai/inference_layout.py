# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI Inference tab — Dash layout + callbacks.

Combines clinical inference (Spleen CT, Pathology) and Silo Foundation Models
(DINOv2, SwinUNETR, YOLOv8n, Vista3D+nnU-Net) in one tab with a unified
async-threaded execution model and a persistent status bar.

Entry points:
  build_inference_tab()              → html.Div
  register_inference_callbacks(app)  → call once from app.py at startup
"""

from __future__ import annotations

import json
import threading
import time

from dash import Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from components.branding import (
    AMD_BORDER, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
    AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN, GPU_ACTIVE,
)
from components.benchmark_card import (
    build_hero_metric, build_hero_row,
)

# ── Layout helpers ────────────────────────────────────────────────────────────

def _section_title(text: str) -> html.Div:
    return html.Div(text, style={
        "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
        "letterSpacing": "0.1em", "textTransform": "uppercase",
        "marginBottom": "10px", "paddingBottom": "6px",
        "borderBottom": f"1px solid {AMD_BORDER}",
    })


def _panel(children, style_extra: dict | None = None) -> html.Div:
    s = {
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "16px",
        "marginBottom": "16px",
    }
    if style_extra:
        s.update(style_extra)
    return html.Div(children=children, style=s)


def _run_button(btn_id: str, label: str = "▶  Run") -> html.Button:
    return html.Button(
        label, id=btn_id, n_clicks=0,
        style={
            "backgroundColor": AMD_TEAL, "color": "#00252b",
            "border": "none", "borderRadius": "4px",
            "padding": "7px 18px", "fontSize": "0.8rem", "fontWeight": "600",
            "cursor": "pointer",
        },
    )


# ── Shared async state (all 6 models) ────────────────────────────────────────

_ALL_MODELS = ["spleen", "pathol", "dinov2", "swinunetr", "yolo", "seg"]

_MODEL_LOCKS:   dict[str, threading.Lock]   = {k: threading.Lock() for k in _ALL_MODELS}
_MODEL_RUNNING: dict[str, bool]             = {k: False for k in _ALL_MODELS}
_MODEL_RESULTS: dict[str, dict | None]      = {k: None  for k in _ALL_MODELS}
_MODEL_STATUS:  dict[str, str]              = {
    "spleen":    "Click ▶ Run to start Spleen CT inference.",
    "pathol":    "Click ▶ Run to start Pathology inference.",
    "dinov2":    "Click ▶ Run to start DINOv2 inference.",
    "swinunetr": "Click ▶ Run to start SwinUNETR inference.",
    "yolo":      "Click ▶ Run to start YOLOv8n inference.",
    "seg":       "Click ▶ Run to start Vista3D + nnU-Net inference.",
}


def _model_thread(key: str, runner_fn, *args, emit_tiles: bool = False) -> None:
    def _progress(msg: str, _pct: float = 0.0) -> None:
        with _MODEL_LOCKS[key]:
            _MODEL_STATUS[key] = msg

    def _tile_cb(tiles: list) -> None:
        with _MODEL_LOCKS[key]:
            existing = _MODEL_RESULTS[key] or {}
            existing["progress_tiles"] = tiles
            _MODEL_RESULTS[key] = existing

    with _MODEL_LOCKS[key]:
        _MODEL_RUNNING[key] = True
        _MODEL_STATUS[key]  = "Running…"
        _MODEL_RESULTS[key] = None
    try:
        extra_kwargs = {"progress_cb": _progress}
        if emit_tiles:
            extra_kwargs["tile_cb"] = _tile_cb
        result = runner_fn(*args, **extra_kwargs)
        with _MODEL_LOCKS[key]:
            _MODEL_RESULTS[key] = result
            _MODEL_STATUS[key]  = (
                result.get("error")
                or f"Complete — {result.get('device', 'unknown device')}"
            )
    except Exception as exc:
        with _MODEL_LOCKS[key]:
            _MODEL_RESULTS[key] = {"error": str(exc)}
            _MODEL_STATUS[key]  = f"Error: {exc}"
    finally:
        with _MODEL_LOCKS[key]:
            _MODEL_RUNNING[key] = False


def _safe_read(key: str) -> tuple[dict | None, str, bool]:
    """Return (results_copy, status_str, is_running) atomically."""
    import copy
    with _MODEL_LOCKS[key]:
        return copy.deepcopy(_MODEL_RESULTS[key]), _MODEL_STATUS[key], _MODEL_RUNNING[key]


# ── Unified model selector metadata ──────────────────────────────────────────

_INF_MODEL_OPTIONS = [
    {"label": "Spleen CT Segmentation  (3D UNet · SlidingWindowInferer)",  "value": "spleen"},
    {"label": "Tumor Detection (ResNet18 · patch batch inference)",         "value": "pathol"},
    {"label": "DINOv2 ViT-B/14  (self-supervised features)",               "value": "dinov2"},
    {"label": "SwinUNETR (3D, 96³ · 14-class segmentation)",               "value": "swinunetr"},
    {"label": "YOLOv8n · Lesion Detection (640×640)",                      "value": "yolo"},
    {"label": "Vista3D + nnU-Net  (3D foundation models)",                 "value": "seg"},
]

_INF_MODEL_DESCS = {
    "spleen": {
        "headline": "3D CT Segmentation — Spleen",
        "detail":   "3D UNet with MONAI SlidingWindowInferer (roi 96³) on an AMD Instinct GPU. "
                    "Produces a 4-panel axial-slice visualisation of the segmentation output. "
                    "Trained on Task09_Spleen (Medical Segmentation Decathlon).",
        "tags": ["3D UNet", "SlidingWindowInferer", "96³ roi", "MONAI Bundle"],
    },
    "pathol": {
        "headline": "Pathology Tumor Detection",
        "detail":   "ResNet18 patch classifier on 224×224 tiles with batch-size throughput "
                    "sweep across [1, 4, 8, 16, 32]. Camelyon-style WSI patch dataset.",
        "tags": ["ResNet18", "Patch classification", "Batch sweep", "Camelyon"],
    },
    "dinov2": {
        "headline": "DINOv2 ViT-B/14 — Self-supervised Features",
        "detail":   "Self-distillation ViT processes a 224×224 image as 196 14-px patches + "
                    "CLS token. No labels required. Runs on hipBLASLt GEMM kernels, which are "
                    "fully optimised on ROCm.",
        "tags": ["ViT-B/14", "Self-supervised", "No labels", "hipBLASLt"],
    },
    "swinunetr": {
        "headline": "SwinUNETR — 3D Swin Transformer",
        "detail":   "Shifted-window attention on 96³ voxels, 14 anatomical classes (BTCV). "
                    "97% of GPU time is spent in naive MIOpen 3D-NCDHW kernels; 3D conv "
                    "optimisation is in progress for ROCm.",
        "tags": ["SwinTransformer", "96³", "BTCV", "14 classes"],
    },
    "yolo": {
        "headline": "YOLOv8n — Lesion Detection",
        "detail":   "YOLOv8 nano variant optimised for speed. Pathology applications use it "
                    "for rapid lesion and cell-nucleus detection in whole-slide images. "
                    "77% naive MIOpen on 2D conv — optimisation ongoing.",
        "tags": ["YOLOv8n", "Object detection", "640×640", "Real-time"],
    },
    "seg": {
        "headline": "Vista3D + nnU-Net — 3D Segmentation Foundation",
        "detail":   "Vista3D (117 anatomical classes, 96³) + nnU-Net self-configuring 3D UNet "
                    "(gold-standard baseline in medical segmentation). Both are heavy 3D conv "
                    "workloads, with the same 3D conv kernels as SwinUNETR.",
        "tags": ["Vista3D", "nnU-Net", "117 classes", "3D UNet"],
    },
}


# ── Input image / dataset metadata per model ─────────────────────────────────

_INF_INPUT_META = {
    "spleen": {
        "label":   "Input: CT Volume",
        "file":    "spleen_11.nii.gz",
        "source":  "Medical Segmentation Decathlon — Task09_Spleen",
        "license": "CC BY-SA 4.0",
        "details": [
            ("Modality",    "CT"),
            ("Volume",      "~96 × 96 × 96 voxels (resampled to 1 mm isotropic)"),
            ("Preprocessing", "Crop foreground → Z-score normalise → 96³ random crop"),
            ("Inference",   "SlidingWindowInferer, roi=96³, overlap=0.5"),
        ],
        "note": "The model segments the spleen from abdominal CT. "
                "Output is a binary 3D mask — the 4-panel view shows axial mid-slices "
                "of the raw CT, the predicted mask, ground-truth (if available), and an overlay.",
    },
    "pathol": {
        "label":   "Input: H&E Whole-Slide Image",
        "file":    "tumor_001.tif",
        "source":  "Camelyon17 — Whole-slide breast histopathology",
        "license": "CC0 Public Domain",
        "details": [
            ("Modality",    "H&E bright-field microscopy"),
            ("Resolution",  "0.25 µm/px (40× equivalent)"),
            ("Patch size",  "224 × 224 px tiles extracted at stride 224"),
            ("Inference",   "ResNet18 binary classifier — tumor / non-tumor per patch"),
        ],
        "note": "Each 224×224 tile is independently classified. "
                "The probability heatmap overlays the slide, and top-scoring tiles "
                "are listed in a table. Batch-size sweep [1–32] measures GPU throughput.",
    },
    "dinov2": {
        "label":   "Input: 224 × 224 RGB image",
        "file":    "Synthetic RGB patch (224 × 224)",
        "source":  "Self-supervised — no task-specific labels required",
        "license": "—",
        "details": [
            ("Modality",    "RGB (normalised ImageNet mean/std)"),
            ("Patch size",  "14 × 14 px → 16 × 16 = 196 patches + CLS token"),
            ("Model",       "ViT-B/14 — 86 M parameters"),
            ("Output",      "768-d CLS embedding + 196 × 768 patch feature matrix"),
        ],
        "note": "DINOv2 requires no segmentation labels — features transfer "
                "to downstream tasks (cell detection, tissue classification) via "
                "k-NN or linear probing. The PCA scatter plots the 196 patch tokens "
                "coloured by the first principal component.",
    },
    "swinunetr": {
        "label":   "Input: 3D CT Volume  (96³ voxels)",
        "file":    "BTCV-style CT (spleen_11.nii.gz or synthetic 96³)",
        "source":  "Beyond the Cranial Vault (BTCV) multi-organ dataset",
        "license": "Research use",
        "details": [
            ("Modality",    "CT"),
            ("Volume",      "96 × 96 × 96 voxels"),
            ("Classes",     "14 abdominal organs (BTCV protocol)"),
            ("Inference",   "Full-volume forward pass — no sliding window"),
        ],
        "note": "SwinUNETR uses shifted-window self-attention to capture long-range "
                "spatial context across the entire 96³ volume simultaneously. "
                "The mid-axial slice heatmap shows per-class logit magnitude.",
    },
    "yolo": {
        "label":   "Input: 640 × 640 RGB image",
        "file":    "Synthetic pathology tile (640 × 640)",
        "source":  "Lesion detection — pathology / radiology applications",
        "license": "—",
        "details": [
            ("Modality",    "RGB (resized + letter-boxed to 640 × 640)"),
            ("Backbone",    "YOLOv8-nano — 3.2 M parameters"),
            ("Output",      "Bounding boxes + class scores at 80 × 80 / 40 × 40 / 20 × 20 heads"),
            ("Post-proc",   "NMS IoU 0.45, confidence ≥ 0.25"),
        ],
        "note": "YOLOv8n detects and localises lesions or cell nuclei in real-time. "
                "In WSI workflows, it tiles the slide and runs on each 640×640 window. "
                "Predicted boxes are overlaid on the input image.",
    },
    "seg": {
        "label":   "Input: 3D CT Volumes (96³ + 128³)",
        "file":    "BTCV-style CT (or synthetic volumes)",
        "source":  "BTCV multi-organ (Vista3D) + MSD decathlon (nnU-Net)",
        "license": "Research use",
        "details": [
            ("Vista3D",   "96³ voxels — 117 anatomical classes"),
            ("nnU-Net",   "128³ voxels — self-configuring 3D UNet (gold-standard baseline)"),
            ("Inference", "Vista3D: full-volume; nnU-Net: SlidingWindowInferer overlap 0.5"),
            ("Output",    "Multi-class segmentation mask — mid-axial slice visualisation"),
        ],
        "note": "Vista3D is a foundation model covering 117 anatomy classes from a single "
                "network. nnU-Net auto-configures architecture and preprocessing per dataset "
                "and is the state-of-the-art reference on every MSD benchmark.",
    },
}


def _inf_input_panel(key: str | None) -> html.Div:
    key  = key or "spleen"
    meta = _INF_INPUT_META.get(key, {})
    if not meta:
        return html.Div()

    detail_rows = [
        html.Div(style={"display": "flex", "gap": "8px", "marginBottom": "3px"}, children=[
            html.Span(k + ":", style={"color": AMD_GRAY, "fontSize": "0.7rem",
                                      "minWidth": "110px", "flexShrink": "0",
                                      "fontWeight": "600"}),
            html.Span(v,       style={"color": AMD_GRAY_L, "fontSize": "0.7rem",
                                      "lineHeight": "1.4"}),
        ])
        for k, v in meta.get("details", [])
    ]

    return html.Div(style={
        "backgroundColor": "rgba(255,255,255,0.02)",
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "5px",
        "padding": "12px 14px",
        "marginBottom": "14px",
        "display": "flex",
        "gap": "16px",
        "flexWrap": "wrap",
    }, children=[
        # Left: label + file + source
        html.Div(style={"flex": "0 0 auto", "minWidth": "160px"}, children=[
            html.Div(meta.get("label", ""), style={
                "fontSize": "0.72rem", "fontWeight": "700", "color": AMD_WHITE,
                "marginBottom": "4px",
            }),
            html.Div(meta.get("file", ""), style={
                "fontSize": "0.68rem", "color": AMD_RED, "fontFamily": "monospace",
                "marginBottom": "3px",
            }),
            html.Div(meta.get("source", ""), style={
                "fontSize": "0.65rem", "color": AMD_GRAY, "fontStyle": "italic",
                "marginBottom": "2px",
            }),
            html.Div(meta.get("license", ""), style={
                "fontSize": "0.62rem", "color": AMD_GRAY,
            }),
        ]),
        # Vertical divider
        html.Div(style={
            "width": "1px", "backgroundColor": AMD_BORDER,
            "flexShrink": "0", "alignSelf": "stretch",
        }),
        # Middle: detail key-value rows
        html.Div(style={"flex": "1", "minWidth": "200px"}, children=detail_rows),
        # Vertical divider
        html.Div(style={
            "width": "1px", "backgroundColor": AMD_BORDER,
            "flexShrink": "0", "alignSelf": "stretch",
        }),
        # Right: plain-language note
        html.Div(style={"flex": "2", "minWidth": "180px"}, children=[
            html.Div("What does the model see?", style={
                "fontSize": "0.65rem", "color": AMD_GRAY, "fontWeight": "700",
                "textTransform": "uppercase", "letterSpacing": "0.07em",
                "marginBottom": "5px",
            }),
            html.Div(meta.get("note", ""), style={
                "fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.55",
            }),
        ]),
    ])


def _avail_chip(label: str, tier: str) -> html.Span:
    """Small badge indicating data/model tier."""
    colors = {
        "scratch":   (GPU_ACTIVE, "rgba(0,200,100,0.08)"),
        "local":     ("#F5821E", "rgba(245,130,30,0.08)"),
        "download":  (GPU_WARN,  "rgba(255,179,0,0.08)"),
        "bundled":   (GPU_ACTIVE, "rgba(0,200,100,0.08)"),
        "synthetic": (AMD_GRAY,  "rgba(120,120,120,0.06)"),
        "none":      (AMD_GRAY,  "rgba(120,120,120,0.06)"),
    }
    fg, bg = colors.get(tier, (AMD_GRAY, "rgba(120,120,120,0.06)"))
    return html.Span(label, style={
        "fontSize": "0.62rem", "fontWeight": "600",
        "color": fg, "backgroundColor": bg,
        "border": f"1px solid {fg}",
        "borderRadius": "3px", "padding": "1px 6px",
        "marginRight": "5px",
    })


def _build_inf_avail_row(key: str, dl_state: dict | None = None) -> html.Div:
    """Availability chips row for inference: data tier + model tier + download status."""
    try:
        from products.monai.data_manager import check_availability
        info = check_availability(key)
        inf_tier   = info["inference_data"]["tier"]
        model_tier = info["model"]["tier"]
    except Exception:
        return html.Div()

    tier_labels = {
        "scratch":   "Data: /scratch",
        "local":     "Data: local demo/",
        "none":      "Data: synthetic",
        "synthetic": "Data: synthetic",
    }
    model_labels = {
        "scratch":   "Model: /scratch",
        "local":     "Model: local",
        "bundled":   "Model: bundled",
        "download":  "Model: ↓ download",
        "synthetic": "Model: synthetic",
    }

    chips = [
        _avail_chip(tier_labels.get(inf_tier, f"Data: {inf_tier}"), inf_tier),
        _avail_chip(model_labels.get(model_tier, f"Model: {model_tier}"), model_tier),
    ]

    # Download status text (the button itself is always in DOM — managed by callback)
    dl_status = html.Span()
    if key == "spleen" and model_tier == "download" and dl_state:
        st = dl_state.get("status", "idle")
        if st == "running":
            pct    = dl_state.get("progress_pct", 0)
            detail = dl_state.get("detail", "Downloading…")
            dl_status = html.Span(f"{pct}%  {detail}", style={
                "fontSize": "0.62rem", "color": GPU_WARN,
                "fontStyle": "italic", "marginLeft": "8px",
            })
        elif st == "done":
            dl_status = html.Span("✓ Downloaded", style={
                "fontSize": "0.62rem", "color": GPU_ACTIVE, "marginLeft": "8px",
            })
        elif st == "error":
            dl_status = html.Span(f"Error: {dl_state.get('error', '')}", style={
                "fontSize": "0.62rem", "color": "#F44336",
                "marginLeft": "8px",
            })

    return html.Div(style={
        "display": "flex", "alignItems": "center", "flexWrap": "wrap",
        "marginBottom": "10px",
    }, children=chips + [dl_status])


def _inf_model_desc_panel(key: str | None) -> html.Div:
    key = key or "spleen"
    info = _INF_MODEL_DESCS.get(key, {})
    headline = info.get("headline", key)
    detail   = info.get("detail", "")
    tags     = info.get("tags", [])
    # No competitive badge. This panel used to render a "N% faster than <competitor>"
    # claim in both directions; the repo is headed for public and a vendor comparison
    # needs legal clearance it does not have. Only AMD-measured latencies appear below.
    badge_style: dict = {}
    badge_text = ""

    tag_chips = [
        html.Span(t, style={"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
                             "borderRadius": "3px", "padding": "1px 7px",
                             "fontSize": "0.68rem", "color": AMD_GRAY_L,
                             "marginRight": "4px", "marginBottom": "4px",
                             "display": "inline-block"})
        for t in tags
    ]

    return html.Div(className="result-reveal", children=[
        html.Div(style={
            "borderLeft": f"3px solid {AMD_RED}",
            "paddingLeft": "12px", "marginBottom": "12px",
        }, children=[
            html.Div(style={"display": "flex", "alignItems": "center",
                            "gap": "10px", "marginBottom": "4px"}, children=[
                html.Div(headline, style={"fontWeight": "700", "color": AMD_WHITE,
                                          "fontSize": "0.9rem"}),
                html.Span(badge_text, style=badge_style) if badge_text else html.Span(),
            ]),
            html.Div(detail, style={"fontSize": "0.78rem", "color": AMD_GRAY_L,
                                     "lineHeight": "1.6", "marginBottom": "8px"}),
            html.Div(tag_chips),
        ]),
    ])


# ── Status bar helpers ────────────────────────────────────────────────────────

def _dot_cls(running: bool, result: dict | None) -> str:
    if running:
        return "status-dot running"
    if result is None:
        return "status-dot idle"
    if result.get("error"):
        return "status-dot error"
    return "status-dot ok"


def _status_span(msg: str, running: bool) -> html.Span:
    color = GPU_WARN if running else AMD_GRAY
    return html.Span(msg, style={"fontSize": "0.75rem", "color": color,
                                  "fontStyle": "italic"})


# ── Disclaimer ────────────────────────────────────────────────────────────────

_MONAI_DISCLAIMER = html.Div(
    style={
        "backgroundColor": "rgba(255,179,0,0.06)",
        "border": f"1px solid {GPU_WARN}",
        "borderRadius": "4px",
        "padding": "8px 14px",
        "marginBottom": "12px",
        "display": "flex", "alignItems": "center", "gap": "10px",
    },
    children=[
        html.Span("ℹ", style={"color": GPU_WARN, "fontSize": "0.9rem", "flexShrink": "0"}),
        html.Span([
            html.Strong("Demo mode. ", style={"color": GPU_WARN}),
            "Clinical inference uses locally trained model weights; if real patient data is "
            "unavailable, synthetic volumes/patches are used — results are for pipeline "
            "demonstration only. Foundation model benchmarks from AMD internal CI "
            "(MI300X gfx942); live numbers use synthetic data unless "
            "pre-staged weights are present under the configured model directory.",
        ], style={"color": AMD_GRAY_L, "fontSize": "0.75rem", "lineHeight": "1.5"}),
    ],
)


# ── Clinical model cards ──────────────────────────────────────────────────────

def _spleen_card() -> html.Div:
    return html.Div(
        style={
            "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "8px", "overflow": "hidden",
            "display": "flex", "flexDirection": "column",
        },
        children=[
            html.Div(style={"height": "3px", "backgroundColor": AMD_TEAL}),
            html.Div(style={"padding": "14px 16px", "flex": "1"}, children=[
                html.Div(style={"display": "flex", "justifyContent": "space-between",
                                "alignItems": "flex-start", "marginBottom": "8px"}, children=[
                    html.Div([
                        html.Div("3D CT Segmentation", style={
                            "fontSize": "0.6rem", "color": AMD_GRAY,
                            "textTransform": "uppercase", "letterSpacing": "0.1em",
                            "marginBottom": "2px",
                        }),
                        html.Div("Spleen CT Segmentation", style={
                            "fontSize": "1rem", "fontWeight": "700", "color": AMD_WHITE,
                        }),
                    ]),
                    html.Div(id="monai-spleen-fidelity"),
                ]),
                html.Div(
                    "3D UNet + SlidingWindowInferer (roi 96³) on AMD Instinct GPU. "
                    "Produces a 4-panel axial-slice visualisation of the segmentation output.",
                    style={"fontSize": "0.78rem", "color": AMD_GRAY_L,
                           "lineHeight": "1.5", "marginBottom": "12px"},
                ),
                html.Div(style={"display": "flex", "alignItems": "center",
                                "gap": "12px", "marginBottom": "10px"}, children=[
                    _run_button("monai-spleen-run-btn", "▶  Run Spleen Inference"),
                    html.Div(id="monai-spleen-status",
                             style={"fontSize": "0.75rem", "color": AMD_GRAY,
                                    "fontStyle": "italic"}),
                ]),
                html.Div(id="monai-spleen-results"),
            ]),
            dcc.Store(id="monai-spleen-store"),
            dcc.Interval(id="monai-spleen-interval", interval=800, disabled=True, n_intervals=0),
        ],
    )


def _pathol_card() -> html.Div:
    return html.Div(
        style={
            "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "8px", "overflow": "hidden",
            "display": "flex", "flexDirection": "column",
        },
        children=[
            html.Div(style={"height": "3px", "backgroundColor": AMD_TEAL}),
            html.Div(style={"padding": "14px 16px", "flex": "1"}, children=[
                html.Div(style={"display": "flex", "justifyContent": "space-between",
                                "alignItems": "flex-start", "marginBottom": "8px"}, children=[
                    html.Div([
                        html.Div("Pathology · Patch Classification", style={
                            "fontSize": "0.6rem", "color": AMD_GRAY,
                            "textTransform": "uppercase", "letterSpacing": "0.1em",
                            "marginBottom": "2px",
                        }),
                        html.Div("Tumor Detection (ResNet18)", style={
                            "fontSize": "1rem", "fontWeight": "700", "color": AMD_WHITE,
                        }),
                    ]),
                    html.Div(id="monai-pathol-fidelity"),
                ]),
                html.Div(
                    "ResNet18 patch classifier on 224×224 tiles with batch-size throughput "
                    "sweep across [1, 4, 8, 16, 32].",
                    style={"fontSize": "0.78rem", "color": AMD_GRAY_L,
                           "lineHeight": "1.5", "marginBottom": "12px"},
                ),
                html.Div(style={"display": "flex", "alignItems": "center",
                                "gap": "12px", "marginBottom": "10px"}, children=[
                    html.Div([
                        html.Label("Batch size", style={
                            "fontSize": "0.75rem", "color": AMD_GRAY,
                            "display": "block", "marginBottom": "4px",
                        }),
                        dcc.Dropdown(
                            id="monai-pathol-batch-size",
                            options=[{"label": str(bs), "value": bs}
                                     for bs in [1, 4, 8, 16, 32]],
                            value=8, clearable=False,
                            style={"width": "80px", "fontSize": "0.8rem"},
                        ),
                    ]),
                    _run_button("monai-pathol-run-btn", "▶  Run Pathology Inference"),
                    html.Div(id="monai-pathol-status",
                             style={"fontSize": "0.75rem", "color": AMD_GRAY,
                                    "fontStyle": "italic"}),
                ]),
                html.Div(id="monai-pathol-results"),
            ]),
            dcc.Store(id="monai-pathol-store"),
            dcc.Interval(id="monai-pathol-interval", interval=800, disabled=True, n_intervals=0),
        ],
    )


# ── Foundation model card builder ─────────────────────────────────────────────

def _foundation_card(
    title: str,
    eyebrow: str,
    description: str,
    btn_id: str,
    status_id: str,
    result_id: str,
    interval_id: str,
    store_id: str,
) -> html.Div:
    return html.Div(
        style={
            "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "8px", "overflow": "hidden",
            "display": "flex", "flexDirection": "column",
        },
        children=[
            html.Div(style={"height": "3px", "backgroundColor": AMD_TEAL}),
            html.Div(style={"padding": "14px 16px", "flex": "1"}, children=[
                html.Div(style={"display": "flex", "justifyContent": "space-between",
                                "alignItems": "flex-start", "marginBottom": "8px"}, children=[
                    html.Div([
                        html.Div(eyebrow, style={
                            "fontSize": "0.6rem", "color": AMD_GRAY,
                            "textTransform": "uppercase", "letterSpacing": "0.1em",
                            "marginBottom": "2px",
                        }),
                        html.Div(title, style={
                            "fontSize": "1rem", "fontWeight": "700", "color": AMD_WHITE,
                        }),
                    ]),
                ]),
                html.Div(description, style={
                    "fontSize": "0.78rem", "color": AMD_GRAY_L,
                    "lineHeight": "1.5", "marginBottom": "12px",
                }),
                html.Div(style={"display": "flex", "alignItems": "center",
                                "gap": "12px", "marginBottom": "10px"}, children=[
                    _run_button(btn_id),
                    html.Div(id=status_id, children="Ready.",
                             style={"fontSize": "0.75rem", "color": AMD_GRAY,
                                    "fontStyle": "italic"}),
                ]),
                html.Div(id=result_id),
            ]),
            dcc.Store(id=store_id),
            dcc.Interval(id=interval_id, interval=800, disabled=True, n_intervals=0),
        ],
    )


# ── Main layout ───────────────────────────────────────────────────────────────

def build_inference_tab() -> html.Div:
    # Hidden cards that hold the per-model dcc.Interval + dcc.Store + status divs
    # needed by the existing 12 run/poll callbacks — never displayed to the user.
    hidden_cards = html.Div(style={"display": "none"}, children=[
        _spleen_card(),
        _pathol_card(),
        _foundation_card(
            title="", eyebrow="", description="",
            btn_id="foundation-dinov2-run-btn",    status_id="foundation-dinov2-status",
            result_id="foundation-dinov2-result",  interval_id="foundation-dinov2-interval",
            store_id="foundation-dinov2-store",
        ),
        _foundation_card(
            title="", eyebrow="", description="",
            btn_id="foundation-swinunetr-run-btn", status_id="foundation-swinunetr-status",
            result_id="foundation-swinunetr-result", interval_id="foundation-swinunetr-interval",
            store_id="foundation-swinunetr-store",
        ),
        _foundation_card(
            title="", eyebrow="", description="",
            btn_id="foundation-yolo-run-btn",      status_id="foundation-yolo-status",
            result_id="foundation-yolo-result",    interval_id="foundation-yolo-interval",
            store_id="foundation-yolo-store",
        ),
        _foundation_card(
            title="", eyebrow="", description="",
            btn_id="foundation-seg-run-btn",       status_id="foundation-seg-status",
            result_id="foundation-seg-result",     interval_id="foundation-seg-interval",
            store_id="foundation-seg-store",
        ),
    ])

    # ── Left column: model configuration ─────────────────────────────────────
    left_col = html.Div(className="monai-left-col", children=[
        _panel([
            _section_title("Model & Inference Configuration"),

            # Model dropdown
            html.Div(style={"marginBottom": "12px"}, children=[
                html.Label("Model", style={
                    "fontSize": "0.68rem", "color": AMD_GRAY,
                    "display": "block", "marginBottom": "5px",
                    "textTransform": "uppercase", "letterSpacing": "0.06em",
                }),
                dcc.Dropdown(
                    id="monai-inf-model-dd",
                    options=_INF_MODEL_OPTIONS,
                    value="spleen",
                    clearable=False,
                    searchable=False,
                    className="dash-dropdown-wrapper",
                ),
            ]),

            # Model description panel
            html.Div(id="monai-inf-model-desc", children=_inf_model_desc_panel("spleen")),

            # Availability chips + download button
            html.Div(style={"display": "flex", "alignItems": "center",
                            "gap": "8px", "flexWrap": "wrap"}, children=[
                html.Div(id="monai-inf-avail-row",
                         children=_build_inf_avail_row("spleen")),
                html.Button(
                    "↓ Download model weights (~170 MB)",
                    id="monai-inf-dl-btn",
                    n_clicks=0,
                    style={
                        "fontSize": "0.62rem", "color": AMD_WHITE,
                        "backgroundColor": AMD_DARK_3,
                        "border": f"1px solid {AMD_BORDER}",
                        "borderRadius": "3px", "padding": "2px 9px",
                        "cursor": "pointer", "display": "none",
                    },
                ),
            ]),

            # Advanced Settings accordion wrapping the input metadata panel
            html.Details(className="monai-accordion", style={"marginTop": "12px"}, children=[
                html.Summary("Advanced Settings"),
                html.Div(className="accordion-body", children=[
                    html.Div(id="monai-inf-input-panel",
                             children=_inf_input_panel("spleen")),
                ]),
            ]),

            # Divider
            html.Hr(style={"borderColor": AMD_BORDER, "margin": "14px 0"}),

            # Run Inference button (full-width)
            html.Button(
                "▶  Run Inference",
                id="monai-inf-unified-run-btn",
                n_clicks=0,
                style={
                    "width": "100%", "backgroundColor": AMD_RED, "color": AMD_WHITE,
                    "border": "none", "borderRadius": "4px",
                    "padding": "11px 0", "fontSize": "0.9rem",
                    "fontWeight": "700", "cursor": "pointer",
                    "letterSpacing": "0.04em",
                },
            ),
        ], style_extra={"marginBottom": "0"}),
    ])

    # ── Right column: results ─────────────────────────────────────────────────
    right_col = html.Div(className="monai-right-col", children=[
        html.Div(
            id="monai-inf-model-result",
            children=html.Div(
                style={
                    "backgroundColor": AMD_DARK_2,
                    "border": f"1px solid {AMD_BORDER}",
                    "borderRadius": "6px",
                    "padding": "48px 24px",
                    "textAlign": "center",
                },
                children=[
                    html.Div("Select a model and click Run Inference", style={
                        "fontSize": "0.92rem", "color": AMD_GRAY_L,
                        "marginBottom": "8px",
                    }),
                    html.Div(
                        "Metrics, charts, and predictions will appear here.",
                        style={
                            "fontSize": "0.75rem", "color": AMD_GRAY,
                            "fontStyle": "italic",
                        },
                    ),
                ],
            ),
        ),
    ])

    return html.Div(children=[
        _MONAI_DISCLAIMER,
        hidden_cards,

        # Full-width status bar
        html.Div(className="hipcim-status-bar", children=[
            html.Div(id="monai-inf-status-dot", className="status-dot idle"),
            html.Span(id="monai-inf-status-text",
                      children="Select a model and click Run Inference."),
        ]),

        # Two-column body
        html.Div(className="monai-two-col", style={"marginTop": "14px"}, children=[
            left_col,
            right_col,
        ]),

        # Hidden stores + intervals
        dcc.Store(id="monai-inf-selected-key", data="spleen"),
        dcc.Interval(id="monai-inf-unified-interval", interval=800, disabled=True, n_intervals=0),
        dcc.Interval(id="monai-inf-dl-interval", interval=1200, disabled=True, n_intervals=0),
    ])


# ── Result renderers ──────────────────────────────────────────────────────────

def _error_div(msg: str) -> html.Div:
    return html.Div(f"Error: {msg}",
                    style={"color": "#F44336", "fontSize": "0.8rem",
                           "padding": "8px", "fontStyle": "italic"})


def _render_spleen(result: dict) -> html.Div:
    if result.get("error"):
        return _error_div(result["error"])
    import numpy as np
    from products.monai.inference_viz import (
        build_spleen_4panel, build_spleen_metric_row, build_spleen_timing,
        build_segmentation_complete_banner,
    )
    slices  = {k: np.array(v) for k, v in result["slices"].items()}
    timing  = result["timing"]
    metrics = result["metrics"]
    device  = result["device"]

    # Hero card: voxels/second throughput
    vox_s   = metrics.get("voxels_per_sec", 0)
    inf_s   = timing.get("inference_s", 0)
    hero_row = html.Div()
    if vox_s and vox_s > 0:
        # Absolute throughput, not a ratio — see build_hero_metric's docstring. Passing it
        # to build_hero_speedup rendered 36 M voxels/sec as "36.00×".
        hero_row = build_hero_row([
            build_hero_metric(
                value=f"{vox_s / 1e6:,.1f}",
                unit="M voxels / sec",
                mode_label="SlidingWindowInferer roi=96³",
                device_label=f"AMD Instinct {device} · ROCm + MONAI",
                reference_label=f"Inference time: {inf_s:.1f} s",
            )
        ])

    return html.Div(className="result-reveal", children=[_panel([
        _section_title("Spleen CT Segmentation — Results"),
        build_segmentation_complete_banner(metrics, timing, device),
        hero_row,
        build_spleen_metric_row(metrics, timing),
        html.Div(style={"marginTop": "14px"},
                 children=[dcc.Graph(figure=build_spleen_4panel(slices),
                                     config={"displayModeBar": False})]),
        html.Div(style={"marginTop": "10px"},
                 children=[dcc.Graph(figure=build_spleen_timing(timing, device),
                                     config={"displayModeBar": False})]),
    ])])


def _render_pathol(result: dict) -> html.Div:
    if result.get("error"):
        return _error_div(result["error"])
    import numpy as np
    from products.monai.inference_viz import (
        build_pathol_batch_sweep, build_pathol_heatmap,
        build_pathol_metric_row, build_pathol_top_tiles_table,
    )
    heatmap   = np.array(result["heatmap"])
    top_tiles = result["top_tiles"]
    batch_sw  = result["batch_sweep"]
    timing    = result["timing"]
    metrics   = result["metrics"]
    device    = result["device"]

    # Hero card: tiles/second throughput.
    # This is an ABSOLUTE measurement, so it must not go through build_hero_speedup —
    # that suffixes "×" and colors it red, which rendered 1200 tiles/sec as "1199.60×"
    # and read as a 1200× speedup against an unnamed baseline. There is no baseline here.
    tiles_s  = metrics.get("tiles_per_sec", 0)
    inf_s    = timing.get("inference_s", 0)
    hero_row = html.Div()
    if tiles_s and tiles_s > 0:
        hero_row = build_hero_row([
            build_hero_metric(
                value=f"{float(tiles_s):,.0f}",
                unit="tiles / sec",
                mode_label="ResNet18 batch inference throughput",
                device_label=f"AMD Instinct {device} · ROCm + MONAI",
                reference_label=f"{metrics.get('total_tiles', 0)} tiles in {inf_s:.1f} s",
            )
        ])

    return html.Div(className="result-reveal", children=[_panel([
        _section_title("Pathology Tumor Detection — Results"),
        hero_row,
        build_pathol_metric_row(metrics, timing),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                        "gap": "16px", "marginTop": "14px"}, children=[
            dcc.Graph(figure=build_pathol_heatmap(heatmap),
                      config={"displayModeBar": False}),
            dcc.Graph(figure=build_pathol_batch_sweep(batch_sw),
                      config={"displayModeBar": False}),
        ]),
        html.Div(style={"marginTop": "14px"}, children=[
            _section_title(f"Top detections ({device})"),
            build_pathol_top_tiles_table(top_tiles),
        ]),
    ])])


def _render_dinov2(result: dict) -> html.Div:
    from products.monai.foundation_viz import (
        build_foundation_metric_row, build_latency_comparison_bar,
        build_batch_sweep_curve, build_token_pca_viz,
    )
    if result.get("error"):
        return _error_div(result["error"])
    ref     = result.get("reference", {})
    metrics = result.get("metrics", {})
    rd      = result.get("result_data", {})
    live_ms = metrics.get("latency_ms")
    ref_mi   = ref.get("mi300x_ms")
    metric_row = build_foundation_metric_row(
        live_ms=live_ms, ref_mi300x_ms=ref_mi,
        extra_chips=[(f"{metrics.get('imgs_per_sec', 0):.0f}", "Images / sec", "#F5821E")],
    )
    lat_fig   = build_latency_comparison_bar(ref_mi or 0,
                                              "ViT-B/14 224×224", live_ms)
    sweep_fig = build_batch_sweep_curve(rd.get("batch_sweep", []), y_key="imgs_per_sec",
                                        y_label="Images / sec", title="Throughput vs Batch Size")
    pca_fig   = build_token_pca_viz(rd.get("patch_features", []))
    hero = html.Div()      # no cross-vendor ratio; see _inf_model_desc_panel
    return html.Div(className="result-reveal", children=[
        hero,
        html.Div(style={"marginBottom": "10px"}, children=metric_row),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(figure=lat_fig,   config={"displayModeBar": False}, style={"height": "150px"}),
                     dcc.Graph(figure=sweep_fig, config={"displayModeBar": False}, style={"height": "200px"}),
                     dcc.Graph(figure=pca_fig,   config={"displayModeBar": False}, style={"height": "220px"}),
                 ]),
    ])


def _render_swinunetr(result: dict) -> html.Div:
    from products.monai.foundation_viz import (
        build_foundation_metric_row, build_latency_comparison_bar, build_seg_slice_panel,
    )
    if result.get("error"):
        return _error_div(result["error"])
    ref     = result.get("reference", {})
    metrics = result.get("metrics", {})
    rd      = result.get("result_data", {})
    live_ms = metrics.get("latency_ms")
    vox_s   = metrics.get("voxels_per_sec", 0)
    ref_mi   = ref.get("mi300x_ms")
    metric_row = build_foundation_metric_row(
        live_ms=live_ms, ref_mi300x_ms=ref_mi,
        extra_chips=[
            (f"{vox_s/1e6:.1f}M", "Voxels / sec", AMD_GRAY),
            (str(metrics.get("output_classes", 14)), "Output classes", AMD_RED),
        ],
    )
    lat_fig   = build_latency_comparison_bar(ref_mi or 0,
                                              "SwinUNETR 96³", live_ms)
    slice_fig = build_seg_slice_panel(rd.get("seg_slice"), "SwinUNETR")
    hero = html.Div()      # no cross-vendor ratio; see _inf_model_desc_panel
    return html.Div(className="result-reveal", children=[
        hero,
        html.Div(style={"marginBottom": "10px"}, children=metric_row),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(figure=lat_fig,   config={"displayModeBar": False}, style={"height": "150px"}),
                     dcc.Graph(figure=slice_fig, config={"displayModeBar": False}, style={"height": "200px"}),
                 ]),
        html.Div("97% of GPU time in naive MIOpen 3D-NCDHW kernels — optimisation ongoing.",
                 style={"fontSize": "0.72rem", "color": GPU_WARN,
                        "marginTop": "8px", "fontStyle": "italic"}),
    ])


def _render_yolo(result: dict) -> html.Div:
    from products.monai.foundation_viz import (
        build_foundation_metric_row, build_latency_comparison_bar,
        build_batch_sweep_curve, build_detection_overlay,
    )
    if result.get("error"):
        return _error_div(result["error"])
    ref     = result.get("reference", {})
    metrics = result.get("metrics", {})
    rd      = result.get("result_data", {})
    live_ms = metrics.get("latency_ms")
    ref_mi   = ref.get("mi300x_ms")
    metric_row = build_foundation_metric_row(
        live_ms=live_ms, ref_mi300x_ms=ref_mi,
        extra_chips=[
            (f"{metrics.get('fps', 0):.0f}", "Frames / sec", "#F5821E"),
            (str(metrics.get("n_detections", 0)), "Detections", AMD_GRAY),
        ],
    )
    lat_fig   = build_latency_comparison_bar(ref_mi or 0,
                                              "YOLOv8n 640×640", live_ms)
    sweep_fig = build_batch_sweep_curve(rd.get("batch_sweep", []), y_key="fps",
                                        y_label="Frames / sec", title="Throughput vs Batch Size")
    det_fig   = build_detection_overlay(rd.get("detections", []))
    hero = html.Div()      # no cross-vendor ratio; see _inf_model_desc_panel
    return html.Div(className="result-reveal", children=[
        hero,
        html.Div(style={"marginBottom": "10px"}, children=metric_row),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(figure=lat_fig,   config={"displayModeBar": False}, style={"height": "150px"}),
                     dcc.Graph(figure=sweep_fig, config={"displayModeBar": False}, style={"height": "200px"}),
                     dcc.Graph(figure=det_fig,   config={"displayModeBar": False}, style={"height": "260px"}),
                 ]),
    ])


def _render_seg(result: dict) -> html.Div:
    from products.monai.foundation_viz import (
        build_foundation_metric_row, build_latency_comparison_bar, build_seg_slice_panel,
    )
    if result.get("error"):
        return _error_div(result["error"])
    ref_v   = result.get("reference", {}).get("vista3d", {})
    ref_n   = result.get("reference", {}).get("nnunet", {})
    metrics = result.get("metrics", {})
    rd      = result.get("result_data", {})
    vista_ms  = metrics.get("vista3d_ms")
    nnunet_ms = metrics.get("nnunet_ms")
    vista_row  = build_foundation_metric_row(live_ms=vista_ms,
                                              ref_mi300x_ms=ref_v.get("mi300x_ms"))
    nnunet_row = build_foundation_metric_row(live_ms=nnunet_ms,
                                              ref_mi300x_ms=ref_n.get("mi300x_ms"))
    vista_lat  = build_latency_comparison_bar(ref_v.get("mi300x_ms", 0),
                                               "Vista3D 96³", vista_ms)
    nnunet_lat = build_latency_comparison_bar(ref_n.get("mi300x_ms", 0),
                                               "nnU-Net 128³", nnunet_ms)
    seg_slice  = rd.get("vista3d", {}).get("seg_slice")
    slice_fig  = build_seg_slice_panel(seg_slice, "Vista3D")
    hero = html.Div()      # no cross-vendor ratio; see _inf_model_desc_panel
    return html.Div(className="result-reveal", children=[
        hero,
        _section_title("Vista3D (96³ · 117 classes)"),
        html.Div(style={"marginBottom": "10px"}, children=vista_row),
        dcc.Graph(figure=vista_lat, config={"displayModeBar": False},
                  style={"height": "150px", "marginBottom": "12px"}),
        _section_title("nnU-Net proxy (3D UNet 128³)"),
        html.Div(style={"marginBottom": "10px"}, children=nnunet_row),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(figure=nnunet_lat, config={"displayModeBar": False},
                               style={"height": "150px"}),
                     dcc.Graph(figure=slice_fig,  config={"displayModeBar": False},
                               style={"height": "200px"}),
                 ]),
        html.Div("97% of GPU time in naive MIOpen 3D-NCDHW kernels — optimisation ongoing.",
                 style={"fontSize": "0.72rem", "color": GPU_WARN,
                        "marginTop": "8px", "fontStyle": "italic"}),
    ])


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_inference_callbacks(app) -> None:  # noqa: C901

    # ── Generic callback factory helpers ────────────────────────────────────

    def _make_run_cb(key: str, runner_import: str, runner_fn_name: str, *extra_args):
        """Register a start callback for a model."""
        @app.callback(
            Output(f"monai-{key}-status" if key in ("spleen", "pathol")
                   else f"foundation-{key}-status",   "children"),
            Output(f"monai-{key}-interval" if key in ("spleen", "pathol")
                   else f"foundation-{key}-interval", "disabled"),
            Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
            Output("monai-inf-status-text", "children",   allow_duplicate=True),
            Input(f"monai-{key}-run-btn" if key in ("spleen", "pathol")
                  else f"foundation-{key}-run-btn",   "n_clicks"),
            prevent_initial_call=True,
        )
        def _run_cb(n, _key=key, _imp=runner_import, _fn=runner_fn_name, _args=extra_args):
            if not n:
                raise PreventUpdate
            import importlib
            mod = importlib.import_module(_imp)
            fn  = getattr(mod, _fn)
            with _MODEL_LOCKS[_key]:
                if _MODEL_RUNNING[_key]:
                    raise PreventUpdate
            threading.Thread(
                target=_model_thread, args=(_key, fn, *_args),
                daemon=True, name=f"monai-inf-{_key}",
            ).start()
            label = _key.upper() if _key not in ("spleen", "pathol") else _key.capitalize()
            return (
                _status_span("Running…", True),
                False,
                "status-dot running",
                f"Running {label}…",
            )
        _run_cb.__name__ = f"run_{key}"

    # ── Spleen ────────────────────────────────────────────────────────────────

    @app.callback(
        Output("monai-spleen-status",      "children",   allow_duplicate=True),
        Output("monai-spleen-interval",    "disabled",   allow_duplicate=True),
        Output("monai-inf-status-dot",     "className",  allow_duplicate=True),
        Output("monai-inf-status-text",    "children",   allow_duplicate=True),
        Output("running-context-store",    "data",       allow_duplicate=True),
        Input("monai-spleen-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_spleen(n):
        if not n:
            raise PreventUpdate
        from products.monai.inference_runner import run_spleen_inference
        with _MODEL_LOCKS["spleen"]:
            if _MODEL_RUNNING["spleen"]:
                raise PreventUpdate
        threading.Thread(
            target=_model_thread, args=("spleen", run_spleen_inference),
            daemon=True, name="monai-inf-spleen",
        ).start()
        ctx = {"product": "MONAI · Spleen CT Segmentation", "stage": "SlidingWindowInferer (96³)", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running Spleen CT inference…", ctx

    @app.callback(
        Output("monai-spleen-results",  "children"),
        Output("monai-spleen-status",   "children",   allow_duplicate=True),
        Output("monai-spleen-fidelity", "children"),
        Output("monai-spleen-interval", "disabled",   allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("monai-spleen-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_spleen(_n):
        result, status, running = _safe_read("spleen")
        dot = _dot_cls(running, result)
        if result is None:
            bar_text = "Running Spleen CT inference…" if running else "Ready — select a model to run."
            return no_update, _status_span(status, running), no_update, no_update, dot, bar_text
        from products.monai.inference_viz import build_fidelity_badge
        fidelity = result.get("fidelity") or result.get("data_fidelity", "synthetic")
        bar_text = f"Spleen CT complete — {result.get('device', '')}" if not running else "Running Spleen CT inference…"
        content  = _render_spleen(result)
        return content, _status_span(status, running), build_fidelity_badge(fidelity), not running, dot, bar_text

    # ── Pathology ─────────────────────────────────────────────────────────────

    @app.callback(
        Output("monai-pathol-status",      "children",   allow_duplicate=True),
        Output("monai-pathol-interval",    "disabled",   allow_duplicate=True),
        Output("monai-inf-status-dot",     "className",  allow_duplicate=True),
        Output("monai-inf-status-text",    "children",   allow_duplicate=True),
        Output("running-context-store",    "data",       allow_duplicate=True),
        Input("monai-pathol-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_pathol(n):
        if not n:
            raise PreventUpdate
        from products.monai.inference_runner import run_pathol_inference
        with _MODEL_LOCKS["pathol"]:
            if _MODEL_RUNNING["pathol"]:
                raise PreventUpdate

        threading.Thread(
            target=_model_thread, args=("pathol", run_pathol_inference, 8),
            kwargs={"emit_tiles": True},
            daemon=True, name="monai-inf-pathol",
        ).start()
        ctx = {"product": "MONAI · Tumor Detection (ResNet18)", "stage": "Batch patch inference", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running Pathology inference…", ctx

    @app.callback(
        Output("monai-pathol-results",  "children"),
        Output("monai-pathol-status",   "children",   allow_duplicate=True),
        Output("monai-pathol-fidelity", "children"),
        Output("monai-pathol-interval", "disabled",   allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("monai-pathol-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_pathol(_n):
        result, status, running = _safe_read("pathol")
        dot = _dot_cls(running, result)
        from products.monai.inference_viz import build_fidelity_badge, build_pathol_progressive_grid

        # Show progressive tile grid while inference is running
        if running:
            tiles_so_far = (result or {}).get("progress_tiles", [])
            n_rows = (result or {}).get("n_rows", 8)
            n_cols = (result or {}).get("n_cols", 8)
            n_done = len(tiles_so_far)
            n_total = n_rows * n_cols
            bar_text = f"Pathology inference — {n_done}/{n_total} tiles processed…"
            content = build_pathol_progressive_grid(tiles_so_far, n_rows, n_cols, status)
            return content, _status_span(status, running), no_update, no_update, dot, bar_text

        if result is None:
            return no_update, _status_span(status, False), no_update, no_update, dot, "Ready — select a model to run."

        fidelity = result.get("fidelity") or result.get("data_fidelity", "synthetic")
        bar_text = f"Pathology complete — {result.get('device', '')}"
        content  = _render_pathol(result)
        return content, _status_span(status, running), build_fidelity_badge(fidelity), not running, dot, bar_text

    # ── DINOv2 ────────────────────────────────────────────────────────────────

    @app.callback(
        Output("foundation-dinov2-status",   "children"),
        Output("foundation-dinov2-interval", "disabled"),
        Output("monai-inf-status-dot",    "className",  allow_duplicate=True),
        Output("monai-inf-status-text",   "children",   allow_duplicate=True),
        Output("running-context-store",   "data",       allow_duplicate=True),
        Input("foundation-dinov2-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_dinov2(n):
        if not n:
            raise PreventUpdate
        from products.monai.foundation_runner import run_dinov2
        with _MODEL_LOCKS["dinov2"]:
            if _MODEL_RUNNING["dinov2"]:
                raise PreventUpdate
        threading.Thread(target=_model_thread, args=("dinov2", run_dinov2, 1),
                         daemon=True, name="monai-inf-dinov2").start()
        ctx = {"product": "MONAI · DINOv2 ViT-B/14", "stage": "Self-supervised feature extraction", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running DINOv2 inference…", ctx

    @app.callback(
        Output("foundation-dinov2-result",   "children"),
        Output("foundation-dinov2-status",   "children", allow_duplicate=True),
        Output("foundation-dinov2-interval", "disabled", allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("foundation-dinov2-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_dinov2(_n):
        result, status, running = _safe_read("dinov2")
        dot = _dot_cls(running, result)
        if result is None:
            bar_text = "Running DINOv2 inference…" if running else "Ready — select a model to run."
            return no_update, _status_span(status, running), no_update, dot, bar_text
        bar_text = f"DINOv2 complete — {result.get('device', '')}" if not running else "Running DINOv2 inference…"
        return _render_dinov2(result), _status_span(status, running), not running, dot, bar_text

    # ── SwinUNETR ─────────────────────────────────────────────────────────────

    @app.callback(
        Output("foundation-swinunetr-status",   "children"),
        Output("foundation-swinunetr-interval", "disabled"),
        Output("monai-inf-status-dot",    "className",  allow_duplicate=True),
        Output("monai-inf-status-text",   "children",   allow_duplicate=True),
        Output("running-context-store",   "data",       allow_duplicate=True),
        Input("foundation-swinunetr-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_swinunetr(n):
        if not n:
            raise PreventUpdate
        from products.monai.foundation_runner import run_swinunetr
        with _MODEL_LOCKS["swinunetr"]:
            if _MODEL_RUNNING["swinunetr"]:
                raise PreventUpdate
        threading.Thread(target=_model_thread, args=("swinunetr", run_swinunetr),
                         daemon=True, name="monai-inf-swinunetr").start()
        ctx = {"product": "MONAI · SwinUNETR (3D, 96³)", "stage": "Swin Transformer forward pass", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running SwinUNETR inference…", ctx

    @app.callback(
        Output("foundation-swinunetr-result",   "children"),
        Output("foundation-swinunetr-status",   "children", allow_duplicate=True),
        Output("foundation-swinunetr-interval", "disabled", allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("foundation-swinunetr-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_swinunetr(_n):
        result, status, running = _safe_read("swinunetr")
        dot = _dot_cls(running, result)
        if result is None:
            bar_text = "Running SwinUNETR inference…" if running else "Ready — select a model to run."
            return no_update, _status_span(status, running), no_update, dot, bar_text
        bar_text = f"SwinUNETR complete — {result.get('device', '')}" if not running else "Running SwinUNETR inference…"
        return _render_swinunetr(result), _status_span(status, running), not running, dot, bar_text

    # ── YOLO ──────────────────────────────────────────────────────────────────

    @app.callback(
        Output("foundation-yolo-status",   "children"),
        Output("foundation-yolo-interval", "disabled"),
        Output("monai-inf-status-dot",    "className",  allow_duplicate=True),
        Output("monai-inf-status-text",   "children",   allow_duplicate=True),
        Output("running-context-store",   "data",       allow_duplicate=True),
        Input("foundation-yolo-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_yolo(n):
        if not n:
            raise PreventUpdate
        from products.monai.foundation_runner import run_yolo
        with _MODEL_LOCKS["yolo"]:
            if _MODEL_RUNNING["yolo"]:
                raise PreventUpdate
        threading.Thread(target=_model_thread, args=("yolo", run_yolo, 1),
                         daemon=True, name="monai-inf-yolo").start()
        ctx = {"product": "MONAI · YOLOv8n Lesion Detection", "stage": "640×640 object detection", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running YOLOv8n inference…", ctx

    @app.callback(
        Output("foundation-yolo-result",   "children"),
        Output("foundation-yolo-status",   "children", allow_duplicate=True),
        Output("foundation-yolo-interval", "disabled", allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("foundation-yolo-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_yolo(_n):
        result, status, running = _safe_read("yolo")
        dot = _dot_cls(running, result)
        if result is None:
            bar_text = "Running YOLOv8n inference…" if running else "Ready — select a model to run."
            return no_update, _status_span(status, running), no_update, dot, bar_text
        bar_text = f"YOLOv8n complete — {result.get('device', '')}" if not running else "Running YOLOv8n inference…"
        return _render_yolo(result), _status_span(status, running), not running, dot, bar_text

    # ── Vista3D + nnU-Net ─────────────────────────────────────────────────────

    @app.callback(
        Output("foundation-seg-status",   "children"),
        Output("foundation-seg-interval", "disabled"),
        Output("monai-inf-status-dot",    "className",  allow_duplicate=True),
        Output("monai-inf-status-text",   "children",   allow_duplicate=True),
        Output("running-context-store",   "data",       allow_duplicate=True),
        Input("foundation-seg-run-btn",   "n_clicks"),
        prevent_initial_call=True,
    )
    def start_seg(n):
        if not n:
            raise PreventUpdate
        from products.monai.foundation_runner import run_seg_foundation
        with _MODEL_LOCKS["seg"]:
            if _MODEL_RUNNING["seg"]:
                raise PreventUpdate
        threading.Thread(target=_model_thread, args=("seg", run_seg_foundation),
                         daemon=True, name="monai-inf-seg").start()
        ctx = {"product": "MONAI · Vista3D + nnU-Net", "stage": "3D segmentation (96³ + 128³)", "ts": time.time()}
        return _status_span("Running…", True), False, "status-dot running", "Running Vista3D + nnU-Net inference…", ctx

    @app.callback(
        Output("foundation-seg-result",   "children"),
        Output("foundation-seg-status",   "children", allow_duplicate=True),
        Output("foundation-seg-interval", "disabled", allow_duplicate=True),
        Output("monai-inf-status-dot",  "className",  allow_duplicate=True),
        Output("monai-inf-status-text", "children",   allow_duplicate=True),
        Input("foundation-seg-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_seg(_n):
        result, status, running = _safe_read("seg")
        dot = _dot_cls(running, result)
        if result is None:
            bar_text = "Running Vista3D + nnU-Net inference…" if running else "Ready — select a model to run."
            return no_update, _status_span(status, running), no_update, dot, bar_text
        bar_text = f"Segmentation complete — {result.get('device', '')}" if not running else "Running Vista3D + nnU-Net inference…"
        return _render_seg(result), _status_span(status, running), not running, dot, bar_text

    # ── Unified selector callbacks ────────────────────────────────────────────

    @app.callback(
        Output("monai-inf-model-desc",   "children"),
        Output("monai-inf-input-panel",  "children"),
        Output("monai-inf-avail-row",    "children"),
        Output("monai-inf-dl-btn",       "style"),
        Input("monai-inf-model-dd",      "value"),
        prevent_initial_call=False,
    )
    def update_inf_model_desc(key):
        k = key or "spleen"
        avail_row = _build_inf_avail_row(k)
        # Show download button only for spleen when model needs downloading
        dl_btn_style = {"display": "none"}
        try:
            from products.monai.data_manager import check_availability, is_downloading
            info = check_availability(k)
            if k == "spleen" and info["model"]["tier"] == "download" and not is_downloading("spleen_model"):
                dl_btn_style = {
                    "fontSize": "0.62rem", "color": AMD_WHITE,
                    "backgroundColor": AMD_DARK_3,
                    "border": f"1px solid {AMD_BORDER}",
                    "borderRadius": "3px", "padding": "2px 9px",
                    "cursor": "pointer",
                }
        except Exception:
            pass
        return _inf_model_desc_panel(k), _inf_input_panel(k), avail_row, dl_btn_style

    @app.callback(
        Output("monai-inf-dl-btn",       "disabled"),
        Output("monai-inf-dl-interval",  "disabled"),
        Input("monai-inf-dl-btn",        "n_clicks"),
        prevent_initial_call=True,
    )
    def start_inf_model_download(n):
        if not n:
            raise PreventUpdate
        try:
            from products.monai.data_manager import start_download
            start_download("spleen_model")
        except Exception:
            pass
        return True, False  # disable button, enable poll interval

    @app.callback(
        Output("monai-inf-avail-row",    "children",  allow_duplicate=True),
        Output("monai-inf-dl-btn",       "style",     allow_duplicate=True),
        Output("monai-inf-dl-btn",       "disabled",  allow_duplicate=True),
        Output("monai-inf-dl-interval",  "disabled",  allow_duplicate=True),
        Input("monai-inf-dl-interval",   "n_intervals"),
        State("monai-inf-model-dd",      "value"),
        prevent_initial_call=True,
    )
    def poll_inf_download(_n, key):
        k = key or "spleen"
        try:
            from products.monai.data_manager import get_download_state, is_downloading
            dl_state = get_download_state("spleen_model")
            status   = dl_state.get("status", "idle")
            avail_row = _build_inf_avail_row(k, dl_state)
            if status == "running":
                return avail_row, {"display": "none"}, True, False
            elif status == "done":
                return avail_row, {"display": "none"}, False, True
            else:
                return avail_row, {"display": "none"}, False, True
        except Exception:
            raise PreventUpdate

    # Map model key → (runner_import, runner_fn, extra_args, emit_tiles)
    _RUN_DISPATCH = {
        "spleen":    ("products.monai.inference_runner",  "run_spleen_inference",  (),    False),
        "pathol":    ("products.monai.inference_runner",  "run_pathol_inference",  (8,),  True),
        "dinov2":    ("products.monai.foundation_runner", "run_dinov2",            (1,),  False),
        "swinunetr": ("products.monai.foundation_runner", "run_swinunetr",         (),    False),
        "yolo":      ("products.monai.foundation_runner", "run_yolo",              (1,),  False),
        "seg":       ("products.monai.foundation_runner", "run_seg_foundation",    (),    False),
    }

    _RENDER_DISPATCH = {
        "spleen":    _render_spleen,
        "pathol":    _render_pathol,
        "dinov2":    _render_dinov2,
        "swinunetr": _render_swinunetr,
        "yolo":      _render_yolo,
        "seg":       _render_seg,
    }

    _MODEL_LABELS = {
        "spleen":    "Spleen CT Segmentation",
        "pathol":    "Tumor Detection (ResNet18)",
        "dinov2":    "DINOv2 ViT-B/14",
        "swinunetr": "SwinUNETR (3D, 96³)",
        "yolo":      "YOLOv8n Lesion Detection",
        "seg":       "Vista3D + nnU-Net",
    }

    _MODEL_REF_KEY = {
        "dinov2":    "dinov2_vitb14",
        "swinunetr": "swinunetr_96",
        "yolo":      "yolov8n",
        "seg":       None,
        "spleen":    None,
        "pathol":    None,
    }

    _MODEL_DATASETS = {
        "spleen":    "BTCV Spleen CT (NIfTI, 96³ patches)",
        "pathol":    "PatchCamelyon (histology tiles, 96×96 px)",
        "dinov2":    "ImageNet-normalised patch (1×3×224×224)",
        "swinunetr": "BTCV multi-organ (1×1×96×96×96 NIfTI)",
        "yolo":      "BRATS 2D projection (1×3×640×640)",
        "seg":       "BTCV multi-organ (1×1×128×128×128 NIfTI)",
    }

    from pathlib import Path as _Path
    _REF_JSON_PATH = _Path(__file__).parent / "reference_benchmarks.json"
    try:
        _REF_BENCH: dict = json.loads(_REF_JSON_PATH.read_text())
    except Exception:
        _REF_BENCH = {}

    @app.callback(
        Output("monai-inf-selected-key",       "data"),
        Output("monai-inf-unified-interval",   "disabled"),
        Output("monai-inf-unified-run-btn",    "disabled"),
        Output("monai-inf-model-result",       "children",  allow_duplicate=True),
        Output("monai-inf-status-dot",         "className", allow_duplicate=True),
        Output("monai-inf-status-text",        "children",  allow_duplicate=True),
        Output("running-context-store",        "data",      allow_duplicate=True),
        Output("llm-context-store",            "data",      allow_duplicate=True),
        Input("monai-inf-unified-run-btn", "n_clicks"),
        State("monai-inf-model-dd",        "value"),
        prevent_initial_call=True,
    )
    def run_inf_selected(n, key):
        if not n:
            raise PreventUpdate
        key = key or "spleen"
        with _MODEL_LOCKS[key]:
            if _MODEL_RUNNING[key]:
                raise PreventUpdate
        mod_path, fn_name, extra_args, emit_tiles = _RUN_DISPATCH[key]
        import importlib
        mod = importlib.import_module(mod_path)
        fn  = getattr(mod, fn_name)
        threading.Thread(
            target=_model_thread,
            args=(key, fn, *extra_args),
            kwargs={"emit_tiles": emit_tiles} if emit_tiles else {},
            daemon=True, name=f"monai-inf-unified-{key}",
        ).start()
        label   = _MODEL_LABELS.get(key, key)
        dataset = _MODEL_DATASETS.get(key, "Medical imaging dataset")
        ctx = {
            "product": f"MONAI · {label}",
            "stage":   "Inference in progress",
            "ts":      time.time(),
        }
        loading_msg = html.Div(
            f"Running {label}…",
            style={"color": GPU_WARN, "fontSize": "0.82rem",
                   "fontStyle": "italic", "padding": "12px 0"},
        )

        from products.llm import llm_prompts
        ref_key  = _MODEL_REF_KEY.get(key)
        ref_data = _REF_BENCH.get(ref_key, {}) if ref_key else {}
        snap     = llm_prompts.get_device_snapshot()
        gpu_name = snap.get("gpu_name") or "AMD Instinct MI300X"
        llm_ctx  = {
            "context_id":    "monai_inference",
            "system_prompt": llm_prompts.MONAI_INFERENCE_SYSTEM,
            "user_prompt":   llm_prompts.monai_inference_starting_prompt(
                model_name=label,
                dataset=dataset,
                gpu_name=gpu_name,
                device_snap=snap,
                amd_ms=ref_data.get("mi300x_ms"),
            ),
            "trigger_ts": time.time(),
        }
        return key, False, True, loading_msg, "status-dot running", f"Running {label}…", ctx, llm_ctx

    @app.callback(
        Output("monai-inf-model-result",     "children",  allow_duplicate=True),
        Output("monai-inf-unified-interval", "disabled",  allow_duplicate=True),
        Output("monai-inf-unified-run-btn",  "disabled",  allow_duplicate=True),
        Output("monai-inf-status-dot",       "className", allow_duplicate=True),
        Output("monai-inf-status-text",      "children",  allow_duplicate=True),
        Output("llm-context-store",          "data",      allow_duplicate=True),
        Input("monai-inf-unified-interval",  "n_intervals"),
        State("monai-inf-selected-key",      "data"),
        prevent_initial_call=True,
    )
    def poll_inf_selected(_n, key):
        key = key or "spleen"
        result, status, running = _safe_read(key)
        dot    = _dot_cls(running, result)
        label  = _MODEL_LABELS.get(key, key)

        if running:
            if key == "pathol":
                from products.monai.inference_viz import build_pathol_progressive_grid
                tiles_so_far = (result or {}).get("progress_tiles", [])
                n_rows = (result or {}).get("n_rows", 8)
                n_cols = (result or {}).get("n_cols", 8)
                n_done = len(tiles_so_far)
                n_total = n_rows * n_cols
                bar_text = f"Pathology inference — {n_done}/{n_total} tiles…"
                content = build_pathol_progressive_grid(tiles_so_far, n_rows, n_cols, status)
                return content, no_update, True, dot, bar_text, no_update
            bar_text = f"Running {label}…"
            return no_update, no_update, True, dot, bar_text, no_update

        if result is None:
            return no_update, True, False, dot, "Select a model and click Run.", no_update

        render_fn = _RENDER_DISPATCH.get(key, lambda r: html.Div(str(r)))
        content   = render_fn(result)
        device    = result.get("device", "")
        bar_text  = f"{label} complete{' — ' + device if device else ''}"

        from products.llm import llm_prompts
        ref_key  = _MODEL_REF_KEY.get(key)
        ref_data = _REF_BENCH.get(ref_key, {}) if ref_key else {}
        dataset  = _MODEL_DATASETS.get(key, "Medical imaging dataset")
        metrics  = (result or {}).get("metrics", {})
        inf_s    = (
            metrics.get("inference_s")
            or metrics.get("elapsed_s")
            or (result or {}).get("elapsed_s")
        )
        inf_s = float(inf_s) if inf_s else 1.0
        snap     = llm_prompts.get_device_snapshot()
        llm_ctx  = {
            "context_id":    "monai_inference",
            "system_prompt": llm_prompts.MONAI_INFERENCE_SYSTEM,
            "user_prompt":   llm_prompts.monai_inference_prompt(
                model_name=label,
                dataset=dataset,
                inference_time_s=inf_s,
                gpu_name=device or "AMD Instinct GPU (ROCm)",
                device_snap=snap,
                amd_ms=ref_data.get("mi300x_ms"),
            ),
            "trigger_ts": time.time(),
        }
        return content, True, False, dot, bar_text, llm_ctx
