# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI training tab — Dash layout + callbacks.

Entry points:
    build_training_tab()              → html.Div
    register_training_callbacks(app)  → call once from app.py at startup
"""

from __future__ import annotations

import time

from dash import Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN, GPU_ACTIVE,
)
from components.longpoll import longpoll_token, wait_until

# How long the delivery callback will hold its request open waiting for a run to finish.
# A real Spleen CT run (5 epochs, SlidingWindowInferer, cold MIOpen kernels) is a few
# minutes; 30 min leaves room for a larger run without ever hanging forever.
_TRAIN_LONGPOLL_TIMEOUT_S = 1800.0

# ── Model registry (display name → id used by runner) ────────────────────────

_MODELS = {
    "Spleen CT Segmentation":  "spleen_ct_seg",
    "Pathology Tumor Detection": "pathology_tumor_detection",
}

_DATASET_OPTIONS: dict[str, list[dict]] = {
    "spleen_ct_seg": [
        {"label": "MSD Task09_Spleen  (41 CT volumes · ~1.5 GB)",    "value": "spleen_data"},
        {"label": "MSD Task07_Pancreas  (420 CT volumes · ~11.4 GB)", "value": "pancreas_data"},
        {"label": "MSD Task10_Colon  (190 CT volumes · ~5.8 GB)",     "value": "colon_data"},
        {"label": "Synthetic  (always available — no download)",        "value": "synthetic"},
    ],
    "pathology_tumor_detection": [
        {"label": "PatchCamelyon  (32 K patches · ~806 MB)",          "value": "pcam_data"},
        {"label": "NCT-CRC-HE-7K  (7 K patches · ~763 MB)",          "value": "nct_data"},
        {"label": "LC25000  (25 K patches · ~886 MB)",                 "value": "lc25k_data"},
        {"label": "Synthetic  (always available — no download)",        "value": "synthetic"},
    ],
}

_MODEL_DEFAULTS = {
    "spleen_ct_seg": {
        "learning_rate": 1e-4,
        "batch_size": 2,
        "epochs": 10,
        "lr_min": 1e-5,  "lr_max": 3e-3, "lr_step": 1e-5,
        "bs_min": 1,     "bs_max": 8,    "bs_step": 1,
        "ep_min": 1,     "ep_max": 50,   "ep_step": 1,
    },
    "pathology_tumor_detection": {
        "learning_rate": 1e-4,
        "batch_size": 32,
        "epochs": 5,
        "lr_min": 1e-5,  "lr_max": 3e-3, "lr_step": 1e-5,
        "bs_min": 1,     "bs_max": 64,   "bs_step": 1,
        "ep_min": 1,     "ep_max": 20,   "ep_step": 1,
    },
}


# ── Shared style helpers (match AMD schema across demo) ───────────────────────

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


# ── Static disclaimer ─────────────────────────────────────────────────────────


# ── Model descriptions (3e-14) ────────────────────────────────────────────────

_TRAIN_MODEL_DESCS = {
    "spleen_ct_seg": {
        "headline": "3D UNet · Spleen CT Segmentation",
        "detail": (
            "MONAI UNet with residual units. "
            "Input: 3D CT volume resampled to 1 mm isotropic, intensity normalised to [−57, 164] HU. "
            "Loss: DiceLoss. Metric: Mean Dice Score. "
            "Inference: SlidingWindowInferer with roi=96³ voxels on AMD Instinct via ROCm."
        ),
        "tags": ["3D Segmentation", "CT", "UNet", "DiceLoss"],
    },
    "pathology_tumor_detection": {
        "headline": "ResNet18 · Pathology Tumor Detection",
        "detail": (
            "ResNet18 patch classifier on 224×224 H&E WSI tiles. "
            "Binary classification: tumor / non-tumor. "
            "Loss: BCEWithLogitsLoss. Batch-size throughput sweep [1–32] on AMD Instinct via ROCm."
        ),
        "tags": ["Patch Classification", "H&E", "ResNet18", "WSI"],
    },
}


def _train_model_desc_panel(model_key: str) -> html.Div:
    info = _TRAIN_MODEL_DESCS.get(model_key, {})
    tags = info.get("tags", [])
    tag_chips = [
        html.Span(t, style={
            "fontSize": "0.58rem", "color": AMD_GRAY_L,
            "backgroundColor": AMD_DARK_3,
            "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "3px", "padding": "2px 7px",
            "fontWeight": "600", "letterSpacing": "0.06em",
        }) for t in tags
    ]
    return html.Div(className="result-reveal", style={
        "backgroundColor": "rgba(0,194,225,0.04)",
        "border": f"1px solid {AMD_BORDER}",
        "borderLeft": f"3px solid {AMD_TEAL}",
        "borderRadius": "4px",
        "padding": "10px 14px",
        "marginBottom": "10px",
    }, children=[
        html.Div(info.get("headline", ""), style={
            "fontSize": "0.8rem", "fontWeight": "700", "color": AMD_WHITE,
            "marginBottom": "5px",
        }),
        html.Div(info.get("detail", ""), style={
            "fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.55",
            "marginBottom": "7px",
        }),
        html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "5px"},
                 children=tag_chips),
    ])


# ── Availability chips ───────────────────────────────────────────────────────

def _avail_chip(label: str, tier: str) -> html.Span:
    colors = {
        "scratch":   (GPU_ACTIVE, "rgba(0,200,100,0.08)"),
        "local":     ("#F5821E",  "rgba(245,130,30,0.08)"),
        "download":  (GPU_WARN,   "rgba(255,179,0,0.08)"),
        "bundled":   (GPU_ACTIVE, "rgba(0,200,100,0.08)"),
        "synthetic": (AMD_GRAY,   "rgba(120,120,120,0.06)"),
        "none":      (AMD_GRAY,   "rgba(120,120,120,0.06)"),
    }
    fg, bg = colors.get(tier, (AMD_GRAY, "rgba(120,120,120,0.06)"))
    return html.Span(label, style={
        "fontSize": "0.62rem", "fontWeight": "600",
        "color": fg, "backgroundColor": bg,
        "border": f"1px solid {fg}",
        "borderRadius": "3px", "padding": "1px 6px",
        "marginRight": "5px",
    })


def _build_train_avail_row(model_key: str, dataset_key: str | None = None) -> html.Div:
    """Availability chip for the selected dataset_key."""
    try:
        from products.monai.data_manager import (
            check_spleen_data_download, check_pancreas_data_download,
            check_colon_data_download, check_pcam_data_download,
            check_nct_data_download, check_lc25k_data_download,
        )
        _checkers = {
            "spleen_data":   check_spleen_data_download,
            "pancreas_data": check_pancreas_data_download,
            "colon_data":    check_colon_data_download,
            "pcam_data":     check_pcam_data_download,
            "nct_data":      check_nct_data_download,
            "lc25k_data":    check_lc25k_data_download,
        }
        if dataset_key == "synthetic" or dataset_key is None:
            chips = [_avail_chip("Synthetic data (no download needed)", "synthetic")]
        elif dataset_key in _checkers:
            info  = _checkers[dataset_key]()
            if info["present"]:
                n_field = info.get("n_pairs") or info.get("n_patches") or 0
                n_str   = f" · {n_field:,} samples" if n_field else ""
                chips = [_avail_chip(f"Downloaded — ready for training{n_str}", "local")]
            else:
                chips = [_avail_chip("Not downloaded — click ⬇ Download below", "download")]
        else:
            chips = [_avail_chip("Checking…", "synthetic")]

        return html.Div(style={
            "display": "flex", "alignItems": "center",
            "flexWrap": "wrap", "gap": "5px", "marginBottom": "8px",
        }, children=chips)
    except Exception:
        return html.Div()


# ── Device radio options (module-level so layout + callback can both reference) ──

_GPU_OPTIONS_ENABLED = [
    {"label": "GPU (ROCm)", "value": "gpu"},
    {"label": "CPU", "value": "cpu"},
]
_GPU_OPTIONS_DISABLED = [
    {"label": "GPU (ROCm)", "value": "gpu", "disabled": True},
    {"label": "CPU  — no GPU available", "value": "cpu"},
]


# ── Left column: configuration panel ─────────────────────────────────────────

def _stepper(component_id: str, label: str, value: int, min_val: int, max_val: int,
             step: int = 1) -> html.Div:
    """Compact − value + stepper. Hidden dcc.Input carries the real value for callbacks."""
    _btn = lambda text, btn_id: html.Button(text, id=btn_id, n_clicks=0, style={
        "width": "26px", "height": "26px", "padding": "0",
        "backgroundColor": AMD_DARK_3, "color": AMD_GRAY_L,
        "border": f"1px solid {AMD_BORDER}", "borderRadius": "3px",
        "fontSize": "0.9rem", "lineHeight": "1", "cursor": "pointer",
        "flexShrink": "0",
    })
    return html.Div(style={"flex": "1", "minWidth": "0"}, children=[
        html.Label(label, style={
            "fontSize": "0.65rem", "color": AMD_GRAY,
            "display": "block", "marginBottom": "5px",
            "textTransform": "uppercase", "letterSpacing": "0.06em",
        }),
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "5px"}, children=[
            _btn("−", f"{component_id}-dec"),
            html.Div(id=f"{component_id}-display", style={
                "flex": "1", "textAlign": "center",
                "fontSize": "0.85rem", "fontWeight": "700", "color": AMD_WHITE,
                "backgroundColor": AMD_DARK, "border": f"1px solid {AMD_BORDER}",
                "borderRadius": "3px", "padding": "3px 0",
                "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
            }, children=str(value)),
            _btn("+", f"{component_id}-inc"),
        ]),
        # Hidden input — carries the actual numeric value read by start_training_cb
        dcc.Input(id=component_id, type="number", value=value,
                  min=min_val, max=max_val, step=step,
                  style={"display": "none"}),
    ])


def _left_config_panel() -> html.Div:
    _lbl = lambda text: html.Label(text, style={
        "fontSize": "0.68rem", "color": AMD_GRAY,
        "display": "block", "marginBottom": "5px",
        "textTransform": "uppercase", "letterSpacing": "0.06em",
    })
    _slider_row = lambda label, slider: html.Div(style={"marginBottom": "16px"}, children=[
        _lbl(label), slider,
    ])
    return _panel([
        _section_title("Model & Training Configuration"),

        # Model selector
        html.Div(style={"marginBottom": "12px"}, children=[
            _lbl("Model"),
            dcc.Dropdown(
                id="monai-train-model-dd",
                options=[{"label": k, "value": v} for k, v in _MODELS.items()],
                value="spleen_ct_seg",
                clearable=False,
                searchable=False,
                className="dash-dropdown-wrapper",
            ),
        ]),

        # Dynamic model description + availability chips
        html.Div(id="monai-train-model-desc",
                 children=_train_model_desc_panel("spleen_ct_seg")),

        # Dataset selector
        html.Div(style={"marginBottom": "8px"}, children=[
            _lbl("Training Dataset"),
            dcc.Dropdown(
                id="monai-train-dataset-dd",
                options=_DATASET_OPTIONS["spleen_ct_seg"],
                value="spleen_data",
                clearable=False,
                searchable=False,
                className="dash-dropdown-wrapper",
            ),
        ]),

        # Dataset status + download button + collapsible detail (no separate avail row)
        html.Div(id="monai-train-data-section"),

        # Epochs + Batch Size steppers on one row
        html.Div(style={"display": "flex", "gap": "12px", "marginBottom": "16px"}, children=[
            _stepper("monai-train-epochs-slider", "Epochs",     value=5,  min_val=1,  max_val=50, step=1),
            _stepper("monai-train-bs-slider",     "Batch Size", value=2,  min_val=1,  max_val=32, step=1),
        ]),

        # Learning Rate slider (log scale — stepper not suitable)
        _slider_row("Learning Rate", dcc.Slider(
            id="monai-train-lr-slider",
            min=1, max=5, step=1, value=3,
            marks={v: {"label": lbl, "style": {"color": "#e0e0e0", "fontSize": "0.72rem"}}
                   for v, lbl in [(1, "1e-5"), (2, "1e-4"), (3, "1e-3"), (4, "3e-3"), (5, "1e-2")]},
            tooltip={"placement": "bottom", "always_visible": False},
            allow_direct_input=False,
        )),

        # Device toggle — label + radios on a single row
        html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "12px",
            "margin": "14px 0 10px 0",
        }, children=[
            html.Span("Device", style={
                "fontSize": "0.65rem", "color": AMD_GRAY,
                "textTransform": "uppercase", "letterSpacing": "0.06em",
                "whiteSpace": "nowrap", "flexShrink": "0",
            }),
            dcc.RadioItems(
                id="monai-train-device-radio",
                options=_GPU_OPTIONS_ENABLED,  # overwritten on load by init_device_radio
                value="gpu",
                inline=True,
                inputStyle={"marginRight": "4px"},
                labelStyle={
                    "display": "inline-flex", "alignItems": "center",
                    "fontSize": "0.73rem", "color": AMD_GRAY_L,
                    "marginRight": "14px", "cursor": "pointer",
                },
            ),
        ]),

        # Initialisation toggle. From-scratch is honest but a 5-epoch 3D UNet reaches
        # Dice ~0.05, which reads as broken on screen; the warm start fine-tunes real
        # published weights and shows anatomy a clinician recognises. Whichever runs is
        # stated next to the metrics, so the two can never be confused.
        html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "12px",
            "margin": "0 0 10px 0",
        }, children=[
            html.Span("Init", style={
                "fontSize": "0.65rem", "color": AMD_GRAY,
                "textTransform": "uppercase", "letterSpacing": "0.06em",
                "whiteSpace": "nowrap", "flexShrink": "0",
            }),
            dcc.RadioItems(
                id="monai-train-init-radio",
                options=[
                    {"label": "Pre-trained", "value": "pretrained"},
                    {"label": "From scratch", "value": "scratch"},
                ],
                value="pretrained",
                inline=True,
                inputStyle={"marginRight": "4px"},
                labelStyle={
                    "display": "inline-flex", "alignItems": "center",
                    "fontSize": "0.73rem", "color": AMD_GRAY_L,
                    "marginRight": "14px", "cursor": "pointer",
                },
            ),
        ]),

        # Divider
        html.Hr(style={"borderColor": AMD_BORDER, "margin": "14px 0 10px 0"}),

        # Inline note — replaces the old "Advanced Options" accordion
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "5px",
                        "marginBottom": "10px"}, children=[
            html.Span("ℹ", style={"color": GPU_WARN, "fontSize": "0.7rem", "flexShrink": "0"}),
            html.Span(
                "Runs in a background thread. Synthetic data used if real data is unavailable "
                "— curves are real, numbers are illustrative.",
                style={"fontSize": "0.62rem", "color": AMD_GRAY, "lineHeight": "1.45",
                       "fontStyle": "italic"},
            ),
        ]),

        # Start / Stop buttons (full-width row)
        html.Div(style={"display": "flex", "gap": "8px"}, children=[
            html.Button(
                "▶  Start Training",
                id="monai-train-start-btn",
                n_clicks=0,
                style={
                    "flex": "1", "backgroundColor": AMD_TEAL, "color": "#00252b",
                    "border": "none", "borderRadius": "4px",
                    "padding": "10px 0", "fontSize": "0.85rem",
                    "fontWeight": "700", "cursor": "pointer",
                    "letterSpacing": "0.04em",
                },
            ),
            html.Button(
                "■  Stop",
                id="monai-train-stop-btn",
                n_clicks=0,
                disabled=True,
                style={
                    "backgroundColor": AMD_DARK_3, "color": AMD_GRAY_L,
                    "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
                    "padding": "10px 16px", "fontSize": "0.85rem",
                    "cursor": "not-allowed", "whiteSpace": "nowrap", "flexShrink": "0",
                },
            ),
        ]),
    ], style_extra={"marginBottom": "0"})


# ── Immediate progress bar helper (used by start/stop callbacks) ─────────────

def _immediate_progress_msg(msg: str, pct: float, color: str) -> html.Div:
    """Inline progress bar rendered synchronously by a button callback."""
    return html.Div([
        html.Div(style={"position": "relative", "height": "6px",
                        "backgroundColor": AMD_DARK_3, "borderRadius": "3px",
                        "overflow": "hidden", "marginBottom": "6px"},
                 children=[html.Div(style={
                     "position": "absolute", "left": 0, "top": 0,
                     "height": "100%", "width": f"{int(pct * 100)}%",
                     "backgroundColor": color,
                 })]),
        html.Div(msg, style={
            "fontSize": "0.72rem", "color": AMD_GRAY_L,
            "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
            "minHeight": "1rem",
        }),
    ])


# ── Progress strip (full-width, above the two-column area) ───────────────────

def _progress_strip() -> html.Div:
    from components.branding import AMD_GRAY, AMD_DARK_3, AMD_BORDER
    _idle_msg = html.Div([
        html.Div(style={"position": "relative", "height": "6px",
                        "backgroundColor": AMD_DARK_3, "borderRadius": "3px",
                        "overflow": "hidden", "marginBottom": "6px"},
                 children=[html.Div(style={"position": "absolute", "left": 0, "top": 0,
                                           "height": "100%", "width": "0%"})]),
        html.Div("Select a model and click  ▶ Start Training  to begin.",
                 style={"fontSize": "0.72rem", "color": AMD_GRAY,
                        "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
                        "fontStyle": "italic", "minHeight": "1rem"}),
    ])
    return html.Div(className="monai-progress-strip", style={"marginBottom": "12px"}, children=[
        html.Div(id="monai-train-progress-bar", style={"marginBottom": "10px"},
                 children=_idle_msg),
        html.Div(id="monai-train-status-row"),
        html.Div(id="monai-train-complete-banner"),
    ])


# ── Right column panels ───────────────────────────────────────────────────────

def _dataset_preview_panel() -> html.Div:
    return _panel([
        _section_title("Dataset Preview"),
        # Cycling interval: enabled during training, rotates visible samples every 7s.
        # Cycling preview was removed (v1.25.13); element kept so other callbacks
        # that target its `disabled` prop don't break — interval is forever disabled.
        dcc.Interval(id="monai-preview-cycle-interval", interval=7000, disabled=True, max_intervals=0),
        html.Div(style={"display": "flex", "flexDirection": "row", "alignItems": "flex-start", "gap": "16px"}, children=[
            # Left: cycling sample grid (expands to fill available space)
            html.Div(id="monai-train-sample-grid", style={"flex": "1", "minWidth": "0"}, children=html.Div(
                "Start training to see live samples from the current training run.",
                style={"fontSize": "0.75rem", "color": AMD_GRAY, "fontStyle": "italic", "padding": "16px 0"},
            )),
            # Right: prediction overlay (fixed width, hidden until first epoch)
            html.Div(id="monai-train-pred-overlay", style={"flexShrink": "0"}),
        ]),
    ], style_extra={"marginBottom": "14px"})


def _training_metrics_panel() -> html.Div:
    return _panel([
        _section_title("Training Metrics"),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(id="monai-train-loss-fig",
                               config={"displayModeBar": False},
                               style={"height": "180px"}),
                     dcc.Graph(id="monai-train-dice-fig",
                               config={"displayModeBar": False},
                               style={"height": "180px"}),
                     dcc.Graph(id="monai-train-lr-fig",
                               config={"displayModeBar": False},
                               style={"height": "180px"}),
                 ]),
    ], style_extra={"marginBottom": "14px"})


def _classification_metrics_panel() -> html.Div:
    return _panel([
        _section_title("Classification Metrics & Timing"),
        html.Div(style={"display": "grid", "gridTemplateColumns": "2fr 1fr", "gap": "10px"},
                 children=[
                     dcc.Graph(id="monai-train-accpr-fig",
                               config={"displayModeBar": False},
                               style={"height": "180px"}),
                     dcc.Graph(id="monai-train-timing-fig",
                               config={"displayModeBar": False},
                               style={"height": "180px"}),
                 ]),
    ], style_extra={"marginBottom": "14px"})


def _results_panel() -> html.Div:
    return _panel([
        _section_title("Results: Predictions vs Ground Truth"),
        html.Div(id="monai-train-pred-history"),
    ], style_extra={"marginBottom": "0"})


# ── Main layout ───────────────────────────────────────────────────────────────

def build_training_tab() -> html.Div:
    return html.Div(children=[
        # Full-width progress strip (progress bar, epoch/status chips, complete banner)
        _progress_strip(),

        # Two-column body
        html.Div(className="monai-two-col", children=[

            # ── Left column: configuration ────────────────────────────────
            html.Div(className="monai-left-col", children=[
                _left_config_panel(),
            ]),

            # ── Right column: preview + charts + results ──────────────────
            html.Div(className="monai-right-col", children=[
                _dataset_preview_panel(),
                _results_panel(),
                _training_metrics_panel(),
                _classification_metrics_panel(),
            ]),
        ]),

        # Hidden stores + intervals
        dcc.Store(id="monai-training-store", data={}),
        # Fires once on page load; callback reads GPU availability and updates device radio
        dcc.Store(id="monai-gpu-check-store", data=None),
        dcc.Interval(
            id="monai-training-interval",
            interval=500,
            disabled=True,
            n_intervals=0,
        ),
        # Long-poll trigger. The interval above gives smooth per-epoch progress while the
        # window is focused, but browsers throttle it when the tab is backgrounded or merely
        # occluded — a finished run then sits on the server and the UI stays on "Starting…".
        # This Store carries a token to a delivery callback that holds its request open until
        # the run reaches a terminal phase, so the final state always lands. See
        # components/longpoll.py.
        dcc.Store(id="monai-train-longpoll", data=None),
        # Dataset download polling (1.5s, enabled while a download is running)
        dcc.Interval(
            id="monai-train-dl-interval",
            interval=1500,
            disabled=True,
            n_intervals=0,
        ),
    ])


# ── Dataset download section builder ─────────────────────────────────────────

# Each model maps to a list of downloadable datasets (shown as separate accordions).
_DS_CATALOG: dict[str, list[dict]] = {
    "spleen_ct_seg": [
        {
            "dl_key":        "spleen_data",
            "label":         "MSD Task09_Spleen",
            "short_label":   "MSD Spleen",
            "size":          "~1.5 GB",
            "license":       "CC BY-SA 4.0",
            "citation":      "Medical Segmentation Decathlon · Antonelli et al. 2022",
            "contents":      "41 labeled CT volumes  (imagesTr/ + labelsTr/)",
            "contents_short": "41 CT volumes",
            "note":          "Public AWS S3 · direct HTTP",
        },
        {
            "dl_key":        "pancreas_data",
            "label":         "MSD Task07_Pancreas",
            "short_label":   "MSD Pancreas",
            "size":          "~11.4 GB",
            "license":       "CC BY-SA 4.0",
            "citation":      "Medical Segmentation Decathlon · Antonelli et al. 2022",
            "contents":      "420 labeled CT volumes  (imagesTr/ + labelsTr/)",
            "contents_short": "420 CT volumes",
            "note":          "Public AWS S3 · direct HTTP · large download",
        },
        {
            "dl_key":        "colon_data",
            "label":         "MSD Task10_Colon",
            "short_label":   "MSD Colon",
            "size":          "~5.8 GB",
            "license":       "CC BY-SA 4.0",
            "citation":      "Medical Segmentation Decathlon · Antonelli et al. 2022",
            "contents":      "190 labeled CT volumes  (imagesTr/ + labelsTr/)",
            "contents_short": "190 CT volumes",
            "note":          "Public AWS S3 · direct HTTP",
        },
    ],
    "pathology_tumor_detection": [
        {
            "dl_key":        "pcam_data",
            "label":         "PatchCamelyon (PCam) validation split",
            "short_label":   "PatchCamelyon (PCam)",
            "size":          "~806 MB",
            "license":       "CC0",
            "citation":      "Veeling et al. 2018 · Zenodo 2546921",
            "contents":      "32 768 × 96×96 H&E patches  (gzipped HDF5)",
            "contents_short": "32,768 H&E patches",
            "note":          "Zenodo public · no login required",
        },
        {
            "dl_key":        "nct_data",
            "label":         "NCT-CRC-HE-7K",
            "short_label":   "NCT-CRC-HE-7K",
            "size":          "~763 MB",
            "license":       "CC BY 4.0",
            "citation":      "Kather et al. 2019, Nature Medicine · Zenodo 1214456",
            "contents":      "7 180 × 224×224 colorectal H&E patches  (9 classes → TUM vs. other)",
            "contents_short": "7,180 H&E patches",
            "note":          "Zenodo public · direct HTTP",
        },
        {
            "dl_key":        "lc25k_data",
            "label":         "LC25000",
            "short_label":   "LC25000",
            "size":          "~886 MB",
            "license":       "CC BY 4.0",
            "citation":      "Borkowski et al. 2019 · Zenodo 14998042",
            "contents":      "25 000 lung & colon patches  (5 classes → cancer vs. benign)",
            "contents_short": "25,000 lung/colon patches",
            "note":          "Zenodo public · 768×768 → 224×224 at load time",
        },
    ],
}


def _dl_btn_style(disabled: bool = False) -> dict:
    base = {
        "backgroundColor": AMD_DARK_3 if disabled else AMD_TEAL,
        "color": AMD_GRAY_L if disabled else "#00252b",
        "border": f"1px solid {AMD_BORDER}" if disabled else "none",
        "borderRadius": "4px",
        "padding": "7px 14px",
        "fontSize": "0.78rem",
        "fontWeight": "600",
        "cursor": "not-allowed" if disabled else "pointer",
        "whiteSpace": "nowrap",
        "flexShrink": "0",
    }
    return base


def _build_one_dataset_accordion(cat: dict) -> html.Div:
    """Status chip + download button (always visible) + collapsible detail accordion."""
    dl_key = cat["dl_key"]

    try:
        from products.monai.data_manager import (
            check_spleen_data_download, check_pancreas_data_download,
            check_colon_data_download, check_pcam_data_download,
            check_nct_data_download, check_lc25k_data_download,
            get_download_state,
        )
        _checkers = {
            "spleen_data":   check_spleen_data_download,
            "pancreas_data": check_pancreas_data_download,
            "colon_data":    check_colon_data_download,
            "pcam_data":     check_pcam_data_download,
            "nct_data":      check_nct_data_download,
            "lc25k_data":    check_lc25k_data_download,
        }
        checker   = _checkers.get(dl_key, lambda: {"present": False})
        info      = checker()
        present   = info["present"]
        dl_state  = get_download_state(dl_key)
        dl_status = dl_state["status"]
        n_field   = info.get("n_pairs") or info.get("n_patches") or 0
    except Exception:
        present   = False
        dl_status = "idle"
        dl_state  = {}
        n_field   = 0

    # Single consolidated status bar text
    n_str    = f" · {n_field:,} samples" if n_field else ""
    bar_base = f"{cat['short_label']} · {cat['contents_short']}{n_str} · {cat['size']}"

    if present:
        tier, chip_text = "local", f"✓  {bar_base}"
        btn_label, btn_disabled = "✓ Downloaded", True
    elif dl_status == "running":
        pct = dl_state.get("progress_pct", 0)
        tier, chip_text = "download", f"Downloading… {pct}%  ·  {bar_base}"
        btn_label, btn_disabled = f"Downloading… {pct}%", True
    elif dl_status == "error":
        tier, chip_text = "none", f"Download failed  ·  {bar_base}"
        btn_label, btn_disabled = "⬇  Retry", False
    else:
        tier, chip_text = "synthetic", bar_base
        btn_label, btn_disabled = "⬇  Download", False

    detail_text = ""
    if dl_status == "running":
        detail_text = dl_state.get("detail", "")
    elif dl_status == "error":
        detail_text = dl_state.get("error", "")

    return html.Div([
        # ── Always-visible row: chip + button ────────────────────────────────
        html.Div(style={"display": "flex", "alignItems": "center",
                        "gap": "8px", "marginBottom": "6px"}, children=[
            _avail_chip(chip_text, tier),
            html.Button(
                btn_label,
                id="monai-train-dl-btn",
                n_clicks=0,
                disabled=btn_disabled,
                style=_dl_btn_style(btn_disabled),
            ),
        ]),
        # Progress/error detail (shown only when active)
        html.Div(
            id="monai-train-dl-detail",
            children=detail_text,
            style={
                "fontSize": "0.65rem", "color": GPU_WARN, "fontStyle": "italic",
                "marginBottom": "4px",
                "display": "none" if not detail_text else "block",
            },
        ),
        # ── Collapsible detail accordion ─────────────────────────────────────
        html.Details(
            id="monai-train-ds-accordion",
            className="monai-accordion",
            open=False,
            children=[
                html.Summary("Dataset details"),
                html.Div(className="accordion-body", children=[
                    html.Div([
                        html.Span("License: ", style={"fontSize": "0.62rem", "color": AMD_GRAY}),
                        html.Span(cat["license"], style={"fontSize": "0.62rem", "color": AMD_GRAY_L}),
                    ], style={"marginBottom": "3px"}),
                    html.Div(cat["contents"], style={
                        "fontSize": "0.62rem", "color": AMD_GRAY, "fontStyle": "italic",
                        "marginBottom": "3px",
                    }),
                    html.Div(cat["note"], style={"fontSize": "0.60rem", "color": AMD_GRAY,
                                                  "marginBottom": "4px"}),
                    html.Div(cat["citation"], style={
                        "fontSize": "0.58rem", "color": AMD_GRAY, "fontStyle": "italic",
                    }),
                ]),
            ],
        ),
    ])


def _build_data_section(model_key: str, dataset_key: str | None = None) -> html.Div:
    """
    Show the download accordion for the selected dataset_key.

    The fixed IDs monai-train-dl-btn and monai-train-dl-detail are always
    rendered (possibly hidden) so their Dash callbacks never break.
    """
    datasets = _DS_CATALOG.get(model_key, [])

    # When synthetic is selected there's nothing to download
    if not datasets or dataset_key == "synthetic":
        return html.Div([
            # Keep fixed IDs in DOM so callbacks don't break
            html.Div(id="monai-train-dl-detail", style={"display": "none"}),
            html.Button("", id="monai-train-dl-btn", n_clicks=0,
                        style={"display": "none"}),
        ])

    # Find the matching entry (default to first)
    cat = next((d for d in datasets if d["dl_key"] == dataset_key), datasets[0])
    return _build_one_dataset_accordion(cat)


# ── LR slider index → float ───────────────────────────────────────────────────

_LR_MAP = {1: 1e-5, 2: 1e-4, 3: 1e-3, 4: 3e-3, 5: 1e-2}


# ── Callbacks ─────────────────────────────────────────────────────────────────


def register_training_callbacks(app) -> None:

    _register_dataset_download_callbacks(app)
    _register_llm_training_callbacks(app)

    @app.callback(
        Output("monai-train-device-radio", "options"),
        Output("monai-train-device-radio", "value"),
        Input("monai-gpu-check-store", "data"),
        prevent_initial_call=False,
    )
    def init_device_radio(_):
        try:
            import torch
            gpu_available = torch.cuda.is_available()
        except Exception:
            gpu_available = False
        if gpu_available:
            return _GPU_OPTIONS_ENABLED, "gpu"
        return _GPU_OPTIONS_DISABLED, "cpu"

    @app.callback(
        Output("monai-train-epochs-slider",         "value"),
        Output("monai-train-epochs-slider-display", "children"),
        Input("monai-train-epochs-slider-dec",      "n_clicks"),
        Input("monai-train-epochs-slider-inc",      "n_clicks"),
        State("monai-train-epochs-slider",          "value"),
        prevent_initial_call=True,
    )
    def step_epochs(n_dec, n_inc, current):
        from dash import ctx
        val = int(current or 5)
        if ctx.triggered_id == "monai-train-epochs-slider-dec":
            val = max(1, val - 1)
        elif ctx.triggered_id == "monai-train-epochs-slider-inc":
            val = min(50, val + 1)
        return val, str(val)

    @app.callback(
        Output("monai-train-bs-slider",         "value"),
        Output("monai-train-bs-slider-display", "children"),
        Input("monai-train-bs-slider-dec",      "n_clicks"),
        Input("monai-train-bs-slider-inc",      "n_clicks"),
        State("monai-train-bs-slider",          "value"),
        prevent_initial_call=True,
    )
    def step_batch_size(n_dec, n_inc, current):
        from dash import ctx
        val = int(current or 2)
        if ctx.triggered_id == "monai-train-bs-slider-dec":
            val = max(1, val - 1)
        elif ctx.triggered_id == "monai-train-bs-slider-inc":
            val = min(32, val + 1)
        return val, str(val)

    @app.callback(
        Output("monai-training-store",          "data",     allow_duplicate=True),
        Output("monai-training-interval",       "disabled", allow_duplicate=True),
        Output("monai-train-start-btn",         "disabled", allow_duplicate=True),
        Output("monai-train-stop-btn",          "disabled", allow_duplicate=True),
        Output("monai-train-stop-btn",          "style",    allow_duplicate=True),
        Output("running-context-store",         "data",     allow_duplicate=True),
        Output("llm-context-store",             "data",     allow_duplicate=True),
        Output("monai-preview-cycle-interval",  "disabled", allow_duplicate=True),
        Output("monai-train-progress-bar",      "children", allow_duplicate=True),
        # Right-column panels cleared immediately so old run state vanishes on Start click
        Output("monai-train-pred-history",      "children", allow_duplicate=True),
        Output("monai-train-sample-grid",       "children", allow_duplicate=True),
        Output("monai-train-loss-fig",          "figure",   allow_duplicate=True),
        Output("monai-train-dice-fig",          "figure",   allow_duplicate=True),
        Output("monai-train-lr-fig",            "figure",   allow_duplicate=True),
        Output("monai-train-accpr-fig",         "figure",   allow_duplicate=True),
        Output("monai-train-timing-fig",        "figure",   allow_duplicate=True),
        Output("monai-train-pred-overlay",      "children", allow_duplicate=True),
        Output("monai-train-complete-banner",   "children", allow_duplicate=True),
        Output("monai-train-status-row",        "children", allow_duplicate=True),
        Output("monai-train-longpoll",          "data",     allow_duplicate=True),
        Input("monai-train-start-btn",      "n_clicks"),
        State("monai-train-model-dd",       "value"),
        State("monai-train-dataset-dd",     "value"),
        State("monai-train-epochs-slider",  "value"),
        State("monai-train-bs-slider",      "value"),
        State("monai-train-lr-slider",      "value"),
        State("monai-train-device-radio",   "value"),
        State("monai-train-init-radio",     "value"),
        prevent_initial_call=True,
    )
    def start_training_cb(n_clicks, model_key, dataset_key, epochs, batch_size, lr_idx,
                          device_choice, init_choice):
        if not n_clicks:
            raise PreventUpdate

        from products.monai.training_runner import start_training, training_is_running
        from products.monai.training_viz import _empty_fig
        from products.llm import llm_prompts

        if training_is_running():
            raise PreventUpdate

        mkey = model_key or "spleen_ct_seg"

        # Coerce dataset_key to one compatible with the selected model. Dash
        # State can lag when the user changes the model dropdown but the
        # dataset dropdown hasn't re-fired its update yet — without this guard
        # we send spleen CT data to a ResNet18 classifier and fall back to
        # synthetic noise.
        _CT_MODELS = {"spleen_ct_seg", "pancreas_ct_seg", "colon_ct_seg"}
        _CT_DATA   = {"spleen_data", "pancreas_data", "colon_data"}
        _CLS_DATA  = {"pcam_data", "nct_data", "lc25k_data"}
        _DEFAULT_DS = {
            "spleen_ct_seg":            "spleen_data",
            "pancreas_ct_seg":          "pancreas_data",
            "colon_ct_seg":             "colon_data",
            "pathology_tumor_detection": "pcam_data",
            "nct_crc_classification":    "nct_data",
            "lc25k_classification":      "lc25k_data",
        }
        _is_ct_model = mkey in _CT_MODELS
        if (_is_ct_model and dataset_key in _CLS_DATA) or \
           ((not _is_ct_model) and dataset_key in _CT_DATA):
            dataset_key = _DEFAULT_DS.get(mkey, "synthetic")

        params = {
            "epochs":        epochs or 5,
            "batch_size":    batch_size or 2,
            "learning_rate": _LR_MAP.get(lr_idx or 3, 1e-3),
            "dataset_key":   dataset_key or "synthetic",
            "device":        device_choice or "gpu",
            "pretrained":    (init_choice or "pretrained") == "pretrained",
        }
        model_label = _TRAIN_MODEL_DESCS.get(mkey, {}).get("headline", mkey)

        _starting_bar = _immediate_progress_msg("Starting…", 0.02, "#F5821E")
        _loading_placeholder = html.Div(
            "Preparing training data…",
            style={"fontSize": "0.75rem", "color": AMD_GRAY, "fontStyle": "italic", "padding": "16px 0"},
        )
        _blank_fig = _empty_fig()

        try:
            start_training(mkey, params)
        except Exception:
            return (
                no_update, True, False, True, _stop_btn_disabled_style(),
                no_update, no_update, True, no_update,
                # right-column: no_update on failure
                no_update, no_update,
                no_update, no_update, no_update, no_update, no_update,
                no_update, no_update, no_update,
                no_update,       # long-poll token: nothing to wait for, the run never started
            )

        ctx = {"product": f"MONAI Training · {model_label}", "stage": f"Epoch 0/{params['epochs']}", "ts": time.time()}

        snap = llm_prompts.get_device_snapshot()
        gpu_name = snap.get("gpu_name") or "AMD Instinct MI300X"
        llm_ctx = {
            "context_id":    "monai_training",
            "system_prompt": llm_prompts.MONAI_TRAINING_SYSTEM,
            "user_prompt":   llm_prompts.monai_training_starting_prompt(
                model_name=model_label,
                dataset=params["dataset_key"],
                epochs=params["epochs"],
                batch_size=params["batch_size"],
                learning_rate=params["learning_rate"],
                device=params["device"],
                gpu_name=gpu_name,
                device_snap=snap,
            ),
            "trigger_ts": time.time(),
        }

        return (
            {},              # reset store
            False,           # enable training interval
            True,            # disable start btn
            False,           # enable stop btn
            _stop_btn_active_style(),
            ctx,
            llm_ctx,
            False,           # enable cycling interval
            _starting_bar,   # immediate progress feedback
            # Right-column: clear immediately so old run state doesn't linger
            None,            # pred-history
            _loading_placeholder,  # sample-grid
            _blank_fig, _blank_fig, _blank_fig,  # loss, dice, lr
            _blank_fig, _blank_fig,              # accpr, timing
            None,            # pred-overlay
            None,            # complete-banner
            None,            # status-row
            longpoll_token(),  # arm the long-poll delivery of the terminal state
        )

    @app.callback(
        Output("monai-train-stop-btn",           "disabled",  allow_duplicate=True),
        Output("monai-train-stop-btn",           "style",     allow_duplicate=True),
        Output("monai-preview-cycle-interval",   "disabled",  allow_duplicate=True),
        Output("monai-train-start-btn",          "disabled",  allow_duplicate=True),
        Output("monai-train-progress-bar",       "children",  allow_duplicate=True),
        Input("monai-train-stop-btn",            "n_clicks"),
        prevent_initial_call=True,
    )
    def stop_training_cb(n_clicks):
        if not n_clicks:
            raise PreventUpdate
        from products.monai.training_runner import stop_training
        stop_training()
        _stopped_bar = _immediate_progress_msg("Training stopped. Select a model and click ▶ Start Training.", 0.0, AMD_GRAY)
        return True, _stop_btn_disabled_style(), True, False, _stopped_bar

    # Dataset Preview is no longer paginated/cycled. poll_training_cb renders
    # 5 random samples from the val loader; they refresh once per epoch during
    # training and stay stable after. The cycle callback below is kept as a
    # registered no-op so any browser that has the old layout cached can still
    # POST to its endpoint without a "Callback function not found" KeyError.
    _DESCRIPTIONS: dict[str, str] = {}  # kept for backwards-compat (unused)

    @app.callback(
        Output("monai-train-sample-grid",       "children", allow_duplicate=True),
        Output("monai-preview-cycle-interval",  "disabled", allow_duplicate=True),
        Input("monai-preview-cycle-interval",   "n_intervals"),
        State("monai-train-model-dd",           "value"),
        prevent_initial_call=True,
    )
    def cycle_preview_samples(_n_intervals, _model_key):
        # Legacy no-op: the cycling preview was removed in v1.25.13. Definition
        # kept so cached browser layouts can still match the callback signature
        # (the interval is permanently disabled, so this never fires in fresh
        # sessions).
        raise PreventUpdate

    def _render_training():
        """Build every training output from the current runner state.

        Shared by the interval poll and the long-poll delivery so the two can never drift.
        Pure read of ``get_training_state()`` — no side effects.
        """
        from products.monai.training_runner import get_training_state
        from products.monai.training_viz import (
            build_loss_curves, build_dice_curves, build_lr_curve,
            build_training_progress_bar, build_training_status_row,
            build_training_complete_banner,
            build_accuracy_curves, build_timing_curve,
            build_sample_grid, build_prediction_overlay,
            build_pred_history_strip,
        )

        state = get_training_state()
        phase = state.get("phase", "idle")
        epoch = state.get("epoch", 0)
        total = state.get("total_epochs", 0)
        loss_list = state.get("train_losses", [])
        best  = state.get("best_metric")
        msg   = state.get("msg", "")

        loss_fig   = build_loss_curves(loss_list, state.get("val_losses", []))
        dice_fig   = build_dice_curves(state.get("train_dices", []), state.get("val_dices", []))
        lr_fig     = build_lr_curve(state.get("lrs", []))
        prog_bar   = build_training_progress_bar(state)
        stat_row   = build_training_status_row(state)
        banner     = build_training_complete_banner(state)
        accpr_fig  = build_accuracy_curves(
            state.get("accuracy", []), state.get("precision", []), state.get("recall", [])
        )
        timing_fig = build_timing_curve(state.get("batch_times", []))
        # Dataset Preview: 5 random val samples, refreshed each epoch during
        # training, frozen once training completes. No pagination, no cycling.
        # (Predictions live in the Results strip further down the page.)
        _dp = state.get("dataset_preview")
        if _dp:
            sample_grid = build_sample_grid(_dp, split_label="Training Dataset")
        elif phase in ("starting", "running"):
            _loading_msg = "Preparing training data…" if phase == "starting" else "Waiting for first batch to complete…"
            sample_grid = html.Div(
                _loading_msg,
                style={"fontSize": "0.75rem", "color": AMD_GRAY, "fontStyle": "italic", "padding": "16px 0"},
            )
        else:
            sample_grid = no_update
        pred_overlay = build_prediction_overlay(state.get("pred_overlay"), state.get("model_key"))
        pred_history = build_pred_history_strip(state.get("pred_history", []))

        active = phase in ("starting", "running")
        done   = phase in ("done", "error", "idle")
        interval_disabled = done
        start_disabled    = active
        stop_disabled     = done
        stop_style        = _stop_btn_disabled_style() if done else _stop_btn_active_style()

        return (
            state,
            loss_fig, dice_fig, lr_fig,
            prog_bar, stat_row, banner,
            interval_disabled,
            start_disabled, stop_disabled, stop_style,
            accpr_fig, timing_fig, sample_grid, pred_overlay, pred_history,
        )

    @app.callback(
        Output("monai-training-store",        "data",      allow_duplicate=True),
        Output("monai-train-loss-fig",        "figure",    allow_duplicate=True),
        Output("monai-train-dice-fig",        "figure",    allow_duplicate=True),
        Output("monai-train-lr-fig",          "figure",    allow_duplicate=True),
        Output("monai-train-progress-bar",    "children",  allow_duplicate=True),
        Output("monai-train-status-row",      "children",  allow_duplicate=True),
        Output("monai-train-complete-banner", "children",  allow_duplicate=True),
        Output("monai-training-interval",     "disabled",  allow_duplicate=True),
        Output("monai-train-start-btn",       "disabled",  allow_duplicate=True),
        Output("monai-train-stop-btn",        "disabled",  allow_duplicate=True),
        Output("monai-train-stop-btn",        "style",     allow_duplicate=True),
        Output("monai-train-accpr-fig",       "figure",    allow_duplicate=True),
        Output("monai-train-timing-fig",      "figure",    allow_duplicate=True),
        Output("monai-train-sample-grid",     "children",  allow_duplicate=True),
        Output("monai-train-pred-overlay",    "children",  allow_duplicate=True),
        Output("monai-train-pred-history",    "children",  allow_duplicate=True),
        Input("monai-training-interval",  "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_training_cb(n_intervals):
        return _render_training()

    @app.callback(
        Output("monai-training-store",        "data",      allow_duplicate=True),
        Output("monai-train-loss-fig",        "figure",    allow_duplicate=True),
        Output("monai-train-dice-fig",        "figure",    allow_duplicate=True),
        Output("monai-train-lr-fig",          "figure",    allow_duplicate=True),
        Output("monai-train-progress-bar",    "children",  allow_duplicate=True),
        Output("monai-train-status-row",      "children",  allow_duplicate=True),
        Output("monai-train-complete-banner", "children",  allow_duplicate=True),
        Output("monai-training-interval",     "disabled",  allow_duplicate=True),
        Output("monai-train-start-btn",       "disabled",  allow_duplicate=True),
        Output("monai-train-stop-btn",        "disabled",  allow_duplicate=True),
        Output("monai-train-stop-btn",        "style",     allow_duplicate=True),
        Output("monai-train-accpr-fig",       "figure",    allow_duplicate=True),
        Output("monai-train-timing-fig",      "figure",    allow_duplicate=True),
        Output("monai-train-sample-grid",     "children",  allow_duplicate=True),
        Output("monai-train-pred-overlay",    "children",  allow_duplicate=True),
        Output("monai-train-pred-history",    "children",  allow_duplicate=True),
        Input("monai-train-longpoll", "data"),
        prevent_initial_call=True,
    )
    def deliver_training_cb(token):
        """Hold the request open until the run ends, then push the final state.

        The interval still drives per-epoch progress while the window is focused. This
        exists because that interval is throttled when the window is backgrounded or
        merely occluded: a run would finish on the server while the UI sat on
        "Starting…" until the user switched windows and back. An in-flight fetch is not
        throttled, so the terminal state lands either way. On timeout we hand back to
        the interval rather than hang.
        """
        if not token:
            raise PreventUpdate
        from products.monai.training_runner import get_training_state

        def _finished() -> bool:
            return get_training_state().get("phase") in ("done", "error", "idle")

        if wait_until(_finished, timeout_s=_TRAIN_LONGPOLL_TIMEOUT_S):
            return _render_training()
        raise PreventUpdate



def _register_llm_training_callbacks(app) -> None:
    """
    Auto-fire the global AI Analyst during and after training.
    Fires mid-training every ~30s or 5 epochs, and on completion.
    The start trigger is handled directly in start_training_cb.
    """
    import time as _time
    from products.llm import llm_prompts

    _last_mid_fire: dict = {"ts": 0.0, "epoch": -1}

    @app.callback(
        Output("llm-context-store", "data", allow_duplicate=True),
        Input("monai-training-store", "data"),
        prevent_initial_call=True,
    )
    def auto_trigger_llm_on_training_update(training_state):
        if not training_state or not isinstance(training_state, dict):
            raise PreventUpdate

        phase = training_state.get("phase", "idle")
        if phase not in ("running", "done"):
            raise PreventUpdate

        model_key   = training_state.get("model_key", "spleen_ct_seg")
        model_label = {
            "spleen_ct_seg":             "MONAI UNet — Spleen CT Segmentation",
            "pathology_tumor_detection": "ResNet18 — Pathology Tumor Detection",
        }.get(model_key, model_key)
        dataset      = training_state.get("dataset_key", "training dataset")
        losses       = training_state.get("train_losses", [0.0])
        dices        = training_state.get("val_dices", [0.0])
        batch_times  = training_state.get("batch_times", [0.0])
        elapsed_s    = float(training_state.get("elapsed_s", 0))
        epoch        = int(training_state.get("epoch", 0))
        total_epochs = int(training_state.get("total_epochs", epoch or 1))
        gpu_label    = training_state.get("gpu_label", "AMD Instinct MI300X")
        snap         = llm_prompts.get_device_snapshot()
        gpu_name     = snap.get("gpu_name") or gpu_label

        final_loss = losses[-1] if losses else 0.0
        best_dice  = max(dices) if dices else 0.0

        if phase == "done":
            avg_batch_ms = (sum(batch_times) / len(batch_times) * 1000) if batch_times else 0.0
            return {
                "context_id":    "monai_training",
                "system_prompt": llm_prompts.MONAI_TRAINING_SYSTEM,
                "user_prompt":   llm_prompts.monai_training_prompt(
                    model_name=model_label,
                    dataset=dataset,
                    final_loss=final_loss,
                    best_dice=best_dice,
                    epochs_completed=epoch,
                    elapsed_s=elapsed_s,
                    batch_time_ms=avg_batch_ms,
                    gpu_name=gpu_name,
                    device_snap=snap,
                ),
                "trigger_ts": _time.time(),
            }

        now       = _time.time()
        last_epoch = _last_mid_fire["epoch"]
        epoch_gap  = epoch - last_epoch if last_epoch >= 0 else 999
        time_gap   = now - _last_mid_fire["ts"]

        if time_gap < 30 and epoch_gap < 5:
            raise PreventUpdate

        _last_mid_fire["ts"]    = now
        _last_mid_fire["epoch"] = epoch

        return {
            "context_id":    "monai_training",
            "system_prompt": llm_prompts.MONAI_TRAINING_SYSTEM,
            "user_prompt":   llm_prompts.monai_training_running_prompt(
                model_name=model_label,
                dataset=dataset,
                epoch=epoch,
                total_epochs=total_epochs,
                current_loss=final_loss,
                best_dice=best_dice,
                elapsed_s=elapsed_s,
                gpu_name=gpu_name,
                device_snap=snap,
            ),
            "trigger_ts": _time.time(),
        }


def _register_dataset_download_callbacks(app) -> None:
    """Dataset download callbacks — wired once from register_training_callbacks."""

    # 1. Model change → reset dataset DD options + value; avail row + data section follow
    @app.callback(
        Output("monai-train-model-desc",   "children"),
        Output("monai-train-dataset-dd",   "options"),
        Output("monai-train-dataset-dd",   "value"),
        Input("monai-train-model-dd",      "value"),
        prevent_initial_call=False,
    )
    def update_model_and_dataset_dd(model_key):
        mk   = model_key or "spleen_ct_seg"
        opts = _DATASET_OPTIONS.get(mk, _DATASET_OPTIONS["spleen_ct_seg"])
        default_val = opts[0]["value"]
        return _train_model_desc_panel(mk), opts, default_val

    # 2. Model or dataset change → update data section (chip is now inside it)
    @app.callback(
        Output("monai-train-data-section", "children"),
        Input("monai-train-model-dd",      "value"),
        Input("monai-train-dataset-dd",    "value"),
        prevent_initial_call=False,
    )
    def refresh_section(model_key, dataset_key):
        mk  = model_key  or "spleen_ct_seg"
        dk  = dataset_key or _DATASET_OPTIONS[mk][0]["value"]
        return _build_data_section(mk, dk)

    # 3. Single download button (fixed ID) — starts download for currently selected dataset
    @app.callback(
        Output("monai-train-dl-btn",      "disabled",  allow_duplicate=True),
        Output("monai-train-dl-btn",      "children",  allow_duplicate=True),
        Output("monai-train-dl-btn",      "style",     allow_duplicate=True),
        Output("monai-train-dl-interval", "disabled",  allow_duplicate=True),
        Input("monai-train-dl-btn",       "n_clicks"),
        State("monai-train-dataset-dd",   "value"),
        prevent_initial_call=True,
    )
    def start_dataset_download(n, dataset_key):
        if not n or not dataset_key or dataset_key == "synthetic":
            raise PreventUpdate
        from products.monai.data_manager import start_download, is_downloading
        if not is_downloading(dataset_key):
            start_download(dataset_key)
        return True, "Downloading…", _dl_btn_style(True), False

    # 4. Poll running download every 1.5 s
    @app.callback(
        Output("monai-train-data-section",  "children",  allow_duplicate=True),
        Output("monai-train-dl-interval",   "disabled",  allow_duplicate=True),
        Input("monai-train-dl-interval",    "n_intervals"),
        State("monai-train-model-dd",       "value"),
        State("monai-train-dataset-dd",     "value"),
        prevent_initial_call=True,
    )
    def poll_dataset_download(_n, model_key, dataset_key):
        from products.monai.data_manager import is_downloading
        mk = model_key  or "spleen_ct_seg"
        dk = dataset_key or _DATASET_OPTIONS[mk][0]["value"]
        still_running = dk != "synthetic" and is_downloading(dk)
        return _build_data_section(mk, dk), not still_running


def _stop_btn_disabled_style() -> dict:
    return {
        "backgroundColor": AMD_DARK_3, "color": AMD_GRAY_L,
        "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
        "padding": "8px 16px", "fontSize": "0.85rem", "cursor": "not-allowed",
    }


def _stop_btn_active_style() -> dict:
    return {
        "backgroundColor": AMD_DARK_3, "color": AMD_WHITE,
        "border": f"1px solid {AMD_GRAY_L}", "borderRadius": "4px",
        "padding": "8px 16px", "fontSize": "0.85rem", "cursor": "pointer",
    }
