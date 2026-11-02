# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI training visualisations (Plotly/Dash, no I/O).

All functions accept plain Python dicts/lists and return Plotly figures
or Dash component trees. Matches AMD design system used across the demo.
"""

from __future__ import annotations

import plotly.graph_objects as go
from dash import html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN,
)

# ── Shared chart layout ───────────────────────────────────────────────────────

_LAYOUT_BASE = dict(
    paper_bgcolor=AMD_DARK_2,
    plot_bgcolor=AMD_DARK,
    margin=dict(l=10, r=10, t=32, b=28),
    font=dict(family="Inter,Helvetica Neue,Arial,sans-serif",
              color=AMD_GRAY_L, size=11),
)

_AXIS_BASE = dict(
    color=AMD_GRAY,
    gridcolor=AMD_DARK_3,
    showline=False,
    zeroline=False,
)


def _empty_fig(msg: str = "No data yet") -> go.Figure:
    fig = go.Figure()
    # Use update_layout(annotations=) instead of add_annotation() to avoid the
    # plotly validator path that touches pandas.Series during partial import.
    fig.update_layout(
        **_LAYOUT_BASE,
        height=200,
        annotations=[dict(
            text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False,
            font=dict(color=AMD_GRAY, size=12),
        )],
    )
    return fig


# ── Chart builders ────────────────────────────────────────────────────────────

def _scatter(x, y, name, color, mode="lines+markers", size=5, width=2, tmpl=None) -> dict:
    """Plain dict scatter trace — avoids the plotly per-property validator that
    probes pd.Series during partial pandas initialization in background threads."""
    t = {
        "type": "scatter", "name": name,
        "x": list(x), "y": list(y),
        "mode": mode,
        "line": {"color": color, "width": width},
    }
    if "markers" in mode:
        t["marker"] = {"color": color, "size": size}
    if tmpl:
        t["hovertemplate"] = tmpl
    return t


def _vline_shape(x: float, color: str, label: str) -> tuple[dict, dict]:
    """Return (shape dict, annotation dict) for a vertical reference line."""
    shape = {"type": "line", "x0": x, "x1": x, "y0": 0, "y1": 1,
             "xref": "x", "yref": "paper",
             "line": {"color": color, "width": 1, "dash": "dot"}}
    ann   = {"x": x, "y": 1, "xref": "x", "yref": "paper",
             "text": label, "showarrow": False,
             "font": {"size": 9, "color": color},
             "xanchor": "left", "yanchor": "top"}
    return shape, ann


def _hline_shape(y: float, color: str, label: str) -> tuple[dict, dict]:
    """Return (shape dict, annotation dict) for a horizontal reference line."""
    shape = {"type": "line", "x0": 0, "x1": 1, "y0": y, "y1": y,
             "xref": "paper", "yref": "y",
             "line": {"color": color, "width": 1, "dash": "dot"}}
    ann   = {"x": 1, "y": y, "xref": "paper", "yref": "y",
             "text": label, "showarrow": False,
             "font": {"size": 9, "color": color},
             "xanchor": "right", "yanchor": "top"}
    return shape, ann


def build_loss_curves(train_losses: list, val_losses: list) -> go.Figure:
    if not train_losses:
        return _empty_fig("Loss curves will appear after the first epoch")

    xs     = list(range(1, len(train_losses) + 1))
    traces = [_scatter(xs, train_losses, "Train loss", AMD_GRAY,
                       tmpl="Epoch %{x}<br>Train loss: %{y:.4f}<extra></extra>")]
    shapes, anns = [], []
    if val_losses:
        xv = list(range(1, len(val_losses) + 1))
        traces.append(_scatter(xv, val_losses, "Val loss", AMD_RED,
                               tmpl="Epoch %{x}<br>Val loss: %{y:.4f}<extra></extra>"))
        best = int(val_losses.index(min(val_losses))) + 1
        s, a = _vline_shape(best, "#00C853", f"best E{best}")
        shapes.append(s); anns.append(a)

    return go.Figure({"data": traces, "layout": {
        **_LAYOUT_BASE, "height": 200,
        "title": {"text": "Loss", "font": {"size": 11, "color": AMD_GRAY_L}},
        "xaxis": {"title": "Epoch", **_AXIS_BASE},
        "yaxis": {"title": "Loss",  **_AXIS_BASE},
        "shapes": shapes, "annotations": anns,
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02,
                   "xanchor": "right", "x": 1, "font": {"size": 10, "color": AMD_GRAY_L}},
    }})


def build_dice_curves(train_dices: list, val_dices: list) -> go.Figure:
    if not train_dices:
        return _empty_fig("Dice metric will appear after the first epoch")

    xs     = list(range(1, len(train_dices) + 1))
    traces = [_scatter(xs, train_dices, "Train Dice", AMD_GRAY,
                       tmpl="Epoch %{x}<br>Train Dice: %{y:.4f}<extra></extra>")]
    shapes, anns = [], []
    if val_dices:
        xv = list(range(1, len(val_dices) + 1))
        traces.append(_scatter(xv, val_dices, "Val Dice", AMD_RED,
                               tmpl="Epoch %{x}<br>Val Dice: %{y:.4f}<extra></extra>"))
        best = int(val_dices.index(max(val_dices))) + 1
        s, a = _vline_shape(best, "#00C853", f"best E{best}")
        shapes.append(s); anns.append(a)
    for target, label in [(0.8, "0.8 target"), (0.9, "0.9 clinical")]:
        s, a = _hline_shape(target, AMD_GRAY, label)
        shapes.append(s); anns.append(a)

    return go.Figure({"data": traces, "layout": {
        **_LAYOUT_BASE, "height": 200,
        "title": {"text": "Dice Metric", "font": {"size": 11, "color": AMD_GRAY_L}},
        "xaxis": {"title": "Epoch", **_AXIS_BASE},
        "yaxis": {"title": "Dice", "range": [0, 1.05], **_AXIS_BASE},
        "shapes": shapes, "annotations": anns,
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02,
                   "xanchor": "right", "x": 1, "font": {"size": 10, "color": AMD_GRAY_L}},
    }})


def build_lr_curve(lrs: list) -> go.Figure:
    if not lrs:
        return _empty_fig("Learning rate will appear after the first epoch")

    xs = list(range(1, len(lrs) + 1))
    return go.Figure({"data": [_scatter(xs, lrs, "LR", "#F5821E",
                                        tmpl="Epoch %{x}<br>LR: %{y:.2e}<extra></extra>")],
                      "layout": {
                          **_LAYOUT_BASE, "height": 200,
                          "title": {"text": "Learning Rate", "font": {"size": 11, "color": AMD_GRAY_L}},
                          "xaxis": {"title": "Epoch", **_AXIS_BASE},
                          "yaxis": {"title": "LR", "type": "log", **_AXIS_BASE},
                      }})


# ── Status / progress components ─────────────────────────────────────────────

def _chip(value: str, label: str, color: str = AMD_GRAY_L) -> html.Div:
    return html.Div(style={
        "display": "inline-flex", "flexDirection": "column",
        "alignItems": "center", "padding": "8px 14px",
        "backgroundColor": AMD_DARK_3,
        "border": f"1px solid {AMD_BORDER}", "borderRadius": "6px",
        "borderTop": f"3px solid {color}",
        "marginRight": "10px",
    }, children=[
        html.Span(value, style={
            "fontSize": "1.1rem", "fontWeight": "700", "color": AMD_WHITE,
            "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
        }),
        html.Span(label, style={
            "fontSize": "0.6rem", "color": AMD_GRAY,
            "textTransform": "uppercase", "letterSpacing": "0.08em",
            "marginTop": "2px",
        }),
    ])


_PHASE_COLORS = {
    "idle":     AMD_GRAY,
    "starting": GPU_WARN,
    "running":  "#00C853",
    "done":     "#00C853",
    "error":    "#FF5252",
}


def build_training_status_row(state: dict) -> html.Div:
    phase    = state.get("phase", "idle")
    epoch    = state.get("epoch", 0)
    total    = state.get("total_epochs", 0)
    best     = state.get("best_metric")
    device   = state.get("device") or "—"
    elapsed  = state.get("elapsed_s", 0.0)
    color    = _PHASE_COLORS.get(phase, AMD_GRAY)
    is_synth = state.get("data_fidelity", "synthetic") == "synthetic"

    phase_label = {"idle": "Idle", "starting": "Starting", "running": "Training", "done": "Done", "error": "Error"}.get(phase, phase)
    dice_label  = "Best Dice — synthetic data" if is_synth else "Best Dice"

    chips = [
        _chip(f"{epoch}/{total}", "Epoch", color),
        _chip(phase_label, "Status", color),
    ]
    if best is not None:
        # Teal, not red: this is the headline AMD-GPU result, and red is Radeon-only.
        chips.append(_chip(f"{best:.4f}", dice_label, AMD_TEAL))
    if elapsed > 0:
        chips.append(_chip(f"{elapsed:.0f}s", "Elapsed", AMD_GRAY_L))
    chips.append(_chip(device, "Device", AMD_GRAY_L))

    rows: list = [html.Div(style={"display": "flex", "flexWrap": "wrap",
                                   "gap": "0", "marginBottom": "12px"},
                           children=chips)]

    if is_synth and phase in ("running", "done", "starting"):
        rows.append(html.Div(
            "● Synthetic training data — real patient data requires dataset download",
            style={"fontSize": "0.65rem", "color": GPU_WARN, "marginBottom": "6px",
                   "fontStyle": "italic"},
        ))

    # How the network was initialised. A Dice of 0.97 fine-tuned from published weights
    # and a Dice of 0.05 from random init are both honest; printing which one ran is what
    # keeps them from being read as the same claim.
    init_note = state.get("init_note") or ""
    if init_note and phase in ("running", "done"):
        warm = init_note.lower().startswith(("warm", "partial", "imagenet"))
        rows.append(html.Div(
            f"● {init_note}",
            style={"fontSize": "0.65rem",
                   "color": AMD_TEAL if warm else AMD_GRAY,
                   "marginBottom": "6px", "fontStyle": "italic"},
        ))

    return html.Div(rows)


def build_training_progress_bar(state: dict) -> html.Div:
    progress = float(state.get("progress", 0.0))
    msg      = state.get("msg", "")
    phase    = state.get("phase", "idle")
    pct      = int(progress * 100)
    color    = _PHASE_COLORS.get(phase, AMD_GRAY)

    bar = html.Div(style={"position": "relative", "height": "6px",
                           "backgroundColor": AMD_DARK_3,
                           "borderRadius": "3px", "overflow": "hidden",
                           "marginBottom": "6px"},
                   children=[
                       html.Div(style={
                           "position": "absolute", "left": 0, "top": 0,
                           "height": "100%", "width": f"{pct}%",
                           "backgroundColor": color,
                           "transition": "width 0.4s ease",
                       })
                   ])

    msg_text_style = {
        "fontSize": "0.72rem", "color": AMD_GRAY_L,
        "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
        "minHeight": "1rem",
    }

    # Embed a live-elapsed-timer span while a `prep_start_ms` anchor exists in
    # state (set during `_resolve_loaders` / PCam HDF5 read). The global
    # clientside tick (app.py → live-elapsed-tick) updates this every 100 ms,
    # so the user sees ticking activity during the long "Preparing training
    # data…" phase instead of a frozen message.
    prep_start_ms = state.get("prep_start_ms")
    if prep_start_ms and phase in ("starting", "running") and progress < 0.06:
        msg_children: list = [
            html.Span(f"{msg}  ·  "),
            html.Span(
                "0.0 s",
                className="live-elapsed-timer",
                **{"data-start-ms": str(int(prep_start_ms))},
                style={"color": AMD_TEAL, "fontWeight": "700"},
            ),
            html.Span(" elapsed"),
        ]
        msg_div = html.Div(msg_children, style=msg_text_style)
    else:
        msg_div = html.Div(msg, style=msg_text_style)

    return html.Div([bar, msg_div])


def build_accuracy_curves(accuracies: list, precisions: list, recalls: list) -> go.Figure:
    if not accuracies:
        return _empty_fig("Accuracy metrics will appear after the first epoch")

    xs     = list(range(1, len(accuracies) + 1))
    pairs  = [(accuracies, "Accuracy", AMD_RED),
              (precisions, "Precision", "#F5821E"),
              (recalls,    "Recall",    AMD_GRAY_L)]
    traces = [_scatter(xs[:len(v)], v, n, c,
                       tmpl=f"Epoch %{{x}}<br>{n}: %{{y:.4f}}<extra></extra>")
              for v, n, c in pairs if v]

    return go.Figure({"data": traces, "layout": {
        **_LAYOUT_BASE, "height": 200,
        "title": {"text": "Accuracy / Precision / Recall", "font": {"size": 11, "color": AMD_GRAY_L}},
        "xaxis": {"title": "Epoch", **_AXIS_BASE},
        "yaxis": {"title": "Score", "range": [0, 1.05], **_AXIS_BASE},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02,
                   "xanchor": "right", "x": 1, "font": {"size": 10, "color": AMD_GRAY_L}},
    }})


def build_timing_curve(batch_times: list) -> go.Figure:
    if not batch_times:
        return _empty_fig("Batch timing will appear during training")

    xs = list(range(1, len(batch_times) + 1))
    return go.Figure({"data": [_scatter(xs, batch_times, "Batch time", AMD_GRAY,
                                        mode="lines", width=1,
                                        tmpl="Batch %{x}: %{y:.3f}s<extra></extra>")],
                      "layout": {
                          **_LAYOUT_BASE, "height": 200,
                          "title": {"text": "Batch Time (s)", "font": {"size": 11, "color": AMD_GRAY_L}},
                          "xaxis": {"title": "Batch", **_AXIS_BASE},
                          "yaxis": {"title": "Seconds", **_AXIS_BASE},
                      }})


def _sample_thumb(b64: str, label: str, border_color: str = AMD_BORDER) -> html.Div:
    """Single fixed-size thumbnail card (112×112 px image).

    Fixed-size matches v1.25.1 — looks consistent whether the parent has 2 or
    5 thumbnails. Parent grid/flex wrappers must NOT stretch this.
    """
    THUMB = "112px"
    img_style = {
        "width": THUMB, "height": THUMB,
        "display": "block", "objectFit": "cover",
        "imageRendering": "auto",
        "borderRadius": "2px",
    }
    img_el = html.Img(
        src=f"data:image/png;base64,{b64}", style=img_style,
    ) if b64 else html.Div(style={
        **img_style, "backgroundColor": AMD_DARK,
        "display": "flex", "alignItems": "center", "justifyContent": "center",
    }, children=html.Span("—", style={"color": AMD_GRAY, "fontSize": "1rem"}))

    return html.Div(style={
        "display": "flex", "flexDirection": "column", "alignItems": "center",
        "flexShrink": "0",
        "backgroundColor": AMD_DARK_3,
        "border": f"1px solid {border_color}", "borderRadius": "4px",
        "padding": "5px 5px 4px 5px",
    }, children=[
        img_el,
        html.Div(label, style={
            "fontSize": "0.58rem", "color": AMD_GRAY,
            "textTransform": "uppercase", "letterSpacing": "0.06em",
            "marginTop": "4px", "textAlign": "center",
        }),
    ])


def build_sample_grid(sample_images: list | None, split_label: str = "Training Dataset") -> html.Div:
    """Two-row grid (Input / Label) of fixed-size 112 px thumbnails.

    Thumbnails are fixed width so the panel looks consistent whether 2 or 5
    samples are shown — no stretching to fill the container. Rows scroll
    horizontally if too many thumbs to fit, instead of wrapping.
    """
    if not sample_images:
        return html.Div()

    def _row(key: str, color: str) -> html.Div:
        thumbs = [
            _sample_thumb(item.get(key, ""), f"#{i+1}", border_color=color)
            for i, item in enumerate(sample_images)
        ]
        return html.Div(style={
            "display": "flex", "flexDirection": "row",
            "gap": "6px", "overflowX": "auto",
        }, children=thumbs)

    return html.Div(children=[
        html.Div(split_label, style={
            "fontSize": "0.68rem", "fontWeight": "600", "color": AMD_GRAY_L,
            "marginBottom": "6px", "marginTop": "4px",
        }),
        _row("input", AMD_BORDER),
        html.Div(style={"height": "4px"}),
        _row("label", AMD_BORDER),
    ])


def build_prediction_overlay(pred_overlay_b64: str | None, model_key: str | None = None) -> html.Div:
    title = html.Div("Prediction Overlay (latest epoch)", style={
        "fontSize": "0.68rem", "fontWeight": "600", "color": AMD_GRAY_L,
        "textTransform": "uppercase", "letterSpacing": "0.06em",
        "marginBottom": "8px",
    })
    if not pred_overlay_b64:
        return html.Div()   # hidden until first epoch — no placeholder text needed here

    # Classification (pathology) — image is self-describing; segmentation overlay
    # legend ("Ground truth / Prediction / Both") doesn't apply.
    _CT_KEYS = {"spleen_ct_seg", "pancreas_ct_seg", "colon_ct_seg"}
    is_cls = bool(model_key) and model_key not in _CT_KEYS

    if is_cls:
        legend = html.Div(style={"fontSize": "0.72rem", "color": AMD_GRAY,
                                 "lineHeight": "1.5"}, children=[
            html.Span("█ ", style={"color": "#00C853"}), "Correct   ",
            html.Span("█ ", style={"color": AMD_RED}),  "Incorrect   ",
            html.Span("│ ", style={"color": "#FFFFFF"}), "Decision threshold",
        ])
        img_w = "320px"
    else:
        legend = html.Div(style={"fontSize": "0.62rem", "color": AMD_GRAY}, children=[
            html.Span("█ ", style={"color": "#00C853"}), "Ground truth   ",
            html.Span("█ ", style={"color": AMD_RED}), "Prediction   ",
            html.Span("█ ", style={"color": "#FFFFFF"}), "Both",
        ])
        img_w = "256px"

    return html.Div(style={
        "display": "flex", "flexDirection": "column", "alignItems": "flex-start", "gap": "6px",
    }, children=[
        title,
        html.Img(
            src=f"data:image/png;base64,{pred_overlay_b64}",
            style={"width": img_w, "maxWidth": "100%",
                   "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
                   "imageRendering": "auto"},
        ),
        legend,
    ])


def build_pred_history_strip(pred_history: list | None) -> html.Div:
    """Per-epoch grid: row labels (INPUT / GT / PREDICTION) on left, one column per epoch.

    Epochs scroll horizontally; the three image types stack vertically so narrow
    screens always show full columns without horizontal truncation inside a card.

    When entries carry a `card` field (compact pre-rendered classification card),
    those are shown side-by-side instead of the 3-row triplet — same look as the
    Prediction Overlay card so the visualization stays consistent.
    """
    if not pred_history:
        return html.Div(style={"color": AMD_GRAY, "fontSize": "0.72rem", "padding": "8px 0"},
                        children="Prediction snapshots will appear after each epoch completes.")

    # Compact mode — every entry has a pre-rendered card image.
    if all(e.get("card") for e in pred_history):
        cards = [
            html.Img(
                src=f"data:image/png;base64,{e['card']}",
                style={"width": "130px", "height": "auto", "flexShrink": "0",
                       "marginRight": "6px", "imageRendering": "auto",
                       "borderRadius": "3px"},
            )
            for e in pred_history
        ]
        return html.Div(style={
            "display": "flex", "flexDirection": "row",
            "overflowX": "auto", "paddingBottom": "4px",
        }, children=cards)

    _PX   = "96px"
    _MONO = "JetBrains Mono,Fira Code,Courier New,monospace"
    _ROWS = [
        ("input", "INPUT",      AMD_GRAY_L),
        ("gt",    "GT",         "#00C853"),
        ("pred",  "PREDICTION", AMD_RED),
    ]

    def _thumb(b64: str, border_color: str) -> html.Div:
        if b64:
            return html.Img(
                src=f"data:image/png;base64,{b64}",
                style={
                    "width": _PX, "height": _PX,
                    "display": "block", "objectFit": "cover",
                    "imageRendering": "auto",
                    "border": f"2px solid {border_color}",
                    "borderRadius": "3px",
                    "backgroundColor": AMD_DARK,
                },
            )
        return html.Div(style={
            "width": _PX, "height": _PX,
            "backgroundColor": AMD_DARK,
            "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "3px",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
        }, children=html.Span("—", style={"color": AMD_GRAY}))

    # Fixed left column: row labels
    label_col = html.Div(style={
        "display": "flex", "flexDirection": "column",
        "gap": "4px", "paddingTop": "32px", "flexShrink": "0", "marginRight": "6px",
    }, children=[
        html.Div(row_label, style={
            "height": _PX,
            "display": "flex", "alignItems": "center",
            "fontSize": "0.55rem", "fontWeight": "700", "color": row_color,
            "textTransform": "uppercase", "letterSpacing": "0.08em",
            "whiteSpace": "nowrap", "paddingRight": "6px",
        }) for _, row_label, row_color in _ROWS
    ])

    # One column per epoch
    epoch_cols = []
    for entry in pred_history:
        epoch = entry.get("epoch", "?")
        dice  = entry.get("dice", 0.0)
        intensity    = min(1.0, max(0.0, float(dice) if dice else 0.0))
        r = int(220 * (1 - intensity))
        g = int(200 * intensity)
        dice_color   = f"rgb({r},{g},60)"

        thumbs = [_thumb(entry.get(key, ""), row_color) for key, _, row_color in _ROWS]

        epoch_cols.append(html.Div(style={
            "display": "flex", "flexDirection": "column",
            "alignItems": "center", "gap": "4px",
            "flexShrink": "0", "marginRight": "8px",
        }, children=[
            # Epoch header
            html.Div(style={"textAlign": "center", "marginBottom": "2px"}, children=[
                html.Div(f"E{epoch}", style={
                    "fontSize": "0.6rem", "color": AMD_GRAY_L,
                    "fontFamily": _MONO, "lineHeight": "1.2",
                }),
                html.Div(f"{dice:.3f}", style={
                    "fontSize": "0.6rem", "color": dice_color,
                    "fontFamily": _MONO, "fontWeight": "700",
                }),
            ]),
            *thumbs,
        ]))

    scroll_area = html.Div(style={
        "display": "flex", "flexDirection": "row",
        "overflowX": "auto", "flex": "1",
        "paddingBottom": "4px",
    }, children=epoch_cols)

    return html.Div(style={"display": "flex", "flexDirection": "row", "alignItems": "flex-start"},
                    children=[label_col, scroll_area])


def build_sample_triplet_grid(sample_images: list | None) -> html.Div:
    """Horizontal strip: one column per epoch, three rows (Input / GT / Prediction).

    Each entry in sample_images is {"epoch": N, "input": b64, "label": b64, "pred": b64}.
    Scrolls horizontally as epochs accumulate.
    """
    if not sample_images:
        return html.Div(style={"color": AMD_GRAY, "fontSize": "0.72rem", "fontStyle": "italic",
                               "padding": "16px 0"},
                        children="Dataset preview will appear after epoch 1 completes.")

    _W = "100px"
    _H = "100px"
    _ROW_LABELS  = ["INPUT", "GROUND TRUTH", "PREDICTION"]
    _ROW_COLORS  = [AMD_GRAY_L, "#00C853", AMD_RED]
    _ROW_KEYS    = ["input", "label", "pred"]

    def _thumb(b64, color):
        if b64:
            return html.Div(style={
                "border": f"1px solid {color}", "borderRadius": "2px",
                "backgroundColor": AMD_DARK_3, "padding": "2px",
            }, children=html.Img(
                src=f"data:image/png;base64,{b64}",
                style={"width": _W, "height": _H, "display": "block",
                       "imageRendering": "auto", "objectFit": "cover"},
            ))
        return html.Div(style={
            "width": _W, "height": _H, "backgroundColor": AMD_DARK,
            "border": f"1px solid {AMD_BORDER}", "borderRadius": "2px",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
        }, children=html.Span("…", style={"color": AMD_GRAY}))

    # Left-side row labels (fixed, not scrollable)
    label_col = html.Div(style={
        "display": "flex", "flexDirection": "column",
        "gap": "4px", "paddingTop": "22px", "flexShrink": "0", "marginRight": "6px",
    }, children=[
        html.Div(lbl, style={
            "height": _H, "display": "flex", "alignItems": "center",
            "fontSize": "0.56rem", "fontWeight": "700", "color": col,
            "textTransform": "uppercase", "letterSpacing": "0.08em",
            "whiteSpace": "nowrap", "paddingRight": "4px",
        }) for lbl, col in zip(_ROW_LABELS, _ROW_COLORS)
    ])

    # One column per epoch (scrolls horizontally)
    epoch_cols = []
    for item in sample_images:
        epoch = item.get("epoch", "?")
        patches = [_thumb(item.get(k, ""), col) for k, col in zip(_ROW_KEYS, _ROW_COLORS)]
        epoch_cols.append(html.Div(style={
            "display": "flex", "flexDirection": "column",
            "alignItems": "center", "gap": "4px", "flexShrink": "0", "marginRight": "6px",
        }, children=[
            html.Div(f"E{epoch}", style={
                "fontSize": "0.6rem", "color": AMD_GRAY,
                "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
                "textAlign": "center", "marginBottom": "2px",
            }),
            *patches,
        ]))

    scroll_area = html.Div(style={
        "display": "flex", "flexDirection": "row",
        "overflowX": "auto", "flex": "1",
    }, children=epoch_cols)

    return html.Div(style={"display": "flex", "flexDirection": "row", "alignItems": "flex-start"},
                    children=[label_col, scroll_area])


def build_training_complete_banner(state: dict) -> html.Div | None:
    if state.get("phase") != "done":
        return None
    best    = state.get("best_metric")
    elapsed = state.get("elapsed_s", 0.0)
    model   = state.get("model_key", "")

    return html.Div(style={
        "backgroundColor": "rgba(0,200,83,0.06)",
        "border": "1px solid #00C853",
        "borderRadius": "6px",
        "padding": "12px 16px",
        "marginTop": "16px",
        "display": "flex", "alignItems": "center", "gap": "12px",
    }, children=[
        html.Span("✓", style={"color": "#00C853", "fontSize": "1.2rem"}),
        html.Div([
            html.Span("Training complete — ", style={"color": "#00C853", "fontWeight": "700"}),
            html.Span(
                f"{model}  ·  Best Dice {best:.4f}  ·  {elapsed:.0f}s total",
                style={"color": AMD_GRAY_L, "fontSize": "0.82rem"},
            ),
        ]),
    ])
