# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Silo Foundation Models visualisations (Plotly/Dash, no I/O).

All functions accept plain dicts/lists/numpy arrays and return Plotly figures
or Dash component trees.  No runner imports here.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL, AMD_WHITE,
)

# ── Common chart theme (matches inference_viz._LAYOUT_BASE) ──────────────────

_LAYOUT_BASE = dict(
    paper_bgcolor=AMD_DARK_2,
    plot_bgcolor=AMD_DARK,
    margin=dict(l=10, r=10, t=32, b=28),
    font=dict(family="Inter,Helvetica Neue,Arial,sans-serif",
              color=AMD_GRAY_L, size=11),
)

_AMD_ORANGE = "#F5821E"
_AMD_GREEN  = "#00C853"


def _no_data_fig(msg: str = "Run model to see results") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(color=AMD_GRAY, size=13))
    fig.update_layout(**_LAYOUT_BASE, height=200)
    return fig


def _metric_badge(value: str, label: str, color: str = AMD_RED) -> html.Div:
    return html.Div(style={
        "textAlign": "center", "padding": "10px 14px",
        "backgroundColor": AMD_DARK_3,
        "border": f"1px solid {AMD_BORDER}", "borderRadius": "6px",
        "borderTop": f"3px solid {color}", "flex": "1",
    }, children=[
        html.Div(value, style={
            "fontSize": "1.35rem", "fontWeight": "700", "color": AMD_WHITE,
            "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
        }),
        html.Div(label, style={
            "fontSize": "0.6rem", "color": AMD_GRAY,
            "textTransform": "uppercase", "letterSpacing": "0.08em",
        }),
    ])


# ── Reference latency comparison bar ─────────────────────────────────────────

def build_latency_comparison_bar(
    mi300x_ms: float,
    label: str,
    live_ms: float | None = None,
) -> go.Figure:
    """Horizontal bar: this run's latency against the AMD CI reference for MI300X.

    Both bars are AMD-measured. No other vendor's part appears here: a comparative
    claim needs legal clearance this repo does not have, and it is headed for public.
    """
    bars = [
        go.Bar(name="MI300X (CI reference)", y=[label], x=[mi300x_ms],
               orientation="h", marker_color=AMD_TEAL,
               text=[f"{mi300x_ms:.1f} ms"], textposition="outside",
               textfont=dict(color=AMD_WHITE, size=10)),
    ]
    if live_ms is not None:
        bars.append(go.Bar(
            name="This run",
            y=[label], x=[live_ms],
            orientation="h", marker_color=_AMD_ORANGE,
            text=[f"{live_ms:.1f} ms"], textposition="outside",
            textfont=dict(color=AMD_WHITE, size=10),
        ))

    widest = max(mi300x_ms, live_ms or 0.0)
    fig = go.Figure(data=bars)
    fig.update_layout(
        **_LAYOUT_BASE,
        height=150,
        barmode="group",
        xaxis=dict(title="Latency (ms)", color=AMD_GRAY, gridcolor=AMD_DARK_3,
                   range=[0, max(widest, 1e-6) * 1.4]),
        yaxis=dict(color=AMD_GRAY, tickfont=dict(size=10), showticklabels=False),
        legend=dict(orientation="h", y=1.15, x=0,
                    font=dict(size=9), bgcolor="rgba(0,0,0,0)"),
        title=dict(text="Latency on AMD Instinct (compile mode, single inference)",
                   font=dict(size=11, color=AMD_GRAY_L)),
    )
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=32))
    return fig


# ── Batch sweep throughput curve ──────────────────────────────────────────────

def build_batch_sweep_curve(
    batch_sweep: list[dict],
    y_key: str = "imgs_per_sec",
    y_label: str = "Images / second",
    title: str = "Batch-size Throughput Sweep",
) -> go.Figure:
    if not batch_sweep:
        return _no_data_fig()
    xs = [d["batch_size"] for d in batch_sweep]
    ys = [d.get(y_key, 0) for d in batch_sweep]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers",
        line=dict(color=AMD_RED, width=2),
        marker=dict(color=AMD_RED, size=7),
        hovertemplate="Batch %{x}: %{y:.1f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE, height=200,
        xaxis=dict(title="Batch size", color=AMD_GRAY, gridcolor=AMD_DARK_3,
                   tickvals=xs, ticktext=[str(x) for x in xs]),
        yaxis=dict(title=y_label, color=AMD_GRAY, gridcolor=AMD_DARK_3),
        title=dict(text=title, font=dict(size=11, color=AMD_GRAY_L)),
    )
    return fig


# ── DINOv2 — 2D PCA token scatter ─────────────────────────────────────────────

def build_token_pca_viz(patch_features: list) -> go.Figure:
    """
    Project 197 patch tokens (768-d) to 2D via PCA for visual inspection.
    patch_features: list of 197 lists of 768 floats (from run_dinov2 result_data).
    """
    if not patch_features:
        return _no_data_fig("Run DINOv2 to see token embeddings")
    try:
        arr = np.array(patch_features, dtype=np.float32)   # (197, 768)
        arr -= arr.mean(axis=0)
        _, _, Vt = np.linalg.svd(arr, full_matrices=False)
        projected = arr @ Vt[:2].T                          # (197, 2)
        pc1 = projected[:, 0]
        pc2 = projected[:, 1]
        colors = pc1 - pc1.min()
        colors = colors / max(colors.max(), 1e-9)           # 0..1 for colorscale
    except Exception:
        return _no_data_fig("PCA failed — see logs")

    fig = go.Figure(go.Scatter(
        x=pc1.tolist(), y=pc2.tolist(), mode="markers",
        marker=dict(
            color=colors.tolist(),
            colorscale=[[0, AMD_DARK_3], [0.5, AMD_GRAY], [1.0, AMD_RED]],
            size=7, opacity=0.85,
            colorbar=dict(title="PC1", tickfont=dict(color=AMD_GRAY_L, size=9),
                          title_font=dict(color=AMD_GRAY_L, size=9),
                          len=0.7, thickness=8),
        ),
        hovertemplate="PC1=%{x:.2f} PC2=%{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE, height=220,
        xaxis=dict(title="PC1", color=AMD_GRAY, gridcolor=AMD_DARK_3, zeroline=False),
        yaxis=dict(title="PC2", color=AMD_GRAY, gridcolor=AMD_DARK_3, zeroline=False),
        title=dict(text="Patch Token Embeddings (PCA projection)",
                   font=dict(size=11, color=AMD_GRAY_L)),
    )
    return fig


# ── YOLO — detection overlay ──────────────────────────────────────────────────

def build_detection_overlay(detections: list[dict]) -> go.Figure:
    """Scatter with box shapes representing YOLO detections on a 640×640 frame."""
    fig = go.Figure()
    if not detections:
        return _no_data_fig("No detections returned")

    class_colors = [AMD_RED, _AMD_ORANGE, _AMD_GREEN, "#29B6F6", "#AB47BC"]
    for d in detections:
        x1, y1, x2, y2 = d["x1"], d["y1"], d["x2"], d["y2"]
        c = class_colors[d.get("class", 0) % len(class_colors)]
        # Box as a scatter rectangle shape
        fig.add_shape(type="rect", x0=x1, y0=y1, x1=x2, y1=y2,
                      line=dict(color=c, width=2),
                      fillcolor="rgba(0,0,0,0)")
        fig.add_annotation(
            x=x1, y=y1 - 4, text=f"cls {d.get('class',0)} {d['conf']:.2f}",
            showarrow=False, xanchor="left", yanchor="bottom",
            font=dict(color=c, size=8), bgcolor="rgba(0,0,0,0.5)",
        )
    # Invisible scatter so axes render correctly
    fig.add_trace(go.Scatter(x=[0, 640], y=[0, 640], mode="markers",
                             marker=dict(opacity=0), showlegend=False))
    fig.update_layout(
        **_LAYOUT_BASE, height=260,
        xaxis=dict(range=[0, 640], showticklabels=False, showgrid=False),
        yaxis=dict(range=[640, 0], showticklabels=False, showgrid=False,
                   scaleanchor="x", scaleratio=1),
        title=dict(text=f"{len(detections)} detections (synthetic, 640×640 frame)",
                   font=dict(size=11, color=AMD_GRAY_L)),
    )
    fig.update_layout(margin=dict(l=4, r=4, t=32, b=4))
    return fig


# ── SwinUNETR / Vista3D — axial seg slice ────────────────────────────────────

def build_seg_slice_panel(seg_slice: list | None, model_name: str,
                          title: str | None = None, grayscale: bool = False) -> go.Figure:
    """Single axial slice heatmap. grayscale=True renders a CT input (black→white)."""
    if seg_slice is None:
        return _no_data_fig(f"Run {model_name} to see output")
    try:
        arr = np.array(seg_slice, dtype=np.float32)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6)
    except Exception:
        return _no_data_fig("Slice render failed")
    colorscale = ([[0, "#000000"], [1.0, "#FFFFFF"]] if grayscale else
                  [[0, AMD_DARK], [0.4, AMD_DARK_3], [0.75, AMD_GRAY], [1.0, AMD_RED]])
    fig = go.Figure(go.Heatmap(
        z=arr, colorscale=colorscale, showscale=False, hoverongaps=False,
        hovertemplate="x=%{x} y=%{y} val=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE, height=380,
        # Keep pixels square + auto-reverse so the slice isn't horizontally stretched.
        xaxis=dict(showticklabels=False, showgrid=False, constrain="domain"),
        yaxis=dict(showticklabels=False, showgrid=False, scaleanchor="x",
                   scaleratio=1, autorange="reversed"),
        title=dict(text=title or f"{model_name} — mid-axial output slice",
                   font=dict(size=11, color=AMD_GRAY_L)),
    )
    fig.update_layout(margin=dict(l=4, r=4, t=28, b=4))
    return fig


# ── Live metric row for a single model card ───────────────────────────────────

def build_foundation_metric_row(
    live_ms: float | None,
    ref_mi300x_ms: float | None,
    extra_chips: list[tuple[str, str, str]] | None = None,   # (value, label, color)
) -> html.Div:
    """
    Row of metric badges: live latency + the MI300X CI reference + any extra chips
    the caller provides. AMD-measured values only.
    """
    chips = []
    if live_ms is not None:
        chips.append(_metric_badge(f"{live_ms:.1f} ms", "Live latency", _AMD_ORANGE))
    if ref_mi300x_ms is not None:
        # Teal, not red: red is Radeon-only brand, and this denotes an Instinct part.
        chips.append(_metric_badge(f"{ref_mi300x_ms:.2f} ms", "MI300X ref", AMD_TEAL))
    for val, lbl, col in (extra_chips or []):
        chips.append(_metric_badge(val, lbl, col))
    return html.Div(style={"display": "flex", "gap": "10px", "flexWrap": "wrap"},
                    children=chips)
