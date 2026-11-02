# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI inference visualisations (Plotly/Dash, no I/O).

All functions accept numpy arrays or plain dicts and return Plotly figures
or Dash component trees.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
    AMD_RED, AMD_WHITE,
)

# ── Common style helpers ──────────────────────────────────────────────────────

_PLOT_BG  = AMD_DARK
_PAPER_BG = AMD_DARK_2
_AXIS_CLR = AMD_GRAY

_LAYOUT_BASE = dict(
    paper_bgcolor=_PAPER_BG,
    plot_bgcolor=_PLOT_BG,
    margin=dict(l=10, r=10, t=28, b=10),
    font=dict(family="Inter,Helvetica Neue,Arial,sans-serif",
              color=AMD_GRAY_L, size=11),
)


def _no_data_fig(msg: str = "No data") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(color=AMD_GRAY, size=13))
    fig.update_layout(**_LAYOUT_BASE)
    return fig


def _metric_badge(value: str, label: str, color: str = AMD_RED) -> html.Div:
    return html.Div(style={
        "textAlign": "center", "padding": "10px 16px",
        "backgroundColor": AMD_DARK_3,
        "border": f"1px solid {AMD_BORDER}", "borderRadius": "6px",
        "borderTop": f"3px solid {color}",
        "flex": "1",
    }, children=[
        html.Div(value, style={
            "fontSize": "1.5rem", "fontWeight": "700", "color": AMD_WHITE,
            "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
        }),
        html.Div(label, style={
            "fontSize": "0.65rem", "color": AMD_GRAY,
            "textTransform": "uppercase", "letterSpacing": "0.08em",
        }),
    ])


# ── Spleen CT 4-panel figure ─────────────────────────────────────────────────

def build_spleen_4panel(slices: dict) -> go.Figure:
    """
    slices: {'ct', 'norm', 'prob', 'overlay'} — 2-D numpy arrays.

    Returns a 1×4 subplot figure.
    """
    from plotly.subplots import make_subplots

    titles = ["CT (original)", "Normalised input", "Seg. probability", "Segmentation overlay"]
    fig = make_subplots(rows=1, cols=4, subplot_titles=titles,
                        horizontal_spacing=0.02)

    def _add_heatmap(arr: np.ndarray, col: int, cmap: str = "gray"):
        if arr.ndim == 3:  # (H, W, 3) overlay
            # Convert RGB float [0,1] → uint8 and show as image
            rgb_uint8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            # Plotly px.imshow is simpler but we stick to go
            h, w, _ = rgb_uint8.shape
            # Encode as a heatmap using the mean channel for now; overlay is
            # shown via a colorscale that maps red accent
            fig.add_trace(
                go.Heatmap(z=rgb_uint8[:, :, 0], colorscale="Reds",
                           showscale=False, hoverongaps=False),
                row=1, col=col,
            )
        else:
            arr_flip = np.flipud(arr)
            fig.add_trace(
                go.Heatmap(z=arr_flip, colorscale=cmap,
                           showscale=False, hoverongaps=False),
                row=1, col=col,
            )

    keys_cmaps = [("ct", "gray"), ("norm", "gray"),
                  ("prob", "RdYlGn"), ("overlay", "gray")]
    for i, (key, cmap) in enumerate(keys_cmaps, start=1):
        arr = slices.get(key)
        if arr is None:
            continue
        _add_heatmap(arr, i, cmap)

    fig.update_layout(**_LAYOUT_BASE, height=340)
    fig.update_layout(margin=dict(l=4, r=4, t=32, b=4))
    for ax in fig.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig.layout[ax].update(showticklabels=False, showgrid=False,
                                  zeroline=False, scaleanchor=None)
    return fig


# ── Spleen timing bar ─────────────────────────────────────────────────────────

def build_spleen_timing(timing: dict, device: str) -> go.Figure:
    """Horizontal bar: model load / inference."""
    labels = ["Model load", "Inference"]
    vals   = [timing.get("model_load_s", 0), timing.get("inference_s", 0)]
    colors = [AMD_GRAY, AMD_RED]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker_color=colors,
        text=[f"{v:.2f} s" for v in vals],
        textposition="outside",
        textfont=dict(color=AMD_WHITE, size=10),
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        height=130,
        xaxis=dict(title="seconds", color=_AXIS_CLR, gridcolor=AMD_DARK_3,
                   showline=False),
        yaxis=dict(color=_AXIS_CLR, tickfont=dict(size=10)),
        title=dict(text=f"Timing ({device})", font=dict(size=11, color=AMD_GRAY_L)),
    )
    fig.update_layout(margin=dict(l=10, r=60, t=24, b=28))
    return fig


def build_spleen_metric_row(metrics: dict, timing: dict) -> html.Div:
    seg_pct = metrics.get("seg_pct", 0)
    inf_s   = timing.get("inference_s", 0)
    vox_s   = metrics.get("voxels_per_sec", 0)
    vox_tot = metrics.get("voxels_total", 0)

    return html.Div(style={"display": "flex", "gap": "10px"}, children=[
        _metric_badge(f"{seg_pct:.1f}%",   "Segmented volume"),
        _metric_badge(f"{inf_s:.1f} s",    "Inference time"),
        _metric_badge(f"{vox_s/1e6:.1f}M", "Voxels / second"),
        _metric_badge(f"{vox_tot//1000}k", "Total voxels"),
    ])


# ── Segmentation complete banner ─────────────────────────────────────────────

def build_segmentation_complete_banner(metrics: dict, timing: dict, device: str) -> html.Div:
    """Green 'SEGMENTATION COMPLETE' banner with a 'What AMD Life Science did' explanation."""
    vox_s   = metrics.get("voxels_per_sec", 0)
    vox_tot = metrics.get("voxels_total", 0)
    inf_s   = timing.get("inference_s", 0)
    return html.Div([
        html.Div("✓  SEGMENTATION COMPLETE", style={
            "color": "#00C853", "fontWeight": "700",
            "fontSize": "0.85rem", "letterSpacing": "0.06em",
            "marginBottom": "6px",
        }),
        html.Div(
            f"SlidingWindowInferer with roi=96³ on {device} — "
            f"{vox_tot // 1000}k voxels in {inf_s:.1f} s "
            f"({vox_s / 1e6:.1f}M voxels/sec via MONAI + ROCm).",
            style={
                "color": AMD_GRAY_L, "fontSize": "0.72rem",
                "fontStyle": "italic", "lineHeight": "1.5",
            },
        ),
    ], style={
        "backgroundColor": "rgba(0,200,83,0.05)",
        "border": "1px solid rgba(0,200,83,0.25)",
        "borderLeft": "3px solid #00C853",
        "borderRadius": "4px",
        "padding": "10px 14px",
        "marginBottom": "14px",
    })


# ── Pathology heatmap ─────────────────────────────────────────────────────────

def build_pathol_heatmap(heatmap: np.ndarray) -> go.Figure:
    """Tumour probability heatmap (rows × cols)."""
    fig = go.Figure(go.Heatmap(
        z=heatmap,
        colorscale=[[0, "#2d2d2d"], [0.5, "#F5821E"], [1, AMD_RED]],
        zmin=0, zmax=1,
        colorbar=dict(title=dict(text="P(tumor)", font=dict(color=AMD_GRAY_L, size=10)),
                      tickfont=dict(color=AMD_GRAY_L), len=0.8, thickness=10),
        hovertemplate="Row %{y}, Col %{x}<br>P(tumor)=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        height=280,
        xaxis=dict(title="Tile column", color=_AXIS_CLR, gridcolor=AMD_DARK_3,
                   tickfont=dict(size=9)),
        yaxis=dict(title="Tile row", color=_AXIS_CLR, gridcolor=AMD_DARK_3,
                   tickfont=dict(size=9), autorange="reversed"),
        title=dict(text="Tile Tumor Probability Heatmap",
                   font=dict(size=12, color=AMD_GRAY_L)),
    )
    return fig


def build_pathol_batch_sweep(batch_sweep: list[dict]) -> go.Figure:
    """Tiles/second vs batch size curve."""
    if not batch_sweep:
        return _no_data_fig("No batch sweep data")

    xs = [d["batch_size"]    for d in batch_sweep]
    ys = [d["tiles_per_sec"] for d in batch_sweep]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers",
        line=dict(color=AMD_RED, width=2),
        marker=dict(color=AMD_RED, size=7),
        name="Tiles/sec",
        hovertemplate="Batch %{x}: %{y:.0f} tiles/s<extra></extra>",
    ))
    fig.update_layout(
        **_LAYOUT_BASE,
        height=200,
        xaxis=dict(title="Batch size", color=_AXIS_CLR, gridcolor=AMD_DARK_3,
                   type="log", tickvals=xs, ticktext=[str(x) for x in xs]),
        yaxis=dict(title="Tiles / second", color=_AXIS_CLR, gridcolor=AMD_DARK_3),
        title=dict(text="Batch-size Throughput Sweep",
                   font=dict(size=12, color=AMD_GRAY_L)),
    )
    return fig


def build_pathol_top_tiles_table(top_tiles: list[dict]) -> html.Div:
    """Simple styled table of highest-confidence detections."""
    if not top_tiles:
        return html.Div("No tile predictions available.",
                        style={"color": AMD_GRAY, "fontSize": "0.8rem"})

    rows = []
    for i, t in enumerate(top_tiles[:10]):
        color = AMD_RED if t["label"] == "Tumor" else "#4caf50"
        rows.append(html.Tr([
            html.Td(str(i + 1),          style={"padding": "4px 8px", "color": AMD_GRAY}),
            html.Td(f"({t['row']},{t['col']})", style={"padding": "4px 8px", "color": AMD_GRAY_L}),
            html.Td(f"{t['prob']:.3f}",  style={"padding": "4px 8px", "color": AMD_WHITE,
                                                  "fontFamily": "monospace"}),
            html.Td(t["label"],          style={"padding": "4px 8px", "color": color,
                                                  "fontWeight": "700"}),
        ]))

    return html.Table(style={
        "width": "100%", "borderCollapse": "collapse",
        "fontSize": "0.8rem",
    }, children=[
        html.Thead(html.Tr([
            html.Th(h, style={"padding": "4px 8px", "textAlign": "left",
                               "color": AMD_GRAY, "fontSize": "0.65rem",
                               "textTransform": "uppercase",
                               "borderBottom": f"1px solid {AMD_BORDER}"})
            for h in ["#", "Tile (row,col)", "P(tumor)", "Label"]
        ])),
        html.Tbody(rows),
    ])


def build_pathol_metric_row(metrics: dict, timing: dict) -> html.Div:
    return html.Div(style={"display": "flex", "gap": "10px"}, children=[
        _metric_badge(f"{metrics.get('tumor_pct', 0):.1f}%",
                      "Tumor coverage"),
        _metric_badge(f"{metrics.get('tiles_per_sec', 0):.0f}",
                      "Tiles / second"),
        _metric_badge(f"{metrics.get('tumor_tiles', 0)}/{metrics.get('total_tiles', 0)}",
                      "Tumor / total tiles"),
        _metric_badge(f"{timing.get('inference_s', 0):.1f} s",
                      "Inference time"),
    ])


# ── Progressive pathology tile grid ──────────────────────────────────────────

def build_pathol_progressive_grid(
    tiles_so_far: list[dict],
    n_rows: int = 8,
    n_cols: int = 8,
    status_msg: str = "",
) -> html.Div:
    """CSS grid of colored tile squares that fills in as inference progresses.

    Computed tiles colored by tumor probability (magenta=high, green=low).
    Pending tiles shown as dark gray placeholders.
    """
    # Build lookup by (row, col)
    computed = {(t["row"], t["col"]): t["prob"] for t in tiles_so_far}
    n_done   = len(computed)
    n_total  = n_rows * n_cols
    pct      = int(100 * n_done / max(n_total, 1))

    cells = []
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in computed:
                prob = computed[(r, c)]
                # Magenta for tumor (high prob), green for normal (low prob)
                red   = int(200 * prob)
                green = int(200 * (1 - prob))
                bg    = f"rgb({red},{green},80)"
                title = f"({r},{c}) P(tumor)={prob:.3f}"
                border = "1px solid rgba(255,255,255,0.15)"
            else:
                bg     = AMD_DARK_3
                title  = f"({r},{c}) pending"
                border = f"1px solid {AMD_BORDER}"

            cells.append(html.Div(
                title=title,
                style={
                    "backgroundColor": bg,
                    "border": border,
                    "borderRadius": "2px",
                    "aspectRatio": "1",
                    "cursor": "default",
                },
            ))

    # Progress bar strip
    prog_bar = html.Div(style={
        "height": "4px", "backgroundColor": AMD_DARK_3,
        "borderRadius": "2px", "overflow": "hidden", "marginBottom": "8px",
    }, children=[html.Div(style={
        "height": "100%", "width": f"{pct}%",
        "backgroundColor": AMD_RED, "transition": "width 0.3s ease",
    })])

    caption = html.Div(style={
        "fontSize": "0.72rem", "color": AMD_GRAY_L, "marginBottom": "8px",
        "fontFamily": "JetBrains Mono,Fira Code,Courier New,monospace",
    }, children=[
        html.Span(f"{n_done}/{n_total} tiles — {pct}%  "),
        html.Span("█ ", style={"color": "rgb(0,200,80)"}),
        html.Span("Normal  "),
        html.Span("█ ", style={"color": "rgb(200,0,80)"}),
        html.Span("Tumor"),
    ])

    if status_msg:
        caption = html.Div([
            html.Div(status_msg, style={
                "fontSize": "0.72rem", "color": AMD_GRAY,
                "fontStyle": "italic", "marginBottom": "4px",
            }),
            caption,
        ])

    tile_grid = html.Div(style={
        "display": "grid",
        "gridTemplateColumns": f"repeat({n_cols}, 1fr)",
        "gap": "3px",
        "width": "fit-content",
        "maxWidth": "320px",
    }, children=cells)

    return html.Div([prog_bar, caption, tile_grid])


# ── Data fidelity badge ───────────────────────────────────────────────────────

_FIDELITY_STYLE = {
    "full":      ("#00C853", "Full data",      "Full validated dataset on the local node"),
    "demo":      ("#F5821E", "Demo data",       "1% public subset via AMD Hugging Face bundle"),
    "synthetic": ("#FFB300", "Synthetic data",  "Pipeline runs; numbers are illustrative"),
}


def build_fidelity_badge(level: str) -> html.Span:
    color, label, tip = _FIDELITY_STYLE.get(level, ("#9E9E9E", "Unknown", ""))
    return html.Span(
        f"● {label}",
        title=tip,
        style={
            "fontSize": "0.7rem", "color": color, "fontWeight": "600",
            "border": f"1px solid {color}",
            "borderRadius": "3px", "padding": "2px 8px",
            "cursor": "default",
        },
    )
