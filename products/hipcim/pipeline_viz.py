# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# hipCIM Phase 4 visualisation builders.
# Pure Plotly/Dash — no I/O, no GPU imports.

from __future__ import annotations

import base64
import io

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_DARK_4,
    AMD_GRAY, AMD_GRAY_L, AMD_TEAL, AMD_WHITE, AMD_OFF_WHITE,
    GPU_ACTIVE,
)

# ── Shared plot config ─────────────────────────────────────────────────────────

_PLOT_CFG = {"displayModeBar": False, "responsive": True}

_BG = dict(
    paper_bgcolor=AMD_DARK,
    plot_bgcolor=AMD_DARK_2,
    font=dict(color=AMD_OFF_WHITE, size=11),
    margin=dict(l=48, r=12, t=28, b=36),
)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _arr_to_b64(arr_list: list) -> str:
    """Convert H×W×3 uint8 list → base64 PNG data URI.

BRAND: AMD red (#ED1C24) is Radeon-only and must never stand for an AMD Instinct /
ROCm result. Every GPU series, value and overlay here is AMD_TEAL (#00C2E1).
"""
    arr = np.array(arr_list, dtype=np.uint8)
    from PIL import Image
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def _tile_img_component(arr_list: list, caption: str, height: str = "160px") -> html.Div:
    src = _arr_to_b64(arr_list)
    return html.Div(style={"textAlign": "center", "flex": "1", "minWidth": "120px"}, children=[
        html.Img(src=src, style={"height": height, "borderRadius": "4px",
                                  "border": f"1px solid {AMD_BORDER}",
                                  "objectFit": "contain", "background": AMD_DARK_3}),
        html.Div(caption, style={"fontSize": "0.7rem", "color": AMD_GRAY_L,
                                  "marginTop": "4px", "fontWeight": "600"}),
    ])


# ── Public builders ────────────────────────────────────────────────────────────

def build_speedup_column(steps: list) -> dcc.Graph:
    """Vertical grouped bar: transform labels on X, GPU vs CPU ms on Y (log scale)."""
    labels    = [s["label"] for s in steps]
    gpu_times = [s["gpu_time_ms"] if s["gpu_time_ms"] is not None else 0 for s in steps]
    cpu_times = [s["cpu_time_ms"] for s in steps]
    speedups  = [
        cpu / gpu if (gpu and gpu > 0) else None
        for cpu, gpu in zip(cpu_times, gpu_times)
    ]

    all_times = [t for t in gpu_times + cpu_times if t and t > 0]
    use_log = bool(all_times and (max(all_times) / min(all_times)) > 20)

    # textposition="outside" with log scale causes Plotly to mis-compute label
    # placement, blowing the y-axis range to absurd values (10^68 etc.).
    # Use "auto" (inside when bar is tall enough, suppressed otherwise) on log scale.
    txt_pos = "auto" if use_log else "outside"

    fig = go.Figure()
    fig.add_bar(
        name="GPU (AMD ROCm)",
        x=labels, y=gpu_times,
        marker_color=AMD_TEAL,
        text=[f"{t:.1f}" for t in gpu_times],
        textposition=txt_pos,
        textfont=dict(size=9),
    )
    fig.add_bar(
        name="CPU (NumPy/scikit-image)",
        x=labels, y=cpu_times,
        marker_color=AMD_DARK_4,
        text=[f"{t:.1f}" for t in cpu_times],
        textposition=txt_pos,
        textfont=dict(size=9),
    )

    # Speedup annotations: placed just above the tallest bar for each group.
    # In log scale the y coordinate is still a data-space value (ms), so we
    # nudge by one log10 step (×5) to clear the bar top cleanly.
    annotations = []
    for i, (su, cpu_t, gpu_t) in enumerate(zip(speedups, cpu_times, gpu_times)):
        if su and su > 1.0:
            top = max(cpu_t, gpu_t or 0)
            ann_y = top * 5 if use_log else top   # nudge above bar in log space
            color = GPU_ACTIVE if su >= 2.0 else "#f59e0b"
            annotations.append(dict(
                x=labels[i],
                y=ann_y,
                text=f"{su:.1f}×",
                showarrow=False,
                yanchor="bottom",
                font=dict(color=color, size=9, family="monospace"),
                xanchor="center",
            ))

    fig.update_layout(
        **{k: v for k, v in _BG.items() if k != "margin"},
        margin=dict(l=8, r=8, t=28, b=8),
        barmode="group",
        yaxis_title="ms",
        yaxis=dict(
            gridcolor="#2a2a2a",
            type="log" if use_log else "linear",
        ),
        xaxis=dict(tickfont=dict(size=9)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(size=9)),
        annotations=annotations,
        height=220,
    )
    return dcc.Graph(figure=fig, config=_PLOT_CFG)


def build_speedup_bar(steps: list) -> dcc.Graph:
    """Horizontal bar: GPU vs CPU time per transform, with speedup annotation."""
    labels     = [s["label"] for s in steps]
    gpu_times  = [s["gpu_time_ms"] if s["gpu_time_ms"] is not None else 0 for s in steps]
    cpu_times  = [s["cpu_time_ms"] for s in steps]
    speedups   = [
        cpu / gpu if (gpu and gpu > 0) else None
        for cpu, gpu in zip(cpu_times, gpu_times)
    ]

    fig = go.Figure()
    fig.add_bar(
        name="GPU (AMD ROCm)",
        x=gpu_times, y=labels,
        orientation="h",
        marker_color=AMD_TEAL,
        text=[f"{t:.1f} ms" for t in gpu_times],
        textposition="auto",
    )
    fig.add_bar(
        name="CPU (NumPy/scikit-image)",
        x=cpu_times, y=labels,
        orientation="h",
        marker_color=AMD_DARK_4,
        text=[f"{t:.1f} ms" for t in cpu_times],
        textposition="auto",
    )

    # Speedup annotations
    annotations = []
    for i, (su, cpu_t) in enumerate(zip(speedups, cpu_times)):
        if su and su > 0:
            annotations.append(dict(
                x=cpu_t, y=i,
                text=f"  {su:.1f}×",
                showarrow=False,
                font=dict(color=GPU_ACTIVE, size=10, family="monospace"),
                xanchor="left",
            ))

    fig.update_layout(
        **_BG,
        barmode="group",
        xaxis_title="Time (ms)",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=annotations,
        height=max(160, 44 * len(steps) + 60),
    )
    return dcc.Graph(figure=fig, config=_PLOT_CFG)


def build_metric_row(steps: list, device: str, data_fidelity: str) -> html.Div:
    """4 AMD-styled metric badges: speedup, GPU total, CPU total, ops count."""
    gpu_total = sum(s["gpu_time_ms"] for s in steps if s["gpu_time_ms"] is not None)
    cpu_total = sum(s["cpu_time_ms"] for s in steps)
    speedup   = cpu_total / gpu_total if gpu_total > 0 else None

    # Color the speedup value by tier: red (<1×), amber (1–2×), green (>2×)
    if speedup is None:
        su_color = AMD_GRAY_L
    elif speedup < 1.0:
        su_color = "#ef4444"   # slower than CPU — red
    elif speedup < 2.0:
        su_color = "#f59e0b"   # marginal gain — amber
    else:
        su_color = GPU_ACTIVE  # clear win — green

    def _badge(val, unit, label, val_color=AMD_WHITE):
        return html.Div(className="metric-badge", children=[
            html.Div(val,   className="metric-badge-value",
                     style={"color": val_color}),
            html.Div(unit,  className="metric-badge-unit"),
            html.Div(label, className="metric-badge-label"),
        ])

    return html.Div(className="metric-row", children=[
        _badge(f"{speedup:.1f}" if speedup else "—", "×", "GPU Speedup",
               val_color=su_color),
        _badge(f"{gpu_total:.1f}" if gpu_total else "—", "ms", "GPU Total"),
        _badge(f"{cpu_total:.1f}", "ms", "CPU Total"),
        _badge(str(len(steps)), "ops", "Transforms"),
        build_fidelity_badge(data_fidelity),
    ])


def build_fidelity_badge(level: str) -> html.Span:
    colors = {"full": "#22c55e", "demo": "#f59e0b", "synthetic": "#f97316"}
    labels = {"full": "Full WSI", "demo": "Demo Data", "synthetic": "Synthetic"}
    color  = colors.get(level, AMD_GRAY_L)
    label  = labels.get(level, level)
    return html.Span(
        f"⬤ {label}",
        style={"fontSize": "0.72rem", "color": color, "fontWeight": "700",
               "padding": "2px 8px", "border": f"1px solid {color}",
               "borderRadius": "4px", "alignSelf": "center"},
    )


def build_thumbnail_strip(tile_orig: list, steps: list) -> html.Div:
    """Horizontal scrolling strip: original tile → output of each transform."""
    if not tile_orig:
        return html.Div()

    cards = [_tile_img_component(tile_orig, "Original", height="140px")]
    for step in steps:
        if step.get("output_img"):
            cards.append(
                _tile_img_component(step["output_img"], step["label"], height="140px")
            )

    return html.Div(
        style={
            "display": "flex",
            "gap": "12px",
            "overflowX": "auto",
            "padding": "8px 4px",
            "background": AMD_DARK_3,
            "borderRadius": "6px",
            "border": f"1px solid {AMD_BORDER}",
        },
        children=cards,
    )


def build_batch_throughput_chart(data: dict) -> html.Div:
    """
    Throughput (tiles/second) vs batch size — CPU vs GPU bars, with the GPU:CPU
    speedup as a line on a secondary axis (it rises as the batch amortises GPU
    overhead), plus a projected whole-slide time callout.
    """
    bs      = [str(b) for b in data.get("batch_sizes", [])]
    cpu_tps = data.get("cpu_tiles_per_s", [])
    gpu_tps = data.get("gpu_tiles_per_s", [])
    speedup = data.get("speedup", [])
    has_gpu = data.get("has_gpu", False)

    fig = go.Figure()
    fig.add_bar(
        name="CPU (NumPy/SciPy)", x=bs, y=cpu_tps, marker_color=AMD_DARK_4,
        text=[f"{v:.0f}" for v in cpu_tps], textposition="auto",
    )
    if has_gpu:
        gclean = [v if v is not None else 0 for v in gpu_tps]
        fig.add_bar(
            name="GPU (AMD ROCm)", x=bs, y=gclean, marker_color=AMD_TEAL,
            text=[f"{v:.0f}" if v else "—" for v in gpu_tps], textposition="auto",
        )
        fig.add_scatter(
            name="GPU speedup", x=bs, y=[s if s is not None else 0 for s in speedup],
            yaxis="y2", mode="lines+markers+text",
            line=dict(color=AMD_TEAL, width=2), marker=dict(size=7, color=AMD_TEAL),
            text=[f"{s:.1f}×" if s else "" for s in speedup],
            textposition="top center", textfont=dict(color=AMD_TEAL, size=10),
        )
    fig.update_layout(
        **{k: v for k, v in _BG.items() if k != "margin"},
        margin=dict(l=52, r=52, t=52, b=36),
        title=dict(text="Transform throughput scales with batch size (grayscale → Sobel)",
                   font=dict(size=12), x=0, y=1.0, yanchor="top"),
        barmode="group",
        xaxis_title="Batch size (tiles)",
        yaxis=dict(title="tiles / second", gridcolor="#333"),
        yaxis2=dict(title="GPU speedup (×)", overlaying="y", side="right",
                    showgrid=False, color=AMD_TEAL, rangemode="tozero"),
        legend=dict(orientation="h", yanchor="top", y=0.98, xanchor="left", x=0,
                    font=dict(size=9)),
        height=300,
    )
    graph = dcc.Graph(figure=fig, config=_PLOT_CFG)

    # Whole-slide projection callout
    proj = None
    st, gs, cs = data.get("slide_tiles"), data.get("gpu_slide_s"), data.get("cpu_slide_s")
    if st and gs and cs:
        def _fmt(s):
            return f"{s/60:.1f} min" if s >= 90 else f"{s:.1f} s"
        proj = html.Div(
            style={"marginTop": "10px", "padding": "10px 14px", "background": AMD_DARK_3,
                   "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
                   "fontSize": "0.78rem", "color": AMD_OFF_WHITE},
            children=[
                html.Span("Projected full-slide edge pass ", style={"color": AMD_GRAY_L}),
                html.Span(f"(~{st:,} tiles @ {data.get('tile_px')}²): "),
                html.Span("GPU ", style={"color": AMD_GRAY_L}),
                html.Span(_fmt(gs), style={"color": AMD_TEAL, "fontWeight": "700"}),
                html.Span("  vs  CPU ", style={"color": AMD_GRAY_L}),
                html.Span(_fmt(cs), style={"fontWeight": "700"}),
                html.Span(f"   ({cs/gs:.1f}× faster)", style={"color": AMD_TEAL,
                          "fontWeight": "700"}),
            ],
        )
    return html.Div([graph] + ([proj] if proj is not None else []))


def build_albumentations_chart(data: dict) -> dcc.Graph:
    """
    Grouped horizontal bar: CPU (Albumentations) vs GPU (hipCIM) per augmentation op.
    Speedup annotations shown for every op (green if GPU wins, red if CPU wins).
    """
    ops      = data.get("ops", [])
    has_gpu  = data.get("has_gpu", False)
    tile_px  = data.get("tile_px", 256)
    n_reps   = data.get("n_reps", 1)
    labels   = [o["label"] for o in ops]
    cpu_ms   = [o["cpu_ms"] for o in ops]
    gpu_ms   = [o["gpu_ms"] if o["gpu_ms"] is not None else 0 for o in ops]

    fig = go.Figure()
    fig.add_bar(
        name="CPU (Albumentations)",
        x=cpu_ms, y=labels,
        orientation="h",
        marker_color=AMD_DARK_4,
        text=[f"{v:.2f} ms" for v in cpu_ms],
        textposition="auto",
    )
    if has_gpu:
        fig.add_bar(
            name="GPU (hipCIM / AMD ROCm)",
            x=gpu_ms, y=labels,
            orientation="h",
            marker_color=AMD_TEAL,
            text=[f"{v:.2f} ms" if v else "—" for v in gpu_ms],
            textposition="auto",
        )

    # Speedup annotations — shown for every op; green = GPU wins, red = CPU wins
    annotations = []
    for i, op in enumerate(ops):
        cpu_t = op["cpu_ms"]
        gpu_t = op["gpu_ms"]
        if gpu_t and gpu_t > 0 and cpu_t > 0:
            su = cpu_t / gpu_t
            color = GPU_ACTIVE if su >= 1.0 else "#ef4444"
            max_t = max(cpu_t, gpu_t)
            annotations.append(dict(
                x=max_t, y=i,
                text=f"  {su:.1f}×",
                showarrow=False,
                font=dict(color=color, size=10, family="monospace"),
                xanchor="left",
            ))

    subtitle = f"{tile_px}px tile · {n_reps} rep{'s' if n_reps != 1 else ''} · avg per image"
    fig.update_layout(
        **_BG,
        title=dict(text=subtitle, font=dict(size=10, color=AMD_GRAY_L), x=0),
        barmode="group",
        xaxis_title="Time per image (ms)",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=annotations,
        height=max(180, 44 * len(ops) + 100),
    )
    return dcc.Graph(figure=fig, config=_PLOT_CFG)


def build_tile_grid_figure(tile_orig: list, grid_n: int = 4) -> dcc.Graph:
    """Show a tile as a Plotly image with a configurable N×N grid overlay."""
    import numpy as np

    arr = np.array(tile_orig, dtype=np.uint8)
    H, W = arr.shape[:2]
    cell_h, cell_w = H / grid_n, W / grid_n

    fig = go.Figure(go.Image(z=arr))

    # Grid lines
    shapes = []
    for i in range(1, grid_n):
        # horizontal
        shapes.append(dict(type="line", x0=0, x1=W, y0=i * cell_h, y1=i * cell_h,
                           line=dict(color=AMD_TEAL, width=1, dash="dot")))
        # vertical
        shapes.append(dict(type="line", x0=i * cell_w, x1=i * cell_w, y0=0, y1=H,
                           line=dict(color=AMD_TEAL, width=1, dash="dot")))

    fig.update_layout(
        **{k: v for k, v in _BG.items() if k != "margin"},
        shapes=shapes,
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, scaleanchor="x"),
        margin=dict(l=4, r=4, t=4, b=4),
        height=260,
    )
    return dcc.Graph(figure=fig, config={**_PLOT_CFG, "staticPlot": True})


def build_wsi_info_row(meta: dict) -> html.Div:
    """Compact key-value row showing WSI metadata under the Summary section."""
    if not meta:
        return html.Div()

    def _fmt_dim(w, h):
        if w and h:
            mp = round(w * h / 1e6, 1)
            return f"{w:,} × {h:,} px  ({mp} MP)"
        return "—"

    def _kv(label: str, value: str) -> html.Span:
        return html.Span([
            html.Span(label + ": ", style={"color": AMD_GRAY_L, "fontSize": "0.68rem"}),
            html.Span(value,        style={"color": AMD_OFF_WHITE, "fontSize": "0.68rem",
                                           "fontWeight": "600", "marginRight": "16px"}),
        ])

    items = [
        _kv("File",    meta.get("name", "—")),
        _kv("Size",    f"{meta['file_size_mb']} MB" if meta.get("file_size_mb") else "—"),
        _kv("Format",  meta.get("format", "—")),
        _kv("Dims",    _fmt_dim(meta.get("width"), meta.get("height"))),
        _kv("Levels",  str(meta["levels"]) if meta.get("levels") else "—"),
    ]
    if meta.get("mpp"):
        items.append(_kv("MPP", f"{meta['mpp']} µm/px"))
    if meta.get("tile_width") and meta.get("tile_height"):
        items.append(_kv("Tile", f"{meta['tile_width']}×{meta['tile_height']}"))

    return html.Div(
        style={
            "display": "flex", "flexWrap": "wrap", "gap": "2px 0",
            "padding": "6px 10px",
            "background": AMD_DARK_3,
            "borderRadius": "4px",
            "border": f"1px solid {AMD_BORDER}",
            "marginTop": "8px",
        },
        children=items,
    )
