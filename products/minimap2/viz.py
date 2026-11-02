# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
minimap2 visualisation builders.

All functions return Dash component trees or Plotly figures.
None of them perform I/O — data is passed in as arguments.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import dcc, html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_DARK_4,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_WHITE, AMD_OFF_WHITE,
    GPU_ACTIVE, GPU_WARN,
)
from components.benchmark_card import build_hero_speedup, build_hero_row

# ── Reference data ────────────────────────────────────────────────────────────
_REF_PATH = Path(__file__).parent / "reference_benchmarks.json"
_REF: dict = json.loads(_REF_PATH.read_text()) if _REF_PATH.exists() else {}


def _gpu_short_name() -> str:
    """Read the first GPU's marketing name from the sidebar polling cache."""
    try:
        from components.gpu_sidebar import _CACHE, _CACHE_LOCK
        with _CACHE_LOCK:
            devices = list(_CACHE.get("devices") or [])
        return devices[0].get("name", "AMD Instinct") if devices else "AMD Instinct"
    except Exception:
        return "AMD Instinct"


def get_reference(mode: str) -> dict:
    return _REF.get(mode, {})


# ── Dataset key → short human label ──────────────────────────────────────────
_DATASET_LABELS: dict[str, str] = {
    "preset_data_1pct":  "1% subset (HPRC)",
    "preset_data":       "Full dataset (HPRC)",
    "intermediate_hifi": "HG002 chr20 — PacBio HiFi",
    "intermediate_ont":  "HG002 chr22 — Nanopore R10",
    "ecoli_hifi":        "E. coli K-12 — PacBio HiFi (ENA)",
    "ecoli_pb":          "E. coli K-12 — PacBio CLR (ENA)",
    "yeast_ont":         "Yeast S288C — Nanopore (ENA)",
    "synthetic":         "Synthetic (illustrative)",
    "auto":              "auto-selected dataset",
}

def dataset_label(key: str) -> str:
    return _DATASET_LABELS.get(key or "auto", key or "—")


# ── Shared Plotly layout defaults ─────────────────────────────────────────────
def _dark_layout(**kwargs) -> dict:
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=AMD_DARK_3,
        font=dict(family="Inter, Helvetica Neue, Arial", color=AMD_GRAY_L, size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        showlegend=False,
    )
    base.update(kwargs)
    return base


def _light_layout(**kwargs) -> dict:
    base = dict(
        paper_bgcolor=AMD_WHITE,
        plot_bgcolor=AMD_OFF_WHITE,
        font=dict(family="Inter, Helvetica Neue, Arial", color=AMD_DARK, size=11),
        margin=dict(l=48, r=16, t=36, b=40),
        showlegend=True,
    )
    base.update(kwargs)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# 2b — Algorithm explainer cards
# ─────────────────────────────────────────────────────────────────────────────

def _seed_data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray]:
    """Generate synthetic seed anchor data for one read vs one reference window."""
    # Winning chain: ~55 anchors along y ≈ 0.97x + 1800 (read aligns w/ slight indels)
    cx = np.sort(rng.uniform(300, 9700, 55)).astype(int)
    cy = np.clip((0.97 * cx + 1800 + rng.normal(0, 60, 55)).astype(int), 0, 11000)
    # Noise anchors: scattered over the full window
    nx = rng.integers(0, 10000, 45)
    ny = rng.integers(0, 11500, 45)
    return cx, cy, nx, ny


def build_seeding_figure() -> go.Figure:
    """Card 1: all seed anchors — no chain selected yet."""
    rng = np.random.default_rng(7)
    cx, cy, nx, ny = _seed_data(rng)

    fig = go.Figure()
    # Noise seeds
    fig.add_trace(go.Scatter(
        x=nx, y=ny, mode="markers",
        marker=dict(size=4, color=AMD_GRAY, opacity=0.45),
        hovertemplate="seed (%{x}, %{y})<extra>noise</extra>",
    ))
    # Chain seeds (shown as same color — no chain revealed yet)
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode="markers",
        marker=dict(size=4, color=AMD_GRAY, opacity=0.45),
        hovertemplate="seed (%{x}, %{y})<extra></extra>",
    ))
    fig.update_layout(
        **_dark_layout(
            height=200,
            xaxis=dict(visible=False, range=[-200, 10200]),
            yaxis=dict(visible=False, range=[-200, 11700]),
        )
    )
    return fig


def build_chaining_figure(show_chain_only: bool = False) -> go.Figure:
    """Card 2: seed anchors with the winning chain highlighted in AMD red."""
    rng = np.random.default_rng(7)
    cx, cy, nx, ny = _seed_data(rng)

    fig = go.Figure()

    if not show_chain_only:
        # Noise anchors (muted)
        fig.add_trace(go.Scatter(
            x=nx, y=ny, mode="markers",
            marker=dict(size=4, color=AMD_GRAY, opacity=0.25),
            hovertemplate="noise seed<extra></extra>",
        ))

    # Chain line — connecting sorted chain anchors
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode="lines",
        line=dict(color=AMD_RED, width=1.2, dash="dot"),
        opacity=0.5,
        hoverinfo="skip",
    ))
    # Chain anchor dots
    fig.add_trace(go.Scatter(
        x=cx, y=cy, mode="markers",
        marker=dict(size=5, color=AMD_RED, opacity=0.9,
                    line=dict(width=0.5, color="#FF6666")),
        hovertemplate="chain anchor (%{x}, %{y})<extra></extra>",
    ))

    fig.update_layout(
        **_dark_layout(
            height=200,
            xaxis=dict(visible=False, range=[-200, 10200]),
            yaxis=dict(visible=False, range=[-200, 11700]),
        )
    )
    return fig


def build_alignment_figure() -> go.Figure:
    """Card 3: schematic CIGAR alignment view (reference bar + read segments)."""
    # CIGAR blocks for an illustrative alignment
    # Format: (start, end, type)  — type: M=match, X=mismatch, D=deletion, I=insertion
    ref_len = 1000
    blocks = [
        (0,   180, "M"),
        (180, 230, "M"),   # small gap in read (deletion) at ~215
        (230, 570, "M"),
        (570, 620, "X"),
        (620, 820, "M"),
        (820, 850, "I"),   # insertion in read
        (850, 1000, "M"),
    ]
    colors = {"M": GPU_ACTIVE, "X": GPU_WARN, "D": AMD_GRAY, "I": "#9C27B0"}
    labels = {"M": "Match", "X": "Mismatch", "D": "Deletion", "I": "Insertion"}

    fig = go.Figure()

    # Reference bar
    fig.add_shape(type="rect", x0=0, x1=ref_len, y0=0.72, y1=0.95,
                  fillcolor="#3A3A3A", line=dict(color=AMD_BORDER, width=1))
    fig.add_annotation(x=ref_len / 2, y=0.835, text="Reference",
                       showarrow=False, font=dict(color=AMD_GRAY_L, size=10))

    # Read alignment blocks
    seen = set()
    for x0, x1, btype in blocks:
        color = colors[btype]
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0.05, y1=0.65,
                      fillcolor=color,
                      opacity=0.85,
                      line=dict(color="rgba(0,0,0,0.2)", width=0.5))
        if btype not in seen:
            # invisible scatter point for legend
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(size=10, color=color, symbol="square"),
                name=labels[btype],
                showlegend=True,
            ))
            seen.add(btype)

    # Connector lines for deletion gaps (visual gap in read bar)
    # The gap between 180–230 is simply the read being narrower there
    fig.add_shape(type="line", x0=180, x1=230, y0=0.35, y1=0.35,
                  line=dict(color=AMD_GRAY, width=1, dash="dash"))

    fig.update_layout(
        **_dark_layout(
            height=200,
            showlegend=True,
            legend=dict(
                orientation="h", x=0, y=-0.02,
                font=dict(size=9, color=AMD_GRAY_L),
                bgcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=8, r=8, t=28, b=36),
            xaxis=dict(visible=False, range=[-30, 1030]),
            yaxis=dict(visible=False, range=[-0.1, 1.1]),
        )
    )
    return fig


def build_explainer_cards(chain_only: bool = False) -> html.Div:
    """Three side-by-side algorithm explainer cards (always visible, no run needed)."""
    card_style = {
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "14px",
        "flex": "1",
        "minWidth": "0",
    }
    eyebrow_style = {
        "color": AMD_RED,
        "fontSize": "0.6rem",
        "fontWeight": "700",
        "letterSpacing": "0.12em",
        "textTransform": "uppercase",
        "marginBottom": "4px",
    }
    title_style = {
        "color": AMD_WHITE,
        "fontSize": "0.82rem",
        "fontWeight": "700",
        "marginBottom": "2px",
    }
    caption_style = {
        "color": AMD_GRAY_L,
        "fontSize": "0.7rem",
        "lineHeight": "1.45",
        "marginTop": "6px",
    }
    gpu_chip_style = {
        "display": "inline-block",
        "backgroundColor": f"rgba(237,28,36,0.15)",
        "border": f"1px solid {AMD_RED}",
        "color": AMD_RED,
        "fontSize": "0.6rem",
        "fontWeight": "700",
        "padding": "1px 7px",
        "borderRadius": "2px",
        "marginTop": "6px",
        "letterSpacing": "0.06em",
    }

    graph_cfg = {"displayModeBar": False, "staticPlot": True}

    return html.Div([
        html.Div("How minimap2 GPU Chaining Works", style={
            "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
            "letterSpacing": "0.1em", "textTransform": "uppercase",
            "marginBottom": "10px", "paddingBottom": "8px",
            "borderBottom": f"1px solid {AMD_BORDER}",
        }),
        html.Div(style={"display": "flex", "gap": "12px"}, children=[

            # Card 1 — Seeding
            html.Div(style=card_style, children=[
                html.Div("Stage 1", style=eyebrow_style),
                html.Div("Seeding", style=title_style),
                dcc.Graph(figure=build_seeding_figure(), config=graph_cfg,
                          style={"height": "200px"}),
                html.Div([
                    "k-mer seeds — exact short matches between the read and reference. "
                    "Thousands of candidate anchors are found across all reads ",
                    html.Strong("simultaneously on the GPU.", style={"color": AMD_GRAY_L}),
                ], style=caption_style),
            ]),

            # Card 2 — Chaining
            html.Div(style=card_style, children=[
                html.Div("Stage 2  ·  GPU Accelerated", style={**eyebrow_style, "color": AMD_RED}),
                html.Div("Chaining", style=title_style),
                dcc.Graph(
                    id="minimap2-chain-card-graph",
                    figure=build_chaining_figure(chain_only),
                    config=graph_cfg,
                    style={"height": "200px"},
                ),
                html.Div([
                    "Dynamic programming selects the best collinear chain of anchors "
                    "(shown in red). Noise anchors are discarded. ",
                    html.Strong("This DP step is what the GPU accelerates — ",
                                style={"color": AMD_WHITE}),
                    html.Strong("2.2–3.3× faster on MI300X.", style={"color": AMD_RED}),
                ], style=caption_style),
                html.Div(style={"marginTop": "8px"}, children=[
                    html.Button(
                        "Show: All seeds" if chain_only else "Show: Chain only",
                        id="minimap2-chain-card-toggle",
                        n_clicks=0,
                        style={
                            "background": "transparent",
                            "border": f"1px solid {AMD_BORDER}",
                            "color": AMD_GRAY_L,
                            "fontSize": "0.68rem",
                            "padding": "3px 10px",
                            "borderRadius": "2px",
                            "cursor": "pointer",
                        },
                    ),
                ]),
                html.Span("GPU Chaining", style=gpu_chip_style),
            ]),

            # Card 3 — Alignment
            html.Div(style=card_style, children=[
                html.Div("Stage 3  ·  GPU Preview", style={**eyebrow_style, "color": GPU_WARN}),
                html.Div("Alignment", style=title_style),
                dcc.Graph(figure=build_alignment_figure(), config=graph_cfg,
                          style={"height": "200px"}),
                html.Div([
                    "Base-level alignment within each chained region, producing CIGAR strings "
                    "and a PAF/SAM output. ",
                    html.Strong("GPU alignment (--gpu-align) is available for evaluation — ",
                                style={"color": AMD_GRAY_L}),
                    "pre-release quality. See speedup comparison below.",
                ], style=caption_style),
                html.Span("GPU Align (Preview)", style={**gpu_chip_style,
                          "borderColor": GPU_WARN, "color": GPU_WARN,
                          "backgroundColor": "rgba(255,179,0,0.12)"}),
            ]),

        ]),
    ], style={"marginBottom": "20px"})


# ─────────────────────────────────────────────────────────────────────────────
# 2c — Chain dot plot
# ─────────────────────────────────────────────────────────────────────────────

def _synthetic_dotplot_data(mode: str, n_points: int = 600) -> dict:
    """
    Generate statistically representative dot-plot data for a given mode.
    Used when no live PAF data is available.
    Returns {x, y, chain_id, mapq} arrays.
    """
    rng = np.random.default_rng({"map-ont": 11, "map-hifi": 22, "map-pb": 33}.get(mode, 0))

    # Simulate reads aligning to 5 different positions on chr1
    clusters = [
        (8_000_000,  8_500_000, 0.97, n_points // 5),   # dense cluster
        (22_000_000, 22_700_000, 0.98, n_points // 5),
        (45_000_000, 45_900_000, 0.99, n_points // 5),
        (71_000_000, 72_100_000, 0.96, n_points // 6),
        (95_000_000, 96_200_000, 0.97, n_points // 6),
    ]

    xs, ys, chains, mapqs = [], [], [], []
    for i, (ref_start, ref_end, slope, n) in enumerate(clusters):
        rx = np.sort(rng.uniform(ref_start, ref_end, n))
        # query position follows reference with slight slope difference (indels)
        ry = ref_start + slope * (rx - ref_start) + rng.normal(0, 1500, n)
        xs.append(rx)
        ys.append(ry)
        chains.append(np.full(n, i))
        mapq = 60 if mode == "map-hifi" else rng.integers(30, 61, n)
        mapqs.append(np.full(n, mapq) if np.isscalar(mapq) else mapq)

    # Add a few noise points (secondary / random alignments)
    n_noise = max(30, n_points // 8)
    xs.append(rng.uniform(1_000_000, 100_000_000, n_noise))
    ys.append(rng.uniform(0, 80_000_000, n_noise))
    chains.append(np.full(n_noise, -1))   # chain_id -1 = noise
    mapqs.append(rng.integers(0, 15, n_noise))

    return {
        "x":        np.concatenate(xs),
        "y":        np.concatenate(ys),
        "chain_id": np.concatenate(chains),
        "mapq":     np.concatenate(mapqs),
    }


_CHAIN_PALETTE = [AMD_RED, "#F5821E", "#F9A825", GPU_ACTIVE, "#7B61FF", "#26C6DA"]


def build_chain_dotplot(
    mode: str,
    chains_only: bool = False,
    live_data: dict | None = None,
    is_reference: bool = True,
) -> go.Figure:
    """
    Scatter plot of seed anchors / alignment start positions.
    x = reference (target) start, y = query start, color = chain group.
    """
    data = live_data if (live_data and "x" in live_data) else _synthetic_dotplot_data(mode)
    x      = np.asarray(data["x"])
    y      = np.asarray(data["y"])
    chain  = np.asarray(data["chain_id"])
    mapq   = np.asarray(data.get("mapq", np.zeros(len(x))))

    # Down-sample to 5000 points for rendering performance
    total = len(x)
    if total > 5000:
        idx = np.random.default_rng(42).choice(total, 5000, replace=False)
        x, y, chain, mapq = x[idx], y[idx], chain[idx], mapq[idx]
        sampled_note = f"displaying 5,000 of {total:,} anchors"
    else:
        sampled_note = f"{total:,} anchors"

    if chains_only:
        mask = chain >= 0
        x, y, chain, mapq = x[mask], y[mask], chain[mask], mapq[mask]

    fig = go.Figure()

    # Noise anchors (chain_id == -1)
    noise_mask = chain == -1
    if np.any(noise_mask) and not chains_only:
        fig.add_trace(go.Scatter(
            x=x[noise_mask], y=y[noise_mask], mode="markers",
            marker=dict(size=3, color=AMD_GRAY, opacity=0.3),
            name="Noise / secondary",
            hovertemplate="pos (%{x:,.0f}, %{y:,.0f})<extra>noise</extra>",
        ))

    # One trace per chain, coloured distinctly
    for i, color in enumerate(_CHAIN_PALETTE):
        mask = chain == i
        if not np.any(mask):
            continue
        fig.add_trace(go.Scatter(
            x=x[mask], y=y[mask], mode="markers",
            marker=dict(size=4, color=color, opacity=0.75),
            name=f"Chain {i + 1}",
            hovertemplate="ref %{x:,.0f} · read %{y:,.0f}<extra>chain " + str(i + 1) + "</extra>",
        ))

    ref_label = {"map-ont": "GRCh38 chr1 (Nanopore)",
                 "map-hifi": "GRCh38 chr1 (HiFi)",
                 "map-pb": "GRCh38 chr1 (CLR)"}.get(mode, mode)

    watermark = "Reference CI data — run setup_data.py for live alignment" if is_reference else ""

    fig.update_layout(
        **_dark_layout(
            height=320,
            showlegend=True,
            legend=dict(
                orientation="v", x=1.01, y=1,
                font=dict(size=9, color=AMD_GRAY_L),
                bgcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=64, r=120, t=36, b=56),
            xaxis=dict(
                title=dict(text=f"Reference position — {ref_label}", font=dict(size=10)),
                tickformat=",.0f", gridcolor=AMD_DARK_4, color=AMD_GRAY_L,
                tickfont=dict(size=9),
            ),
            yaxis=dict(
                title=dict(text="Read position (bp)", font=dict(size=10)),
                tickformat=",.0f", gridcolor=AMD_DARK_4, color=AMD_GRAY_L,
                tickfont=dict(size=9),
            ),
            annotations=[
                dict(text=sampled_note, xref="paper", yref="paper",
                     x=0, y=-0.14, showarrow=False,
                     font=dict(size=8, color=AMD_GRAY), xanchor="left"),
                dict(text=watermark, xref="paper", yref="paper",
                     x=1, y=-0.14, showarrow=False,
                     font=dict(size=8, color=AMD_GRAY, style="italic"), xanchor="right"),
            ],
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2d — Alignment identity histogram
# ─────────────────────────────────────────────────────────────────────────────

def _synthetic_identity_data(mode: str, n: int = 800) -> np.ndarray:
    """Generate a realistic identity distribution for the given sequencing mode."""
    rng = np.random.default_rng({"map-ont": 13, "map-hifi": 24, "map-pb": 35}.get(mode, 0))
    if mode == "map-hifi":
        # HiFi: very tight, >99.5%
        vals = rng.normal(loc=99.65, scale=0.18, size=n)
    elif mode == "map-pb":
        # CLR: broader, lower
        vals = rng.normal(loc=88.5, scale=3.2, size=n)
    else:
        # ONT sup basecalling: centred ~94-95%, small left tail
        core = rng.normal(loc=95.1, scale=1.8, size=int(n * 0.88))
        tail = rng.normal(loc=89.0, scale=2.5, size=int(n * 0.12))
        vals = np.concatenate([core, tail])
    return np.clip(vals, 70, 100)


def build_identity_histogram(
    mode: str,
    live_data: dict | None = None,
    is_reference: bool = True,
) -> go.Figure:
    """Histogram of per-read alignment identity (%)."""
    if live_data and "identities" in live_data:
        identities = np.asarray(live_data["identities"])
        n_reads = len(identities)
    else:
        ref = get_reference(mode)
        n_reads = ref.get("n_aligned") or 800
        identities = _synthetic_identity_data(mode, min(n_reads, 1200))

    if len(identities) == 0:
        identities = _synthetic_identity_data(mode, 800)

    mean_id = float(np.mean(identities))
    sd_id   = float(np.std(identities))
    pct_90  = float(np.mean(identities >= 90) * 100)

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=identities,
        nbinsx=40,
        marker=dict(color=AMD_RED, opacity=0.85, line=dict(color=AMD_DARK_2, width=0.5)),
        name="Reads",
        hovertemplate="%{y} reads at %{x:.1f}%<extra></extra>",
    ))

    # Mean ± 1 SD overlay
    for val, label, dash in [
        (mean_id, f"Mean {mean_id:.1f}%", "solid"),
        (mean_id - sd_id, f"−1σ {mean_id - sd_id:.1f}%", "dash"),
        (mean_id + sd_id, f"+1σ {mean_id + sd_id:.1f}%", "dash"),
    ]:
        fig.add_vline(x=val, line=dict(color=AMD_GRAY_L, width=1, dash=dash),
                      annotation_text=label,
                      annotation_font=dict(size=8, color=AMD_GRAY_L),
                      annotation_position="top right" if "σ" not in label else "top left")

    watermark = "Reference CI data" if is_reference else ""

    fig.update_layout(
        **_dark_layout(
            height=320,
            showlegend=False,
            margin=dict(l=52, r=16, t=36, b=48),
            xaxis=dict(
                title=dict(text="Alignment identity (%)", font=dict(size=10)),
                gridcolor=AMD_DARK_4, color=AMD_GRAY_L, tickfont=dict(size=9),
                range=[max(70, mean_id - 4 * sd_id - 1), 100.5],
            ),
            yaxis=dict(
                title=dict(text="Read count", font=dict(size=10)),
                gridcolor=AMD_DARK_4, color=AMD_GRAY_L, tickfont=dict(size=9),
            ),
            annotations=[
                dict(
                    text=f"n = {n_reads:,}  ·  ≥ 90%: {pct_90:.1f}%  {watermark}",
                    xref="paper", yref="paper", x=0, y=-0.15,
                    showarrow=False, font=dict(size=8, color=AMD_GRAY, style="italic"),
                    xanchor="left",
                ),
            ],
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2f — Benchmark results charts
# ─────────────────────────────────────────────────────────────────────────────

def build_timing_bars(mode: str, results: dict | None = None) -> go.Figure:
    """
    Horizontal bar chart: CPU wall time (gray) vs GPU-chain wall time (AMD red).
    results = {"cpu_s": float, "gpu_s": float} from live run, or None for reference.
    """
    ref = get_reference(mode)
    if results:
        cpu_s = results.get("cpu_s", ref.get("cpu_3t_s"))
        gpu_s = results.get("gpu_s", ref.get("gpu_chain_s"))
        source_label = "Live run"
    else:
        cpu_s = ref.get("cpu_3t_s")
        gpu_s = ref.get("gpu_chain_s")
        source_label = "Reference CI"

    if cpu_s is None:
        return _no_data_figure("No benchmark data for this mode yet")

    speedup = cpu_s / gpu_s if gpu_s else None
    if speedup and speedup >= 1.0:
        badge = f"  {speedup:.2f}× faster"
    elif speedup:
        badge = f"  {speedup:.2f}× (slower)"
    else:
        badge = ""

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=["CPU (3 threads)", f"GPU chain{badge}"],
        x=[cpu_s, gpu_s],
        orientation="h",
        marker=dict(color=[AMD_GRAY, AMD_RED]),
        text=[f"{cpu_s:.1f} s", f"{gpu_s:.1f} s"],
        textposition="outside",
        textfont=dict(color=AMD_WHITE, size=11),
        hovertemplate="%{y}: %{x:.2f} s<extra></extra>",
    ))
    fig.update_layout(
        **_light_layout(
            height=160,
            showlegend=False,
            margin=dict(l=120, r=80, t=28, b=32),
            xaxis=dict(title="Wall time (s)", gridcolor="#E8E8E8"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            annotations=[
                dict(text=f"Source: {source_label} · {ref.get('dataset', '')}",
                     xref="paper", yref="paper", x=0, y=-0.22,
                     showarrow=False, font=dict(size=8, color=AMD_GRAY), xanchor="left"),
            ],
        )
    )
    return fig


def build_stage_breakdown(mode: str, results: dict | None = None) -> go.Figure:
    """
    Grouped bar chart: Seed / Chain / Align times for CPU and GPU-chain.
    """
    ref = get_reference(mode)
    if results and "stage_cpu_s" in results:
        cpu_stages = results["stage_cpu_s"]
        # Only show GPU stage bars when GPU chain was actually run
        gpu_stages = results.get("stage_gpu_s") or {}
        source_label = "Live run"
    else:
        cpu_stages = ref.get("stage_cpu_s")
        gpu_stages = ref.get("stage_gpu_s") or {}
        source_label = "Reference CI"

    if not cpu_stages:
        return _no_data_figure("Stage breakdown not available for this mode")

    stages = ["Seed", "Chain", "Align"]
    cpu_vals = [cpu_stages.get(k.lower(), 0) for k in stages]
    gpu_vals = [gpu_stages.get(k.lower(), 0) for k in stages]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="CPU (3 threads)", x=stages, y=cpu_vals,
        marker_color=AMD_GRAY,
        text=[f"{v:.1f}s" for v in cpu_vals], textposition="outside",
        hovertemplate="%{x}: %{y:.2f} s (CPU)<extra></extra>",
    ))
    if any(v > 0 for v in gpu_vals):
        fig.add_trace(go.Bar(
            name="GPU chain", x=stages, y=gpu_vals,
            marker_color=AMD_RED,
            text=[f"{v:.1f}s" for v in gpu_vals], textposition="outside",
            hovertemplate="%{x}: %{y:.2f} s (GPU chain)<extra></extra>",
        ))

    # Annotate the Chain bar — that's where GPU wins
    chain_idx = stages.index("Chain")
    speedup = cpu_vals[chain_idx] / gpu_vals[chain_idx] if gpu_vals[chain_idx] else None
    if speedup:
        fig.add_annotation(
            x="Chain", y=max(cpu_vals[chain_idx], gpu_vals[chain_idx]) * 1.18,
            text=f"⬆ {speedup:.1f}× GPU speedup",
            showarrow=False, font=dict(size=10, color=AMD_RED, weight=700),
        )

    fig.update_layout(
        **_light_layout(
            height=260,
            barmode="group",
            legend=dict(orientation="h", y=-0.22),
            margin=dict(l=48, r=16, t=48, b=60),
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            yaxis=dict(title="Wall time (s)", gridcolor="#E8E8E8"),
            annotations=[
                dict(text=f"Source: {source_label}", xref="paper", yref="paper",
                     x=0, y=-0.28, showarrow=False,
                     font=dict(size=8, color=AMD_GRAY), xanchor="left"),
            ] + ([
                dict(x="Chain", y=max(cpu_vals[chain_idx], gpu_vals[chain_idx]) * 1.18,
                     text=f"⬆ {speedup:.1f}× GPU speedup",
                     showarrow=False, font=dict(size=10, color=AMD_RED))
            ] if speedup else []),
        )
    )
    return fig


def _no_data_figure(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color=AMD_GRAY_L))
    fig.update_layout(**_dark_layout(height=180))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Reference numbers panel
# ─────────────────────────────────────────────────────────────────────────────

def build_reference_panel(mode: str) -> html.Div:
    """Static panel showing AMD CI reference numbers for the selected mode."""
    ref = get_reference(mode)
    meta = _REF.get("_meta", {})

    if not ref or ref.get("cpu_3t_s") is None:
        return html.Div([
            html.Div("Reference CI Numbers", style={
                "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.1em", "textTransform": "uppercase",
                "marginBottom": "10px",
            }),
            html.Div("No reference data available for this mode yet.",
                     style={"color": AMD_GRAY, "fontSize": "0.78rem", "fontStyle": "italic"}),
        ])

    speedup = ref.get("speedup_x", 0)
    cpu_s   = ref.get("cpu_3t_s", 0)
    gpu_s   = ref.get("gpu_chain_s", 0)
    n_reads = ref.get("n_reads", 0)
    throughput = ref.get("throughput_reads_per_s", 0)
    mean_id = ref.get("mean_identity", 0)

    def _kv(label, value):
        return html.Div([
            html.Span(label, style={"color": AMD_GRAY, "fontSize": "0.72rem", "minWidth": "130px", "display": "inline-block"}),
            html.Span(str(value), style={"color": AMD_WHITE, "fontSize": "0.72rem",
                                          "fontFamily": "'JetBrains Mono', monospace", "fontWeight": "600"}),
        ], style={"marginBottom": "4px"})

    return html.Div([
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": "10px", "marginBottom": "10px"}, children=[
            html.Div("Reference CI Numbers", style={
                "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.1em", "textTransform": "uppercase",
            }),
            html.Span(meta.get("source", ""), style={
                "color": AMD_GRAY, "fontSize": "0.65rem", "fontStyle": "italic",
            }),
        ]),
        html.Div(style={"display": "flex", "gap": "32px", "flexWrap": "wrap"}, children=[
            html.Div([
                html.Div(f"{speedup:.2f}×", style={
                    "color": AMD_RED, "fontSize": "2rem", "fontWeight": "700",
                    "lineHeight": "1", "fontFamily": "'JetBrains Mono', monospace",
                }),
                html.Div("GPU speedup (chain)", style={"color": AMD_GRAY_L, "fontSize": "0.7rem"}),
            ]),
            html.Div([
                html.Div(f"{throughput:,}", style={
                    "color": AMD_WHITE, "fontSize": "2rem", "fontWeight": "700",
                    "lineHeight": "1", "fontFamily": "'JetBrains Mono', monospace",
                }),
                html.Div("reads / sec (GPU chain)", style={"color": AMD_GRAY_L, "fontSize": "0.7rem"}),
            ]),
            html.Div(style={"flex": "1", "minWidth": "200px"}, children=[
                _kv("CPU (3 threads)", f"{cpu_s:.1f} s"),
                _kv("GPU chain", f"{gpu_s:.1f} s"),
                _kv("Reads aligned", f"{ref.get('n_aligned', 0):,} of {n_reads:,}"),
                _kv("Mean identity", f"{mean_id:.1f} %"),
            ]),
        ]),
    ], style={
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "4px",
        "padding": "14px",
        "marginBottom": "16px",
    })


# ── Coverage pileup ───────────────────────────────────────────────────────────

def _synthetic_alignments(mode: str, n: int = 300, window: int = 10_000) -> list:
    """Generate plausible synthetic alignments for display when no live data."""
    rng = np.random.default_rng({"map-hifi": 1, "map-pb": 2}.get(mode, 0))
    read_len_mean = {"map-hifi": 15_000, "map-pb": 8_000, "map-ont": 12_000}.get(mode, 10_000)
    alns = []
    for _ in range(n):
        start  = int(rng.integers(0, window - 1000))
        length = int(rng.exponential(read_len_mean))
        length = min(length, window - start)
        strand = "+" if rng.random() < 0.5 else "-"
        alns.append((start, start + max(length, 200), strand))
    return alns


def build_live_alignment_schematic(viz: dict, max_reads: int = 40) -> go.Figure:
    """
    Mini genome-browser schematic: horizontal bars for each aligned read on the reference.
    Forward strand = AMD_RED, reverse strand = AMD_GRAY_L.
    Uses actual alignment data from viz["alignments"] when available; synthetic otherwise.
    (3e-9)
    """
    mode       = viz.get("mode", "map-ont")
    alignments = viz.get("alignments") or []
    is_synth   = not alignments

    if is_synth:
        alignments = _synthetic_alignments(mode, n=max_reads, window=30_000)

    # Cap to max_reads, sorted by start position
    alignments = sorted(alignments[:max_reads], key=lambda a: a[0])

    ref_end  = max((a[1] for a in alignments), default=10_000)
    ref_start = min((a[0] for a in alignments), default=0)
    span     = ref_end - ref_start or 1
    ref_len  = ref_end + int(span * 0.05)

    fwd_color = AMD_RED
    rev_color = "#4A90E2"   # blue for reverse strand to contrast AMD_RED

    fig = go.Figure()

    # Reference genome bar (gray backbone)
    fig.add_trace(go.Scatter(
        x=[0, ref_len], y=[0, 0],
        mode="lines",
        line=dict(color=AMD_GRAY, width=4),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_annotation(
        x=ref_len * 0.5, y=-0.25,
        text="Reference genome (chr22 window)",
        showarrow=False,
        font=dict(size=9, color=AMD_GRAY),
    )

    # Place reads in lanes to avoid vertical overlap (simple greedy packing)
    lane_ends: list[int] = []
    lanes: list[int] = []
    for (start, end, *rest) in alignments:
        strand = rest[0] if rest else "+"
        placed = False
        for i, le in enumerate(lane_ends):
            if start > le + int(span * 0.01):
                lane_ends[i] = end
                lanes.append(i + 1)
                placed = True
                break
        if not placed:
            lane_ends.append(end)
            lanes.append(len(lane_ends))

    max_lane = max(lanes) if lanes else 1
    y_scale  = 1.2 / max(max_lane, 1)

    for (aln, lane) in zip(alignments, lanes):
        start, end = aln[0], aln[1]
        strand = aln[2] if len(aln) > 2 else "+"
        y = lane * y_scale
        color = fwd_color if strand == "+" else rev_color
        read_kb = (end - start) / 1000
        fig.add_trace(go.Scatter(
            x=[start, end, end, start, start],
            y=[y - y_scale * 0.35, y - y_scale * 0.35,
               y + y_scale * 0.35, y + y_scale * 0.35,
               y - y_scale * 0.35],
            fill="toself",
            fillcolor=color,
            line=dict(color=color, width=0.5),
            opacity=0.75,
            mode="lines",
            hovertemplate=(
                f"Start: {start:,}<br>End: {end:,}<br>"
                f"Length: {read_kb:.1f} kb<br>Strand: {strand}<extra></extra>"
            ),
            showlegend=False,
        ))

    # Legend
    for label, color in [("Forward strand", fwd_color), ("Reverse strand", rev_color)]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(color=color, size=10, symbol="square"),
            name=label, showlegend=True,
        ))

    src_note = " (synthetic)" if is_synth else ""
    _axis_base = dict(showgrid=True, gridcolor=AMD_BORDER, zeroline=False, color=AMD_GRAY_L)
    fig.update_layout(
        **_dark_layout(
            height=220,
            showlegend=True,
            title=dict(
                text=f"Read alignment schematic{src_note} — {len(alignments)} reads",
                font=dict(size=11, color=AMD_GRAY_L),
            ),
            xaxis=dict(
                title="Reference position (bp)", **_axis_base,
                tickformat=",d",
            ),
            yaxis=dict(
                visible=False, range=[-0.5, (max_lane + 1) * y_scale + 0.2],
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                        xanchor="right", x=1,
                        font=dict(size=9, color=AMD_GRAY_L)),
            hovermode="closest",
            margin=dict(l=48, r=16, t=36, b=40),
        )
    )
    return fig


def build_speedup_ladder(mode: str, results: dict | None = None) -> go.Figure:
    """
    Grouped bar chart comparing speedup across GPU modes (GPU_CHAIN, GPU_ALIGN)
    relative to the CPU baseline. Uses reference CI numbers when no live data.
    """
    ref = get_reference(mode)
    cpu_s = None
    chain_s = align_s = None
    is_ref = True

    if results:
        cpu_s   = results.get("cpu_s") or ref.get("cpu_3t_s")
        chain_s = results.get("gpu_chain_s")   # only from live run, no ref fallback
        align_s = results.get("gpu_align_s")   # only from live run, no ref fallback
        both_s  = results.get("gpu_both_s")
        if results.get("cpu_s") or results.get("gpu_chain_s"):
            is_ref = False
    else:
        cpu_s   = ref.get("cpu_3t_s")
        chain_s = ref.get("gpu_chain_s")
        align_s = ref.get("gpu_align_s")
        both_s  = None

    if cpu_s is None:
        return _no_data_figure("No reference data for this mode")

    bars = []
    if chain_s:
        bars.append(("GPU Chain\n(--gpu-chain)", cpu_s / chain_s, AMD_RED))
    if align_s:
        bars.append(("GPU Align\n(--gpu-align)", cpu_s / align_s, GPU_WARN))
    if both_s:
        bars.append(("GPU Both\n(--gpu-chain\n--gpu-align)", cpu_s / both_s, GPU_ACTIVE))

    if not bars:
        if results:  # live mode — GPU stages haven't run yet
            return _no_data_figure("Run GPU stages above to see speedup")
        return _no_data_figure("No GPU data available")

    labels  = [b[0] for b in bars]
    speedups = [b[1] for b in bars]
    colors  = [b[2] for b in bars]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels,
        y=speedups,
        marker=dict(color=colors),
        text=[f"{s:.2f}×" for s in speedups],
        textposition="outside",
        textfont=dict(color=AMD_WHITE, size=13, family="'JetBrains Mono', monospace"),
        hovertemplate="%{x}: %{y:.2f}× faster than CPU<extra></extra>",
    ))

    # 1× reference line
    fig.add_hline(y=1.0, line=dict(color=AMD_GRAY, width=1, dash="dot"),
                  annotation_text="CPU baseline", annotation_font=dict(size=9, color=AMD_GRAY),
                  annotation_position="bottom right")

    source_note = "Reference CI" if is_ref else "Live run"
    fig.update_layout(
        **_light_layout(
            height=220,
            showlegend=False,
            margin=dict(l=48, r=16, t=48, b=56),
            yaxis=dict(title="Speedup vs CPU (×)", gridcolor="#E8E8E8", rangemode="tozero"),
            xaxis=dict(gridcolor="rgba(0,0,0,0)"),
            annotations=[
                dict(text=f"Source: {source_note} · CPU baseline {cpu_s:.1f} s",
                     xref="paper", yref="paper", x=0, y=-0.22,
                     showarrow=False, font=dict(size=8, color=AMD_GRAY), xanchor="left"),
            ],
        )
    )
    return fig


def build_multi_mode_bars(mode: str, results: dict | None = None) -> go.Figure:
    """
    Horizontal grouped bar showing wall time for CPU, GPU Chain, GPU Align side-by-side.
    """
    ref = get_reference(mode)
    is_ref = True

    if results:
        cpu_s   = results.get("cpu_s") or ref.get("cpu_3t_s")
        chain_s = results.get("gpu_chain_s")   # only from live run, no ref fallback
        align_s = results.get("gpu_align_s")   # only from live run, no ref fallback
        both_s  = results.get("gpu_both_s")
        if results.get("cpu_s") or results.get("gpu_chain_s"):
            is_ref = False
    else:
        cpu_s   = ref.get("cpu_3t_s")
        chain_s = ref.get("gpu_chain_s")
        align_s = ref.get("gpu_align_s")
        both_s  = None

    if cpu_s is None:
        return _no_data_figure("No reference data for this mode")

    rows = []
    if cpu_s:
        rows.append(("CPU baseline", cpu_s, AMD_GRAY))
    if chain_s:
        rows.append(("GPU Chain", chain_s, AMD_RED))
    if align_s:
        rows.append(("GPU Align", align_s, GPU_WARN))
    if both_s:
        rows.append(("GPU Both", both_s, GPU_ACTIVE))

    labels = [r[0] for r in rows]
    times  = [r[1] for r in rows]
    colors = [r[2] for r in rows]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=times,
        orientation="h",
        marker=dict(color=colors),
        text=[f"{t:.1f} s" for t in times],
        textposition="outside",
        textfont=dict(color=AMD_WHITE, size=11),
        hovertemplate="%{y}: %{x:.2f} s<extra></extra>",
    ))

    source_note = "Reference CI" if is_ref else "Live run"
    fig.update_layout(
        **_light_layout(
            height=180,
            showlegend=False,
            margin=dict(l=100, r=80, t=28, b=40),
            xaxis=dict(title="Wall time (s)", gridcolor="#E8E8E8"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            annotations=[
                dict(text=f"Source: {source_note}",
                     xref="paper", yref="paper", x=0, y=-0.22,
                     showarrow=False, font=dict(size=8, color=AMD_GRAY), xanchor="left"),
            ],
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Stage result builders (shown inside pipeline explorer cards after a run)
# ─────────────────────────────────────────────────────────────────────────────

def _metric_chip(value: str, label: str, color: str) -> html.Div:
    return html.Div([
        html.Div(value, style={
            "color": color, "fontSize": "1.55rem", "fontWeight": "700",
            "lineHeight": "1", "fontFamily": "'JetBrains Mono', monospace",
        }),
        html.Div(label, style={"color": AMD_GRAY_L, "fontSize": "0.62rem",
                               "marginTop": "2px", "whiteSpace": "nowrap"}),
    ])


def _stage_error(msg: str) -> html.Div:
    return html.Div(msg, style={
        "color": GPU_WARN, "fontSize": "0.72rem", "fontStyle": "italic",
        "padding": "10px 0",
    })


_MODE_TECH = {
    "map-ont":  "Oxford Nanopore",
    "map-hifi": "PacBio HiFi",
    "map-pb":   "PacBio CLR",
}

_MODE_IDENTITY_FLOOR = {
    "map-ont":  85,
    "map-hifi": 99,
    "map-pb":   85,
}


def _alignment_stats(viz: dict) -> tuple:
    """
    Compute alignment statistics from viz dict.
    Returns (n_aligned, n_mapped_reads, n_input_reads, id_str, hq_str, long_str,
             tech, id_floor, explain).

    `n_aligned` counts PAF records (chimeric / secondary / supplementary reads
    contribute multiple rows). `n_mapped_reads` counts distinct query IDs
    actually mapped, and `n_input_reads` is the total reads in the input
    FASTQ (parsed from minimap2's `[M::main] mapped N sequences` stderr).
    """
    import numpy as np

    mode        = viz.get("mode", "map-ont")
    n_aligned   = viz.get("n_aligned") or 0
    n_input     = viz.get("n_input_reads") or 0
    # Prefer the full distinct-read count computed at parse time; fall back to
    # the (capped 2000-entry) alignment_qnames list for older payloads.
    n_mapped    = viz.get("n_mapped_reads")
    if n_mapped is None:
        aln_qnames = viz.get("alignment_qnames") or []
        n_mapped   = len(set(aln_qnames)) if aln_qnames else n_aligned
    identities  = viz.get("identities") or []
    alignments  = viz.get("alignments") or []
    tech        = _MODE_TECH.get(mode, mode)
    id_floor    = _MODE_IDENTITY_FLOOR.get(mode, 90)

    if identities:
        arr    = np.asarray(identities, dtype=float)
        id_str = f"{float(np.mean(arr)):.1f}%"
        hq_str = f"{float(np.mean(arr >= id_floor) * 100):.0f}% ≥ {id_floor}%"
    else:
        id_str = "—"
        hq_str = "—"

    if alignments:
        longest  = max(abs(int(e) - int(s)) for s, e, *_ in alignments)
        long_str = f"{longest:,} bp"
    else:
        long_str = "—"

    # Headline number used in the prose: prefer distinct mapped reads over PAF
    # row count (avoids overstating mapping when reads have many secondary hits).
    n_for_prose = n_mapped or n_aligned
    of_input    = f" of {n_input:,} input reads" if n_input else ""
    if mode == "map-ont":
        explain = (
            f"minimap2 mapped {n_for_prose:,}{of_input} Oxford Nanopore reads to the reference genome "
            f"(producing {n_aligned:,} PAF alignment records — some reads map to multiple "
            f"regions). The seed anchor map (left) shows where each read lands — diagonal "
            f"clusters mean reads aligning to distinct genomic regions, and color separates chains. "
            f"The identity histogram (center) shows how closely reads match the reference; "
            f"Nanopore's ~5–15% raw error rate means values above {id_floor}% indicate "
            f"successful alignment. Longest alignment is the longest individual read that "
            f"fully mapped end-to-end."
        )
    elif mode == "map-hifi":
        explain = (
            f"minimap2 mapped {n_for_prose:,}{of_input} PacBio HiFi reads to the reference genome "
            f"(producing {n_aligned:,} PAF alignment records — some reads map to multiple "
            f"regions). The seed anchor map (left) shows collinear chains of k-mer anchors; each "
            f"diagonal stripe is one read aligning to a genomic region. "
            f"HiFi reads are 10–25 kb with >99% per-base accuracy — identity close to 100% "
            f"is expected and healthy. Longest alignment reflects the longest read that "
            f"fully mapped end-to-end."
        )
    else:
        explain = (
            f"minimap2 mapped {n_for_prose:,}{of_input} PacBio CLR reads to the reference genome "
            f"(producing {n_aligned:,} PAF alignment records — some reads map to multiple "
            f"regions). CLR reads are long but noisier (~85% raw accuracy) — the identity histogram "
            f"(center) confirms alignments are meaningful when values stay above {id_floor}%. "
            f"The seed anchor map (left) shows chains; scattered dots are noise anchors "
            f"filtered out during chaining. Longest alignment is the longest read that mapped."
        )

    return n_aligned, n_mapped, n_input, id_str, hq_str, long_str, tech, id_floor, explain


def build_alignment_section(
    viz: dict,
    dot_plot_fig,
    identity_fig,
    run_source: str = "",
    dot_plot_toggle: bool = False,
) -> html.Div:
    """
    Combined alignment section: seed anchor map | identity histogram | summary chips.
    Single "What this means" explanation below. Used inside the performance dashboard.
    """
    n_aligned, n_mapped, n_input, id_str, hq_str, long_str, tech, id_floor, explain = _alignment_stats(viz)
    using_synthetic = viz.get("using_synthetic", True)
    ds_lbl = dataset_label(viz.get("dataset_key", ""))

    badge_text  = run_source or ("reference CI data" if using_synthetic else "live run data")
    badge_color = AMD_GRAY if (using_synthetic and not run_source) else GPU_ACTIVE

    col_label = lambda text: html.Div(text, style={
        "color": AMD_GRAY_L, "fontSize": "0.62rem", "fontWeight": "700",
        "textTransform": "uppercase", "letterSpacing": "0.08em", "marginBottom": "5px",
    })

    chip_style = {
        "background": AMD_DARK_3, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "5px", "padding": "8px 12px", "minWidth": "90px",
    }
    mono = {"fontFamily": "'JetBrains Mono', monospace", "lineHeight": "1"}
    def chip(value, label, color=AMD_WHITE, tooltip: str = ""):
        outer = html.Div([
            html.Div(value, style={"color": color, "fontSize": "1.2rem",
                                   "fontWeight": "700", **mono}),
            html.Div(label, style={"color": AMD_GRAY_L, "fontSize": "0.59rem",
                                   "marginTop": "3px"}),
        ], style=chip_style, title=tooltip or None)
        return outer

    # Two-line "Reads mapped" headline when we have both counts; tooltips
    # explain how each number is computed so the audience isn't surprised by
    # mismatches like "input 2,500 / aligned 769 / records 18,449".
    reads_mapped_str = (f"{n_mapped:,} / {n_input:,}" if n_input
                        else f"{n_mapped:,}" if n_mapped else f"{n_aligned:,}")
    reads_mapped_tip = (
        f"Distinct reads with at least one alignment ({n_mapped:,}) / total reads "
        f"in the input FASTQ ({n_input:,}).  Reads with no match anywhere in the "
        f"reference, low-quality basecalls, or scores below minimap2's threshold "
        f"are not counted."
    ) if n_input else "Distinct reads with at least one alignment."
    aln_records_tip = (
        f"PAF alignment records produced by minimap2 ({n_aligned:,}). One read can "
        f"yield multiple records when it maps to several regions (chimeric / "
        f"secondary / supplementary alignments)."
    )

    chips_col = html.Div([
        col_label("Alignment Stats"),
        html.Div([
            chip(reads_mapped_str, "Reads mapped (of input)", AMD_RED,
                 tooltip=reads_mapped_tip),
            chip(f"{n_aligned:,}", "Alignment records (PAF rows)",
                 tooltip=aln_records_tip),
            chip(id_str, "Mean identity"),
            chip(hq_str, f"High-quality (≥{id_floor}%)"),
            chip(long_str, "Longest alignment"),
            chip(tech, "Technology"),
        ], style={"display": "flex", "flexDirection": "column", "gap": "7px"}),
    ], style={"flex": "1", "minWidth": "140px"})

    dot_col = html.Div([
        col_label("Seed Anchor Map"),
        dcc.Graph(
            id="minimap2-dotplot-graph",
            figure=dot_plot_fig,
            config={"displayModeBar": True,
                    "modeBarButtonsToRemove": ["toImage", "lasso2d"],
                    "displaylogo": False},
            style={"height": "250px"},
        ),
        html.Div(style={"marginTop": "4px"}, children=[
            html.Button(
                "All anchors", id="minimap2-dotplot-toggle", n_clicks=0,
                style={
                    "background": "transparent",
                    "border": f"1px solid {AMD_BORDER}",
                    "color": AMD_GRAY_L, "fontSize": "0.65rem",
                    "padding": "3px 10px", "borderRadius": "2px",
                    "cursor": "pointer",
                },
            ),
        ]),
    ], style={"flex": "2", "minWidth": "0"})

    identity_col = html.Div([
        col_label("Identity Distribution"),
        dcc.Graph(
            id="minimap2-identity-graph",
            figure=identity_fig,
            config={"displayModeBar": False},
            style={"height": "250px"},
        ),
    ], style={"flex": "1", "minWidth": "0"})

    return html.Div([
        # Section header
        html.Div([
            html.Div([
                html.Span("ALIGNMENT RESULTS", style={
                    "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                    "letterSpacing": "0.08em",
                }),
                html.Span(f"  ·  {ds_lbl}", style={
                    "color": AMD_GRAY_L, "fontSize": "0.62rem", "fontStyle": "italic",
                    "marginLeft": "4px",
                }),
            ]),
            html.Div(badge_text, style={
                "color": badge_color, "fontSize": "0.62rem", "fontStyle": "italic",
            }),
        ], style={"display": "flex", "justifyContent": "space-between",
                  "alignItems": "center", "marginBottom": "10px"}),

        # Three-column row
        html.Div([dot_col, identity_col, chips_col],
                 style={"display": "flex", "gap": "14px", "alignItems": "flex-start"}),

        # Alignment schematic (3e-9)
        html.Div([
            html.Div("Read Alignment Schematic", style={
                "color": AMD_GRAY_L, "fontSize": "0.62rem", "fontWeight": "700",
                "textTransform": "uppercase", "letterSpacing": "0.08em", "marginBottom": "5px",
            }),
            dcc.Graph(
                figure=build_live_alignment_schematic(viz),
                config={"displayModeBar": False},
                style={"height": "220px"},
            ),
        ], style={"marginTop": "14px"}),

        # Single "What this means"
        html.Div([
            html.Div("What this means", style={
                "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "600",
                "letterSpacing": "0.05em", "marginBottom": "4px",
            }),
            html.Div(explain, style={
                "color": AMD_GRAY, "fontSize": "0.71rem", "lineHeight": "1.55",
            }),
        ], style={
            "borderTop": f"1px solid {AMD_BORDER}",
            "marginTop": "12px", "paddingTop": "10px",
        }),
    ], style={
        "borderTop": f"1px solid {AMD_BORDER}",
        "marginTop": "16px", "paddingTop": "16px",
    })


def build_alignment_summary_card(viz: dict) -> html.Div:
    """Standalone alignment summary card (used when no dot plot / histogram available)."""
    n_aligned, n_mapped, n_input, id_str, hq_str, long_str, tech, id_floor, explain = _alignment_stats(viz)
    using_synthetic = viz.get("using_synthetic", True)
    badge_text  = "reference CI data" if using_synthetic else "live run data"
    badge_color = AMD_GRAY if using_synthetic else GPU_ACTIVE

    chip_style = {
        "background": AMD_DARK_3, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "padding": "10px 16px", "minWidth": "110px",
    }
    mono = {"fontFamily": "'JetBrains Mono', monospace", "lineHeight": "1"}

    reads_mapped_str = (f"{n_mapped:,} / {n_input:,}" if n_input
                        else f"{n_mapped:,}" if n_mapped else f"{n_aligned:,}")
    reads_mapped_tip = (
        f"Distinct reads with at least one alignment ({n_mapped:,}) / total reads "
        f"in the input FASTQ ({n_input:,})."
    ) if n_input else "Distinct reads with at least one alignment."
    aln_records_tip = (
        f"PAF alignment records ({n_aligned:,}). One read can yield multiple "
        f"records when it maps to several regions (chimeric / secondary / "
        f"supplementary alignments)."
    )

    chips = html.Div([
        html.Div([
            html.Div(reads_mapped_str, style={"color": AMD_RED, "fontSize": "1.45rem",
                                              "fontWeight": "700", **mono}),
            html.Div("Reads mapped (of input)",
                     style={"color": AMD_GRAY_L, "fontSize": "0.62rem", "marginTop": "3px"}),
        ], style=chip_style, title=reads_mapped_tip),
        html.Div([
            html.Div(f"{n_aligned:,}", style={"color": AMD_WHITE, "fontSize": "1.45rem",
                                              "fontWeight": "700", **mono}),
            html.Div("Alignment records (PAF rows)",
                     style={"color": AMD_GRAY_L, "fontSize": "0.62rem", "marginTop": "3px"}),
        ], style=chip_style, title=aln_records_tip),
        html.Div([
            html.Div(id_str, style={"color": AMD_WHITE, "fontSize": "1.45rem",
                                    "fontWeight": "700", **mono}),
            html.Div("Mean identity", style={"color": AMD_GRAY_L, "fontSize": "0.62rem",
                                             "marginTop": "3px"}),
        ], style=chip_style),
        html.Div([
            html.Div(hq_str, style={"color": AMD_WHITE, "fontSize": "1.45rem",
                                    "fontWeight": "700", **mono}),
            html.Div(f"High-quality (≥{id_floor}%)", style={"color": AMD_GRAY_L,
                                                             "fontSize": "0.62rem", "marginTop": "3px"}),
        ], style=chip_style),
        html.Div([
            html.Div(long_str, style={"color": AMD_WHITE, "fontSize": "1.45rem",
                                      "fontWeight": "700", **mono}),
            html.Div("Longest alignment", style={"color": AMD_GRAY_L, "fontSize": "0.62rem",
                                                 "marginTop": "3px"}),
        ], style=chip_style),
        html.Div([
            html.Div(tech, style={"color": AMD_WHITE, "fontSize": "1.0rem",
                                  "fontWeight": "600", "lineHeight": "1"}),
            html.Div("Technology", style={"color": AMD_GRAY_L, "fontSize": "0.62rem",
                                          "marginTop": "3px"}),
        ], style=chip_style),
    ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "14px"})

    return html.Div([
        html.Div([
            html.Div("ALIGNMENT SUMMARY", style={
                "color": AMD_GRAY_L, "fontSize": "0.68rem", "fontWeight": "700",
                "letterSpacing": "0.08em",
            }),
            html.Div(badge_text, style={
                "color": badge_color, "fontSize": "0.62rem", "fontStyle": "italic",
            }),
        ], style={"display": "flex", "justifyContent": "space-between",
                  "alignItems": "center", "marginBottom": "12px"}),
        chips,
        html.Div([
            html.Div("What this means", style={
                "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "600",
                "letterSpacing": "0.05em", "marginBottom": "5px",
            }),
            html.Div(explain, style={
                "color": AMD_GRAY, "fontSize": "0.72rem", "lineHeight": "1.55",
            }),
        ], style={"borderTop": f"1px solid {AMD_BORDER}", "paddingTop": "10px"}),
    ], style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "padding": "16px", "marginBottom": "16px",
    })


def build_stage1_result(viz: dict) -> html.Div:
    """
    Result card content for Stage 1 (CPU seeding baseline).
    Shows CPU timing, reads aligned, and dotplot of anchor positions.
    """
    cpu_s = viz.get("cpu_s")
    n     = viz.get("n_aligned") or 0

    if cpu_s is None:
        return _stage_error("CPU run did not complete — check minimap2 installation.")

    is_synthetic = viz.get("using_synthetic", False)
    threads      = viz.get("threads", 1)
    ds_label     = dataset_label(viz.get("dataset_key", ""))
    reason       = viz.get("synthetic_reason") or ""

    chip_row = html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap",
                               "marginBottom": "10px"}, children=[
        _metric_chip(f"{cpu_s:.1f} s", f"CPU wall time (-t{threads})", AMD_WHITE),
        _metric_chip(f"{n:,}",         "reads aligned",                AMD_WHITE),
    ])

    banner_children: list = [
        "⚠ Synthetic data — numbers illustrative only" if is_synthetic else
        f"✓ Real run — {n:,} reads aligned",
        html.Span(f"  ·  {ds_label}",
                  style={"color": AMD_GRAY_L, "fontStyle": "italic"}),
    ]
    if is_synthetic and reason:
        banner_children.append(html.Div(
            f"Reason: {reason}",
            style={"color": AMD_GRAY, "fontSize": "0.62rem",
                   "fontStyle": "italic", "marginTop": "2px"},
        ))
    source = html.Div(banner_children, style={
        "color": GPU_WARN if is_synthetic else GPU_ACTIVE,
        "fontSize": "0.68rem", "marginBottom": "8px",
    })

    # Compact dotplot from PAF data
    alignments = viz.get("alignments", [])
    if alignments:
        dot_fig = _compact_dotplot_from_alignments(
            alignments, title="Seed anchor positions (all reads · CPU run)"
        )
        graph = dcc.Graph(
            figure=dot_fig,
            config={"displayModeBar": False, "staticPlot": True},
            style={"height": "190px"},
        )
    else:
        graph = html.Div("No alignment data to display.",
                         style={"color": AMD_GRAY, "fontSize": "0.7rem",
                                "fontStyle": "italic", "padding": "12px 0"})

    next_hint = html.Div(
        "→ GPU Chaining will apply dynamic programming to select the best chains from these anchors.",
        style={"color": AMD_GRAY, "fontSize": "0.68rem", "marginTop": "8px",
               "fontStyle": "italic"},
    )

    return html.Div([chip_row, source, graph, next_hint])


def build_stage2_result(viz: dict, stage1_viz: dict | None) -> html.Div:
    """
    Result card content for Stage 2 (GPU Chain).
    Shows GPU Chain timing, speedup vs CPU baseline, chain dot-plot.
    """
    chain_s = viz.get("gpu_chain_s") or viz.get("gpu_s")
    cpu_s   = (stage1_viz or {}).get("cpu_s")
    speedup = (cpu_s / chain_s) if cpu_s and chain_s else None
    n       = viz.get("n_aligned") or 0

    if chain_s is None:
        return _stage_error("GPU chain run did not complete.")

    is_synthetic = viz.get("using_synthetic", False)
    ds_label     = dataset_label(viz.get("dataset_key", ""))
    reason       = viz.get("synthetic_reason") or ""

    speedup_color = AMD_RED if (speedup or 0) >= 1.0 else AMD_GRAY
    speedup_note  = "" if (speedup or 0) >= 1.0 else " (dataset too small for GPU benefit)"
    chip_row = html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap",
                               "marginBottom": "10px"}, children=[
        _metric_chip(f"{chain_s:.1f} s", "GPU chain wall time", AMD_RED),
        _metric_chip(f"{speedup:.2f}×{speedup_note}" if speedup else "—",
                     "speedup vs CPU baseline", speedup_color),
        _metric_chip(f"{n:,}", "reads aligned", AMD_WHITE),
    ])

    banner_children: list = [
        "⚠ Synthetic data — numbers illustrative only" if is_synthetic else
        "✓ Real GPU chain run",
        html.Span(f"  ·  {ds_label}",
                  style={"color": AMD_GRAY_L, "fontStyle": "italic"}),
    ]
    if is_synthetic and reason:
        banner_children.append(html.Div(
            f"Reason: {reason}",
            style={"color": AMD_GRAY, "fontSize": "0.62rem",
                   "fontStyle": "italic", "marginTop": "2px"},
        ))
    source = html.Div(banner_children, style={
        "color": GPU_WARN if is_synthetic else GPU_ACTIVE,
        "fontSize": "0.68rem", "marginBottom": "8px",
    })

    # Compact dotplot — chains only (GPU run output)
    alignments = viz.get("alignments", [])
    if alignments:
        dot_fig = _compact_dotplot_from_alignments(
            alignments,
            title="Winning chains selected by GPU DP (noise anchors removed)",
            color=AMD_RED,
        )
        graph = dcc.Graph(
            figure=dot_fig,
            config={"displayModeBar": False, "staticPlot": True},
            style={"height": "190px"},
        )
    else:
        graph = html.Div("No chain data to display.",
                         style={"color": AMD_GRAY, "fontSize": "0.7rem",
                                "fontStyle": "italic", "padding": "12px 0"})

    # Mini CPU vs GPU bar
    if cpu_s and chain_s:
        bar = _mini_timing_bar(cpu_s, chain_s, speedup)
    else:
        bar = html.Div()

    next_hint = html.Div(
        "→ GPU Alignment will perform base-level CIGAR alignment within each chained region.",
        style={"color": AMD_GRAY, "fontSize": "0.68rem", "marginTop": "8px",
               "fontStyle": "italic"},
    )

    hero_row = html.Div()
    if speedup and not is_synthetic:
        mode_key = viz.get("mode", "map-ont")
        hero_row = build_hero_row([
            build_hero_speedup(
                speedup_x=speedup,
                mode_label=f"GPU Chain vs CPU · {mode_key}",
                device_label=f"AMD Instinct {_gpu_short_name()} · ROCm 7.15",
                reference_label=ds_label,
            )
        ])

    return html.Div([hero_row, chip_row, source, graph, bar, next_hint])


def build_stage3_result(viz: dict, stage1_viz: dict | None) -> html.Div:
    """
    Result card content for Stage 3 (GPU Align).
    Shows GPU Align timing, speedup vs CPU, identity histogram.
    """
    align_s = viz.get("gpu_align_s")
    cpu_s   = (stage1_viz or {}).get("cpu_s")
    speedup = (cpu_s / align_s) if cpu_s and align_s else None
    n       = viz.get("n_aligned") or 0

    if align_s is None:
        return _stage_error("GPU align run did not complete.")

    is_synthetic = viz.get("using_synthetic", False)
    ds_label     = dataset_label(viz.get("dataset_key", ""))
    reason       = viz.get("synthetic_reason") or ""

    speedup_color = GPU_WARN if (speedup or 0) >= 1.0 else AMD_GRAY
    speedup_note  = "" if (speedup or 0) >= 1.0 else " (dataset too small for GPU benefit)"
    chip_row = html.Div(style={"display": "flex", "gap": "20px", "flexWrap": "wrap",
                               "marginBottom": "10px"}, children=[
        _metric_chip(f"{align_s:.1f} s", "GPU align wall time", GPU_WARN),
        _metric_chip(f"{speedup:.2f}×{speedup_note}" if speedup else "—",
                     "speedup vs CPU baseline", speedup_color),
        _metric_chip(f"{n:,}", "reads aligned", AMD_WHITE),
    ])

    banner_children: list = [
        "⚠ Synthetic data — numbers illustrative only" if is_synthetic else
        f"✓ Real run — {_gpu_short_name()} GPU align (pre-release)",
        html.Span(f"  ·  {ds_label}",
                  style={"color": AMD_GRAY_L, "fontStyle": "italic"}),
    ]
    if is_synthetic and reason:
        banner_children.append(html.Div(
            f"Reason: {reason}",
            style={"color": AMD_GRAY, "fontSize": "0.62rem",
                   "fontStyle": "italic", "marginTop": "2px"},
        ))
    source = html.Div(banner_children, style={
        "color": GPU_WARN,
        "fontSize": "0.68rem", "marginBottom": "8px",
    })

    # Identity histogram from live data
    identities = viz.get("identities", [])
    if identities:
        mode = viz.get("mode", "map-ont") if isinstance(viz, dict) else "map-ont"
        hist_fig = build_identity_histogram(
            mode, live_data=viz, is_reference=False
        )
        graph = dcc.Graph(
            figure=hist_fig,
            config={"displayModeBar": False, "staticPlot": True},
            style={"height": "190px"},
        )
    else:
        graph = html.Div("No identity data to display.",
                         style={"color": AMD_GRAY, "fontSize": "0.7rem",
                                "fontStyle": "italic", "padding": "12px 0"})

    if cpu_s and align_s:
        bar = html.Div(
            _mini_timing_bar(cpu_s, align_s, speedup, gpu_label="GPU Align",
                             gpu_color=GPU_WARN),
            style={"marginTop": "14px"},
        )
    else:
        bar = html.Div()

    complete = html.Div(
        f"✓ GPU chaining and alignment complete on {_gpu_short_name()}.",
        style={"color": GPU_ACTIVE, "fontSize": "0.7rem", "fontWeight": "600",
               "marginTop": "10px"},
    )

    hero_row = html.Div()
    if speedup and not is_synthetic:
        mode_key = viz.get("mode", "map-ont")
        hero_row = build_hero_row([
            build_hero_speedup(
                speedup_x=speedup,
                mode_label=f"GPU Align vs CPU · {mode_key}",
                device_label=f"AMD Instinct {_gpu_short_name()} · ROCm 7.15",
                reference_label=ds_label,
            )
        ])

    return html.Div([hero_row, chip_row, source, graph, bar, complete])


def _compact_dotplot_from_alignments(
    alignments: list,
    title: str = "",
    color: str | None = None,
    max_points: int = 1000,
) -> go.Figure:
    """
    Compact dot-plot from alignment (t_start, t_end, strand) tuples.
    Uses t_start as x and maps reads sequentially as y-axis.
    """
    if not alignments:
        return _no_data_figure("No alignment data")

    alns = alignments[:max_points]
    xs = [a[0] for a in alns]
    ys = list(range(len(alns)))
    pt_color = color or AMD_RED

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(size=3, color=pt_color, opacity=0.65),
        hovertemplate="ref pos %{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        **_dark_layout(
            height=190,
            margin=dict(l=8, r=8, t=24, b=8),
            xaxis=dict(visible=True, tickformat=",.0f", color=AMD_GRAY_L,
                       tickfont=dict(size=7), gridcolor=AMD_DARK_4),
            yaxis=dict(visible=False),
            title=dict(text=title, font=dict(size=9, color=AMD_GRAY_L), x=0),
        )
    )
    return fig


def _mini_timing_bar(
    cpu_s: float, gpu_s: float, speedup: float | None,
    gpu_label: str = "GPU Chain",
    gpu_color: str = AMD_RED,
) -> go.Figure:
    """Small horizontal bar: CPU vs GPU wall time comparison."""
    if speedup and speedup >= 1.0:
        badge = f"  {speedup:.2f}× faster"
    elif speedup:
        badge = f"  {speedup:.2f}× (slower — small dataset)"
    else:
        badge = ""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=["CPU baseline", f"{gpu_label}{badge}"],
        x=[cpu_s, gpu_s],
        orientation="h",
        marker=dict(color=[AMD_GRAY, gpu_color]),
        text=[f"{cpu_s:.1f} s", f"{gpu_s:.1f} s"],
        textposition="outside",
        textfont=dict(color=AMD_WHITE, size=10),
        hovertemplate="%{y}: %{x:.2f} s<extra></extra>",
    ))
    fig.update_layout(
        **_light_layout(
            height=110,
            showlegend=False,
            margin=dict(l=100, r=70, t=16, b=16),
            xaxis=dict(title="Wall time (s)", gridcolor="#E8E8E8",
                       tickfont=dict(size=9)),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=9)),
        )
    )
    return dcc.Graph(
        figure=fig,
        config={"displayModeBar": False, "staticPlot": True},
        style={"height": "110px", "marginTop": "8px"},
    )


def build_coverage_pileup(
    alignments: list,      # list of (t_start, t_end, strand) tuples or lists
    mode: str = "map-ont",
    window_bp: int = 10_000,
):
    """
    Two-panel figure:
      Top  — coverage depth area chart (AMD red fill)
      Bottom — reads as horizontal bars (forward=AMD red, reverse=gray),
               staggered into tracks to avoid overlap
    """
    is_synthetic = False
    if not alignments:
        alignments = _synthetic_alignments(mode, window=window_bp)
        is_synthetic = True

    # Convert to tuples and clamp to window
    alns = []
    for a in alignments:
        s, e, strand = int(a[0]), int(a[1]), a[2]
        if e <= 0 or s >= window_bp:
            continue
        alns.append((max(s, 0), min(e, window_bp), strand))

    if not alns:
        alns = _synthetic_alignments(mode, window_bp=window_bp)
        is_synthetic = True

    # ── Coverage depth array ──────────────────────────────────────────────────
    cov = np.zeros(window_bp, dtype=np.int32)
    for s, e, _ in alns:
        cov[s:e] += 1
    x_cov = np.arange(window_bp)

    # ── Track assignment (greedy stagger) ────────────────────────────────────
    MAX_TRACKS = 30
    track_ends: list[int] = []
    read_tracks: list[int] = []
    for s, e, _ in alns:
        assigned = False
        for t_idx, t_end in enumerate(track_ends):
            if s >= t_end + 50:
                track_ends[t_idx] = e
                read_tracks.append(t_idx)
                assigned = True
                break
        if not assigned and len(track_ends) < MAX_TRACKS:
            track_ends.append(e)
            read_tracks.append(len(track_ends) - 1)
        elif not assigned:
            read_tracks.append(MAX_TRACKS - 1)

    n_tracks = max(read_tracks) + 1 if read_tracks else 1

    # ── Build figure with two row-subplots ───────────────────────────────────
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.30, 0.70],
        shared_xaxes=True,
        vertical_spacing=0.04,
    )

    # Coverage area
    fig.add_trace(go.Scatter(
        x=x_cov, y=cov,
        fill="tozeroy",
        fillcolor=f"rgba(237,28,36,0.35)",
        line=dict(color=AMD_RED, width=1),
        name="Coverage depth",
        showlegend=False,
    ), row=1, col=1)

    # Read bars — two traces (forward / reverse) for legend
    fwd_added = rev_added = False
    shapes = []
    for (s, e, strand), track in zip(alns, read_tracks):
        y_center = -(track + 0.5)
        color  = AMD_RED if strand == "+" else "#6B7280"
        shapes.append(dict(
            type="rect",
            x0=s, x1=e,
            y0=y_center - 0.38, y1=y_center + 0.38,
            fillcolor=color,
            opacity=0.75,
            line=dict(width=0),
            xref="x2", yref="y2",
        ))
        # Legend proxy traces (one per strand, added once)
        if strand == "+" and not fwd_added:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(color=AMD_RED, size=8, symbol="square"),
                name="Forward (+)", showlegend=True,
            ), row=2, col=1)
            fwd_added = True
        elif strand == "-" and not rev_added:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker=dict(color="#6B7280", size=8, symbol="square"),
                name="Reverse (−)", showlegend=True,
            ), row=2, col=1)
            rev_added = True

    title_suffix = "  (synthetic data)" if is_synthetic else f"  ({len(alns):,} reads)"
    fig.update_layout(
        paper_bgcolor=AMD_DARK,
        plot_bgcolor=AMD_DARK_2,
        font=dict(color=AMD_OFF_WHITE, size=11),
        margin=dict(l=56, r=12, t=36, b=40),
        height=380,
        title=dict(
            text=f"Coverage Pileup — {window_bp // 1000} kbp window{title_suffix}",
            font=dict(size=12), x=0,
        ),
        shapes=shapes,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis2=dict(title="Reference position (bp)", gridcolor="#333"),
        yaxis=dict(title="Depth", gridcolor="#333", rangemode="tozero"),
        yaxis2=dict(
            range=[-(n_tracks + 0.5), 0.5],
            showticklabels=False,
            gridcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Dataset visualization — passport card, read length histogram, base color strip
# ─────────────────────────────────────────────────────────────────────────────

def _inline_base_strip(seq: str, label: str, height_px: int = 10) -> html.Div:
    """Compact single-row base strip for inline use inside the passport card."""
    BASE_COLORS = {"A": "#4CAF50", "T": "#F44336", "G": "#2196F3",
                   "C": "#FFEB3B", "N": "#9E9E9E"}
    bases = [
        html.Span(style={
            "display": "inline-block",
            "width": "1px",
            "height": f"{height_px}px",
            "backgroundColor": BASE_COLORS.get(b, "#9E9E9E"),
            "verticalAlign": "middle",
        })
        for b in seq.upper()
    ]
    return html.Div([
        html.Span(label, style={
            "fontSize": "0.6rem", "color": AMD_GRAY_L,
            "display": "inline-block", "width": "64px",
            "verticalAlign": "middle", "marginRight": "4px",
            "whiteSpace": "nowrap",
        }),
        *bases,
        html.Span(f" {len(seq)} bp", style={
            "fontSize": "0.6rem", "color": AMD_GRAY_L,
            "marginLeft": "4px", "verticalAlign": "middle",
        }),
    ], style={"lineHeight": f"{height_px}px", "marginTop": "5px", "overflowX": "hidden"})


def build_dataset_passport(metadata: dict, ref_seq: str = "") -> html.Div:
    """
    Render a compact passport card from get_dataset_metadata() output.
    Renders instantly — no file I/O required.
    If ref_seq is provided, shows a compact reference base strip below the genome chip.
    """
    tech_colors = {
        "Nanopore":    ("#0077CC", "#003366"),
        "PacBio HiFi": ("#7B2D8B", "#3E0060"),
        "PacBio CLR":  ("#7B2D8B", "#3E0060"),
        "Synthetic":   (AMD_GRAY, AMD_DARK_2),
    }
    tech_short = metadata.get("tech_short", "—")
    tc, tc_dark = tech_colors.get(tech_short, (AMD_GRAY, AMD_DARK_2))

    def _chip(label: str, value: str, accent: str = AMD_BORDER, tooltip: str = "") -> html.Div:
        label_style = {
            "fontSize": "0.62rem", "color": AMD_GRAY_L, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "display": "block", "marginBottom": "1px",
        }
        if tooltip:
            label_style["cursor"] = "help"
            label_style["textDecoration"] = "underline dotted"
        label_kwargs = {"style": label_style}
        if tooltip:
            label_kwargs["title"] = tooltip
        label_el = html.Span(label, **label_kwargs)
        return html.Div([
            label_el,
            html.Span(value, style={
                "fontSize": "0.82rem", "fontWeight": "600", "color": AMD_WHITE,
            }),
        ], style={
            "background": AMD_DARK_3,
            "border": f"1px solid {accent}",
            "borderRadius": "4px",
            "padding": "5px 10px",
            "minWidth": "80px",
        })

    chips = html.Div([
        _chip("Reads (queries)", metadata.get("read_count_est", "—"),
              tooltip="Reads = short or long sequence fragments from the sequencer. "
                      "Queries = what minimap2 maps against the reference genome."),
        _chip("Dataset size", metadata.get("size_hint", "—"),
              tooltip="Compressed file size of the input reads (FASTQ/BAM/CRAM)."),
        _chip("Mean length", metadata.get("mean_read_len_est", "—"),
              tooltip="Average read length in base pairs (bp). "
                      "1 bp = one A, T, G or C nucleotide. "
                      "Nanopore reads can reach 100 kb+; HiFi reads cluster around 10–25 kb."),
        _chip("Coverage", metadata.get("coverage_est", "—"),
              tooltip="Coverage (depth) = how many times each position in the reference genome "
                      "is covered by a read on average. Higher coverage improves variant-calling accuracy."),
        _chip("Genome", f"{metadata.get('organism','?')} {metadata.get('genome','')}", AMD_BORDER,
              tooltip="Reference genome assembly used for alignment. "
                      "GRCh38 is the current human reference (Genome Reference Consortium, build 38)."),
    ], style={"display": "flex", "gap": "8px", "flexWrap": "wrap"})

    tech_badge = html.Span(tech_short, style={
        "background": f"linear-gradient(90deg, {tc_dark}, {tc})",
        "color": AMD_WHITE,
        "fontSize": "0.72rem",
        "fontWeight": "700",
        "padding": "2px 10px",
        "borderRadius": "12px",
        "letterSpacing": "0.04em",
        "whiteSpace": "nowrap",
    })

    header = html.Div([
        html.Div([
            html.Span("📋  Dataset Profile", style={
                "fontSize": "0.72rem", "fontWeight": "700", "color": AMD_GRAY_L,
                "textTransform": "uppercase", "letterSpacing": "0.08em",
            }),
        ], style={"marginBottom": "4px"}),
        html.Div([
            html.Span(
                f"{metadata.get('organism', '?')} · {metadata.get('sample', '—')}",
                style={"fontSize": "0.88rem", "fontWeight": "600", "color": AMD_WHITE},
            ),
            html.Span("  "),
            tech_badge,
        ], style={"display": "flex", "alignItems": "center", "gap": "8px", "flexWrap": "wrap"}),
        html.Div(
            f"{metadata.get('cohort', '—')} · {metadata.get('genome', '—')}",
            style={"fontSize": "0.73rem", "color": AMD_GRAY_L, "marginTop": "2px"},
        ),
    ])

    ref_strip_section = []
    if ref_seq:
        ref_strip_section = [
            html.Div(style={
                "borderTop": f"1px solid {AMD_BORDER}",
                "marginTop": "10px",
                "paddingTop": "8px",
            }, children=[
                html.Span(
                    [
                        "Reference genome · first 300 ",
                        html.Span("bp", title="bp = base pairs — the unit of DNA length. "
                                  "Each base pair is one A·T or G·C nucleotide pair on the double helix.",
                                  style={"cursor": "help", "textDecoration": "underline dotted"}),
                        " of chr1  (each pixel = 1 base; A=green T=red G=blue C=yellow)",
                    ],
                    style={
                        "fontSize": "0.6rem", "color": AMD_GRAY_L,
                        "fontStyle": "italic", "display": "block", "marginBottom": "3px",
                    },
                ),
                _inline_base_strip(ref_seq, "GRCh38 ·", height_px=10),
            ]),
        ]

    def _tt(text: str, tip: str) -> html.Span:
        return html.Span(text, title=tip,
                         style={"cursor": "help", "textDecoration": "underline dotted"})

    chip_note = html.Div([
        _tt("Reads (queries)", "Reads = raw sequence fragments from the sequencer. "
            "minimap2 aligns these to a reference genome to find where each fragment comes from."),
        " = sequence fragments to be mapped  ·  ",
        _tt("Coverage", "How many times each base in the reference genome is covered by a read on average. "
            "e.g. 30× means each position is read ~30 times."),
        " = how many times each genome base is read on average  ·  ",
        _tt("Mean length", "Average number of base pairs per read. "
            "1 bp = one nucleotide (A, T, G or C)."),
        " = average fragment length",
    ], style={
        "fontSize": "0.6rem", "color": AMD_GRAY_L, "marginTop": "6px",
        "lineHeight": "1.4", "fontStyle": "italic",
    })

    tech_blurbs = {
        "Nanopore": (
            "Oxford Nanopore threads DNA through a protein pore and measures current changes. "
            "Reads span 1 kb–100 kb+ in a broad bimodal distribution (short fragments + long runs). "
            "Error rate ~5–15% raw; excellent for structural variants and de novo assembly."
        ),
        "PacBio HiFi": (
            "HiFi sequences each molecule in a circle, reading it multiple times. "
            "This circular consensus achieves <0.1% error at 10–25 kb. "
            "The tight bell-curve length distribution reflects high-precision selection."
        ),
        "PacBio CLR": (
            "Single-pass PacBio Continuous Long Reads reach 5–100 kb+ but carry ~10–15% error. "
            "The wide length distribution reflects variable polymerase run lengths. "
            "Useful for scaffolding and resolving complex repeats."
        ),
        "Synthetic": (
            "Synthetic reads are generated on-the-fly for instant demos without downloading data. "
            "Lengths and base composition are statistically representative of the selected preset."
        ),
    }
    blurb_text = tech_blurbs.get(tech_short, "")

    pipeline_note = html.Div([
        html.Div(
            "About the pipeline:",
            style={"fontSize": "0.62rem", "fontWeight": "700", "color": AMD_GRAY_L,
                   "textTransform": "uppercase", "letterSpacing": "0.06em",
                   "marginBottom": "3px"},
        ),
        html.Div(
            "minimap2 maps long reads in three stages: "
            "Seed — find exact k-mer matches between read and reference genome; "
            "Chain — dynamic-programming selection of the best collinear seed path (GPU-accelerated here); "
            "Align — base-level CIGAR string computation for precise variant calling.",
            style={"fontSize": "0.65rem", "color": AMD_GRAY_L, "lineHeight": "1.5"},
        ),
    ], style={
        "borderTop": f"1px solid {AMD_BORDER}",
        "marginTop": "10px", "paddingTop": "8px",
    })

    tech_blurb_div = html.Div([
        html.Div(
            f"About {tech_short}:" if tech_short != "Synthetic" else "About this dataset:",
            style={"fontSize": "0.62rem", "fontWeight": "700", "color": AMD_GRAY_L,
                   "textTransform": "uppercase", "letterSpacing": "0.06em",
                   "marginBottom": "3px"},
        ),
        html.Div(blurb_text,
                 style={"fontSize": "0.65rem", "color": AMD_GRAY_L, "lineHeight": "1.5"}),
    ], style={
        "borderTop": f"1px solid {AMD_BORDER}",
        "marginTop": "10px", "paddingTop": "8px",
    }) if blurb_text else html.Div()

    return html.Div([
        header,
        html.Div(style={"height": "8px"}),
        chips,
        chip_note,
        tech_blurb_div,
        pipeline_note,
        *ref_strip_section,
    ], style={
        "background": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "10px 14px",
        "marginTop": "6px",
    })


def build_read_length_histogram(
    lengths: list[int],
    mode: str,
    dataset_key: str,
) -> go.Figure:
    """
    Plotly histogram of read lengths.  Log x-axis to handle the 4-order-of-magnitude
    span typical of long-read datasets.
    """
    if not lengths:
        fig = go.Figure()
        fig.add_annotation(
            text="No read-length data for this dataset",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(color=AMD_GRAY_L, size=11),
        )
        fig.update_layout(**_dark_layout(
            height=160,
            margin=dict(l=46, r=12, t=28, b=36),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        ))
        return fig

    n     = len(lengths)
    mean  = sum(lengths) / n
    med   = sorted(lengths)[n // 2]

    tech_labels = {
        "map-ont":  "Nanopore — broad bimodal 1 kb–100 kb",
        "map-hifi": "PacBio HiFi — tight bell curve 10–25 kb",
        "map-pb":   "PacBio CLR — wide distribution 5–50 kb",
    }
    subtitle = tech_labels.get(mode, mode)

    import math as _math
    log_lengths = [_math.log10(max(l, 1)) for l in lengths]

    fig = go.Figure(go.Histogram(
        x=log_lengths,
        nbinsx=40,
        marker_color=AMD_RED,
        opacity=0.85,
        hovertemplate="Length: 10^%{x:.2f} bp<br>Count: %{y}<extra></extra>",
    ))

    for val, lbl, dash in [
        (_math.log10(max(mean, 1)), f"mean {mean/1000:.1f} kb", "dash"),
        (_math.log10(max(med, 1)),  f"med {med/1000:.1f} kb",   "dot"),
    ]:
        fig.add_vline(x=val, line_width=1.5, line_dash=dash,
                      line_color=GPU_WARN,
                      annotation_text=lbl,
                      annotation_position="top right",
                      annotation_font_size=10,
                      annotation_font_color=GPU_WARN)

    tick_vals  = [2, 3, 4, 5]
    tick_texts = ["100 bp", "1 kb", "10 kb", "100 kb"]

    fig.update_layout(**_dark_layout(
        height=160,
        title=dict(text=f"Read lengths · {subtitle}", font_size=11, x=0, xanchor="left"),
        xaxis=dict(
            title="Read length",
            tickvals=tick_vals,
            ticktext=tick_texts,
            gridcolor=AMD_DARK_4,
        ),
        yaxis=dict(title="Count", gridcolor=AMD_DARK_4),
        margin=dict(l=46, r=12, t=28, b=36),
    ))
    fig.add_annotation(
        text=f"n={n:,} reads sampled",
        xref="paper", yref="paper", x=0.99, y=0.96,
        xanchor="right", yanchor="top", showarrow=False,
        font=dict(size=9, color=AMD_GRAY_L),
    )
    fig.add_annotation(
        text="Log scale · dashed=mean · dotted=median",
        xref="paper", yref="paper", x=0.0, y=-0.18,
        xanchor="left", yanchor="top", showarrow=False,
        font=dict(size=8, color=AMD_GRAY_L), align="left",
    )
    return fig


def build_base_color_strip(
    reads: list[tuple[str, int]],
    ref_seq: str = "",
    ref_actual_len: int = 0,
) -> html.Div:
    """
    Render reads (and optionally a reference row) as colored base strips.
    Standard genomics color scheme: A=green, T=red, G=blue, C=yellow, N=gray.

    reads: list of (preview_seq, actual_length) tuples.
    ref_seq: preview bases for the reference row (first N bp of chr1).
    ref_actual_len: full chr1 length in bp (for display label).

    Each row shows: head bases ··· tail bases  <actual length> bp
    """
    if not reads and not ref_seq:
        return html.Div(
            "No reads available for selected dataset.",
            style={"color": AMD_GRAY_L, "fontSize": "0.8rem", "padding": "8px"},
        )

    BASE_COLORS = {
        "A": "#4CAF50",
        "T": "#F44336",
        "G": "#2196F3",
        "C": "#FFEB3B",
        "N": "#9E9E9E",
    }
    BASE_TIPS = {
        "A": "Adenine — pairs with Thymine (T) in the DNA double helix.",
        "T": "Thymine — pairs with Adenine (A) in the DNA double helix.",
        "G": "Guanine — pairs with Cytosine (C) in the DNA double helix.",
        "C": "Cytosine — pairs with Guanine (G) in the DNA double helix.",
        "N": "N = unknown base — the sequencer could not determine this nucleotide.",
    }
    _BP_TIP = "bp = base pairs — the unit of DNA length. Each column is one base (A, T, G or C)."

    # Split preview into head + tail; middle bases are replaced by an ellipsis
    _HEAD = 80
    _TAIL = 40

    def _base_span(b: str) -> html.Span:
        return html.Span(style={
            "display": "inline-block", "width": "2px", "height": "14px",
            "backgroundColor": BASE_COLORS.get(b, "#9E9E9E"),
            "verticalAlign": "middle",
        })

    def _bases_with_ellipsis(seq: str) -> list:
        seq = seq.upper()
        if len(seq) <= _HEAD + _TAIL:
            return [_base_span(b) for b in seq]
        head_spans = [_base_span(b) for b in seq[:_HEAD]]
        tail_spans = [_base_span(b) for b in seq[-_TAIL:]]
        ellipsis = html.Span(
            "···",
            title=f"{len(seq) - _HEAD - _TAIL} bases omitted from display",
            style={
                "fontSize": "0.72rem", "color": "#888",
                "verticalAlign": "middle", "margin": "0 3px",
                "letterSpacing": "0.05em", "cursor": "help",
            },
        )
        return [*head_spans, ellipsis, *tail_spans]

    def _bp(n: int, is_approx: bool = False) -> html.Span:
        prefix = "~" if is_approx else ""
        label = f"{prefix}{n:,}"
        return html.Span(
            [f" {label} ", html.Span("bp", title=_BP_TIP,
                                     style={"cursor": "help", "textDecoration": "underline dotted"})],
            style={"fontSize": "0.62rem", "color": AMD_GRAY_L,
                   "marginLeft": "6px", "verticalAlign": "middle"},
        )

    rows = []

    # ── Reference row (adjacent to reads for direct comparison) ──────────────
    if ref_seq:
        rows.append(html.Div([
            html.Span(
                "GRCh38 ·",
                title="Human reference genome chr1 (GRCh38 assembly). "
                      "Reads below are aligned against this sequence.",
                style={
                    "fontSize": "0.62rem", "color": AMD_GRAY_L,
                    "display": "inline-block", "width": "50px",
                    "verticalAlign": "middle", "marginRight": "4px",
                    "fontStyle": "italic", "cursor": "help",
                },
            ),
            *_bases_with_ellipsis(ref_seq),
            _bp(ref_actual_len if ref_actual_len else len(ref_seq),
                is_approx=ref_actual_len > len(ref_seq)),
        ], style={"marginBottom": "3px", "lineHeight": "14px"}))
        # thin separator between reference and reads
        rows.append(html.Div(style={
            "borderBottom": f"1px solid {AMD_BORDER}",
            "margin": "3px 0 5px 0",
        }))

    # ── Read rows: first 3, vertical ellipsis, last 2 ────────────────────────
    def _read_row(i: int, seq: str, actual_len: int) -> html.Div:
        return html.Div([
            html.Span(
                f"read {i+1}",
                title="One sequencing read — a single DNA fragment produced by the sequencer.",
                style={
                    "fontSize": "0.62rem", "color": AMD_GRAY_L,
                    "display": "inline-block", "width": "42px",
                    "verticalAlign": "middle", "marginRight": "4px",
                    "cursor": "help",
                },
            ),
            *_bases_with_ellipsis(seq),
            _bp(actual_len),
        ], style={"marginBottom": "3px", "lineHeight": "14px"})

    n = len(reads)
    if n <= 5:
        for i, (seq, actual_len) in enumerate(reads):
            rows.append(_read_row(i, seq, actual_len))
    else:
        for i in range(3):
            rows.append(_read_row(i, reads[i][0], reads[i][1]))
        # vertical ellipsis separator
        rows.append(html.Div(
            "⋮",
            title=f"{n - 5} reads not shown",
            style={
                "fontSize": "1rem", "color": "#666",
                "textAlign": "left", "paddingLeft": "16px",
                "lineHeight": "1", "margin": "2px 0",
                "cursor": "help",
            },
        ))
        for i in range(n - 2, n):
            rows.append(_read_row(i, reads[i][0], reads[i][1]))

    # ── Shared legend for reference + reads ───────────────────────────────────
    legend = html.Div([
        html.Span(
            "Base: ",
            title="Each DNA base (nucleotide): A=Adenine, T=Thymine, G=Guanine, C=Cytosine, N=unknown.",
            style={"fontSize": "0.68rem", "color": AMD_GRAY_L, "cursor": "help"},
        ),
        *[
            html.Span([
                html.Span(style={
                    "display": "inline-block", "width": "10px", "height": "10px",
                    "backgroundColor": c, "borderRadius": "2px",
                    "marginRight": "2px", "verticalAlign": "middle",
                }),
                html.Span(b, title=BASE_TIPS.get(b, ""), style={
                    "fontSize": "0.68rem", "color": AMD_GRAY_L,
                    "marginRight": "8px", "cursor": "help",
                }),
            ])
            for b, c in BASE_COLORS.items()
        ],
    ], style={"marginTop": "6px"})

    return html.Div([
        html.Div(
            "Sequence preview — each column is one base (A/T/G/C)",
            style={"fontSize": "0.72rem", "color": AMD_GRAY_L,
                   "marginBottom": "6px", "fontStyle": "italic"},
        ),
        *rows,
        legend,
    ], style={
        "background": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "10px 12px",
        "overflowX": "auto",
        "fontFamily": "monospace",
    })
