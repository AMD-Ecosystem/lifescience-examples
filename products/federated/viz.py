# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Federated Learning surface — viz (pure Plotly figure builders, NO I/O, NO compute).

All figures are illustrative (see runner.py). Colours follow AMD Brand Guidelines:
AMD_TEAL is the AMD Life Science accent; AMD_RED is reserved and not used here.
"""

from __future__ import annotations

import math

import plotly.graph_objects as go

from components.branding import (
    AMD_TEAL, AMD_DARK, AMD_DARK_2, AMD_GRAY, AMD_GRAY_L, AMD_WHITE,
    GPU_ACTIVE, GPU_WARN, FONT_STACK,
)

_PAPER = AMD_DARK_2
_GRID = "rgba(255,255,255,0.06)"


def _base_layout(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=_PAPER,
        plot_bgcolor=_PAPER,
        font=dict(family=FONT_STACK, size=11, color=AMD_GRAY_L),
        margin=dict(l=44, r=16, t=16, b=36),
        height=height,
        showlegend=False,
    )
    return fig


def topology_figure(n_sites: int, aggregating: bool = False) -> go.Figure:
    """
    Hub-and-spoke: N site nodes around a central AMD Instinct aggregator.
    Edges light up (teal) when aggregating; data never leaves the sites.
    """
    fig = go.Figure()
    cx, cy = 0.0, 0.0
    r = 1.0
    positions = []
    for i in range(n_sites):
        ang = math.pi / 2 + 2 * math.pi * i / n_sites
        positions.append((r * math.cos(ang), r * math.sin(ang)))

    edge_color = AMD_TEAL if aggregating else "rgba(255,255,255,0.18)"
    edge_width = 3 if aggregating else 1.4
    for (x, y) in positions:
        fig.add_trace(go.Scatter(
            x=[x, cx], y=[y, cy], mode="lines",
            line=dict(color=edge_color, width=edge_width),
            hoverinfo="skip",
        ))

    # Site nodes
    fig.add_trace(go.Scatter(
        x=[p[0] for p in positions], y=[p[1] for p in positions],
        mode="markers+text",
        marker=dict(size=34, color=AMD_DARK, line=dict(color=AMD_TEAL, width=2)),
        text=[f"Site {chr(65+i)}" for i in range(n_sites)],
        textposition="bottom center",
        textfont=dict(color=AMD_GRAY_L, size=10),
        hovertemplate="%{text} — local model, private data<extra></extra>",
    ))

    # Central aggregator
    fig.add_trace(go.Scatter(
        x=[cx], y=[cy], mode="markers+text",
        marker=dict(size=54, color=AMD_TEAL, line=dict(color=AMD_WHITE, width=2),
                    symbol="hexagon"),
        text=["Global<br>model"], textposition="middle center",
        textfont=dict(color=AMD_DARK, size=10, family=FONT_STACK),
        hovertemplate="AMD Instinct aggregator — FedAvg of encrypted model updates<extra></extra>",
    ))

    fig.update_xaxes(visible=False, range=[-1.5, 1.5])
    fig.update_yaxes(visible=False, range=[-1.5, 1.5], scaleanchor="x", scaleratio=1)
    _base_layout(fig, height=300)
    fig.update_layout(margin=dict(l=8, r=8, t=8, b=8))
    return fig


def convergence_figure(history: list[dict], n_sites: int,
                       y_title: str = "Validation Dice") -> go.Figure:
    """Global vs per-site validation metric over FedAvg rounds."""
    fig = go.Figure()
    if not history:
        fig.add_annotation(
            text="Run a FedAvg round to see the global model converge",
            showarrow=False, font=dict(color=AMD_GRAY, size=12),
            x=0.5, y=0.5, xref="paper", yref="paper",
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return _base_layout(fig, height=300)

    rounds = [h["round"] for h in history]

    # Faint per-site lines
    for i in range(n_sites):
        fig.add_trace(go.Scatter(
            x=rounds, y=[h["sites"][i] for h in history],
            mode="lines", line=dict(color="rgba(158,158,158,0.35)", width=1.2),
            hovertemplate=f"Site {chr(65+i)} round %{{x}}: %{{y:.3f}}<extra></extra>",
        ))

    # Bold global line
    fig.add_trace(go.Scatter(
        x=rounds, y=[h["global"] for h in history],
        mode="lines+markers",
        line=dict(color=AMD_TEAL, width=3),
        marker=dict(size=7, color=AMD_TEAL, line=dict(color=AMD_WHITE, width=1)),
        hovertemplate="Global round %{x}: %{y:.3f}<extra></extra>",
    ))

    fig.update_xaxes(title="FedAvg round", gridcolor=_GRID, dtick=1,
                     color=AMD_GRAY_L, zeroline=False)
    fig.update_yaxes(title=y_title, gridcolor=_GRID, range=[0.35, 1.0],
                     color=AMD_GRAY_L, zeroline=False)
    return _base_layout(fig, height=300)


def roadmap_badge():
    """Prominent 'Roadmap / Next' pill so the surface is never mistaken for a shipped feature."""
    return {
        "text": "ROADMAP · NEXT",
        "color": AMD_DARK,
        "bg": GPU_WARN,
    }
