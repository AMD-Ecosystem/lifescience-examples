# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Image builders for the federated pillar. PURE — arrays in, base64 PNG out, no I/O.

Same discipline as `genomics_viz`, and for the same reasons: one hue because every chart
is a single series (so colour carries no identity and colourblind safety stops being a
question), a muted fill with the bright brand teal reserved for the stroke (flat
``#00C2E1`` glares as a large fill on a dark surface), text in ink tokens, and a
sparkline variant for the card because a full chart is a smudge at ~140 px.

The charts answer the two questions an audience actually has about federated learning:
"did it work?" (convergence) and "who contributed?" (site data).
"""

from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use("Agg")                                            # before pyplot; no display
import matplotlib.pyplot as plt                                   # noqa: E402

from solutions.genomics_viz import (GRID, INK, INK_MUTED, SURFACE,  # noqa: E402
                                    TEAL, TEAL_FILL, TEAL_SOFT, _DPI, _PLATE)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_DPI, facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_MUTED, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK_MUTED, fontsize=8.5)
    ax.tick_params(colors=INK_MUTED, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def convergence(history: list[dict]) -> str:
    """Accuracy of the shared model after each round — did federating help?"""
    rounds = [h["round"] for h in history] or [0]
    vals = [h["global"] for h in history] or [0.0]
    fig, ax = plt.subplots(figsize=(5.6, 2.1), facecolor=SURFACE)
    ax.fill_between(rounds, vals, color=TEAL_FILL, alpha=0.95, linewidth=0)
    ax.plot(rounds, vals, color=TEAL, linewidth=1.8, marker="o", markersize=5,
            markerfacecolor=TEAL, markeredgecolor=SURFACE, markeredgewidth=1.2)
    # Label only the two points that carry the story: where it started, where it got to.
    if len(vals) > 1:
        ax.annotate(f"{vals[-1]:.3f}", xy=(rounds[-1], vals[-1]), xytext=(-4, 9),
                    textcoords="offset points", ha="right", color=INK, fontsize=8.5,
                    bbox=_PLATE)
        ax.annotate(f"{vals[0]:.3f}", xy=(rounds[0], vals[0]), xytext=(4, -12),
                    textcoords="offset points", ha="left", color=INK_MUTED, fontsize=8,
                    bbox=_PLATE)
    _style(ax, "Shared model accuracy, round by round", "Round", "Accuracy")
    ax.set_xticks(rounds)
    ax.set_ylim(0, min(1.0, max(vals) * 1.25) if vals else 1.0)
    return _png(fig)


def site_data(sizes: list[int]) -> str:
    """How much data each site holds. Uneven on purpose — real sites are."""
    labels = [f"Site {i + 1}" for i in range(len(sizes))]
    fig, ax = plt.subplots(figsize=(5.6, 1.9), facecolor=SURFACE)
    bars = ax.barh(labels, sizes, color=TEAL_SOFT, height=0.55)
    total = sum(sizes) or 1
    for b, v in zip(bars, sizes):
        ax.annotate(f"{v:,}  ({100 * v / total:.0f}%)",
                    xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8.5)
    # No x axis label: the ticks are suppressed because every bar is directly labelled.
    _style(ax, "Records held at each site — never pooled", "", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=False)
    ax.invert_yaxis()
    ax.set_xlim(0, max(sizes) * 1.3 if sizes else 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    return _png(fig)


def _spark(values, *, marker: bool = False) -> str:
    vals = [float(v) for v in values] or [0.0]
    fig, ax = plt.subplots(figsize=(3.0, 0.78), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = range(len(vals))
    ax.fill_between(xs, vals, color=TEAL_FILL, linewidth=0)
    ax.plot(xs, vals, color=TEAL, linewidth=1.3,
            marker="o" if marker else None, markersize=3)
    ax.set_ylim(0, max(vals) * 1.1 or 1)
    ax.set_xlim(0, max(len(vals) - 1, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def convergence_spark(history: list[dict]) -> str:
    return _spark([h["global"] for h in history], marker=True)


def sites_spark(sizes: list[int]) -> str:
    """A stacked proportion bar: who holds how much, readable at card size."""
    vals = [max(float(v), 0.0) for v in sizes] or [1.0]
    total = sum(vals) or 1.0
    shades = [TEAL, TEAL_SOFT, TEAL_FILL]
    fig, ax = plt.subplots(figsize=(3.0, 0.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    left = 0.0
    for i, v in enumerate(vals):
        ax.barh([0], [v / total], left=left, color=shades[i % len(shades)],
                height=0.62, edgecolor=SURFACE, linewidth=1.4)
        left += v / total
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


__all__ = ["convergence", "site_data", "convergence_spark", "sites_spark"]
