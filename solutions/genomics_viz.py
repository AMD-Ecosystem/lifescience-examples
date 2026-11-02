# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Image builders for the genomics pillar. PURE — takes arrays, returns base64 PNG, no I/O.

WHY THESE CHARTS, AND NOT OTHERS
The imaging pillar has a segmentation overlay, so it reads as a result. Genomics had only
counts. These three are the honest visual signal that genomics actually produces, one per
stage, each derived from the artefact that stage wrote:

  coverage_profile   from the sorted BAM  — how evenly the reads cover the genome
  variant_density    from the VCF         — where the differences are
  variant_types      from the VCF         — what kind of differences they are

DESIGN DECISIONS, and the reasons (see the dataviz method):
  * Form follows the data's job. Coverage and density are magnitude over genomic
    position → filled area. Variant types are three labelled categories → horizontal
    bars with the value at the end of each bar.
  * ONE hue, not a categorical palette. Every chart is a single series, so colour carries
    no identity: the axis label does. That removes the whole class of colourblind-safety
    problems rather than mitigating it.
  * Sequential teal, NOT flat brand teal. The palette validator puts #00C2E1 at lightness
    0.749, outside the band for a large fill on a dark surface — it glares. So the fill is
    a muted step and the bright brand teal is kept for the 2 px stroke, where it reads as
    an accent. Contrast of the stroke against the surface passes (>= 3:1).
  * Text wears ink tokens (white / grey), never the series colour.
  * Recessive grid, no frame, selective direct labels — a number on the few points that
    carry meaning (mean, peak), never on every point.
  * AMD red is never used here: it is Radeon-only, and this is Instinct work.
"""

from __future__ import annotations

import base64
import io

# Non-interactive backend MUST be selected before pyplot is imported — the app has no
# display and matplotlib otherwise tries to pick a GUI backend and fails at import.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.ticker import FuncFormatter                       # noqa: E402

# ── Surface + sequential teal ramp ───────────────────────────────────────────
SURFACE = "#12191B"        # matches the dark card the PNG sits on
INK = "#E8E8E8"            # primary text
INK_MUTED = "#8A8A8A"      # axis labels, secondary text
GRID = "#243034"           # recessive grid
TEAL = "#00C2E1"           # AMD Instinct accent — the 2 px stroke
TEAL_FILL = "#0E4A57"      # muted step of the same hue for the area fill
TEAL_SOFT = "#1E7C90"      # mid step, for bars


# The drill-down renders these at the full width of its main column (~950 px). At the
# original 130 dpi a 5.6in figure is 728 px and had to be upscaled there, which blurs the
# 1px grid and the 8pt labels. 170 dpi lands at ~950 px: 1:1 in the drill-down, a clean
# downscale in the outcome band and the card thumbnail.
_DPI = 170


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


def _mb(x, _pos):
    return f"{x / 1e6:.1f}"


# A direct label sitting on top of a dense trace is unreadable, and both of these
# charts are dense everywhere. Give every annotation an opaque surface plate so it
# punches through the marks instead of competing with them.
_PLATE = dict(facecolor=SURFACE, edgecolor="none", pad=2.0, alpha=0.92)


def coverage_profile(positions, depths, mean_depth: float | None = None) -> str:
    """Read depth across the genome. One series: how evenly the reads landed."""
    fig, ax = plt.subplots(figsize=(5.6, 2.1), facecolor=SURFACE)
    ax.fill_between(positions, depths, color=TEAL_FILL, alpha=0.95, linewidth=0)
    ax.plot(positions, depths, color=TEAL, linewidth=1.4, solid_capstyle="round")
    if mean_depth:
        ax.axhline(mean_depth, color=INK_MUTED, linewidth=1.0,
                   linestyle=(0, (4, 3)), alpha=0.85)
        # Direct-label only the line that carries meaning, not every point.
        # Pinned to the axes corner, not to a data point: anchored at the right
        # data edge it was clipped, and at the left it sat under the trace.
        ax.annotate(f"mean {mean_depth:.0f}×",
                    xy=(0.995, 0.93), xycoords="axes fraction",
                    ha="right", va="center",
                    color=INK_MUTED, fontsize=8, bbox=_PLATE)
    _style(ax, "Read depth across the genome", "Genome position (Mb)", "Depth (×)")
    ax.xaxis.set_major_formatter(FuncFormatter(_mb))
    # Headroom so a peak touching the top edge does not run into the title.
    ax.set_ylim(0, max(depths) * 1.18 if len(depths) else 1)
    ax.set_xlim(positions[0], positions[-1])
    return _png(fig)


def variant_density(bin_starts, counts, bin_kb: int) -> str:
    """Where the called variants sit along the genome."""
    fig, ax = plt.subplots(figsize=(5.6, 2.1), facecolor=SURFACE)
    ax.fill_between(bin_starts, counts, color=TEAL_FILL, alpha=0.95,
                    linewidth=0, step="mid")
    ax.step(bin_starts, counts, where="mid", color=TEAL, linewidth=1.4)
    peak_i = max(range(len(counts)), key=lambda i: counts[i]) if counts else 0
    if counts:
        # Sits beside the peak rather than above it, so it never stacks under the
        # title, and flips to the left when the peak is near the right edge.
        near_end = bin_starts[peak_i] > (bin_starts[0] + bin_starts[-1]) / 2
        ax.annotate(f"peak {counts[peak_i]} / {bin_kb} kb",
                    xy=(bin_starts[peak_i], counts[peak_i]),
                    xytext=(-7 if near_end else 7, -2),
                    textcoords="offset points",
                    ha="right" if near_end else "left", va="top",
                    color=INK_MUTED, fontsize=8, bbox=_PLATE)
    _style(ax, f"Called variants per {bin_kb} kb",
           "Genome position (Mb)", "Variants")
    ax.xaxis.set_major_formatter(FuncFormatter(_mb))
    # Headroom keeps the tallest bin clear of the title band.
    ax.set_ylim(0, max(counts) * 1.2 if counts else 1)
    if bin_starts:
        ax.set_xlim(bin_starts[0], bin_starts[-1])
    return _png(fig)


def variant_types(counts: dict) -> str:
    """SNV / insertion / deletion split. Three labelled bars — the label carries
    identity, so no second hue is needed and colourblind safety is moot."""
    order = [k for k in ("SNV", "Insertion", "Deletion") if k in counts]
    vals = [counts[k] for k in order]
    fig, ax = plt.subplots(figsize=(5.6, 1.75), facecolor=SURFACE)
    bars = ax.barh(order, vals, color=TEAL_SOFT, height=0.55)
    for b in bars:                      # 4px-equivalent rounded data end
        b.set_linewidth(0)
    total = sum(vals) or 1
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:,}  ({100 * v / total:.0f}%)",
                    xy=(b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=8.5)
    # No x axis label: the ticks are suppressed (every bar is directly labelled),
    # so "Count" would caption an axis that is not drawn.
    _style(ax, "What kind of differences", "", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=False)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.3 if vals else 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    return _png(fig)


def sparkline(values, *, kind: str = "area") -> str:
    """A label-free miniature of a series, for the ~140 px card thumbnail.

    A full chart CANNOT be read at card size — shrinking one just produces a smudge with
    unreadable 8pt labels, which is exactly what the first attempt did. A sparkline is the
    right artefact for that slot: drop the axes, grid, title and every label, keep only the
    shape, and draw it thick enough to survive the downscale. The card then carries a
    visual signal ("coverage is even", "variants are spread") and the legible chart lives
    in the drill-down and the outcome band, where there is room for it.
    """
    vals = [float(v) for v in values] or [0.0]
    fig, ax = plt.subplots(figsize=(3.0, 0.78), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = range(len(vals))
    if kind == "step":
        ax.fill_between(xs, vals, color=TEAL_FILL, step="mid", linewidth=0)
        ax.step(xs, vals, where="mid", color=TEAL, linewidth=1.1)
    else:
        ax.fill_between(xs, vals, color=TEAL_FILL, linewidth=0)
        ax.plot(xs, vals, color=TEAL, linewidth=1.1, solid_capstyle="round")
    ax.set_ylim(0, max(vals) * 1.05 or 1)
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


def types_spark(counts: dict) -> str:
    """A one-bar miniature of the SNV / insertion / deletion split, for the outcome card.

    The outcome card used to borrow the variant-density sparkline, which made it a
    pixel-for-pixel copy of the Clair3 card beside it — the chain read as though the last
    step produced nothing new. This is a miniature of the chart the outcome band actually
    shows, so card and band agree.
    """
    order = [k for k in ("SNV", "Insertion", "Deletion") if k in counts]
    vals = [max(float(counts[k]), 0.0) for k in order]
    total = sum(vals) or 1.0
    # Light -> dark along one hue: the segments are ordered, not unrelated categories.
    shades = [TEAL, TEAL_SOFT, TEAL_FILL]
    fig, ax = plt.subplots(figsize=(3.0, 0.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    left = 0.0
    for v, c in zip(vals, shades):
        # A 2px surface gap between segments, so a sliver never fuses with its neighbour.
        ax.barh([0], [v / total], left=left, color=c, height=0.62,
                edgecolor=SURFACE, linewidth=1.4)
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


__all__ = ["coverage_profile", "variant_density", "variant_types",
           "sparkline", "types_spark"]
