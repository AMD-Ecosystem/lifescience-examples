# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
GPU acceleration hero numbers panel.

build_hero_speedup() → html.Div  — large prominent speedup number card.
"""

from __future__ import annotations

from dash import html

from components.branding import (
    AMD_BORDER, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL,
)


def build_hero_speedup(
    speedup_x: float,
    mode_label: str,
    device_label: str,
    reference_label: str = "",
) -> html.Div:
    """Large centered speedup hero number card.

    speedup_x      — e.g. 2.31 (ratio vs baseline)
    mode_label     — e.g. "GPU Chain vs CPU · map-ont"
    device_label   — e.g. "AMD Instinct MI300X · ROCm 7.15"
    reference_label — optional secondary context, e.g. "1% HPRC subset"

    There is deliberately NO vendor-comparison parameter. This card used to accept a
    competitor gap and render a "N% vs <competitor>" badge; it was never called, and a
    public repo carrying code that renders a competitive claim is an exposure whether or
    not anything invokes it. Comparisons against our own CPU baseline go in `mode_label`.
    """
    is_win = speedup_x >= 1.0
    number_color = AMD_RED if is_win else AMD_GRAY_L
    border_color = AMD_RED if is_win else AMD_GRAY_L
    arrow = "▲" if is_win else "▼"

    number_div = html.Div(f"{speedup_x:.2f}×", style={
        "fontSize": "2.5rem",
        "fontWeight": "900",
        "color": number_color,
        "fontFamily": "JetBrains Mono, Fira Code, Courier New, monospace",
        "lineHeight": "1.0",
        "letterSpacing": "-0.02em",
    })

    caption_div = html.Div(mode_label, style={
        "fontSize": "0.62rem",
        "color": AMD_GRAY_L,
        "textTransform": "uppercase",
        "letterSpacing": "0.08em",
        "marginTop": "6px",
    })

    device_div = html.Div(device_label, style={
        "fontSize": "0.60rem",
        "color": AMD_GRAY,
        "marginTop": "2px",
    })

    children: list = [number_div, caption_div, device_div]

    if reference_label:
        children.append(html.Div(reference_label, style={
            "fontSize": "0.58rem",
            "color": AMD_GRAY,
            "marginTop": "2px",
            "fontStyle": "italic",
        }))

    return html.Div(style={
        "textAlign": "center",
        "padding": "16px 20px",
        "backgroundColor": AMD_DARK_3,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "borderTop": f"3px solid {border_color}",
    }, children=children)


def build_hero_metric(
    value: str,
    unit: str,
    mode_label: str,
    device_label: str,
    reference_label: str = "",
    accent: str = AMD_TEAL,
) -> html.Div:
    """Large centered hero number for an ABSOLUTE measurement (throughput, latency, …).

    Deliberately separate from build_hero_speedup: that one suffixes the number with "×"
    and colors it AMD_RED, which is only correct for a ratio against a baseline. Feeding an
    absolute figure through it renders e.g. 1200 tiles/sec as "1199.60×", which a customer
    reads as a 1200× speedup. Absolute metrics get their real unit and the teal accent.
    """
    number_div = html.Div([
        html.Span(value, style={"fontSize": "2.5rem", "fontWeight": "900"}),
        html.Span(f" {unit}", style={"fontSize": "0.95rem", "fontWeight": "700",
                                     "opacity": "0.75", "marginLeft": "4px"}),
    ], style={
        "color": accent,
        "fontFamily": "JetBrains Mono, Fira Code, Courier New, monospace",
        "lineHeight": "1.0",
        "letterSpacing": "-0.02em",
    })

    children: list = [
        number_div,
        html.Div(mode_label, style={
            "fontSize": "0.62rem", "color": AMD_GRAY_L, "textTransform": "uppercase",
            "letterSpacing": "0.08em", "marginTop": "6px"}),
        html.Div(device_label, style={
            "fontSize": "0.60rem", "color": AMD_GRAY, "marginTop": "2px"}),
    ]
    if reference_label:
        children.append(html.Div(reference_label, style={
            "fontSize": "0.58rem", "color": AMD_GRAY, "marginTop": "2px",
            "fontStyle": "italic"}))

    return html.Div(style={
        "textAlign": "center", "padding": "16px 20px",
        "backgroundColor": AMD_DARK_3, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "borderTop": f"3px solid {accent}",
    }, children=children)


def build_hero_row(cards: list) -> html.Div:
    """Horizontal flex row of hero speedup cards."""
    return html.Div(style={
        "display": "flex",
        "gap": "12px",
        "flexWrap": "wrap",
        "marginBottom": "16px",
    }, children=cards)
