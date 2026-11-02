# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI Model Zoo visualisations (Plotly/Dash, no I/O) — AMD Life Science 26.08.

Reuses the shared foundation_viz builders (latency bar, seg-slice heatmap,
metric row) and adds a per-bundle ROCm-overlay summary card + a fidelity badge.
No runner imports here.
"""

from __future__ import annotations

from dash import html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
    AMD_RED, AMD_WHITE, GPU_WARN,
)

# Re-export the shared builders so the layout imports from one place.
from products.monai.foundation_viz import (  # noqa: F401
    build_latency_comparison_bar,
    build_seg_slice_panel,
    build_foundation_metric_row,
)

_TEAL = "#00C2E1"   # AMD Instinct/ROCm accent (brand-compliant for AMD Life Science)


def _legend_chips(legend: list[dict], n_total: int | None = None) -> html.Div:
    """Named-organ legend: color swatch + structure name, from the bundle's channel_def."""
    def _clean(name: str) -> str:
        # Bundle metadata uses snake_case ("lung_lower_lobe_left") and has a source typo
        # ("Kideny"); normalize for a clean, professional legend.
        return name.replace("_", " ").replace("Kideny", "Kidney").strip()

    chips = []
    for item in legend or []:
        chips.append(html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "6px",
            "padding": "2px 8px 2px 5px", "borderRadius": "10px",
            "backgroundColor": AMD_DARK_3, "border": f"1px solid {AMD_BORDER}"},
            children=[
                html.Span(style={"width": "11px", "height": "11px", "borderRadius": "2px",
                                 "backgroundColor": item.get("rgb", "#888"),
                                 "flexShrink": "0", "display": "inline-block"}),
                html.Span(_clean(item.get("name", "")), style={
                    "fontSize": "0.68rem", "color": AMD_GRAY_L,
                    "textTransform": "capitalize", "whiteSpace": "nowrap"}),
            ]))
    if not chips:
        return html.Div()
    # The legend lists the largest structures; say so when the slice contains more, rather
    # than showing 14 chips under a caption that claims 32 (which reads as a bug).
    extra = (n_total or 0) - len(chips)
    if extra > 0:
        chips.append(html.Div(f"+{extra} more", style={
            "display": "flex", "alignItems": "center", "padding": "2px 9px",
            "borderRadius": "10px", "backgroundColor": AMD_DARK_3,
            "border": f"1px dashed {AMD_BORDER}", "fontSize": "0.68rem",
            "color": AMD_GRAY, "whiteSpace": "nowrap"}))
    return html.Div([
        html.Div("Structures detected", style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.08em", "marginBottom": "7px", "marginTop": "12px"}),
        html.Div(chips, style={"display": "flex", "flexWrap": "wrap", "gap": "6px"}),
    ])


def _filmstrip_row(filmstrip: list[dict]) -> html.Div:
    """Row of small overlay thumbnails across the volume (low/mid/high levels)."""
    if not filmstrip:
        return html.Div()
    thumbs = [
        html.Div(style={"flex": "0 0 auto"}, children=[
            html.Img(src=(f.get("url") or f"data:image/png;base64,{f.get('png','')}"),
                     style={"width": "108px", "height": "108px", "display": "block",
                            "objectFit": "cover", "borderRadius": "4px",
                            "border": f"1px solid {AMD_BORDER}"}),
            html.Div(f.get("label", ""), style={
                "fontSize": "0.58rem", "color": AMD_GRAY, "marginTop": "4px",
                "textAlign": "center", "fontFamily": "JetBrains Mono,monospace"}),
        ]) for f in filmstrip
    ]
    return html.Div([
        html.Div("Segmentation across the volume", style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.08em", "marginBottom": "7px", "marginTop": "14px"}),
        html.Div(thumbs, style={"display": "flex", "gap": "10px", "flexWrap": "wrap"}),
    ])


def build_step_breakdown(steps: list[dict] | None, wall_s: float | None = None) -> html.Div:
    """Per-stage wall-clock for the run, so the GPU number and the perceived wait reconcile.

    The headline latency is the GPU pass alone (tens of ms). Everything else a viewer
    experiences — loading weights, preparing the volume, shipping the result to the
    browser — is real time too, and hiding it makes the headline look dishonest.
    """
    if not steps:
        return html.Div()
    total = sum(float(s.get("seconds") or 0) for s in steps)
    rows = []
    for s in steps:
        sec = float(s.get("seconds") or 0)
        pct = (sec / total * 100.0) if total > 0 else 0.0
        rows.append(html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "10px",
            "padding": "3px 0"}, children=[
            # This block renders on the LIGHT result canvas, so it needs dark-on-light
            # colors — AMD_WHITE text here is invisible, and the dark chip background
            # used elsewhere reads as a heavy black bar.
            html.Div(s.get("name", ""), style={
                "flex": "0 0 190px", "fontSize": "0.68rem", "color": AMD_GRAY}),
            html.Div(style={"flex": "1 1 auto", "height": "6px",
                            "backgroundColor": "#E4E7EA", "borderRadius": "3px",
                            "overflow": "hidden"}, children=[
                html.Div(style={"width": f"{max(pct, 1.0):.1f}%", "height": "100%",
                                "backgroundColor": _TEAL})]),
            html.Div(f"{sec * 1000:.0f} ms" if sec < 1 else f"{sec:.2f} s", style={
                "flex": "0 0 66px", "textAlign": "right", "fontSize": "0.68rem",
                "fontWeight": "600", "color": AMD_DARK,
                "fontFamily": "JetBrains Mono,monospace"}),
            html.Div(s.get("detail", ""), style={
                "flex": "0 0 200px", "fontSize": "0.62rem", "color": AMD_GRAY}),
        ]))
    head = f"Where the time went — {total:.2f} s server-side"
    if wall_s:
        head += f" · {wall_s:.2f} s end-to-end"
    return html.Div(style={"marginTop": "14px"}, children=[
        html.Div(head, style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.08em", "marginBottom": "6px"}),
        html.Div(rows),
    ])


def build_overlay_images(ct_png: str, overlay_png: str, model_name: str,
                         n_structures: int | None = None,
                         slice_desc: str | None = None,
                         legend: list[dict] | None = None,
                         filmstrip: list[dict] | None = None,
                         ct_url: str | None = None,
                         overlay_url: str | None = None,
                         n_predicted: int | None = None,
                         task_note: str | None = None) -> html.Div:
    """Input CT vs. colored segmentation overlay, rendered as two PNG <img> tiles,
    with a named-organ legend below.

    Both PNGs are precomputed (real bundle weights + the bundle's own preprocessing);
    see model_zoo_precompute.py. Base64 payloads come straight from the runner — this
    builder does no I/O and never fabricates a result.
    """
    def _tile(png_b64: str, caption: str, accent: str, url: str | None = None) -> html.Div:
        # Prefer a cached /assets URL over an inlined base64 payload: the images are the
        # same on every run, so inlining re-sent ~600 KB per click (≈2.5 s on the demo
        # link) while the GPU sat idle. Compact, fixed tile size keeps the pair reading as
        # a neat chiplet rather than two oversized panels.
        src = url if url else f"data:image/png;base64,{png_b64}"
        return html.Div(style={"flex": "0 1 340px", "maxWidth": "340px",
                               "minWidth": "240px"}, children=[
            html.Div(caption, style={"fontSize": "0.68rem", "color": AMD_GRAY_L,
                                     "marginBottom": "5px", "fontWeight": "600",
                                     "whiteSpace": "nowrap", "overflow": "hidden",
                                     "textOverflow": "ellipsis"}),
            html.Img(src=src, style={
                "width": "100%", "aspectRatio": "1 / 1", "objectFit": "cover",
                "display": "block", "borderRadius": "4px",
                "border": f"1px solid {AMD_BORDER}", "borderTop": f"3px solid {accent}"}),
        ])

    struct_txt = (f"{n_structures} anatomical structure{'s' if n_structures != 1 else ''} in view"
                  if n_structures else "segmentation")
    seg_caption = f"{model_name} — {struct_txt}"
    if slice_desc:
        seg_caption += f"  ·  {slice_desc}"

    return html.Div([
        html.Div([
            _tile(ct_png, "Input CT — real anatomy", AMD_GRAY, ct_url),
            _tile(overlay_png, seg_caption, _TEAL, overlay_url),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                  "alignItems": "flex-start"}),
        _filmstrip_row(filmstrip),
        _legend_chips(legend, n_structures),
        # Say what the model did across the whole volume, not just this slice — otherwise a
        # 130-class foundation model looks like it only found the handful shown here.
        html.Div([
            html.Span(task_note + " ", style={"color": AMD_GRAY_L}) if task_note else "",
            html.Span(
                f"Segmented {n_predicted} structures across the volume; "
                f"this cross-section shows {n_structures}. "
                if n_predicted and n_structures else ""),
            html.Span(
                f"Representative output — segmented with the {model_name} validated bundle "
                "weights (precomputed). Live latency above is measured on-GPU at click time."),
        ], style={"fontSize": "0.68rem", "color": AMD_GRAY, "fontStyle": "italic",
                  "marginTop": "10px", "lineHeight": "1.5"}),
    ])


def build_ea_badge() -> html.Span:
    """Early-Access pill for the Model Zoo (26.08 ships this component as EA)."""
    return html.Span(
        "Early Access · 26.08",
        style={"color": _TEAL, "backgroundColor": "rgba(0,194,225,0.10)",
               "border": f"1px solid {_TEAL}", "borderRadius": "3px",
               "padding": "2px 9px", "fontSize": "0.68rem", "fontWeight": "600"},
    )


def build_fidelity_badge(fidelity: str) -> html.Span:
    """Data-fidelity chip: full weights / demo weights / synthetic."""
    label, color = {
        "full":      ("Validated bundle weights", "#00C853"),
        "demo":      ("Demo weights", GPU_WARN),
        "synthetic": ("Synthetic (no weights)", AMD_GRAY),
    }.get(fidelity, ("Synthetic", AMD_GRAY))
    return html.Span(
        label,
        style={"color": color, "border": f"1px solid {color}",
               "borderRadius": "3px", "padding": "2px 9px",
               "fontSize": "0.66rem", "fontWeight": "600"},
    )


def build_overlay_card(bundle: str, overlay: list[str]) -> html.Div:
    """Summarise the AMD ROCm overlay (inference_rocm.json) applied to a bundle."""
    chips = [
        html.Span(o, style={
            "color": AMD_GRAY_L, "backgroundColor": AMD_DARK_3,
            "border": f"1px solid {AMD_BORDER}", "borderRadius": "3px",
            "padding": "2px 8px", "fontSize": "0.64rem",
        })
        for o in overlay
    ]
    return html.Div(style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "padding": "12px 14px", "marginTop": "10px",
    }, children=[
        html.Div("AMD ROCm overlay", style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "marginBottom": "6px",
        }),
        html.Div(f"inference_rocm.json · {bundle}", style={
            "fontSize": "0.72rem", "color": AMD_WHITE,
            "fontFamily": "JetBrains Mono,Fira Code,monospace", "marginBottom": "8px",
        }),
        html.Div(chips, style={"display": "flex", "gap": "6px", "flexWrap": "wrap"}),
        html.Div(
            "Weights are unmodified — the overlay applies channels-last 3D memory format, "
            "BF16 autocast, and device-aware checkpoint loading at inference time.",
            style={"fontSize": "0.64rem", "color": AMD_GRAY, "marginTop": "8px",
                   "fontStyle": "italic"},
        ),
    ])
