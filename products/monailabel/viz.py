# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAILabel visualisations (Plotly/Dash, no I/O) — AMD Life Science 26.08.

Renders the server status / capabilities / live GPU-telemetry cards. No pre-recorded
performance numbers are shown — this is a live demo, not a benchmark run. No runner imports.
"""

from __future__ import annotations

import re

import plotly.graph_objects as go
from dash import dcc, html

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
    AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN,
)

_TEAL  = "#00C2E1"
_GREEN = "#00C853"


def build_ea_badge() -> html.Span:
    return html.Span("Early Access · 26.08", style={
        "color": _TEAL, "backgroundColor": "rgba(0,194,225,0.10)",
        "border": f"1px solid {_TEAL}", "borderRadius": "3px",
        "padding": "2px 9px", "fontSize": "0.68rem", "fontWeight": "600"})


def build_status_card(probe: dict) -> html.Div:
    """Green 'online' card with server info, or amber 'offline' card + launch help."""
    host = probe.get("host", "")
    if probe.get("reachable"):
        info    = probe.get("info") or {}
        name    = info.get("name", "MONAILabel server")
        version = str(info.get("version") or "").strip()
        # The server derives its version from versioneer; without git metadata that comes
        # back as "0+unknown", and the app name embeds it too ("… - Radiology (0+unknown)").
        # Don't surface placeholder text to a customer — drop it rather than print "v0+unknown".
        _unknown = (not version) or version.startswith("0+unknown") or version in ("—", "unknown")
        name = re.sub(r"\s*\(0\+unknown\)", "", str(name)).strip()
        models  = probe.get("models", [])
        return html.Div(style={
            "backgroundColor": "rgba(0,200,83,0.06)", "border": f"1px solid {_GREEN}",
            "borderRadius": "6px", "padding": "14px 16px",
        }, children=[
            html.Div([
                html.Span("● ", style={"color": _GREEN}),
                html.Strong(f"Connected — {name}" + ("" if _unknown else f" v{version}"),
                            style={"color": AMD_WHITE}),
            ], style={"fontSize": "0.85rem", "marginBottom": "6px"}),
            html.Div(host, style={"fontSize": "0.68rem", "color": AMD_GRAY,
                                  "fontFamily": "JetBrains Mono,monospace"}),
            html.Div(f"{len(models)} model(s): {', '.join(models) or '—'}",
                     style={"fontSize": "0.72rem", "color": AMD_GRAY_L, "marginTop": "6px"}),
        ])
    # Offline
    return html.Div(style={
        "backgroundColor": "rgba(255,179,0,0.06)", "border": f"1px solid {GPU_WARN}",
        "borderRadius": "6px", "padding": "14px 16px",
    }, children=[
        html.Div([
            html.Span("○ ", style={"color": GPU_WARN}),
            html.Strong("No MONAILabel server connected", style={"color": AMD_WHITE}),
        ], style={"fontSize": "0.85rem", "marginBottom": "6px"}),
        html.Div("The MONAILabel server is starting up on AMD Instinct — this can take a "
                 "moment on first launch while it loads its models. Use ↻ Refresh connection "
                 "to re-check.",
                 style={"fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.5"}),
    ])


def _parse_rocm_smi(text: str) -> dict | None:
    """Parse the rocm-smi 'Concise Info' data row into labeled metrics (best-effort)."""
    import re
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)          # strip ANSI
    # The device data row starts with an integer index; find the first such line that
    # also carries a temperature reading.
    for line in clean.splitlines():
        row = line.strip()
        if not re.match(r"^\d+\s", row) or "°C" not in row and "C " not in row:
            continue
        temp   = re.search(r"([\d.]+)\s*°?C", row)
        watts  = re.findall(r"([\d.]+)\s*W", row)          # [power, pwrcap]
        clocks = re.findall(r"(\d+)\s*Mhz", row)           # [sclk, mclk]
        pcts   = re.findall(r"(\d+)\s*%", row)             # [fan, vram, gpu] (trailing 2 = vram,gpu)
        did    = re.search(r"(0x[0-9a-fA-F]+)", row)
        if not temp:
            continue
        return {
            "did":    did.group(1) if did else None,
            "temp":   temp.group(1),
            "power":  watts[0] if watts else None,
            "pwrcap": watts[-1] if len(watts) > 1 else None,
            "sclk":   clocks[0] if clocks else None,
            "mclk":   clocks[1] if len(clocks) > 1 else None,
            "vram":   pcts[-2] if len(pcts) >= 2 else None,
            "gpu":    pcts[-1] if pcts else None,
        }
    return None


def _rocm_smi_card(raw: str) -> html.Div:
    """Clean, labeled GPU-telemetry card built from a live rocm-smi dump."""
    m = _parse_rocm_smi(raw)

    def _metric(value, label, accent=AMD_WHITE):
        return html.Div(style={"flex": "1 1 90px", "minWidth": "84px",
                               "backgroundColor": AMD_DARK_3, "borderRadius": "5px",
                               "padding": "9px 11px", "border": f"1px solid {AMD_BORDER}"},
            children=[
                html.Div(value, style={"fontSize": "1.02rem", "fontWeight": "700",
                                       "color": accent, "fontFamily": "JetBrains Mono,monospace"}),
                html.Div(label, style={"fontSize": "0.58rem", "color": AMD_GRAY,
                                       "textTransform": "uppercase", "letterSpacing": "0.06em",
                                       "marginTop": "2px"}),
            ])

    header = html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px",
                             "marginBottom": "10px"}, children=[
        html.Span(style={"width": "8px", "height": "8px", "borderRadius": "50%",
                         "backgroundColor": _GREEN, "boxShadow": f"0 0 6px {_GREEN}"}),
        html.Div("ROCm GPU telemetry — live from the MONAILabel server", style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em"}),
    ])

    if not m:   # parse failed — fall back to a cleaned monospace block, still readable
        import re
        return html.Div(style={"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
                               "borderRadius": "6px", "padding": "12px 14px"}, children=[
            header,
            html.Pre(re.sub(r"\x1b\[[0-9;]*m", "", raw).strip(), style={
                "fontSize": "0.58rem", "color": AMD_GRAY_L, "margin": "0",
                "fontFamily": "JetBrains Mono,monospace", "whiteSpace": "pre", "overflowX": "auto"}),
        ])

    # Each metric carries a one-line "what this tells you" caption. The strip previously
    # stretched six bare numbers across the full width with no explanation, which left a lot
    # of dead space and told a viewer nothing about why the numbers matter.
    specs = [
        ("gpu",   f"{m.get('gpu')}%",        "GPU util",      _TEAL,
         "Share of the Instinct GPU busy — spikes during inference, idles between runs"),
        ("vram",  f"{m.get('vram')}%",       "VRAM used",     _TEAL,
         "HBM held by the loaded model and the CT volume being segmented"),
        ("temp",  f"{m.get('temp')}°C",      "Junction temp", AMD_WHITE,
         "Hottest on-die sensor — headroom against the thermal limit"),
        ("power", f"{m.get('power')} W",     "Power",         AMD_WHITE,
         f"Board draw now{' of ' + str(m.get('pwrcap')) + ' W cap' if m.get('pwrcap') else ''}"),
        ("sclk",  f"{m.get('sclk')} MHz",    "SCLK",          AMD_WHITE,
         "Compute clock — climbs under load, drops back when idle"),
        ("mclk",  f"{m.get('mclk')} MHz",    "MCLK",          AMD_WHITE,
         "Memory clock feeding HBM bandwidth"),
    ]

    def _tile(value, label, accent, why):
        return html.Div(style={
            "flex": "1 1 190px", "minWidth": "170px", "backgroundColor": AMD_DARK_3,
            "borderRadius": "5px", "padding": "10px 12px",
            "border": f"1px solid {AMD_BORDER}", "borderTop": f"2px solid {accent}"},
            children=[
                html.Div(value, style={"fontSize": "1.05rem", "fontWeight": "700",
                                       "color": accent,
                                       "fontFamily": "JetBrains Mono,monospace"}),
                html.Div(label, style={"fontSize": "0.58rem", "color": AMD_GRAY_L,
                                       "textTransform": "uppercase",
                                       "letterSpacing": "0.06em", "marginTop": "2px"}),
                html.Div(why, style={"fontSize": "0.6rem", "color": AMD_GRAY,
                                     "marginTop": "5px", "lineHeight": "1.35"}),
            ])

    chips = [_tile(v, lab, acc, why) for key, v, lab, acc, why in specs if m.get(key)]
    return html.Div(style={"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
                           "borderRadius": "6px", "padding": "12px 14px"}, children=[
        header,
        html.Div(
            "Read live from the MONAILabel server's own GPU via rocm-smi — the same device "
            "serving the segmentation requests, not a separate probe. Watch GPU util and "
            "power rise while a run is in flight.",
            style={"fontSize": "0.64rem", "color": AMD_GRAY_L, "lineHeight": "1.45",
                   "marginBottom": "10px", "maxWidth": "62ch"}),
        html.Div(chips, style={"display": "flex", "flexWrap": "wrap", "gap": "8px"}),
        html.Div(f"AMD Instinct GPU · {m['did']}" if m.get("did") else "AMD Instinct GPU",
                 style={"fontSize": "0.6rem", "color": AMD_GRAY, "marginTop": "9px",
                        "fontFamily": "JetBrains Mono,monospace"}),
    ])


def build_gpu_card(gpu: dict | None) -> html.Div:
    """Render the /gpu endpoint payload (ROCm GPU memory map, new in 0.8.5)."""
    if not gpu:
        return html.Div(
            "GPU telemetry unavailable — connect a MONAILabel server to see it live.",
            style={"fontSize": "0.72rem", "color": AMD_GRAY, "fontStyle": "italic",
                   "padding": "8px 0"})
    # Newer AMD port returns a live rocm-smi dump (/logs/gpu) — parse it into a clean card.
    if isinstance(gpu, dict) and gpu.get("raw_smi"):
        return _rocm_smi_card(gpu["raw_smi"])
    rows = []
    for dev, stats in (gpu.items() if isinstance(gpu, dict) else []):
        detail = stats if isinstance(stats, str) else ", ".join(
            f"{k}: {v}" for k, v in (stats or {}).items())
        rows.append(html.Div([
            html.Span(str(dev), style={"color": AMD_WHITE, "fontWeight": "600"}),
            html.Span(f"  {detail}", style={"color": AMD_GRAY_L}),
        ], style={"fontSize": "0.72rem", "marginBottom": "4px",
                  "fontFamily": "JetBrains Mono,monospace"}))
    return html.Div(style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "padding": "12px 14px",
    }, children=[
        html.Div("ROCm GPU telemetry · /gpu", style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "marginBottom": "8px"}),
        *(rows or [html.Div("(no devices reported)", style={"color": AMD_GRAY})]),
    ])

# NOTE: a pre-recorded MI355X 7.48 ms / 311× perf bar was removed here — this is a live
# demo, not a benchmark run, and pre-recorded numbers are not shown. Real performance is
# read live from the connected MONAILabel server's /gpu endpoint (build_gpu_card).
