# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# hipCIM Phase 4 — Dash layout + callbacks.
#
# Entry points:
#   build_hipcim_tab()              → html.Div  (called from app.py)
#   register_hipcim_callbacks(app)  → call once at startup

from __future__ import annotations

from dash import Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_DARK_4,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL, AMD_WHITE, AMD_OFF_WHITE,
)
from products.hipcim.pipeline_runner import (
    TRANSFORM_CATALOG, hipcim_available, hipcim_import_error,
    get_data_sources_status, list_wsi_files,
    WSI_CATALOG, start_wsi_download, get_wsi_download_state,
)

# ── UI helpers ────────────────────────────────────────────────────────────────

def _section_title(text: str) -> html.Div:
    return html.Div(text, style={
        "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
        "letterSpacing": "0.1em", "textTransform": "uppercase",
        "marginBottom": "10px", "paddingBottom": "6px",
        "borderBottom": f"1px solid {AMD_BORDER}",
    })


def _panel(children, style_extra: dict | None = None) -> html.Div:
    s = {
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "16px",
        "marginBottom": "16px",
    }
    if style_extra:
        s.update(style_extra)
    return html.Div(children=children, style=s)


def _run_button(btn_id: str, label: str) -> html.Button:
    return html.Button(
        label,
        id=btn_id,
        n_clicks=0,
        style={
            "background": AMD_TEAL,
            "color": "#00252b",
            "border": "none",
            "borderRadius": "4px",
            "padding": "8px 20px",
            "fontWeight": "700",
            "cursor": "pointer",
            "fontSize": "0.82rem",
            "letterSpacing": "0.04em",
        },
    )


def _status_div(div_id: str) -> html.Div:
    return html.Div(id=div_id, style={
        "color": AMD_GRAY_L, "fontSize": "0.75rem",
        "marginTop": "8px", "minHeight": "18px",
    })


# ── Transform checklist ───────────────────────────────────────────────────────

def _transform_checklist() -> dcc.Checklist:
    options = [
        {"label": f" {meta['label']}", "value": key}
        for key, meta in TRANSFORM_CATALOG.items()
    ]
    return dcc.Checklist(
        id="hipcim-ops-checklist",
        options=options,
        value=["stain_sep", "sobel", "rotate"],   # sensible defaults
        labelStyle={"display": "block", "marginBottom": "6px",
                    "color": AMD_OFF_WHITE, "fontSize": "0.82rem",
                    "cursor": "pointer"},
        inputStyle={"marginRight": "8px", "accentColor": AMD_TEAL},
    )


_LEVEL_COLOR = {
    "full": "#22c55e", "demo": "#f59e0b",
    "synthetic": "#f97316", "missing": "#ef4444",
}
_LEVEL_LABEL = {
    "full": "Full dataset",
    "demo": "Demo data (local)",
    "synthetic": "Synthetic (no data)",
    "missing": "Not found",
}


def _build_source_rows(status: dict) -> list:
    """Build the data-source row divs from a status dict (reusable in callback)."""
    def _row(name, level):
        color = _LEVEL_COLOR.get(level, AMD_GRAY_L)
        label = _LEVEL_LABEL.get(level, level)
        return html.Div(style={"display": "flex", "justifyContent": "space-between",
                               "alignItems": "center", "marginBottom": "6px"}, children=[
            html.Span(name, style={"color": AMD_GRAY_L, "fontSize": "0.72rem"}),
            html.Span(f"⬤  {label}", style={
                "color": color, "fontSize": "0.68rem", "fontWeight": "600",
            }),
        ])

    # Scoped to hipCIM's own data source — other products have their own tabs, and
    # showing their "Not found"/"Synthetic" here read as a hipCIM problem.
    return [
        _row("hipCIM (WSI)", status["hipcim"]),
    ]


def _wsi_selector() -> html.Div:
    """Dropdown to choose among available WSI files. Hidden when only 0-1 files found."""
    files = list_wsi_files()
    if len(files) <= 1:
        # Still render the component (callback needs it), but hidden
        value   = files[0]["path"] if files else ""
        options = [{"label": files[0]["name"], "value": files[0]["path"]}] if files else []
        return html.Div([
            dcc.Dropdown(id="hipcim-wsi-select", options=options, value=value,
                         clearable=False, style={"display": "none"}),
        ])

    options = [
        {"label": f['name'], "value": f['path']}
        for f in files
    ]
    return html.Div([
        _section_title("WSI File"),
        dcc.Dropdown(
            id="hipcim-wsi-select",
            options=options,
            value=options[0]["value"],
            clearable=False,
        ),
    ])


def _btn_style(enabled: bool) -> dict:
    return {
        "width": "100%", "marginTop": "6px", "padding": "6px",
        "background": "transparent",
        "border": f"1px solid {'#4a4a4a' if not enabled else AMD_GRAY_L}",
        "color": "#4a4a4a" if not enabled else AMD_GRAY_L,
        "fontSize": "0.72rem", "borderRadius": "3px",
        "cursor": "not-allowed" if not enabled else "pointer",
    }


def _data_status_panel() -> html.Div:
    """Shows current data source availability for all tabs and setup instructions."""
    status = get_data_sources_status()
    scratch_ok = status["scratch_available"]
    hipcim_ok  = status["hipcim"] != "synthetic"

    setup_note = html.Div([
        html.Button(
            "⬇  Load full dataset",
            id="hipcim-setup-btn",
            n_clicks=0,
            disabled=not scratch_ok,
            title="" if scratch_ok else "Full dataset not available in this environment",
            style=_btn_style(scratch_ok),
        ),
        # Curated H&E slide picker (OpenSlide CC0 test data)
        dcc.Dropdown(
            id="hipcim-wsi-choice",
            options=[{"label": v["label"], "value": k} for k, v in WSI_CATALOG.items()],
            value="cmu-2",
            clearable=False,
            className="dash-dropdown-wrapper",
            style={"marginTop": "8px", "fontSize": "0.72rem"},
        ),
        html.Button(
            "⬇  Download demo WSI",
            id="hipcim-download-btn",
            n_clicks=0,
            disabled=hipcim_ok,
            title="Demo slide already present" if hipcim_ok else
                  "Download a CC0 H&E slide from openslide.cs.cmu.edu",
            style=_btn_style(not hipcim_ok),
        ),
        html.Div(id="hipcim-setup-status",
                 style={"color": AMD_GRAY_L, "fontSize": "0.68rem", "marginTop": "4px"}),
        # Drives live "Downloading…" feedback; enabled only while a download runs.
        dcc.Interval(id="hipcim-download-poll", interval=1000, n_intervals=0, disabled=True),
    ])

    return html.Div([
        _section_title("Data Sources"),
        html.Div(id="hipcim-data-sources-rows", children=_build_source_rows(status)),
        setup_note,
    ], style={"marginTop": "8px"})


_MARK_STYLE = {"color": AMD_GRAY_L, "fontSize": "0.72rem"}

def _tile_size_slider() -> dcc.Slider:
    return dcc.Slider(
        id="hipcim-tile-px",
        min=128, max=1024, step=None,
        value=256,
        marks={
            128:  {"label": "128",  "style": _MARK_STYLE},
            256:  {"label": "256",  "style": _MARK_STYLE},
            512:  {"label": "512",  "style": _MARK_STYLE},
            1024: {"label": "1024", "style": _MARK_STYLE},
        },
        tooltip={"placement": "bottom", "always_visible": False},
    )


# ── Layout ────────────────────────────────────────────────────────────────────

def build_hipcim_tab() -> html.Div:
    if not hipcim_available():
        err = hipcim_import_error()
        detail_items = [
            html.Div("hipCIM not available", style={
                "color": AMD_GRAY_L, "fontWeight": "700",
                "fontSize": "1rem", "marginBottom": "8px",
            }),
            html.Div("Install GPU packages:", style={
                "color": AMD_GRAY_L, "fontSize": "0.78rem", "marginBottom": "4px",
            }),
            html.Pre(
                "pip install -r requirements/base.txt\n"
                "pip install -r requirements/rocm-7.15.0.txt",
                style={"color": AMD_GRAY_L, "fontSize": "0.75rem",
                       "fontFamily": "monospace", "background": AMD_DARK_3,
                       "padding": "8px", "borderRadius": "4px",
                       "marginBottom": "10px", "whiteSpace": "pre"},
            ),
        ]
        if err:
            detail_items.append(html.Div("Import error:", style={
                "color": AMD_GRAY_L, "fontSize": "0.72rem", "marginBottom": "4px",
            }))
            detail_items.append(html.Pre(err, style={
                "color": "#f59e0b", "fontSize": "0.72rem",
                "fontFamily": "monospace", "background": AMD_DARK_3,
                "padding": "8px", "borderRadius": "4px", "whiteSpace": "pre-wrap",
                "wordBreak": "break-all",
            }))
        return html.Div(_panel(detail_items))

    return html.Div([
        # ── Persistent global status bar ──────────────────────────────────────
        html.Div(id="hipcim-global-status", className="hipcim-status-bar", children=[
            html.Div(className="status-dot idle", id="hipcim-status-dot"),
            html.Span("Ready — select transforms and click ▶ Run Pipeline.",
                      id="hipcim-status-text",
                      style={"flex": "1"}),
        ]),

        # ── Controls ─────────────────────────────────────────────────────────
        html.Div(
            style={"display": "flex", "gap": "16px", "alignItems": "flex-start"},
            children=[
                # Left: transform selector + tile size
                _panel([
                    _section_title("Transform Pipeline"),
                    html.Div(
                        "Select transforms to run in sequence (GPU + CPU, timed):",
                        style={"color": AMD_GRAY_L, "fontSize": "0.78rem",
                               "marginBottom": "12px"},
                    ),
                    _transform_checklist(),
                    html.Div(style={"height": "16px"}),
                    _section_title("Tile Size (px)"),
                    _tile_size_slider(),
                    html.Div(style={"height": "16px"}),
                    _wsi_selector(),
                    html.Div(style={"height": "16px"}),
                    _run_button("hipcim-run-btn", "▶  Run Pipeline"),
                    html.Hr(style={"borderColor": AMD_BORDER, "margin": "14px 0"}),
                    _data_status_panel(),
                ], style_extra={"flex": "0 0 260px", "minWidth": "200px"}),

                # Right: results area (with spinner while computing)
                dcc.Loading(
                    type="circle",
                    color=AMD_TEAL,
                    children=html.Div(
                        id="hipcim-results",
                        style={"flex": "1", "minWidth": "0"},
                        children=[html.Div(
                            "Run the pipeline to see results.",
                            style={"color": AMD_GRAY_L, "fontSize": "0.82rem",
                                   "padding": "32px", "textAlign": "center",
                                   "background": AMD_DARK_3, "borderRadius": "6px",
                                   "border": f"1px solid {AMD_BORDER}"},
                        )],
                    ),
                ),
            ],
        ),
        # ── Batch throughput (GPU scales with tile count) ─────────────────────
        _panel([
            _section_title("Batch Throughput — GPU scales with tile count"),
            html.Div(
                style={"display": "flex", "gap": "16px", "alignItems": "center",
                       "marginBottom": "12px"},
                children=[
                    html.Div(
                        "Process N tiles through a grayscale → Sobel edge pipeline. The GPU "
                        "processes the whole batch on-device, so as the batch grows it "
                        "amortises fixed launch/transfer overhead — tiles/second and the "
                        "GPU speedup rise with batch size. This is the real whole-slide "
                        "metric (a slide is tens of thousands of tiles), unlike single-tile "
                        "latency.",
                        style={"color": AMD_GRAY_L, "fontSize": "0.78rem", "flex": "1"},
                    ),
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "10px"},
                        children=[
                            _run_button("batch-run-btn", "▶  Run Throughput Benchmark"),
                            _status_div("batch-status"),
                        ],
                    ),
                ],
            ),
            dcc.Loading(
                type="circle", color=AMD_TEAL,
                children=html.Div(id="batch-results", children=[
                    html.Div(
                        "Click ▶ Run Throughput Benchmark to see tiles/second and the "
                        "GPU speedup grow with batch size, plus a projected whole-slide time.",
                        style={"color": AMD_GRAY_L, "fontSize": "0.78rem",
                               "padding": "20px", "textAlign": "center",
                               "background": AMD_DARK_3, "borderRadius": "4px"},
                    )
                ]),
            ),
        ]),
        # (rocjpeg decode benchmark removed — the available Python API cannot measure a
        #  genuine GPU JPEG decode; it silently fell back to a host→device byte copy, so
        #  the numbers were not an honest decode benchmark. Batch Throughput above and the
        #  Albumentations A/B below are genuine GPU-compute comparisons.)
        # ── Albumentations A/B benchmark ─────────────────────────────────────
        _panel([
            _section_title("Albumentations A/B — CPU vs GPU"),
            html.Div(
                style={"display": "flex", "gap": "16px", "alignItems": "center",
                       "marginBottom": "12px"},
                children=[
                    html.Div(
                        "Same augmentation applied via Albumentations (CPU) and the "
                        "equivalent hipCIM/CuPy kernel (GPU). Reports the best (min) ms per "
                        "image over N repeats, after a per-op warm-up — steady-state, "
                        "excluding one-time kernel compilation. Note: for very cheap ops on a "
                        "single tile the GPU is launch-bound and CPU can win; GPU dominates at "
                        "batch scale (see Batch Throughput).",
                        style={"color": AMD_GRAY_L, "fontSize": "0.78rem", "flex": "1"},
                    ),
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "10px"},
                        children=[
                            html.Div([
                                html.Div("Tile size (px)", style={
                                    "color": AMD_GRAY_L, "fontSize": "0.68rem",
                                    "marginBottom": "4px",
                                }),
                                dcc.Slider(
                                    id="albu-tile-px",
                                    min=128, max=2048, step=None,
                                    value=512,
                                    marks={
                                        128:  {"label": "128",  "style": _MARK_STYLE},
                                        512:  {"label": "512",  "style": _MARK_STYLE},
                                        1024: {"label": "1K",   "style": _MARK_STYLE},
                                        2048: {"label": "2K",   "style": _MARK_STYLE},
                                    },
                                    tooltip={"placement": "bottom",
                                             "always_visible": False},
                                ),
                            ], style={"width": "200px"}),
                            # Subtle vertical divider between the two slider groups
                            html.Div(style={
                                "width": "1px", "height": "44px",
                                "background": AMD_BORDER,
                                "alignSelf": "center", "flexShrink": "0",
                                "margin": "0 4px",
                            }),
                            html.Div([
                                html.Div("Repeats", style={
                                    "color": AMD_GRAY_L, "fontSize": "0.68rem",
                                    "marginBottom": "4px",
                                }),
                                dcc.Slider(
                                    id="albu-n-reps",
                                    min=1, max=50, step=None,
                                    value=10,
                                    marks={
                                        1:  {"label": "1",  "style": _MARK_STYLE},
                                        10: {"label": "10", "style": _MARK_STYLE},
                                        25: {"label": "25", "style": _MARK_STYLE},
                                        50: {"label": "50", "style": _MARK_STYLE},
                                    },
                                    tooltip={"placement": "bottom",
                                             "always_visible": False},
                                ),
                            ], style={"width": "160px"}),
                            _run_button("albu-run-btn", "▶  Run A/B Benchmark"),
                            _status_div("albu-status"),
                        ],
                    ),
                ],
            ),
            dcc.Loading(
                type="circle",
                color=AMD_TEAL,
                children=html.Div(id="albu-results", children=[
                    html.Div(
                        "Click ▶ Run A/B Benchmark to compare Albumentations CPU vs hipCIM GPU.",
                        style={"color": AMD_GRAY_L, "fontSize": "0.78rem",
                               "padding": "20px", "textAlign": "center",
                               "background": AMD_DARK_3, "borderRadius": "4px"},
                    )
                ]),
            ),
        ]),
        # Hidden stores
        dcc.Store(id="hipcim-store"),
        dcc.Store(id="batch-store"),
        dcc.Store(id="albu-store"),
    ])


# ── Callbacks ─────────────────────────────────────────────────────────────────

def register_hipcim_callbacks(app) -> None:

    # Merged pipeline callback: runs compute + renders results in one shot so
    # the dcc.Loading spinner on hipcim-results covers the full computation.
    @app.callback(
        Output("hipcim-results",    "children"),
        Output("hipcim-store",      "data"),
        Output("hipcim-status-dot", "className"),
        Output("hipcim-status-text","children"),
        Input("hipcim-run-btn", "n_clicks"),
        State("hipcim-ops-checklist",  "value"),
        State("hipcim-tile-px",        "value"),
        State("hipcim-wsi-select",     "value"),
        prevent_initial_call=True,
    )
    def run_pipeline(n_clicks, selected_ops, tile_px, preferred_wsi):
        if not n_clicks:
            raise PreventUpdate
        if not selected_ops:
            return (
                [html.Div("Select at least one transform.",
                          style={"color": AMD_GRAY_L, "padding": "20px"})],
                no_update, "status-dot error", "Select at least one transform.",
            )

        from products.hipcim.pipeline_runner import run_pipeline as _run
        from products.hipcim.pipeline_viz import (
            build_speedup_column, build_metric_row,
            build_thumbnail_strip, build_tile_grid_figure,
            build_wsi_info_row,
        )

        result = _run(selected_ops, tile_px=int(tile_px or 256),
                      preferred_wsi=preferred_wsi or "")

        if result.get("error"):
            msg = result["error"][:160]
            return (
                [html.Div(f"Pipeline error: {msg}",
                          style={"color": "#ef4444", "padding": "20px",
                                 "fontSize": "0.8rem", "fontFamily": "monospace"})],
                no_update, "status-dot error", f"Pipeline error: {msg[:80]}",
            )

        steps         = result.get("steps", [])
        tile_orig     = result.get("tile_orig")
        data_fidelity = result.get("data_fidelity", "synthetic")
        device        = result.get("device", "CPU only")
        wsi_meta      = result.get("wsi_meta")

        children = []

        if steps:
            children.append(_panel([
                html.Div(style={"display": "flex", "gap": "20px",
                                "alignItems": "flex-start", "flexWrap": "wrap"},
                         children=[
                    html.Div([
                        _section_title("Summary"),
                        build_metric_row(steps, device, data_fidelity),
                        build_wsi_info_row(wsi_meta),
                    ], style={"flex": "0 0 auto"}),
                    html.Div([
                        _section_title("GPU vs CPU Timing"),
                        build_speedup_column(steps),
                    ], style={"flex": "1", "minWidth": "320px"}),
                ]),
            ]))

        if tile_orig:
            children.append(_panel([
                _section_title("Tile Grid Visualization"),
                html.Div(
                    style={"display": "flex", "gap": "16px", "alignItems": "flex-start"},
                    children=[
                        html.Div([
                            html.Div("Extracted tile with 4×4 grid overlay",
                                     style={"color": AMD_GRAY_L, "fontSize": "0.75rem",
                                            "marginBottom": "8px"}),
                            build_tile_grid_figure(tile_orig, grid_n=4),
                        ], style={"flex": "0 0 240px"}),
                        html.Div([
                            html.Div("Transform output strip",
                                     style={"color": AMD_GRAY_L, "fontSize": "0.75rem",
                                            "marginBottom": "8px"}),
                            build_thumbnail_strip(tile_orig, steps),
                        ], style={"flex": "1", "minWidth": "0"}),
                    ],
                ),
            ]))

        if result.get("warnings"):
            children.append(html.Div(
                [html.Div(f"⚠ {w}", style={"color": "#f59e0b", "fontSize": "0.72rem"})
                 for w in result["warnings"]],
                style={"padding": "8px"},
            ))

        n   = len(steps)
        msg = f"✓ {n} transform{'s' if n != 1 else ''} complete — {device}"
        return (
            children or [html.Div("No results.", style={"color": AMD_GRAY_L})],
            result, "status-dot ok", msg,
        )

    @app.callback(
        Output("batch-store",  "data"),
        Output("batch-status", "children"),
        Input("batch-run-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def run_batch(n_clicks):
        if not n_clicks:
            raise PreventUpdate
        from products.hipcim.pipeline_runner import run_batch_throughput_benchmark
        data = run_batch_throughput_benchmark(tile_px=256)
        if data.get("error"):
            return data, f"Error: {data['error'][:80]}"
        n = data["batch_sizes"][-1] if data.get("batch_sizes") else 0
        tag = f"GPU (AMD ROCm) — {data['speedup'][-1]:.1f}× at {n} tiles" \
            if data.get("has_gpu") and data.get("speedup") and data["speedup"][-1] else \
            ("GPU (AMD ROCm)" if data.get("has_gpu") else "CPU only")
        return data, f"✓ {tag}"

    @app.callback(
        Output("batch-results", "children"),
        Input("batch-store", "data"),
        prevent_initial_call=True,
    )
    def render_batch(data):
        if not data:
            raise PreventUpdate
        from products.hipcim.pipeline_viz import build_batch_throughput_chart
        if data.get("error"):
            return html.Div(f"Benchmark error: {data['error']}",
                            style={"color": AMD_RED, "fontSize": "0.8rem", "padding": "12px"})
        return build_batch_throughput_chart(data)

    @app.callback(
        Output("albu-store",  "data"),
        Output("albu-status", "children"),
        Input("albu-run-btn", "n_clicks"),
        State("albu-tile-px", "value"),
        State("albu-n-reps",  "value"),
        prevent_initial_call=True,
    )
    def run_albu(n_clicks, tile_px, n_reps):
        if not n_clicks:
            raise PreventUpdate
        from products.hipcim.pipeline_runner import run_albumentations_benchmark
        data = run_albumentations_benchmark(
            tile_px=int(tile_px or 512),
            n_reps=max(1, int(n_reps or 1)),
        )
        if data.get("error"):
            return no_update, f"Error: {data['error'][:120]}"
        n    = len(data.get("ops", []))
        reps = data.get("n_reps", 1)
        tag  = "GPU+CPU" if data["has_gpu"] else "CPU only"
        return data, f"✓ {n} augmentations benchmarked — {tag} — {reps}× repeats, {int(tile_px or 512)}px tile"

    @app.callback(
        Output("albu-results", "children"),
        Input("albu-store", "data"),
        prevent_initial_call=True,
    )
    def render_albu(data):
        if not data:
            raise PreventUpdate
        from products.hipcim.pipeline_viz import build_albumentations_chart

        ops     = data.get("ops", [])
        has_gpu = data.get("has_gpu", False)

        badges = []
        if ops:
            all_speedups = [
                o["cpu_ms"] / o["gpu_ms"]
                for o in ops
                if o.get("gpu_ms") and o["gpu_ms"] > 0
            ]
            if all_speedups:
                peak_su = max(all_speedups)
                avg_val = sum(all_speedups) / len(all_speedups)
                n_ops   = len(all_speedups)
                avg_color = "#22c55e" if avg_val > 2 else ("#f59e0b" if avg_val > 1 else "#ef4444")
                badges.append(html.Div(className="metric-badge", children=[
                    html.Div(f"{avg_val:.1f}×", className="metric-badge-value",
                             style={"color": avg_color}),
                    html.Div("",               className="metric-badge-unit"),
                    html.Div(f"Avg Speedup ({n_ops} ops)",
                             className="metric-badge-label"),
                ]))
                badges.append(html.Div(className="metric-badge", children=[
                    html.Div(f"{peak_su:.1f}×", className="metric-badge-value",
                             style={"color": "#22c55e" if peak_su > 2 else "#f59e0b"}),
                    html.Div("",                 className="metric-badge-unit"),
                    html.Div("Peak GPU Speedup", className="metric-badge-label"),
                ]))

        children = []
        if badges:
            children.append(html.Div(className="metric-row", children=badges,
                                     style={"marginBottom": "12px"}))
        children.append(build_albumentations_chart(data))
        return children

    # ── /scratch copy ──
    @app.callback(
        Output("hipcim-setup-status",     "children",  allow_duplicate=True),
        Output("hipcim-data-sources-rows","children",  allow_duplicate=True),
        Output("hipcim-status-dot",       "className", allow_duplicate=True),
        Output("hipcim-status-text",      "children",  allow_duplicate=True),
        Input("hipcim-setup-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def run_setup(n_clicks):
        if not n_clicks:
            raise PreventUpdate
        import subprocess
        try:
            r = subprocess.run(
                ["bash", "setup.sh"],
                capture_output=True, text=True, timeout=120,
                cwd=__import__("os").path.join(
                    __import__("os").path.dirname(__file__), "..", ".."
                ),
            )
            from products.hipcim.pipeline_runner import get_data_sources_status
            status = get_data_sources_status()
            rows   = _build_source_rows(status)
            if r.returncode == 0:
                return ("✓ Full dataset loaded", rows,
                        "status-dot ok", "✓ Full dataset loaded")
            msg = (r.stderr or r.stdout)[:120]
            return (f"Error: {msg}", rows,
                    "status-dot error", f"Setup error: {msg}")
        except subprocess.TimeoutExpired:
            from products.hipcim.pipeline_runner import get_data_sources_status
            rows = _build_source_rows(get_data_sources_status())
            return ("Timed out after 120 s", rows,
                    "status-dot error", "Setup timed out after 120 s")
        except Exception as exc:
            from products.hipcim.pipeline_runner import get_data_sources_status
            rows = _build_source_rows(get_data_sources_status())
            return (f"Error: {exc}", rows,
                    "status-dot error", f"Setup error: {exc}")

    # ── WSI download: start (immediate feedback) ──
    @app.callback(
        Output("hipcim-setup-status",   "children",  allow_duplicate=True),
        Output("hipcim-download-btn",   "disabled",  allow_duplicate=True),
        Output("hipcim-download-poll",  "disabled",  allow_duplicate=True),
        Output("hipcim-status-dot",     "className", allow_duplicate=True),
        Output("hipcim-status-text",    "children",  allow_duplicate=True),
        Input("hipcim-download-btn", "n_clicks"),
        State("hipcim-wsi-choice",   "value"),
        prevent_initial_call=True,
    )
    def start_download(n_clicks, slide_key):
        if not n_clicks:
            raise PreventUpdate
        fname = start_wsi_download(slide_key or "cmu-2")
        msg = f"⏳ Downloading {fname}… (this can take 1–2 min — please wait)"
        # disable the button, enable the poll interval so the UI updates live
        return (msg, True, False, "status-dot running", msg)

    # ── WSI download: poll until complete ──
    @app.callback(
        Output("hipcim-setup-status",      "children",  allow_duplicate=True),
        Output("hipcim-data-sources-rows", "children",  allow_duplicate=True),
        Output("hipcim-download-poll",     "disabled",  allow_duplicate=True),
        Output("hipcim-download-btn",      "disabled",  allow_duplicate=True),
        Output("hipcim-status-dot",        "className", allow_duplicate=True),
        Output("hipcim-status-text",       "children",  allow_duplicate=True),
        Input("hipcim-download-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_download(_n):
        st = get_wsi_download_state()
        phase = st.get("phase")
        if phase == "running":
            secs = int(st.get("elapsed", 0))
            fname = st.get("file", "slide")
            msg = f"⏳ Downloading {fname}… {secs}s elapsed"
            # keep polling; button stays disabled; don't touch the rows yet
            return (msg, no_update, False, True, "status-dot running", msg)

        rows = _build_source_rows(get_data_sources_status())
        if phase == "done":
            msg = "✓ Demo WSI downloaded — click ▶ Run Pipeline"
            # stop polling; keep button disabled (data now present)
            return (msg, rows, True, True, "status-dot ok", msg)
        if phase == "error":
            msg = f"Download error: {st.get('msg', 'unknown')}"
            # stop polling; re-enable button so the user can retry
            return (msg, rows, True, False, "status-dot error", msg)
        raise PreventUpdate
