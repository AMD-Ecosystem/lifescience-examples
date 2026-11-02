# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAILabel tab (AMD Life Science 26.08, Early Access) — Dash layout + callbacks.

MONAILabel 0.8.5 is a server product (active-learning annotation), so this tab is
a connection-status + capabilities panel rather than an embedded annotator. When a
MONAILabel server is reachable (ROCMLS_MONAILABEL_HOST) it shows live server info
and ROCm GPU telemetry via the /gpu endpoint added in 0.8.5; otherwise it shows how
to launch one. The AMD ROCm port touches only 3 files and leaves the API unmodified.

Entry points:
  build_monailabel_tab()              → html.Div
  register_monailabel_callbacks(app)  → call once from app.py at startup
"""

from __future__ import annotations

import copy
import threading
import time

from dash import Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

import config
from components.branding import (
    AMD_BORDER, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
    AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN as GPU_WARN_LOCAL,
)
from components.longpoll import longpoll_token, wait_until
from products.monailabel import runner, viz

# ── Live auto-segmentation run state (one slot; single-user demo) ─────────────
_ML_RUN: dict = {"running": False, "result": None}
_ML_LOCK = threading.Lock()
_AUTO_SEG_MODEL = "deepedit_seg"   # the radiology app's automatic segmentation model
_ALL_ORGANS = runner._ALL_ORGANS   # sentinel for the "All structures" choice


def _run_auto_seg_thread(host: str, model: str, volume: str | None,
                         organ: str | None, labels: dict | None) -> None:
    with _ML_LOCK:
        _ML_RUN["running"] = True
        _ML_RUN["result"] = None
    try:
        res = runner.run_auto_seg(host, model or _AUTO_SEG_MODEL,
                                  volume=volume, organ=organ, labels=labels)
    except Exception as exc:                                     # noqa: BLE001
        res = {"ok": False, "error": str(exc)}
    with _ML_LOCK:
        _ML_RUN["result"] = res
        _ML_RUN["running"] = False


def _run_state():
    with _ML_LOCK:
        return _ML_RUN["running"], copy.deepcopy(_ML_RUN["result"])


def _run_idle_panel() -> html.Div:
    return _panel([
        html.Div("Auto-segmentation — live on the server", style={
            "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "marginBottom": "8px"}),
        html.Div(
            "Click ▶ Run auto-segmentation to send a real abdominal CT to the connected "
            "MONAILabel server. It segments organs automatically on the AMD Instinct GPU via "
            "PyTorch-ROCm and returns the labelled volume — the same one-click auto-seg that "
            "bootstraps annotations from unlabelled scans (no per-customer training required).",
            style={"fontSize": "0.74rem", "color": AMD_GRAY_L, "lineHeight": "1.55"}),
    ])


def _run_running_panel(model: str = "", volume: str = "", organ: str = "") -> html.Div:
    import os
    bits = [b for b in (
        model or None,
        os.path.basename(volume) if volume else None,
        None if (not organ or organ == _ALL_ORGANS) else organ,
    ) if b]
    subject = "  ·  ".join(bits)
    return html.Div(style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderLeft": f"3px solid {AMD_TEAL}", "borderRadius": "6px", "padding": "20px 22px",
    }, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px"}, children=[
            html.Div(className="mz-run-spinner"),
            html.Div("Running auto-segmentation on AMD Instinct via ROCm…", style={
                "fontSize": "0.9rem", "fontWeight": "700", "color": AMD_WHITE}),
        ]),
        html.Div(subject, style={
            "fontSize": "0.72rem", "color": AMD_TEAL, "marginTop": "7px",
            "fontFamily": "JetBrains Mono,monospace"}) if subject else None,
        html.Div("Uploading the CT to the MONAILabel server, running the auto-seg model on "
                 "the GPU, and returning the labelled volume. First run includes model warm-up.",
                 style={"fontSize": "0.72rem", "color": AMD_GRAY, "fontStyle": "italic",
                        "marginTop": "10px", "lineHeight": "1.5"}),
    ])


def _run_result_panel(res: dict) -> html.Div:
    if not res or not res.get("ok"):
        return _panel([
            html.Div("Auto-segmentation didn't complete", style={
                "fontSize": "0.8rem", "fontWeight": "700", "color": AMD_WHITE,
                "marginBottom": "6px"}),
            html.Div((res or {}).get("error", "Unknown error") + " — is a MONAILabel server "
                     "connected? Use ↻ Refresh connection, then try again.",
                     style={"fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.5"}),
        ])
    metric = lambda v, l: html.Div(style={
        "flex": "1 1 120px", "backgroundColor": AMD_DARK_3, "borderRadius": "5px",
        "padding": "10px 12px", "border": f"1px solid {AMD_BORDER}"}, children=[
        html.Div(v, style={"fontSize": "1.05rem", "fontWeight": "700", "color": AMD_WHITE,
                           "fontFamily": "JetBrains Mono,monospace"}),
        html.Div(l, style={"fontSize": "0.58rem", "color": AMD_GRAY, "textTransform": "uppercase",
                           "letterSpacing": "0.06em", "marginTop": "2px"}),
    ])
    return _panel([
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px",
                        "marginBottom": "10px"}, children=[
            html.Div("● ", style={"color": "#00C853"}),
            html.Div(f"Auto-segmentation complete — {res.get('model')} on AMD Instinct via ROCm",
                     style={"fontSize": "0.82rem", "fontWeight": "700", "color": AMD_WHITE}),
        ]),
        html.Div([
            metric(f"{res.get('time_ms', 0):,.0f} ms", "Server round-trip"),
            metric(f"{res.get('n_structures', 0)}", "Structures segmented"),
            metric(f"{res.get('slice_idx', 0)} / {res.get('n_slices', 0)}", "Axial slice shown"),
        ], style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginBottom": "12px"}),
        # The server returns the whole multi-organ map; this is measured from it, so the
        # numbers and the picture are the same inference.
        _organ_breakdown(res),
        html.Div([
            _img_tile(res["ct_png"], f"Input CT · {res.get('ct_name', '')}", AMD_GRAY),
            _img_tile(res["overlay_png"],
                      (f"Auto-segmentation · {res['organ'].title()}"
                       if res.get("organ") and res["organ"] != _ALL_ORGANS
                       else f"Auto-segmentation · {res.get('n_structures', 0)} structures"),
                      AMD_TEAL),
        ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap",
                  "alignItems": "flex-start"}),
        html.Div("Live result from the connected MONAILabel server — a real auto-seg inference "
                 "on the AMD Instinct GPU (not precomputed).",
                 style={"fontSize": "0.68rem", "color": AMD_GRAY, "fontStyle": "italic",
                        "marginTop": "9px"}),
    ])


def _organ_breakdown(res: dict) -> html.Div | None:
    """Per-structure voxel counts from the returned label map, largest first."""
    counts = res.get("organ_counts") or []
    note = res.get("organ_note")
    if not counts and not note:
        return None
    total = sum(c["voxels"] for c in counts) or 1
    focus = res.get("organ")
    rows = []
    for c in counts:
        is_focus = focus and focus != _ALL_ORGANS and c["name"] == focus
        pct = 100.0 * c["voxels"] / total
        rows.append(html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "3px"},
            children=[
                html.Div(c["name"].title(), style={
                    "flex": "0 0 130px", "fontSize": "0.68rem",
                    "color": AMD_TEAL if is_focus else AMD_GRAY_L,
                    "fontWeight": "700" if is_focus else "400"}),
                html.Div(style={"flex": "1 1 auto", "height": "7px", "borderRadius": "3px",
                                "backgroundColor": AMD_DARK_3, "overflow": "hidden"},
                         children=html.Div(style={
                             "width": f"{max(pct, 1.2):.1f}%", "height": "100%",
                             "backgroundColor": AMD_TEAL if is_focus else "#2d6b78"})),
                html.Div(f"{c['voxels']:,}", style={
                    "flex": "0 0 82px", "textAlign": "right", "fontSize": "0.64rem",
                    "color": AMD_GRAY, "fontFamily": "JetBrains Mono,monospace"}),
            ]))
    children = []
    if note:
        children.append(html.Div(f"ⓘ {note}", style={
            "fontSize": "0.68rem", "color": GPU_WARN_LOCAL, "marginBottom": "8px"}))
    if rows:
        children += [
            html.Div("Voxels per structure · measured on the returned label map", style={
                "fontSize": "0.6rem", "color": AMD_GRAY, "textTransform": "uppercase",
                "letterSpacing": "0.06em", "marginBottom": "6px"}),
            *rows,
        ]
    return html.Div(children, style={"marginBottom": "12px"})


def _img_tile(png_b64: str, caption: str, accent: str) -> html.Div:
    return html.Div(style={"flex": "1 1 320px", "maxWidth": "420px", "minWidth": "260px"},
                    children=[
        html.Div(caption, style={"fontSize": "0.72rem", "color": AMD_GRAY_L,
                                 "marginBottom": "6px", "fontWeight": "600"}),
        html.Img(src=f"data:image/png;base64,{png_b64}", style={
            "width": "100%", "display": "block", "borderRadius": "4px",
            "border": f"1px solid {AMD_BORDER}", "borderTop": f"3px solid {accent}"}),
    ])


def _panel(children, extra=None) -> html.Div:
    style = {"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
             "borderRadius": "6px", "padding": "16px 18px"}
    if extra:
        style.update(extra)
    return html.Div(style=style, children=children)


def _info_panel() -> html.Div:
    def _row(title, body):
        return html.Div(style={"marginBottom": "10px"}, children=[
            html.Div(title, style={"fontSize": "0.74rem", "fontWeight": "700",
                                  "color": AMD_WHITE, "marginBottom": "2px"}),
            html.Div(body, style={"fontSize": "0.72rem", "color": AMD_GRAY_L,
                                 "lineHeight": "1.45"}),
        ])
    return _panel([
        html.Div("MONAILabel on AMD Instinct", style={
            "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "marginBottom": "10px"}),
        _row("Runs unchanged on ROCm",
             "Standard MONAILabel runs on AMD Instinct GPUs via PyTorch-ROCm — the framework "
             "API, apps, and plugins are all upstream, no application changes required."),
        _row("Validated",
             "Interactive segmentation, auto-segmentation, and model fine-tuning on AMD "
             "Instinct GPUs via PyTorch-ROCm."),
        _row("Known issue (26.08)",
             "Pathology app workflows are not validated in this release."),
    ])


def _field(label: str, children) -> html.Div:
    """One labelled control in the run-configuration stack."""
    return html.Div(style={"marginBottom": "12px"}, children=[
        html.Div(label, style={
            "fontSize": "0.62rem", "color": AMD_GRAY, "textTransform": "uppercase",
            "letterSpacing": "0.06em", "marginBottom": "5px"}),
        *children,
    ])


def _volume_options() -> tuple[list[dict], str | None]:
    try:
        vols = runner.list_volumes()
    except Exception:                                            # noqa: BLE001
        vols = []
    opts = [{"label": v["label"], "value": v["path"]} for v in vols]
    return opts, (opts[0]["value"] if opts else None)


def _model_options(info: dict | None):
    """Dropdown options, the models metadata to stash, and the note for the default pick.

    Models that need per-voxel prompts (SAM2's deepgrow, the GraphCut scribbles models)
    are listed but disabled: they are real capabilities of this server, and hiding them
    would understate it — but they cannot be driven from a single button, so offering
    them as if they could would just produce a confusing failure.
    """
    try:
        models = runner.list_models(info)
    except Exception:                                            # noqa: BLE001
        models = []
    opts, meta = [], {}
    for m in models:
        suffix = f"  ·  {m['note']}"
        opts.append({"label": f"{m['key']}{suffix}", "value": m["key"],
                     "disabled": not m["one_click"]})
        meta[m["key"]] = {"labels": m["labels"], "note": m["note"],
                          "one_click": m["one_click"], "type": m["type"]}
    first = next((m["key"] for m in models if m["one_click"]), None)
    note = ""
    if models:
        n_inter = sum(1 for m in models if not m["one_click"])
        note = (f"{len(models)} models on this server"
                + (f"; {n_inter} need click or scribble prompts and are driven from a "
                   "viewer such as OHIF, not from here." if n_inter else "."))
    return opts, (first or _AUTO_SEG_MODEL), meta, note


def _organ_options(labels: dict | None) -> list[dict]:
    labels = labels or {}
    opts = [{"label": "All structures", "value": _ALL_ORGANS}]
    opts += [{"label": name.title(), "value": name}
             for name, idx in sorted(labels.items(), key=lambda kv: kv[1])
             if int(idx) != 0]
    return opts


def build_monailabel_tab() -> html.Div:
    # Probe once at build time so the right panel + connection card populate immediately
    # (short-timeout network I/O; degrades to the offline card if the server isn't up yet).
    try:
        probe0 = runner.probe_server(config.MONAILABEL_HOST, config.MONAILABEL_TIMEOUT)
    except Exception:                                            # noqa: BLE001
        probe0 = {"reachable": False, "host": config.MONAILABEL_HOST, "error": "Probing…"}
    connected0 = bool(probe0.get("reachable"))

    vol_opts0, vol_val0 = _volume_options()
    model_opts0, model_val0, models_meta0, model_note0 = _model_options(probe0.get("info"))
    organ_opts0 = _organ_options((models_meta0.get(model_val0) or {}).get("labels"))

    left_col = html.Div(className="monai-left-col", children=[
        _panel([
            html.Div(style={"display": "flex", "alignItems": "center",
                            "justifyContent": "space-between", "marginBottom": "10px"},
                     children=[
                html.Div("Server connection", style={
                    "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
                    "letterSpacing": "0.06em"}),
                viz.build_ea_badge(),
            ]),
            html.Div(id="monailabel-status-card", children=viz.build_status_card(probe0)),
            html.Button("↻ Refresh connection", id="monailabel-refresh-btn", n_clicks=0,
                        style={"marginTop": "12px", "width": "100%",
                               "backgroundColor": AMD_DARK_3, "color": AMD_WHITE,
                               "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
                               "padding": "8px 0", "fontSize": "0.78rem", "cursor": "pointer"}),
        ]),
        # Live auto-segmentation run control
        html.Div(style={"marginTop": "14px"}, children=[_panel([
            html.Div("Try it — auto-segmentation", style={
                "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
                "letterSpacing": "0.06em", "marginBottom": "8px"}),
            html.Div("Pick a study, a model and the structure you care about, then run it "
                     "live on the AMD Instinct GPU via the connected server.",
                     style={"fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.5",
                            "marginBottom": "12px"}),

            _field("Input volume", [
                dcc.Dropdown(id="monailabel-volume-dd", options=vol_opts0,
                             value=vol_val0, clearable=False, optionHeight=42,
                             placeholder="No study volumes found",
                             className="dash-dropdown-wrapper"),
                dcc.Upload(id="monailabel-upload", accept=".nii,.gz,.nii.gz",
                           multiple=False, children=html.Div(
                    "⬆  Drop a .nii.gz here, or click to browse",
                    style={"fontSize": "0.68rem", "color": AMD_GRAY_L}),
                    style={"marginTop": "7px", "padding": "9px 10px", "textAlign": "center",
                           "border": f"1px dashed {AMD_BORDER}", "borderRadius": "4px",
                           "cursor": "pointer", "backgroundColor": AMD_DARK_3}),
                html.Div(id="monailabel-upload-msg", style={
                    "fontSize": "0.66rem", "marginTop": "6px", "lineHeight": "1.4"}),
            ]),

            _field("Model", [
                dcc.Dropdown(id="monailabel-model-dd", options=model_opts0,
                             value=model_val0, clearable=False, optionHeight=42,
                             placeholder="Connect a server to list models",
                             className="dash-dropdown-wrapper"),
                html.Div(id="monailabel-model-note", children=model_note0, style={
                    "fontSize": "0.66rem", "color": AMD_GRAY, "marginTop": "6px",
                    "lineHeight": "1.4"}),
            ]),

            _field("Structure", [
                dcc.Dropdown(id="monailabel-organ-dd", options=organ_opts0,
                             value=_ALL_ORGANS, clearable=False,
                             className="dash-dropdown-wrapper"),
            ]),

            html.Button("▶  Run auto-segmentation", id="monailabel-run-btn", n_clicks=0,
                        style={"width": "100%", "backgroundColor": AMD_TEAL, "color": "#00252b",
                               "border": "none", "borderRadius": "4px", "padding": "10px 0",
                               "fontSize": "0.85rem", "fontWeight": "700", "cursor": "pointer",
                               "letterSpacing": "0.03em", "marginTop": "4px"}),
            html.Div(id="monailabel-run-hint",
                     children=("" if connected0 else
                               "Waiting for the server to connect…"),
                     style={"fontSize": "0.68rem", "color": AMD_GRAY, "marginTop": "8px",
                            "fontStyle": "italic"}),
        ])]),
        html.Div(style={"marginTop": "14px"}, children=[_info_panel()]),
    ])

    right_col = html.Div(className="monai-right-col", children=[
        html.Div(id="monailabel-run-result", children=_run_idle_panel(),
                 style={"marginBottom": "14px"}),
        html.Div(id="monailabel-gpu-card", children=viz.build_gpu_card(probe0.get("gpu"))),
    ])

    return html.Div([
        html.Div(className="hipcim-status-bar", children=[
            html.Div(id="monailabel-status-dot",
                     className="status-dot ok" if connected0 else "status-dot idle"),
            html.Span(id="monailabel-status-text",
                      children=("Connected — MONAILabel server on AMD Instinct" if connected0
                                else "Checking for a MONAILabel server…")),
        ]),
        html.Div(className="monai-two-col", style={"marginTop": "14px"}, children=[
            left_col, right_col,
        ]),
        # Slow auto-refresh for status/telemetry (server probe does short-timeout I/O).
        dcc.Interval(id="monailabel-interval", interval=15000, n_intervals=0),
        # Fast poll only while an auto-seg run is in flight.
        # Long-poll trigger: set on click, a dedicated callback then holds ONE request open
        # until the run finishes. The interval below is only a dropped-request fallback,
        # because timer polling gets throttled when the window is backgrounded/occluded.
        dcc.Store(id="monailabel-longpoll", data=None),
        # {model_key: {labels, note, one_click, type}} — refreshed whenever the server is
        # re-probed, so the organ list always matches the model actually selected.
        dcc.Store(id="monailabel-models-store", data=models_meta0),
        dcc.Interval(id="monailabel-run-interval", interval=2000, disabled=True, n_intervals=0),
    ])


def register_monailabel_callbacks(app) -> None:

    @app.callback(
        Output("monailabel-status-card", "children"),
        Output("monailabel-gpu-card",    "children"),
        Output("monailabel-status-dot",  "className"),
        Output("monailabel-status-text", "children"),
        Output("monailabel-interval",    "interval"),
        Input("monailabel-interval",     "n_intervals"),
        Input("monailabel-refresh-btn",  "n_clicks"),
        prevent_initial_call=False,
    )
    def _refresh(_n, _clicks):
        probe = runner.probe_server(config.MONAILABEL_HOST, config.MONAILABEL_TIMEOUT)
        status_card = viz.build_status_card(probe)
        gpu_card    = viz.build_gpu_card(probe.get("gpu"))
        if probe.get("reachable"):
            info = probe.get("info") or {}
            dot  = "status-dot ok"
            text = f"Connected — MONAILabel v{info.get('version', '?')} at {probe['host']}"
        else:
            dot  = "status-dot idle"
            text = f"No MONAILabel server at {probe['host']} — see launch instructions."
        # Poll hard while disconnected so a server that is still loading its models is
        # picked up within seconds; back off once connected (the probe does network I/O).
        return status_card, gpu_card, dot, text, (15_000 if probe.get("reachable") else 4_000)

    # ── Model list follows the server ─────────────────────────────────────────
    @app.callback(
        Output("monailabel-model-dd",     "options"),
        Output("monailabel-model-dd",     "value"),
        Output("monailabel-models-store", "data"),
        # Shared with _organs_for_model — EVERY writer of a shared output needs
        # allow_duplicate, including this, the first registrant. Without it Dash silently
        # refuses to register the other callback and the note never updates on model change.
        Output("monailabel-model-note",   "children", allow_duplicate=True),
        Input("monailabel-interval",    "n_intervals"),
        Input("monailabel-refresh-btn", "n_clicks"),
        State("monailabel-model-dd",    "value"),
        prevent_initial_call="initial_duplicate",
    )
    def _refresh_models(_n, _clicks, current):
        probe = runner.probe_server(config.MONAILABEL_HOST, config.MONAILABEL_TIMEOUT)
        opts, first, meta, note = _model_options(probe.get("info"))
        if not opts:
            raise PreventUpdate
        # Keep the user's pick across refreshes unless the server stopped offering it.
        keep = current if any(o["value"] == current and not o.get("disabled")
                              for o in opts) else first
        return opts, keep, meta, note

    # ── Structure list follows the chosen model ───────────────────────────────
    @app.callback(
        Output("monailabel-organ-dd",   "options"),
        Output("monailabel-organ-dd",   "value"),
        Output("monailabel-model-note", "children", allow_duplicate=True),
        Input("monailabel-model-dd",     "value"),
        State("monailabel-models-store", "data"),
        State("monailabel-organ-dd",     "value"),
        prevent_initial_call=True,
    )
    def _organs_for_model(model, meta, current):
        entry = (meta or {}).get(model) or {}
        opts = _organ_options(entry.get("labels"))
        # Preserve the selected structure if the new model also segments it.
        keep = current if any(o["value"] == current for o in opts) else _ALL_ORGANS
        labels = entry.get("labels") or {}
        note = (f"{model}: {entry.get('note', '')} · "
                f"{len(labels)} labelled structures" if labels
                else f"{model}: {entry.get('note', '')}")
        return opts, keep, note

    # ── Upload a study ────────────────────────────────────────────────────────
    @app.callback(
        Output("monailabel-volume-dd",  "options"),
        Output("monailabel-volume-dd",  "value"),
        Output("monailabel-upload-msg", "children"),
        Input("monailabel-upload", "contents"),
        State("monailabel-upload", "filename"),
        prevent_initial_call=True,
    )
    def _handle_upload(contents, filename):
        if not contents:
            raise PreventUpdate
        res = runner.save_upload(filename, contents)
        opts, default = _volume_options()
        if not res.get("ok"):
            return opts, no_update, html.Span(
                f"✕ {res.get('error', 'upload failed')}", style={"color": AMD_RED})
        shape = "×".join(str(x) for x in res.get("shape", ()))
        return opts, res["path"], html.Span(
            f"✓ {res['name']} · {shape} voxels · {res['size_mb']} MB — selected.",
            style={"color": AMD_TEAL})

    # ── Live auto-segmentation: start ─────────────────────────────────────────
    @app.callback(
        Output("monailabel-run-result",   "children", allow_duplicate=True),
        Output("monailabel-run-interval", "disabled", allow_duplicate=True),
        Output("monailabel-run-btn",      "disabled", allow_duplicate=True),
        Output("monailabel-longpoll",     "data",     allow_duplicate=True),
        Input("monailabel-run-btn", "n_clicks"),
        State("monailabel-volume-dd", "value"),
        State("monailabel-model-dd",  "value"),
        State("monailabel-organ-dd",  "value"),
        State("monailabel-models-store", "data"),
        prevent_initial_call=True,
    )
    def _start_run(n, volume, model, organ, models_meta):
        if not n:
            raise PreventUpdate
        running, _ = _run_state()
        if running:
            raise PreventUpdate
        model = model or _AUTO_SEG_MODEL
        labels = ((models_meta or {}).get(model) or {}).get("labels") or {}
        threading.Thread(
            target=_run_auto_seg_thread,
            args=(config.MONAILABEL_HOST, model, volume, organ, labels),
            daemon=True, name="monailabel-autoseg").start()
        # Interval stays DISABLED — delivery rides on the long-poll below. See _deliver_run.
        return _run_running_panel(model, volume, organ), True, True, longpoll_token()

    # ── Live auto-segmentation: deliver via long-poll ─────────────────────────
    @app.callback(
        Output("monailabel-run-result",   "children", allow_duplicate=True),
        Output("monailabel-run-interval", "disabled", allow_duplicate=True),
        Output("monailabel-run-btn",      "disabled", allow_duplicate=True),
        Input("monailabel-longpoll", "data"),
        prevent_initial_call=True,
    )
    def _deliver_run(token):
        """Hold one request open until the auto-seg finishes, then return it in that reply.

        Same fix as the Model Zoo tab: delivery used to ride on `dcc.Interval`, and browsers
        throttle `setInterval` when the page is backgrounded — Chrome also does it when the
        window is merely occluded — so the poll stopped firing and the spinner sat there
        until the user switched away and back. An in-flight fetch is not throttled that way.
        """
        if not token:
            raise PreventUpdate

        def _ready() -> bool:
            running, result = _run_state()
            return (not running) and result is not None

        if wait_until(_ready):
            _, result = _run_state()
            return _run_result_panel(result), True, False
        # Overran the hold — hand back to the interval fallback rather than stranding the UI.
        return no_update, False, no_update

    # ── Fallback poll (only used if the long-poll request is dropped) ─────────
    @app.callback(
        Output("monailabel-run-result",   "children", allow_duplicate=True),
        Output("monailabel-run-interval", "disabled", allow_duplicate=True),
        Output("monailabel-run-btn",      "disabled", allow_duplicate=True),
        Input("monailabel-run-interval", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_run(_n):
        running, result = _run_state()
        if running or result is None:
            raise PreventUpdate
        return _run_result_panel(result), True, False
