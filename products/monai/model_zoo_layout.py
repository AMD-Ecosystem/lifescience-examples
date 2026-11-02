# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI Model Zoo subtab (AMD Life Science 26.08, Early Access) — Dash layout + callbacks.

Five inference-validated MONAI Bundle models with AMD ROCm overlays. Mirrors the
async thread + dcc.Interval streaming pattern used by inference_layout.py, kept
self-contained (its own state dicts) so it does not collide with the Inference tab.

Entry points:
  build_model_zoo_tab()              → html.Div
  register_model_zoo_callbacks(app)  → call once from app.py at startup
"""

from __future__ import annotations

import copy
import threading
import time

from dash import Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L,
     AMD_TEAL, AMD_WHITE,
)
from products.monai.model_zoo_runner import (
    BUNDLES, run_bundle,
    bundle_weights_present, start_bundle_download, get_bundle_download_state,
)


def _is_classification(key: str) -> bool:
    return _ENTRIES.get(key, {}).get("kind") == "classification"


def _weights_present(key: str) -> bool:
    # Classification entry has no monai.bundle download — it runs on a sample H&E slide
    # if present, else synthetic patches; treat as "ready" so no download button shows.
    return True if _is_classification(key) else bundle_weights_present(key)


def _dl_hint(key: str) -> str:
    if _is_classification(key):
        return "Runs on a sample H&E slide if present, else synthetic patches."
    if bundle_weights_present(key):
        return "✓ Model weights present — inference runs on them."
    return ("No weights downloaded yet — inference uses a synthetic volume. "
            "Download the model weights to run on them.")


def _dl_btn_label(present: bool) -> str:
    return "✓  Model weights downloaded" if present else "⬇  Download model weights"
from products.monai import model_zoo_viz as mzv

# ── Async state (one slot per bundle) ────────────────────────────────────────
# Pathology tumor detection (ResNet18 classifier) folded in from the retired Inference
# tab — a classification entry (kind="classification"), rendered live (heatmap), not a
# precomputed segmentation overlay. See products/monai/MODEL_ZOO.md.
_PATHOL_KEY = "pathol"
_PATHOL_CFG = {
    "title":       "ResNet18 — Pathology Tumor Detection",
    "task":        "H&E whole-slide patch tumor classification (Camelyon)",
    "bundle":      "pathology_tumor_detection",
    "overlay":     ["channels-last", "BF16 AMP", "batch-size throughput"],
    "out_channels": 2,
    "kind":        "classification",
}
# Merged registry: validated segmentation bundles + the pathology classifier.
_ENTRIES = {**BUNDLES, _PATHOL_KEY: _PATHOL_CFG}

_KEYS = list(_ENTRIES.keys())
_LOCKS:   dict[str, threading.Lock]  = {k: threading.Lock() for k in _KEYS}
_RUNNING: dict[str, bool]            = {k: False for k in _KEYS}
_RESULTS: dict[str, dict | None]     = {k: None for k in _KEYS}
_STATUS:  dict[str, str]             = {k: "Click ▶ Run Inference to start." for k in _KEYS}


def _run_thread(key: str) -> None:
    def _progress(msg: str, _pct: float = 0.0) -> None:
        with _LOCKS[key]:
            _STATUS[key] = msg
    with _LOCKS[key]:
        _RUNNING[key] = True
        _STATUS[key]  = "Running…"
        _RESULTS[key] = None
    t_click = time.time()
    try:
        if _ENTRIES[key].get("kind") == "classification":
            from products.monai.inference_runner import run_pathol_inference
            result = run_pathol_inference(progress_cb=_progress)
        else:
            result = run_bundle(key, progress_cb=_progress)
        # True click-to-result wall time, so the breakdown reconciles with what a viewer
        # actually waited through (the GPU pass alone is only tens of ms).
        if isinstance(result, dict):
            result.setdefault("timing", {})["wall_s"] = time.time() - t_click
        with _LOCKS[key]:
            _RESULTS[key] = result
            _STATUS[key]  = result.get("error") or f"Complete — {result.get('device', '')}"
    except Exception as exc:                      # noqa: BLE001
        with _LOCKS[key]:
            _RESULTS[key] = {"error": str(exc)}
            _STATUS[key]  = f"Error: {exc}"
    finally:
        with _LOCKS[key]:
            _RUNNING[key] = False


def _safe_read(key: str) -> tuple[dict | None, str, bool]:
    with _LOCKS[key]:
        return copy.deepcopy(_RESULTS[key]), _STATUS[key], _RUNNING[key]


def _dot_cls(running: bool, result: dict | None) -> str:
    if running:
        return "status-dot running"
    if result is None:
        return "status-dot idle"
    if result.get("error"):
        return "status-dot error"
    return "status-dot ok"


# ── Static metadata ──────────────────────────────────────────────────────────
_OPTIONS = [{"label": cfg["title"], "value": k} for k, cfg in _ENTRIES.items()]
# Open on a bundle that has a precomputed colored overlay so the first impression is
# impactful (see products/monai/MODEL_ZOO.md). Falls back to the first bundle otherwise.
_DEFAULT = "wholebody_ct" if "wholebody_ct" in _KEYS else _KEYS[0]

# How long the delivery callback holds its request open waiting for a run. Comfortably
# longer than the slowest cold bundle observed (~17 s for VISTA-3D with MIOpen compiling
# its kernels), so the result lands in that response rather than depending on a timer.
_LONGPOLL_TIMEOUT_S = 120.0

_DISCLAIMER = html.Div(style={
    "display": "flex", "alignItems": "center", "gap": "8px",
    "backgroundColor": "rgba(0,194,225,0.06)", "border": "1px solid rgba(0,194,225,0.35)",
    "borderRadius": "6px", "padding": "8px 12px", "marginBottom": "12px",
}, children=[
    html.Span("ⓘ", style={"color": "#00C2E1", "flexShrink": "0"}),
    html.Span([
        html.Strong("MONAI Model Zoo (Inference) — Early Access (AMD Life Science 26.08). "),
        "Inference-validated MONAI bundles with AMD ROCm overlays, plus pathology tumor "
        "detection. Download a model's weights to run on them; otherwise a synthetic "
        "volume/patches are used for a representative timing.",
    ], style={"color": AMD_GRAY_L, "fontSize": "0.72rem", "lineHeight": "1.4"}),
])


def _panel(children, extra=None) -> html.Div:
    style = {"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
             "borderRadius": "6px", "padding": "16px 18px"}
    if extra:
        style.update(extra)
    return html.Div(style=style, children=children)


def _desc_panel(key: str) -> html.Div:
    cfg = _ENTRIES[key]
    return html.Div([
        html.Div(cfg["title"], style={"fontSize": "0.92rem", "fontWeight": "700",
                                      "color": AMD_WHITE, "marginBottom": "4px"}),
        html.Div(cfg["task"], style={"fontSize": "0.74rem", "color": AMD_GRAY_L,
                                    "marginBottom": "8px"}),
        html.Div([
            html.Span(f"bundle: {cfg['bundle']}", style={
                "fontSize": "0.64rem", "color": AMD_GRAY,
                "fontFamily": "JetBrains Mono,monospace"}),
        ]),
        mzv.build_overlay_card(cfg["bundle"], cfg["overlay"]),
    ])


def _idle_result() -> html.Div:
    return html.Div(style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px", "padding": "48px 24px", "textAlign": "center",
    }, children=[
        html.Div("Select a bundle and click Run Inference", style={
            "fontSize": "0.92rem", "color": AMD_GRAY_L, "marginBottom": "8px"}),
        html.Div("Segmentation output, latency, and the ROCm overlay appear here.",
                 style={"fontSize": "0.75rem", "color": AMD_GRAY, "fontStyle": "italic"}),
    ])


def _running_panel(key: str) -> html.Div:
    """Bundle-specific 'what's happening' explainer shown while inference runs.

    Every line is factual for the selected bundle — no invented speedups. Derived
    straight from the BUNDLES config (weights, ROI, channels, overlay, class count).
    """
    cfg    = _ENTRIES[key]
    model  = cfg["title"].split(" — ")[0]
    if cfg.get("kind") == "classification":
        return _running_panel_steps(model, [
            f"Loading {model} weights (falls back to synthetic patches if absent)",
            "Tiling the H&E whole-slide image into 224×224 patches",
            f"Batched ResNet18 inference — {' · '.join(cfg['overlay'])} — on AMD Instinct",
            "Per-tile tumor probability → whole-slide heatmap + batch-size throughput sweep",
        ], tail="Tumor-probability heatmap, throughput, and top detections appear on completion.")
    roi    = "×".join(str(x) for x in cfg["roi"])
    in_ch  = cfg.get("in_channels", 1)
    ovl    = " · ".join(cfg["overlay"])
    n_cls  = cfg.get("out_channels")

    # Middle step is honest about how each bundle is exercised.
    if cfg.get("promptable"):
        core = (f"{model} is prompt-driven (point/class prompts) — timing the "
                f"class-conditioned representative forward pass")
    elif in_ch > 1:
        core = (f"Sliding-window inference over the {roi} ROI "
                f"({in_ch}-channel input: image + interaction clicks)")
    else:
        core = f"Sliding-window inference over the {roi} ROI"

    steps = [
        f"Loading validated bundle weights — {cfg['bundle']}",
        f"Preparing a real abdominal CT volume — resample to {roi}, window HU intensities",
        core,
        f"AMD ROCm overlay — {ovl} — BF16 autocast on AMD Instinct",
        (f"Argmax → {n_cls} anatomical classes; best-of-N latency measured"
         if n_cls else "Collecting best-of-N latency"),
    ]
    return _running_panel_steps(model, steps,
        tail="Live latency, output classes, and the segmentation output appear as soon "
             "as the run completes.")


def _running_panel_steps(model: str, steps: list[str], tail: str) -> html.Div:
    """Shared 'what's happening' card: teal spinner + numbered steps + a closing note."""
    step_rows = [
        html.Div(style={"display": "flex", "gap": "10px", "alignItems": "flex-start",
                        "marginBottom": "9px"}, children=[
            html.Div(f"{i}", style={
                "flexShrink": 0, "width": "18px", "height": "18px", "borderRadius": "50%",
                "border": f"1px solid {AMD_TEAL}", "color": AMD_TEAL, "fontSize": "0.62rem",
                "fontWeight": "700", "textAlign": "center", "lineHeight": "17px"}),
            html.Div(txt, style={"fontSize": "0.78rem", "color": AMD_GRAY_L,
                                 "lineHeight": "1.5"}),
        ]) for i, txt in enumerate(steps, 1)
    ]
    return html.Div(style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderLeft": f"3px solid {AMD_TEAL}", "borderRadius": "6px", "padding": "20px 22px",
    }, children=[
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px",
                        "marginBottom": "14px"}, children=[
            html.Div(className="mz-run-spinner"),
            html.Div(f"Running {model} on AMD Instinct via ROCm…", style={
                "fontSize": "0.9rem", "fontWeight": "700", "color": AMD_WHITE}),
        ]),
        html.Div(step_rows),
        html.Div(tail, style={"fontSize": "0.72rem", "color": AMD_GRAY,
                              "fontStyle": "italic", "marginTop": "6px"}),
    ])


def build_model_zoo_tab() -> html.Div:
    left_col = html.Div(className="monai-left-col", children=[
        _panel([
            html.Div("Bundle & Inference", style={
                "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
                "letterSpacing": "0.06em", "marginBottom": "10px"}),
            html.Label("Validated bundle", style={
                "fontSize": "0.68rem", "color": AMD_GRAY, "display": "block",
                "marginBottom": "5px", "textTransform": "uppercase"}),
            dcc.Dropdown(id="mz-model-dd", options=_OPTIONS, value=_DEFAULT,
                         clearable=False, searchable=False,
                         className="dash-dropdown-wrapper"),
            html.Div(id="mz-desc", children=_desc_panel(_DEFAULT),
                     style={"marginTop": "12px"}),
            html.Hr(style={"borderColor": AMD_BORDER, "margin": "14px 0"}),
            # Real-weight download (else a synthetic volume is used for representative timing)
            html.Button(_dl_btn_label(bundle_weights_present(_DEFAULT)),
                        id="mz-dl-btn", n_clicks=0, className="mz-dl-btn",
                        disabled=bundle_weights_present(_DEFAULT), style={
                "width": "100%", "backgroundColor": AMD_DARK_3, "color": AMD_WHITE,
                "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
                "padding": "8px 0", "fontSize": "0.78rem", "cursor": "pointer",
                "marginBottom": "6px"}),
            html.Div(id="mz-dl-status", children=_dl_hint(_DEFAULT),
                     style={"fontSize": "0.68rem", "color": AMD_GRAY_L,
                            "marginBottom": "10px", "lineHeight": "1.4"}),
            html.Button("▶  Run Inference", id="mz-run-btn", n_clicks=0, style={
                "width": "100%", "backgroundColor": AMD_TEAL, "color": "#00252b",
                "border": "none", "borderRadius": "4px", "padding": "11px 0",
                "fontSize": "0.9rem", "fontWeight": "700", "cursor": "pointer",
                "letterSpacing": "0.04em"}),
        ]),
    ])

    right_col = html.Div(className="monai-right-col", children=[
        html.Div(id="mz-result", children=_idle_result()),
    ])

    return html.Div([
        _DISCLAIMER,
        html.Div(className="hipcim-status-bar", children=[
            html.Div(id="mz-status-dot", className="status-dot idle"),
            html.Span(id="mz-status-text", children="Select a bundle and click Run Inference."),
        ]),
        html.Div(className="monai-two-col", style={"marginTop": "14px"}, children=[
            left_col, right_col,
        ]),
        dcc.Store(id="mz-selected-key", data=_DEFAULT),
        # Long-poll trigger. Set by the run callback; a dedicated callback then holds ONE
        # request open server-side until the run finishes and returns the result in that
        # response. See _deliver() for why this exists instead of timer polling.
        dcc.Store(id="mz-longpoll", data=None),
        # Fallback only. Browsers throttle dcc.Interval (setInterval) hard when the page is
        # backgrounded or occluded — which is what stranded the spinner until the user
        # switched windows and back. Delivery now rides on the long-poll above; this stays
        # as a safety net for the case where the long-poll request is dropped.
        dcc.Interval(id="mz-interval", interval=1500, disabled=True, n_intervals=0),
        dcc.Interval(id="mz-dl-interval", interval=1000, disabled=True, n_intervals=0),
    ])


# ── Result renderer ──────────────────────────────────────────────────────────
def _render_result(key: str, result: dict) -> html.Div:
    if result.get("error"):
        return html.Div(f"Error: {result['error']}", style={
            "color": "#F44336", "fontSize": "0.8rem", "padding": "8px",
            "fontStyle": "italic"})

    # Classification entry (pathology tumor detection) — reuse the dedicated pathology
    # renderer (tumor-probability heatmap + throughput + top detections).
    if _ENTRIES[key].get("kind") == "classification":
        from products.monai.inference_layout import _render_pathol
        return _render_pathol(result)
    cfg     = _ENTRIES[key]
    ref     = result.get("reference", {})
    metrics = result.get("metrics", {})
    live_ms = metrics.get("latency_ms")
    rdata   = result.get("result_data", {})
    seg     = rdata.get("seg_slice")
    in_slice = rdata.get("input_slice")
    ct_name  = rdata.get("ct_name")

    header = html.Div(style={"display": "flex", "alignItems": "center",
                             "gap": "10px", "flexWrap": "wrap", "marginBottom": "10px"},
                      children=[
        html.Div(cfg["title"], style={"fontSize": "0.95rem", "fontWeight": "700",
                                     "color": AMD_DARK}),
        mzv.build_ea_badge(),
        mzv.build_fidelity_badge(result.get("data_fidelity", "synthetic")),
    ])

    # Live-only latency. No reference figure is shown here: the demo GPU varies between
    # nodes, so a fixed MI300X reference would be compared against a part it was not
    # measured on. Cross-vendor comparison appears nowhere in this repo.
    vps = metrics.get("voxels_per_sec")
    extra = [(f"{metrics.get('output_classes', '—')}", "Output classes", AMD_GRAY)]
    if vps:
        extra.append((f"{vps/1e6:.0f} M", "Voxels / sec", AMD_GRAY))
    metric_row = mzv.build_foundation_metric_row(
        live_ms=live_ms, ref_mi300x_ms=None, extra_chips=extra,
    )

    model_name = cfg["title"].split(" — ")[0]

    # Preferred: precomputed colored segmentation overlay (real bundle weights + the bundle's
    # own preprocessing, generated offline) — impactful and distinct per bundle. Live latency
    # above is still measured on-GPU at click time. See products/monai/MODEL_ZOO.md.
    overlay_png = rdata.get("overlay_png")
    ct_png      = rdata.get("ct_png")
    overlay_url = rdata.get("overlay_url")
    ct_url      = rdata.get("ct_url")
    if (overlay_url and ct_url) or (overlay_png and ct_png):
        figs = [mzv.build_overlay_images(ct_png, overlay_png, model_name,
                                         n_structures=rdata.get("n_structures"),
                                         slice_desc=rdata.get("slice_desc"),
                                         legend=rdata.get("legend"),
                                         filmstrip=rdata.get("filmstrip"),
                                         ct_url=ct_url, overlay_url=overlay_url,
                                         n_predicted=rdata.get("n_predicted"),
                                         task_note=_ENTRIES[key].get("task"))]
        return html.Div([
            header,
            html.Div(metric_row, style={"marginBottom": "12px"}),
            *figs,
            mzv.build_step_breakdown(result.get("steps"),
                                     (result.get("timing") or {}).get("wall_s")),
        ])

    # Fallback (bundle not yet precomputed): the real input-CT slice + honest latency.
    # Square pixels + full-width panel would otherwise leave the slice marooned in a
    # wide black box — cap each graph's width and centre it so the image fills its frame.
    _gstyle = {"maxWidth": "380px", "width": "100%", "margin": "0 auto"}
    panels = []
    # Real input CT slice (real anatomy) when we ran on a downloaded CT volume.
    if in_slice is not None and rdata.get("real_input"):
        ct_title = f"Input CT — mid-axial · {ct_name}" if ct_name else "Input CT — mid-axial"
        panels.append(dcc.Graph(config={"displayModeBar": False}, style=_gstyle,
            figure=mzv.build_seg_slice_panel(in_slice, model_name, title=ct_title,
                                             grayscale=True)))
    # Real segmentation (exact bundle network + full weights) beside the input CT —
    # only when it's actually meaningful (non-trivial foreground), never a near-empty map.
    if rdata.get("seg_meaningful") and seg is not None:
        panels.append(dcc.Graph(config={"displayModeBar": False}, style=_gstyle,
            figure=mzv.build_seg_slice_panel(seg, model_name,
                                             title=f"{model_name} — segmentation (mid-axial)")))
    if not panels:   # synthetic tier — representative output slice
        panels.append(dcc.Graph(config={"displayModeBar": False}, style=_gstyle,
            figure=mzv.build_seg_slice_panel(seg, model_name)))
    figs = ([html.Div(panels, style={"display": "flex", "gap": "12px",
                                     "flexWrap": "wrap", "justifyContent": "center"})]
            if len(panels) > 1 else panels)

    # (The AMD ROCm overlay card is already shown in the left panel — not repeated here.)
    return html.Div([
        header,
        html.Div(metric_row, style={"marginBottom": "12px"}),
        *figs,
    ])


# ── Callbacks ────────────────────────────────────────────────────────────────
def register_model_zoo_callbacks(app) -> None:

    @app.callback(
        Output("mz-desc", "children"),
        Output("mz-dl-status", "children", allow_duplicate=True),
        Output("mz-dl-btn", "disabled", allow_duplicate=True),
        Output("mz-dl-btn", "children", allow_duplicate=True),
        Output("mz-result", "children", allow_duplicate=True),
        Output("mz-status-dot", "className", allow_duplicate=True),
        Output("mz-status-text", "children", allow_duplicate=True),
        Input("mz-model-dd", "value"),
        prevent_initial_call="initial_duplicate",
    )
    def _update_desc(key):
        key = key or _DEFAULT
        present = _weights_present(key)
        btn_label = "— No download needed" if _is_classification(key) else _dl_btn_label(present)
        # Reset the result panel so a previously-run bundle's output never lingers
        # under a newly-selected bundle (stale-result guard).
        return (_desc_panel(key), _dl_hint(key), present, btn_label,
                _idle_result(), "status-dot idle",
                "Select a bundle and click Run Inference.")

    # ── Bundle weight download: start ─────────────────────────────────────────
    @app.callback(
        Output("mz-dl-status",   "children", allow_duplicate=True),
        Output("mz-dl-btn",      "disabled", allow_duplicate=True),
        Output("mz-dl-btn",      "children", allow_duplicate=True),
        Output("mz-dl-interval", "disabled", allow_duplicate=True),
        Input("mz-dl-btn", "n_clicks"),
        State("mz-model-dd", "value"),
        prevent_initial_call=True,
    )
    def _start_dl(n, key):
        if not n:
            raise PreventUpdate
        key = key or _DEFAULT
        if _is_classification(key):                              # no bundle download for pathol
            raise PreventUpdate
        name = start_bundle_download(key)
        return (f"⏳ Downloading {name} weights… (first time can take 1–2 min)",
                True, "⏳  Downloading…", False)

    # ── Bundle weight download: poll ──────────────────────────────────────────
    @app.callback(
        Output("mz-dl-status",   "children", allow_duplicate=True),
        Output("mz-dl-btn",      "disabled", allow_duplicate=True),
        Output("mz-dl-btn",      "children", allow_duplicate=True),
        Output("mz-dl-interval", "disabled", allow_duplicate=True),
        Input("mz-dl-interval", "n_intervals"),
        State("mz-model-dd", "value"),
        prevent_initial_call=True,
    )
    def _poll_dl(_n, key):
        key = key or _DEFAULT
        st = get_bundle_download_state()
        phase = st.get("phase")
        if phase == "running":
            secs = int(st.get("elapsed", 0))
            return f"⏳ Downloading {st.get('bundle','')} weights… {secs}s", True, "⏳  Downloading…", False
        if phase == "done":
            # button disabled + relabelled once weights are present for the selected bundle
            present = _weights_present(key)
            return _dl_hint(key), present, _dl_btn_label(present), True
        if phase == "error":
            return f"Download failed: {st.get('msg','unknown')}", False, _dl_btn_label(False), True
        raise PreventUpdate

    @app.callback(
        Output("mz-selected-key", "data"),
        Output("mz-interval",  "disabled",  allow_duplicate=True),
        Output("mz-run-btn",   "disabled",  allow_duplicate=True),
        Output("mz-result",    "children",  allow_duplicate=True),
        Output("mz-status-dot", "className", allow_duplicate=True),
        Output("mz-status-text", "children", allow_duplicate=True),
        Output("running-context-store", "data", allow_duplicate=True),
        Output("llm-context-store",     "data", allow_duplicate=True),
        Output("mz-longpoll",           "data", allow_duplicate=True),
        Input("mz-run-btn", "n_clicks"),
        State("mz-model-dd", "value"),
        prevent_initial_call=True,
    )
    def _run(n, key):
        if not n:
            raise PreventUpdate
        key = key or _DEFAULT
        with _LOCKS[key]:
            if _RUNNING[key]:
                raise PreventUpdate
        threading.Thread(target=_run_thread, args=(key,), daemon=True,
                         name=f"monai-mz-{key}").start()
        cfg   = _ENTRIES[key]
        label = cfg["title"]
        loading = _running_panel(key)
        run_ctx = {"product": f"MONAI Model Zoo · {label}",
                   "stage": "Inference in progress", "ts": time.time()}
        llm_ctx = {
            "context_id": "monai_model_zoo",
            "system_prompt": (
                "You are an AMD ROCm performance analyst. Explain MONAI Model Zoo "
                "inference on AMD Instinct GPUs concisely and factually. Report only "
                "what this run measured. Never invent a speedup, and never compare "
                "against another vendor's hardware."),
            "user_prompt": (
                f"The user is running the '{label}' MONAI bundle ({cfg['bundle']}) via its "
                f"AMD ROCm overlay (inference_rocm.json: {', '.join(cfg['overlay'])}) on an "
                f"AMD Instinct GPU. Briefly describe the task ({cfg['task']}) and what the "
                f"ROCm overlay does. Results are streaming in."),
            "trigger_ts": time.time(),
        }
        # Return the running panel immediately (instant feedback), and hand delivery of the
        # result to the long-poll callback via this token. The interval stays disabled: it
        # is only a fallback, because timer-based polling is exactly what got throttled.
        return (key, True, True, loading, "status-dot running",
                f"Running {label}…", run_ctx, llm_ctx,
                {"key": key, "ts": time.time()})

    @app.callback(
        Output("mz-result",      "children",  allow_duplicate=True),
        Output("mz-run-btn",     "disabled",  allow_duplicate=True),
        Output("mz-status-dot",  "className", allow_duplicate=True),
        Output("mz-status-text", "children",  allow_duplicate=True),
        Output("mz-interval",    "disabled",  allow_duplicate=True),
        Input("mz-longpoll", "data"),
        prevent_initial_call=True,
    )
    def _deliver(token):
        """Hold ONE request open until the run finishes, and return the result in it.

        Delivery used to ride on `dcc.Interval`. Browsers throttle `setInterval` hard when
        a page is backgrounded — and Chrome also does it when the window is merely occluded
        by another window — so the poll stopped firing and the running spinner sat there
        until the user switched away and back, which resumed timers. An in-flight fetch is
        not throttled that way, so a single long-poll delivers regardless of window focus.

        Blocking here is cheap: it holds one server thread (Flask runs threaded) and no GPU
        work, and the run itself is already on its own daemon thread.
        """
        if not token:
            raise PreventUpdate
        key      = (token or {}).get("key") or _DEFAULT
        label    = _ENTRIES[key]["title"]
        deadline = time.time() + _LONGPOLL_TIMEOUT_S
        while time.time() < deadline:
            result, _status, running = _safe_read(key)
            if not running and result is not None:
                content = _render_result(key, result)
                if result.get("error"):
                    bar_text = f"{label} failed"
                else:
                    device   = result.get("device", "")
                    bar_text = f"{label} complete{' — ' + device if device else ''}"
                return content, False, _dot_cls(False, result), bar_text, True
            time.sleep(0.05)
        # Overran the hold: hand back to the interval fallback rather than stranding the UI.
        from dash import no_update
        return (no_update, no_update, no_update,
                f"Running {label}… (taking longer than usual)", False)

    @app.callback(
        Output("mz-result",     "children",  allow_duplicate=True),
        Output("mz-interval",   "disabled",  allow_duplicate=True),
        Output("mz-run-btn",    "disabled",  allow_duplicate=True),
        Output("mz-status-dot", "className", allow_duplicate=True),
        Output("mz-status-text", "children", allow_duplicate=True),
        Input("mz-interval", "n_intervals"),
        State("mz-selected-key", "data"),
        prevent_initial_call=True,
    )
    def _poll(_n, key):
        key = key or _DEFAULT
        result, status, running = _safe_read(key)
        dot   = _dot_cls(running, result)
        label = _ENTRIES[key]["title"]
        if running:
            from dash import no_update
            return no_update, no_update, True, dot, f"Running {label}…"
        if result is None:
            return _idle_result(), True, False, dot, "Select a bundle and click Run Inference."
        content  = _render_result(key, result)
        if result.get("error"):
            bar_text = f"{label} failed"
        else:
            device   = result.get("device", "")
            bar_text = f"{label} complete{' — ' + device if device else ''}"
        return content, True, False, dot, bar_text
