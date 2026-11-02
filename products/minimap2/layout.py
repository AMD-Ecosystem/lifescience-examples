# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
minimap2 tab layout and Dash callbacks.

Entry point: build_tab() → html.Div (called once from app.py render_tab())
Callbacks:   register_callbacks(app) → called once from app.py at startup
"""

from __future__ import annotations

import json
import logging
import time as _time
import threading as _threading

log = logging.getLogger(__name__)

from dash import Input, Output, State, dcc, html, no_update
from dash.exceptions import PreventUpdate

import config

from products.llm import llm_prompts as _llm_prompts

from components.branding import (
    AMD_BORDER, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_DARK_4,
    AMD_GRAY, AMD_GRAY_L, AMD_RED, AMD_TEAL, AMD_WHITE, GPU_WARN, GPU_ACTIVE,
)
from products.minimap2.benchmark import (
    minimap2_available,
    gpu_available,
    run_benchmark,
    results_to_viz_data,
    merge_stage_viz,
    list_available_datasets,
    get_default_dataset,
    get_dataset_metadata,
    sample_read_lengths,
    sample_reads_for_display,
    sample_reference_for_display,
    index_cache_status,
    _resolve_inputs,
    _MODE_FILES,
)
from products.minimap2.viz import (
    build_alignment_section,
    build_alignment_summary_card,
    build_chain_dotplot,
    build_chaining_figure,
    build_coverage_pileup,
    build_identity_histogram,
    build_multi_mode_bars,
    build_reference_panel,
    build_speedup_ladder,
    build_stage_breakdown,
    build_stage1_result,
    build_stage2_result,
    build_stage3_result,
    build_timing_bars,
    build_dataset_passport,
    build_read_length_histogram,
    build_base_color_strip,
    build_live_alignment_schematic,
    get_reference,
)

# ─────────────────────────────────────────────────────────────────────────────
# Background run-all state (shared between thread and poll callback)
# ─────────────────────────────────────────────────────────────────────────────

_MM2_RUN_LOCK = _threading.Lock()
_MM2_RUN_STATE: dict = {
    "phase": "idle",       # idle | running | done | error
    "current_stage": 0,    # 1=cpu running, 2=gpu_chain, 3=gpu_align, 0=none
    "mode": None, "dataset": None, "threads": 16, "gpu_checks": [],
    "s1": None, "s2": None, "s3": None,
    "error": None,
    "stage_start": 0.0,   # time.time() when current stage began
    "stage_msg": "",      # live sub-status (e.g. "Mapping reads — 4,096 processed…")
    "run_id": 0,          # incremented on each new Run All; thread exits if stale
}

# Index-build state — shared with the "Build Index" button next to the dataset
# dropdown. Background thread writes here; poll callback reads.
_MM2_IDX_LOCK = _threading.Lock()
_MM2_IDX_STATE: dict = {
    "phase": "idle",      # idle | running | done | error
    "mode": None, "dataset_key": None,
    "msg": "",
    "error": None,
    "elapsed_s": 0.0,
}


def _mm2_build_index_thread(mode: str, dataset_key: str) -> None:
    """Background thread: resolves ref for (mode, dataset_key) and runs
    build_index_cache(). Updates _MM2_IDX_STATE.
    """
    from products.minimap2.benchmark import (
        _resolve_inputs, build_index_cache, _MODE_FILES,
    )
    def _set(**kw: object) -> None:
        with _MM2_IDX_LOCK:
            _MM2_IDX_STATE.update(kw)

    try:
        ref, _ = _resolve_inputs(mode, dataset_key)
        if ref is None:
            _set(phase="error", error="dataset files not present on this node")
            return
        preset = _MODE_FILES[mode]["preset"]
        _set(phase="running", msg=f"Building index for {ref.name}…", error=None)

        def _progress(m: str) -> None:
            with _MM2_IDX_LOCK:
                _MM2_IDX_STATE["msg"] = m

        result = build_index_cache(preset, ref, progress_cb=_progress)
        if result.get("ok"):
            _set(phase="done", elapsed_s=result.get("wall_s", 0.0),
                 msg=f"Index ready ({result.get('wall_s', 0.0):.1f}s)")
        else:
            _set(phase="error", error=result.get("error", "unknown error"))
    except Exception as exc:
        _set(phase="error", error=str(exc))


def _mm2_run_all_thread(mode: str, dataset: str, threads: int, gpu_checks: list,
                        run_id: int) -> None:
    """
    Background thread: runs each benchmark stage sequentially, writing results to
    _MM2_RUN_STATE.  Exits silently if run_id no longer matches (superseded by a
    newer Run All click) — prevents stale GPU subprocesses from corrupting state.
    """
    def _upd(**kw: object) -> bool:
        """Update shared state; returns False if this run has been superseded."""
        with _MM2_RUN_LOCK:
            if _MM2_RUN_STATE["run_id"] != run_id:
                return False
            _MM2_RUN_STATE.update(kw)
            return True

    def _stale() -> bool:
        with _MM2_RUN_LOCK:
            return _MM2_RUN_STATE["run_id"] != run_id

    def _override_stage_time(viz: dict, key: str, wall_s: float) -> dict:
        """Replace subprocess-only time with end-to-end wall-clock observed by
        the user. Subprocess time was misleading (missed Python prep + per-stage
        result processing), so the final card claimed e.g. '1.5 s' for a stage
        the audience timed at ~30 s."""
        if not viz or not isinstance(viz, dict):
            return viz
        viz = dict(viz)
        viz[key] = float(wall_s)
        # Stage breakdowns are derived from the total — rescale them too
        if key == "cpu_s":
            ref_total = sum((viz.get("stage_cpu_s") or {}).values())
            if ref_total > 0:
                scale = wall_s / ref_total
                viz["stage_cpu_s"] = {k: v * scale for k, v in viz["stage_cpu_s"].items()}
        elif key == "gpu_chain_s":
            ref_total = sum((viz.get("stage_gpu_chain_s") or {}).values())
            if ref_total > 0:
                scale = wall_s / ref_total
                viz["stage_gpu_chain_s"] = {k: v * scale for k, v in viz["stage_gpu_chain_s"].items()}
        elif key == "gpu_align_s":
            ref_total = sum((viz.get("stage_gpu_align_s") or {}).values())
            if ref_total > 0:
                scale = wall_s / ref_total
                viz["stage_gpu_align_s"] = {k: v * scale for k, v in viz["stage_gpu_align_s"].items()}
        return viz

    def _progress(msg: str) -> None:
        # Fire-and-forget; do not block the stderr-drain thread on the state lock.
        with _MM2_RUN_LOCK:
            if _MM2_RUN_STATE["run_id"] == run_id:
                _MM2_RUN_STATE["stage_msg"] = msg

    try:
        t_stage = _time.time()
        if not _upd(phase="running", current_stage=1, s1=None, s2=None, s3=None,
                    error=None, stage_start=t_stage, stage_msg="Starting CPU baseline…"):
            return

        # Auto-build the .mmi index cache on first run for this (preset, ref).
        # Subsequent Run All clicks find the cache and skip this step entirely,
        # giving a noticeable speedup for the demo's repeat-click flow.
        from products.minimap2.benchmark import (
            index_cache_status as _idx_status,
            build_index_cache as _build_idx,
            _resolve_inputs as _r_inputs,
            _MODE_FILES as _mode_files,
        )
        _ref, _ = _r_inputs(mode, dataset or "auto")
        if _ref is not None:
            _preset = _mode_files[mode]["preset"]
            if not _idx_status(_preset, _ref)["available"]:
                if not _upd(stage_msg=f"Building index cache for {_ref.name} (first run only)…"):
                    return
                # Also publish to the global index state so the "Build Index"
                # button shows the same in-progress label.
                with _MM2_IDX_LOCK:
                    _MM2_IDX_STATE.update(
                        phase="running", mode=mode, dataset_key=dataset or "auto",
                        msg=f"Building index for {_ref.name}…", error=None,
                    )
                _t_idx = _time.time()
                _result = _build_idx(_preset, _ref,
                                     progress_cb=lambda m: _upd(stage_msg=m))
                if _stale():
                    return
                with _MM2_IDX_LOCK:
                    if _result.get("ok"):
                        _MM2_IDX_STATE.update(
                            phase="done", elapsed_s=_result.get("wall_s", 0.0),
                            msg=f"Index ready ({_result.get('wall_s', 0.0):.1f}s)",
                            error=None,
                        )
                    else:
                        _MM2_IDX_STATE.update(
                            phase="error", error=_result.get("error", "unknown"),
                        )
                # Reset stage_start so the spinner timer doesn't include
                # index-build time in the CPU baseline number.
                t_stage = _time.time()
                if not _upd(stage_start=t_stage, stage_msg="Starting CPU baseline…"):
                    return

        raw = run_benchmark(mode=mode, threads=threads, run_cpu=True,
                            run_gpu_chain=False, dataset_key=dataset or "auto",
                            is_stale=_stale, progress_cb=_progress)
        if _stale():
            return
        s1 = _override_stage_time(results_to_viz_data(raw), "cpu_s", _time.time() - t_stage)
        next_s = 2 if "gpu_chain" in gpu_checks else (3 if "gpu_align" in gpu_checks else 0)
        t_stage = _time.time()
        if not _upd(s1=s1, current_stage=next_s,
                    phase="running" if next_s else "done", stage_start=t_stage,
                    stage_msg="Starting GPU chain…" if next_s == 2 else
                              ("Starting GPU align…" if next_s == 3 else "")):
            return

        if "gpu_chain" in gpu_checks:
            raw = run_benchmark(mode=mode, threads=threads, run_cpu=False,
                                run_gpu_chain=True, dataset_key=dataset or "auto",
                                is_stale=_stale, progress_cb=_progress)
            if _stale():
                return
            s2 = _override_stage_time(results_to_viz_data(raw), "gpu_chain_s", _time.time() - t_stage)
            next_s = 3 if "gpu_align" in gpu_checks else 0
            t_stage = _time.time()
            if not _upd(s2=s2, current_stage=next_s,
                        phase="running" if next_s else "done", stage_start=t_stage,
                        stage_msg="Starting GPU align…" if next_s == 3 else ""):
                return

        if "gpu_align" in gpu_checks:
            raw = run_benchmark(mode=mode, threads=threads, run_cpu=False,
                                run_gpu_align=True, dataset_key=dataset or "auto",
                                is_stale=_stale, progress_cb=_progress)
            if _stale():
                return
            s3 = _override_stage_time(results_to_viz_data(raw), "gpu_align_s", _time.time() - t_stage)
            _upd(s3=s3, current_stage=0, phase="done", stage_msg="")

    except Exception as exc:
        with _MM2_RUN_LOCK:
            if _MM2_RUN_STATE["run_id"] == run_id:
                _MM2_RUN_STATE.update({"phase": "error", "current_stage": 0, "error": str(exc)})


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_PRESET_OPTIONS = [
    {"label": "Nanopore (map-ont)",     "value": "map-ont"},
    {"label": "PacBio HiFi (map-hifi)", "value": "map-hifi"},
    {"label": "PacBio CLR (map-pb)",    "value": "map-pb"},
]

_THREAD_MARKS   = {
    v: {"label": str(v), "style": {"color": "#e0e0e0", "fontSize": "0.75rem"}}
    for v in (1, 4, 8, 16)
}
_THREAD_DEFAULT = 16
_THREAD_MAX     = 16

_HERO = html.Div(className="tab-hero", children=[
    html.Div(className="tab-hero-text", children=[
        html.Div("minimap2 · GPU-Accelerated Genomics (beta)", className="tab-hero-eyebrow"),
        html.Div("Sequence Alignment on AMD Instinct — Beta Preview", className="tab-hero-title"),
        html.Div(
            "GPU-accelerated chaining delivers significant speedups for long-read alignment "
            "(Nanopore, HiFi, PacBio CLR) on AMD Instinct GPUs — with full PAF/SAM output compatibility. "
            "Walk through the three-stage pipeline below to see the GPU acceleration live.",
            className="tab-hero-desc",
        ),
        html.Div(className="tab-hero-badge-row", children=[
            html.Span("Beta preview",     className="product-badge product-badge-red"),
            html.Span("GPU Chain",        className="product-badge"),
            html.Span("GPU Align",        className="product-badge"),
            html.Span("map-ont",          className="product-badge"),
            html.Span("map-hifi",         className="product-badge"),
            html.Span("map-pb",           className="product-badge"),
            html.Span("v2.24.0a3",        className="product-badge"),
        ]),
        html.Div(style={
            "display": "flex", "alignItems": "center", "gap": "6px",
            "marginTop": "10px",
        }, children=[
            html.Span("⚠", style={"color": GPU_WARN, "fontSize": "0.8rem", "flexShrink": "0"}),
            html.Span([
                html.Strong("Binary-only beta — not part of AMD Life Science 26.08. ",
                            style={"color": GPU_WARN}),
                "A separate genomics preview, distributed as a binary — for evaluation "
                "only, not for clinical or production use.",
            ], style={"color": AMD_GRAY_L, "fontSize": "0.7rem", "lineHeight": "1.4"}),
        ]),
    ]),
    html.Img(
        # AMD brand-kit AI imagery (Adobe Stock asset removed for brand compliance).
        src="/assets/brand/ai-imagery/neural_network_option_1.jpg",
        style={"height": "110px", "borderRadius": "4px", "opacity": "0.65",
               "objectFit": "cover", "flexShrink": "0"},
    ),
])


# ── Shared helpers ────────────────────────────────────────────────────────────

def _section_title(text: str) -> html.Div:
    return html.Div(text, style={
        "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
        "letterSpacing": "0.1em", "textTransform": "uppercase",
        "marginBottom": "10px", "paddingBottom": "8px",
        "borderBottom": f"1px solid {AMD_BORDER}",
    })


def _card(children, style: dict | None = None) -> html.Div:
    base = {
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "4px",
        "padding": "16px",
        "marginBottom": "16px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)


def _label(text: str) -> html.Div:
    return html.Div(text, style={
        "color": AMD_GRAY_L, "fontSize": "0.68rem", "fontWeight": "600",
        "marginBottom": "6px", "whiteSpace": "nowrap",
    })


def _control_group(label: str, children) -> html.Div:
    return html.Div([_label(label), children], style={"minWidth": "0"})


def _divider() -> html.Div:
    return html.Div(style={"width": "1px", "alignSelf": "stretch",
                            "background": AMD_BORDER, "flexShrink": "0"})


# ─────────────────────────────────────────────────────────────────────────────
# Top control bar
# ─────────────────────────────────────────────────────────────────────────────

def _dataset_dropdown_opts(mode: str) -> list:
    """Options list only (no default value)."""
    return _dataset_dropdown_options(mode)[0]


_INTER_KEYS = {"intermediate_hifi", "intermediate_ont", "ecoli_hifi", "ecoli_pb", "yeast_ont"}


def _dataset_dropdown_options(mode: str) -> tuple[list, str]:
    """Build dcc.Dropdown options list and default value for the given mode."""
    datasets = list_available_datasets(mode)
    options  = []
    default  = "synthetic"
    for ds in datasets:
        is_inter = ds["value"] in _INTER_KEYS
        opt = {
            "label":    ds["label"],
            "value":    ds["value"],
            # Intermediate datasets are always selectable — selecting them shows
            # the Download button even when the files aren't present yet.
            "disabled": not ds["available"] and not is_inter,
        }
        options.append(opt)
        if ds["available"] and default == "synthetic" and ds["value"] != "synthetic":
            default = ds["value"]
    return options, default


def _top_controls() -> html.Div:
    mm2_ok = minimap2_available()
    gpu_ok = gpu_available()

    preset_dd = dcc.Dropdown(
        id="minimap2-mode-dd",
        options=_PRESET_OPTIONS,
        value="map-ont",
        clearable=False,
        searchable=False,          # no search box — clean single-select
        className="dash-dropdown-wrapper",
        style={"width": "200px"},
    )

    # Dataset selector — options populated on mode change via callback
    init_opts, init_val = _dataset_dropdown_options("map-ont")
    dataset_dd = dcc.Dropdown(
        id="minimap2-dataset-dd",
        options=init_opts,
        value=init_val,
        clearable=False,
        searchable=False,
        className="dash-dropdown-wrapper",
        style={"width": "240px"},
    )

    # Download button — lives directly in the controls bar so it's never clipped
    dl_btn = html.Button(
        "⬇ Download",
        id="minimap2-inter-dl-btn",
        n_clicks=0,
        style={"display": "none"},  # shown by update_dl_btn callback when needed
    )

    # Build Index button — caches a preset-specific .mmi for the selected
    # dataset's reference so subsequent runs skip the index-build step.
    build_idx_btn = html.Button(
        "⚙ Build Index",
        id="minimap2-build-idx-btn",
        n_clicks=0,
        title="Pre-build a minimap2 .mmi index for this dataset's reference. "
              "Subsequent runs will skip the index-build step.",
        style={"display": "none"},  # shown by update_build_idx_btn callback
    )

    _gpu_option_color = AMD_WHITE if gpu_ok else AMD_GRAY
    gpu_checks = html.Div([
        dcc.Checklist(
            id="minimap2-gpu-checks",
            options=[
                {"label": " GPU Chain (--gpu-chain)", "value": "gpu_chain",
                 "disabled": not gpu_ok},
                {"label": " GPU Align (--gpu-align)", "value": "gpu_align",
                 "disabled": not gpu_ok},
            ],
            value=["gpu_chain", "gpu_align"] if gpu_ok else [],
            labelStyle={"display": "block", "marginBottom": "4px",
                        "color": _gpu_option_color, "fontSize": "0.78rem",
                        "cursor": "pointer" if gpu_ok else "not-allowed"},
            inputStyle={"marginRight": "6px", "accentColor": AMD_RED},
        ),
        *([html.Div("No GPU detected", style={"color": GPU_WARN, "fontSize": "0.65rem",
                                               "marginTop": "2px", "fontStyle": "italic"})]
          if not gpu_ok else []),
    ])

    thread_ctrl = html.Div([
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "8px",
                        "marginBottom": "4px"}, children=[
            _label("Threads"),
            html.Span(id="minimap2-thread-label",
                      style={"color": AMD_WHITE, "fontSize": "0.78rem",
                             "fontFamily": "'JetBrains Mono', monospace",
                             "marginBottom": "6px"}),
        ]),
        dcc.Slider(
            id="minimap2-thread-slider",
            min=1, max=_THREAD_MAX, step=None, value=_THREAD_DEFAULT,
            marks=_THREAD_MARKS,
            tooltip={"placement": "bottom", "always_visible": False},
        ),
    ], style={"width": "180px"})

    # Run All button — triggers all stages sequentially
    if mm2_ok:
        run_btn = html.Button(
            "▶  Run All Stages",
            id="minimap2-run-btn",
            n_clicks=0,
            style={
                "padding": "9px 20px",
                "background": AMD_TEAL, "color": "#00252b",
                "border": "none", "borderRadius": "3px",
                "fontSize": "0.85rem", "fontWeight": "700",
                "cursor": "pointer", "whiteSpace": "nowrap",
                "alignSelf": "flex-end", "marginBottom": "2px",
            },
        )
    else:
        run_btn = html.Div([
            html.Button("▶  Run All Stages", id="minimap2-run-btn", disabled=True,
                        style={
                            "padding": "9px 20px",
                            "background": AMD_DARK_4, "color": AMD_GRAY,
                            "border": f"1px solid {AMD_BORDER}", "borderRadius": "3px",
                            "fontSize": "0.85rem", "fontWeight": "700",
                            "cursor": "not-allowed", "whiteSpace": "nowrap",
                        }),
            html.Div("minimap2 not installed",
                     style={"color": AMD_GRAY, "fontSize": "0.65rem",
                            "marginTop": "4px", "fontStyle": "italic"}),
        ], style={"alignSelf": "flex-end"})

    return html.Div(
        id="minimap2-control-bar",
        style={
            "backgroundColor": AMD_DARK_2,
            "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "4px",
            "padding": "14px 20px",
            "marginBottom": "16px",
            "display": "flex",
            "gap": "28px",
            "alignItems": "flex-start",
            "flexWrap": "wrap",
        },
        children=[
            _control_group("Sequencing Preset", preset_dd),
            _divider(),
            _control_group("Dataset", dataset_dd),
            html.Div(dl_btn, style={"alignSelf": "flex-end", "paddingBottom": "2px"}),
            html.Div(build_idx_btn, style={"alignSelf": "flex-end", "paddingBottom": "2px"}),
            # Poll interval drives the Build Index status update; disabled when idle.
            dcc.Interval(id="minimap2-build-idx-poll", interval=500, disabled=True),
            dcc.Store(id="minimap2-build-idx-state", data={}),
            _divider(),
            _control_group("GPU Modes", gpu_checks),
            _divider(),
            thread_ctrl,
            html.Div(style={"flex": "1"}),
            html.Div(
                id="minimap2-warmup-status",
                style={"display": "none", "alignSelf": "center"},
            ),
            run_btn,
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Explorer — 3-stage interactive cards
# ─────────────────────────────────────────────────────────────────────────────

def _stage_btn(btn_id: str, label: str, disabled: bool, mm2_ok: bool,
               color: str = AMD_RED) -> html.Button:
    enabled = mm2_ok and not disabled
    return html.Button(
        f"▶  {label}",
        id=btn_id,
        n_clicks=0,
        disabled=not enabled,
        style={
            "marginTop": "12px",
            "padding": "7px 16px",
            "background": color if enabled else AMD_DARK_4,
            "color": AMD_WHITE if enabled else AMD_GRAY,
            "border": f"1px solid {color if enabled else AMD_BORDER}",
            "borderRadius": "3px",
            "fontSize": "0.78rem", "fontWeight": "700",
            "cursor": "pointer" if enabled else "not-allowed",
            "whiteSpace": "nowrap",
            "width": "100%",
        },
    )


def _pipeline_section() -> html.Div:
    mm2_ok  = minimap2_available()
    gpu_ok  = gpu_available()
    _NO_GPU = html.Div(
        "No GPU detected — GPU stages are disabled on this node. "
        "Run Stage 1 to see the CPU baseline.",
        style={"color": GPU_WARN, "fontSize": "0.68rem", "marginTop": "6px",
               "fontStyle": "italic"},
    ) if not gpu_ok else None

    card_base = {
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "6px",
        "padding": "16px",
        "flex": "1",
        "minWidth": "0",
        "display": "flex",
        "flexDirection": "column",
    }

    eyebrow_base = {
        "fontSize": "0.6rem", "fontWeight": "700",
        "letterSpacing": "0.12em", "textTransform": "uppercase",
        "marginBottom": "4px",
    }
    title_style = {
        "color": AMD_WHITE, "fontSize": "0.9rem",
        "fontWeight": "700", "marginBottom": "8px",
    }
    desc_style = {
        "color": AMD_GRAY_L, "fontSize": "0.72rem", "lineHeight": "1.55",
    }

    # ── Stage 1 — Seeding ────────────────────────────────────────────────────
    stage1_card = html.Div(id="minimap2-stage1-card", style=card_base, children=[
        html.Div("Stage 1  ·  CPU Baseline", style={**eyebrow_base, "color": AMD_GRAY_L}),
        html.Div("Full pipeline on CPU", style=title_style),
        html.Div([
            "Stage 1 runs the ",
            html.Strong("complete minimap2 pipeline on CPU", style={"color": AMD_WHITE}),
            " — seeding, chaining, and alignment — using all selected threads. "
            "This establishes the wall-time baseline that Stages 2 and 3 will compare against using GPU acceleration.",
        ], style=desc_style),
        _stage_btn("minimap2-stage1-btn", "Run Stage 1",
                   disabled=False, mm2_ok=mm2_ok, color=AMD_GRAY_L),
        html.Div(
            id="minimap2-stage1-spinner",
            style={"display": "none", "marginTop": "10px", "textAlign": "center"},
            children="Starting…",
        ),
        html.Div(id="minimap2-stage1-result", style={"marginTop": "10px", "flex": "1"}),
    ])

    # ── Stage 2 — Chaining ───────────────────────────────────────────────────
    stage2_card = html.Div(id="minimap2-stage2-card", style={**card_base, "border": f"1px solid {AMD_RED}33"}, children=[
        html.Div("Stage 2  ·  Chaining", style={**eyebrow_base, "color": AMD_RED}),
        html.Div("Chaining", style=title_style),
        html.Div([
            "Dynamic programming selects the ",
            html.Strong("best collinear chain of anchors", style={"color": AMD_WHITE}),
            " for each read — discarding noise anchors and resolving overlapping candidates. "
            "This computationally expensive DP step is highly parallelisable "
            "and the primary target of GPU acceleration in minimap2. "
            + ("Select GPU modes above before running."
               if gpu_ok else
               "Available when running on a GPU node."),
        ], style=desc_style),
        *([_NO_GPU] if not gpu_ok else []),
        _stage_btn("minimap2-stage2-btn", "Run Stage 2",
                   disabled=True, mm2_ok=mm2_ok and gpu_ok, color=AMD_RED),
        html.Div(
            id="minimap2-stage2-spinner",
            style={"display": "none", "marginTop": "10px", "textAlign": "center"},
            children="Starting…",
        ),
        html.Div(id="minimap2-stage2-result", style={"marginTop": "10px", "flex": "1"}),
    ])

    # ── Stage 3 — Alignment ──────────────────────────────────────────────────
    stage3_card = html.Div(id="minimap2-stage3-card", style={**card_base, "border": f"1px solid {GPU_WARN}44"}, children=[
        html.Div("Stage 3  ·  Alignment", style={**eyebrow_base, "color": GPU_WARN}),
        html.Div("Alignment", style=title_style),
        html.Div([
            "Within each chained region, minimap2 performs ",
            html.Strong("base-level alignment", style={"color": AMD_WHITE}),
            " to produce CIGAR strings and final PAF/SAM output. "
            "This step is currently in pre-release GPU evaluation — "
            + ("performance varies by dataset and is shown in the charts below."
               if gpu_ok else
               "available when running on a GPU node."),
        ], style=desc_style),
        *([_NO_GPU] if not gpu_ok else []),
        _stage_btn("minimap2-stage3-btn", "Run Stage 3",
                   disabled=True, mm2_ok=mm2_ok and gpu_ok, color=GPU_WARN),
        html.Div(
            id="minimap2-stage3-spinner",
            style={"display": "none", "marginTop": "10px", "textAlign": "center"},
            children="Starting…",
        ),
        html.Div(id="minimap2-stage3-result", style={"marginTop": "10px", "flex": "1"}),
    ])

    # Always render the banner — hidden when mm2 is already installed so the
    # install button IDs are always in the DOM and the callback can show/hide it.
    _MM2_NOT_INSTALLED = html.Div(
        id="minimap2-not-installed-banner",
        style={
            "backgroundColor": "rgba(255,179,0,0.07)",
            "border": f"1px solid {GPU_WARN}",
            "borderRadius": "4px",
            "padding": "8px 14px",
            "marginBottom": "12px",
            "display": "none" if mm2_ok else "flex",
            "alignItems": "center", "gap": "12px",
            "flexWrap": "wrap",
        },
        children=[
            html.Span("⚠", style={"color": GPU_WARN, "fontSize": "0.9rem", "flexShrink": "0"}),
            html.Span([
                html.Strong("minimap2 not installed. ", style={"color": GPU_WARN}),
                "Run buttons are disabled. Install the minimap2 GPU binary to enable the pipeline.",
            ], style={"color": AMD_GRAY_L, "fontSize": "0.72rem", "flex": "1"}),
            html.Button(
                "⬇ Install minimap2",
                id="minimap2-install-btn",
                n_clicks=0,
                style={
                    "padding": "4px 12px",
                    "background": "rgba(255,179,0,0.15)",
                    "color": GPU_WARN,
                    "border": f"1px solid {GPU_WARN}",
                    "borderRadius": "3px",
                    "fontSize": "0.72rem", "fontWeight": "600",
                    "cursor": "pointer", "whiteSpace": "nowrap", "flexShrink": "0",
                },
                title="Install minimap2 GPU binary from AMD cluster scratch",
            ),
            html.Div(id="minimap2-install-status",
                     style={"fontSize": "0.68rem", "color": AMD_GRAY_L, "fontStyle": "italic"}),
        ],
    )

    return html.Div([
        _section_title("Pipeline Explorer — Run Stages to See Live Results"),
        _MM2_NOT_INSTALLED,
        html.Div(
            "Click each stage button in sequence. Each step runs a real minimap2 subprocess "
            "on your selected dataset and displays live performance numbers from your GPU.",
            style={"color": AMD_GRAY, "fontSize": "0.7rem", "marginBottom": "12px",
                   "fontStyle": "italic"},
        ),
        html.Div(style={"display": "flex", "gap": "12px", "alignItems": "stretch"}, children=[
            stage1_card,
            # Arrow connector
            html.Div("→", style={"color": AMD_GRAY, "fontSize": "1.4rem",
                                  "alignSelf": "center", "flexShrink": "0",
                                  "paddingBottom": "40px"}),
            stage2_card,
            html.Div("→", style={"color": AMD_GRAY, "fontSize": "1.4rem",
                                  "alignSelf": "center", "flexShrink": "0",
                                  "paddingBottom": "40px"}),
            stage3_card,
        ]),
        # Dataset info strip
        html.Div(id="minimap2-dataset-info",
                 style={"marginTop": "8px", "color": AMD_GRAY, "fontSize": "0.68rem",
                        "fontStyle": "italic"}),
    ], style={
        "backgroundColor": AMD_DARK_2,
        "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "4px",
        "padding": "16px",
        "marginBottom": "16px",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Main tab builder
# ─────────────────────────────────────────────────────────────────────────────

def build_tab() -> html.Div:
    """Full minimap2 tab layout. Called once from app.py render_tab()."""

    # ── Dataset accordion (left column, 32%) ─────────────────────────────────
    dataset_accordion = html.Div(
        id="minimap2-dataset-preview",
        style={"display": "none"},
        children=[
            # Toggle header
            html.Div(style={
                "display": "flex", "alignItems": "center",
                "justifyContent": "space-between", "marginBottom": "6px",
            }, children=[
                html.Span("Dataset Profile", style={
                    "fontSize": "0.7rem", "fontWeight": "700", "color": AMD_GRAY_L,
                    "textTransform": "uppercase", "letterSpacing": "0.1em",
                }),
                html.Button("▲  Collapse", id="minimap2-preview-toggle", n_clicks=0, style={
                    "padding": "2px 10px", "background": "transparent",
                    "color": AMD_GRAY_L, "border": f"1px solid {AMD_BORDER}",
                    "borderRadius": "3px", "fontSize": "0.68rem", "cursor": "pointer",
                }),
            ]),
            # Collapsible body — stacked vertically in the left column
            html.Div(id="minimap2-preview-body", children=[
                html.Div(id="minimap2-passport-inner", style={"marginBottom": "10px"}),
                html.Div(id="minimap2-histogram-inner"),
            ]),
            # Placeholder IDs kept for callback compat
            html.Button(id="minimap2-show-read-btn", n_clicks=0, style={"display": "none"}),
            html.Div(id="minimap2-base-strip-panel", style={"display": "none"}),
        ],
    )

    return html.Div([
        _HERO,

        # ── Controls at top (preset, dataset, GPU modes, threads, Run All) ──
        _top_controls(),

        # ── Persistent status bar — just below controls, matching MONAI pattern ──
        html.Div(className="hipcim-status-bar", children=[
            html.Div(className="status-dot idle", id="mm2-status-dot"),
            html.Span(
                "Ready — select a dataset and GPU modes, then run stages in sequence.",
                id="mm2-status-text",
                style={"flex": "1"},
            ),
        ]),

        # ── Main body: 32% dataset accordion | 68% pipeline explorer ──────────
        html.Div(style={
            "display": "flex", "gap": "16px", "alignItems": "flex-start",
            "marginBottom": "16px",
        }, children=[
            # Left column — dataset profile accordion
            html.Div(style={"width": "32%", "flexShrink": "0", "minWidth": "0"},
                     children=[dataset_accordion]),
            # Right column — 3-stage pipeline explorer
            html.Div(style={"flex": "1", "minWidth": "0"},
                     children=[_pipeline_section()]),
        ]),

        # ── Live performance dashboard (updates as stages complete) ──
        html.Div(id="minimap2-perf-panel",
                 children=_build_perf_panel("map-ont")),

        # ── Alignment summary card (shown after any run) ──
        html.Div(id="minimap2-alignment-summary-panel"),

        # ── PAF output sample — permanently hidden; DOM ID kept for callback compat ──
        html.Div(id="minimap2-paf-sample-panel", style={"display": "none"}),

        # ── Coverage pileup — permanently hidden; DOM ID kept for callback compat ──
        html.Div(id="minimap2-pileup-panel", style={"display": "none"}),

        # ── Download store + poll interval ──
        dcc.Store(id="minimap2-dl-state", data={"status": "idle"}),
        dcc.Interval(id="minimap2-dl-poll", interval=1500, disabled=True),

        # ── Stores ──
        dcc.Store(id="minimap2-stage1-data", data=None),
        dcc.Store(id="minimap2-stage2-data", data=None),
        dcc.Store(id="minimap2-stage3-data", data=None),
        dcc.Store(id="minimap2-run-results", data=None),  # kept for compat
        dcc.Store(id="minimap2-dotplot-chains-only", data=False),
        dcc.Store(id="minimap2-base-strip-visible", data=False),

        # ── GPU pre-warm ──
        dcc.Interval(id="minimap2-warmup-trigger", interval=500, max_intervals=1,
                     disabled=not minimap2_available()),
        dcc.Store(id="minimap2-warmup-done", data=False),

        # ── Run-all progress poll (enabled by run_all_stages, disabled when done) ──
        dcc.Interval(id="minimap2-run-all-poll", interval=300, disabled=False),

        # NOTE: the clientside elapsed timer now lives at app-level
        # (`live-elapsed-tick` interval in app.py), so it ticks regardless of
        # which tab is active. Per-stage cards render <span class="live-elapsed-timer"
        # data-start-ms="…"> which the global JS callback updates.

        # ── Chain card state (kept for compat if referenced elsewhere) ──
        dcc.Store(id="minimap2-chain-card-state", data=False),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Performance panel
# ─────────────────────────────────────────────────────────────────────────────

def _big_metric(value: str, label: str, color: str) -> html.Div:
    return html.Div([
        html.Div(value, style={
            "color": color, "fontSize": "1.8rem", "fontWeight": "700",
            "lineHeight": "1", "fontFamily": "'JetBrains Mono', monospace",
        }),
        html.Div(label, style={"color": AMD_GRAY_L, "fontSize": "0.7rem", "marginTop": "2px"}),
    ])


def _build_perf_panel(
    mode: str,
    stage1_data: dict | None = None,
    stage2_data: dict | None = None,
    stage3_data: dict | None = None,
    running_stage: int = 0,
    elapsed_s: int = 0,
) -> list:
    """
    Performance dashboard. Accepts per-stage viz_data dicts; merges them.
    Falls back to reference CI numbers when no stage data is present.
    """
    ref  = get_reference(mode)
    viz  = merge_stage_viz(stage1_data, stage2_data, stage3_data)
    live = viz is not None

    if live:
        cpu_s    = viz.get("cpu_s")
        chain_s  = viz.get("gpu_chain_s")
        align_s  = viz.get("gpu_align_s")
        n_reads  = viz.get("n_aligned") or 0
        chain_sp = (cpu_s / chain_s) if cpu_s and chain_s else None
        align_sp = (cpu_s / align_s) if cpu_s and align_s else None
        chain_thr = int(n_reads / chain_s) if chain_s and n_reads else None

        header_children = []
        if chain_sp:
            chain_color = AMD_RED if chain_sp >= 1.0 else AMD_GRAY
            header_children.append(
                _big_metric(f"{chain_sp:.2f}×", "GPU Chain speedup", chain_color))
        if align_sp:
            align_color = GPU_WARN if align_sp >= 1.0 else AMD_GRAY
            header_children.append(
                _big_metric(f"{align_sp:.2f}×", "GPU Align speedup", align_color))
        if cpu_s:
            header_children.append(
                _big_metric(f"{cpu_s:.1f} s", "CPU wall time", AMD_WHITE))
        if chain_s:
            header_children.append(
                _big_metric(f"{chain_s:.1f} s", "GPU Chain time", AMD_WHITE))
        if chain_thr:
            header_children.append(
                _big_metric(f"{chain_thr:,}", "reads/s (GPU Chain)", AMD_WHITE))

        source_badge = html.Span("Live run", style={
            "backgroundColor": "rgba(0,200,83,0.15)",
            "border": f"1px solid {GPU_ACTIVE}",
            "color": GPU_ACTIVE, "fontSize": "0.65rem", "fontWeight": "700",
            "padding": "1px 8px", "borderRadius": "2px",
        })
        # Warn when GPU is slower (small-dataset overhead dominates)
        any_slowdown = (chain_sp and chain_sp < 1.0) or (align_sp and align_sp < 1.0)
        if any_slowdown:
            header_children.append(html.Div(
                "⚠ GPU slower on this dataset size — HIP init overhead dominates small runs. "
                "Switch to a larger dataset to see GPU speedup.",
                style={"fontSize": "0.68rem", "color": GPU_WARN, "marginTop": "4px",
                       "fontStyle": "italic", "flexBasis": "100%"},
            ))
    else:
        # No live data yet — placeholder with hidden graph stubs so Dash callback
        # targets (minimap2-dotplot-graph, etc.) always exist in the DOM.
        _empty_fig = {"data": [], "layout": {"paper_bgcolor": "rgba(0,0,0,0)",
                                              "plot_bgcolor": "rgba(0,0,0,0)"}}
        _stage_labels = {1: "CPU baseline", 2: "GPU chain", 3: "GPU align"}
        if running_stage:
            _stg_label = _stage_labels.get(running_stage, f"Stage {running_stage}")
            placeholder = html.Div([
                html.Span(
                    f"Stage {running_stage} — {_stg_label}",
                    style={"color": AMD_TEAL, "fontWeight": "600",
                           "fontSize": "0.8rem"},
                ),
                html.Span(
                    f"  running…  {elapsed_s} s elapsed",
                    style={"color": AMD_GRAY_L, "fontSize": "0.8rem",
                           "fontStyle": "italic"},
                ),
                html.Div(
                    "Performance metrics will appear here once the first stage completes.",
                    style={"color": AMD_GRAY_L, "fontSize": "0.72rem",
                           "fontStyle": "italic", "marginTop": "4px"},
                ),
            ], style={"padding": "14px 0", "textAlign": "center"})
        else:
            placeholder = html.Div(
                "Run the stages above to see live performance metrics.",
                style={
                    "color": AMD_GRAY_L, "fontSize": "0.8rem", "fontStyle": "italic",
                    "padding": "18px 0", "textAlign": "center",
                },
            )
        return [
            placeholder,
            # Hidden graph stubs — keep IDs that have OTHER callbacks targeting them.
            # DO NOT put minimap2-dotplot-graph / minimap2-identity-graph here:
            # poll_run_all has standalone Output() targets for those same IDs; having
            # them in the perf-panel children simultaneously causes a duplicate-ID
            # exception that Dash swallows silently, freezing the poll timer at 0 s.
            html.Div(style={"display": "none"}, children=[
                dcc.Graph(id="minimap2-speedup-ladder",   figure=_empty_fig,
                          config={"displayModeBar": False}),
                dcc.Graph(id="minimap2-timing-bars",      figure=_empty_fig,
                          config={"displayModeBar": False}),
                dcc.Graph(id="minimap2-stage-breakdown",  figure=_empty_fig,
                          config={"displayModeBar": False}),
                html.Button("All anchors", id="minimap2-dotplot-toggle", n_clicks=0),
            ]),
        ]

    metric_row = html.Div(
        style={"display": "flex", "gap": "28px", "flexWrap": "wrap",
               "alignItems": "center", "marginBottom": "16px"},
        children=header_children + [source_badge],
    )

    # Only show charts section if there are metrics to display
    charts_row = html.Div(
        style={"display": "flex", "gap": "16px", "alignItems": "flex-start"},
        children=[
            html.Div(style={"flex": "1", "minWidth": "0"}, children=[
                html.Div("GPU Speedup vs CPU", style={
                    "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                    "textTransform": "uppercase", "letterSpacing": "0.1em",
                    "marginBottom": "6px",
                }),
                dcc.Graph(id="minimap2-speedup-ladder",
                          figure=build_speedup_ladder(mode, viz),
                          config={"displayModeBar": False},
                          style={"height": "220px"}),
            ]),
            html.Div(style={"flex": "1", "minWidth": "0"}, children=[
                html.Div("Wall Time Comparison", style={
                    "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                    "textTransform": "uppercase", "letterSpacing": "0.1em",
                    "marginBottom": "6px",
                }),
                dcc.Graph(id="minimap2-timing-bars",
                          figure=build_multi_mode_bars(mode, viz),
                          config={"displayModeBar": False},
                          style={"height": "180px"}),
            ]),
            html.Div(style={"flex": "1", "minWidth": "0"}, children=[
                html.Div("Stage Breakdown — Chain", style={
                    "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                    "textTransform": "uppercase", "letterSpacing": "0.1em",
                    "marginBottom": "6px",
                }),
                dcc.Graph(id="minimap2-stage-breakdown",
                          figure=build_stage_breakdown(mode, viz),
                          config={"displayModeBar": False},
                          style={"height": "260px"}),
            ]),
        ],
    )

    # Derive run source label for the alignment section header
    if viz:
        if viz.get("gpu_align_s"):
            run_src = "GPU Align run"
        elif viz.get("gpu_chain_s"):
            run_src = "GPU Chain run"
        elif viz.get("cpu_s"):
            run_src = "CPU baseline run"
        else:
            run_src = "reference CI data"
    else:
        run_src = "reference CI data"

    dot_fig   = build_chain_dotplot(mode, chains_only=False,
                                    live_data=viz, is_reference=not live)
    ident_fig = build_identity_histogram(mode, live_data=viz, is_reference=not live)
    align_section = build_alignment_section(viz or {}, dot_fig, ident_fig, run_source=run_src)

    return [
        _card([
            _section_title("Performance Dashboard"),
            metric_row,
            charts_row,
            align_section,
        ])
    ]


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Running-stage timer card — AMD-branded, no emoji
# ─────────────────────────────────────────────────────────────────────────────

def _running_card(label: str, elapsed_s: float, stage_start_ms: int | None = None,
                  sub_status: str = "") -> html.Div:
    """
    AMD-branded running indicator used in stage chiplets.
    AMD Red 'RUNNING' pill label, teal monospace elapsed counter, gray description.

    The displayed elapsed value is updated by a *clientside* callback that ticks
    every 100 ms in the browser, reading `data-start-ms` from a sibling element.
    This keeps the counter ticking even when the gunicorn worker is blocked on
    the active minimap2 subprocess, so the user no longer sees jumps from
    "0.0 s" → "46 s".

    elapsed_s is the server-side initial value; once the clientside tick starts,
    it overrides this with Date.now() - stage_start_ms.
    """
    if elapsed_s < 10:
        elapsed_txt = f"{elapsed_s:.1f} s"
    else:
        elapsed_txt = f"{int(elapsed_s)} s"
    start_ms = stage_start_ms if stage_start_ms is not None else int(_time.time() * 1000)
    return html.Div(
        style={"textAlign": "center", "padding": "8px 0"},
        children=[
            html.Div(
                "RUNNING",
                style={
                    "display": "inline-block",
                    "fontSize": "0.55rem", "fontWeight": "700",
                    "letterSpacing": "0.18em",
                    "color": AMD_WHITE,
                    "background": AMD_TEAL,
                    "borderRadius": "2px", "padding": "2px 8px",
                    "marginBottom": "8px",
                },
            ),
            # data-start-ms is read by the clientside tick callback. className
            # marks this span so the callback can find every active timer (more
            # than one stage card might display a timer if layouts overlap).
            html.Div(
                elapsed_txt,
                className="live-elapsed-timer",
                **{"data-start-ms": str(start_ms)},
                style={
                    "fontFamily": "monospace", "fontSize": "2.2rem",
                    "color": AMD_TEAL,
                    "fontWeight": "700",
                    "letterSpacing": "0.04em", "lineHeight": "1",
                },
            ),
            html.Div(
                label,
                style={
                    "fontSize": "0.65rem", "color": AMD_GRAY_L,
                    "marginTop": "6px", "fontStyle": "italic",
                },
            ),
            html.Div(
                sub_status or "",
                style={
                    "fontSize": "0.7rem", "color": AMD_WHITE,
                    "marginTop": "8px",
                    "minHeight": "1em",  # reserve space so layout doesn't jump
                    "fontFamily": "'JetBrains Mono', monospace",
                    "opacity": "0.85" if sub_status else "0",
                },
            ),
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

def register_callbacks(app) -> None:
    """Register all minimap2 callbacks against the Dash app object."""

    # ── Clientside elapsed-timer tick ────────────────────────────────────────
    # Updates every <span.live-elapsed-timer> in the page every 100 ms using
    # `Date.now() - data-start-ms`. Runs in the browser, so it stays smooth
    # even when the Python worker is blocked on the active minimap2 subprocess
    # (which was causing the "0.0 s → 46 s" jump in the status bar).
    app.clientside_callback(
        """
        function(n) {
            var els = document.getElementsByClassName('live-elapsed-timer');
            for (var i = 0; i < els.length; i++) {
                var el = els[i];
                var startMs = parseInt(el.getAttribute('data-start-ms'), 10);
                if (!startMs || isNaN(startMs)) continue;
                var s = Math.max(0, (Date.now() - startMs) / 1000.0);
                el.textContent = (s < 10) ? (s.toFixed(1) + ' s') : (Math.floor(s) + ' s');
            }
            return window.dash_clientside.no_update;
        }
        """,
        Output("live-elapsed-tick", "disabled"),
        Input("live-elapsed-tick", "n_intervals"),
        prevent_initial_call=False,
    )

    # ── LLM pre-run trigger — fires immediately on Run All click ─────────────
    from dash.exceptions import PreventUpdate as _PU

    @app.callback(
        Output("llm-context-store", "data", allow_duplicate=True),
        Input("minimap2-run-btn", "n_clicks"),
        State("minimap2-mode-dd",       "value"),
        State("minimap2-dataset-dd",    "value"),
        State("minimap2-thread-slider", "value"),
        State("minimap2-gpu-checks",    "value"),
        prevent_initial_call=True,
    )
    def _llm_prerun_trigger(n_clicks, mode, dataset, threads, gpu_checks):
        if not n_clicks:
            raise _PU
        gpu_checks = gpu_checks or []
        gpu_mode = (
            "gpu_align" if "gpu_align" in gpu_checks
            else "gpu_chain" if "gpu_chain" in gpu_checks
            else "cpu"
        )
        meta = get_dataset_metadata(mode or "map-ont", dataset or "auto")
        snap = _llm_prompts.get_device_snapshot()
        return {
            "context_id":    "minimap2_dynamic",
            "system_prompt": _llm_prompts.MINIMAP2_SYSTEM,
            "user_prompt":   _llm_prompts.minimap2_starting_prompt(
                preset=mode or "map-ont",
                reference=meta.get("reference", "GRCh38"),
                query_desc=meta.get("query_desc", f"{dataset or 'demo'} reads"),
                threads=int(threads or 4),
                gpu_mode=gpu_mode,
                device_snap=snap,
            ),
            "trigger_ts": _time.time(),
        }

    # Button style constants — defined early so running= params can reference them
    _RUN_ALL_BTN_ACTIVE = {
        "padding": "9px 20px",
        "background": AMD_TEAL, "color": "#00252b",
        "border": "none", "borderRadius": "3px",
        "fontSize": "0.85rem", "fontWeight": "700",
        "cursor": "pointer", "whiteSpace": "nowrap",
        "alignSelf": "flex-end", "marginBottom": "2px",
    }

    # ── Thread slider label ──
    @app.callback(
        Output("minimap2-thread-label", "children"),
        Input("minimap2-thread-slider", "value"),
    )
    def update_thread_label(n):
        return str(n)

    # ── Dataset options update when preset changes ──
    @app.callback(
        Output("minimap2-dataset-dd", "options"),
        Output("minimap2-dataset-dd", "value"),
        Output("minimap2-dataset-info", "children"),
        Input("minimap2-mode-dd", "value"),
    )
    def update_dataset_options(mode):
        datasets = list_available_datasets(mode)
        options  = []
        default  = "synthetic"
        available_count = 0
        for ds in datasets:
            is_inter = ds["value"] in _INTER_KEYS
            opt = {
                "label":    ds["label"],
                "value":    ds["value"],
                "disabled": not ds["available"] and not is_inter,
            }
            options.append(opt)
            if ds["available"]:
                available_count += 1
                if default == "synthetic" and ds["value"] != "synthetic":
                    default = ds["value"]

        # Dataset info strip
        sel_ds = next((d for d in datasets if d["value"] == default), None)
        if sel_ds:
            info = (f"Dataset: {sel_ds['label']} · {sel_ds.get('size_hint', '')} · "
                    f"{sel_ds.get('source', '')} — {sel_ds.get('description', '')}")
        else:
            info = ""

        return options, default, info

    # ── Dataset selection info update ──
    @app.callback(
        Output("minimap2-dataset-info", "children", allow_duplicate=True),
        Input("minimap2-dataset-dd", "value"),
        State("minimap2-mode-dd", "value"),
        prevent_initial_call=True,
    )
    def update_dataset_info(dataset_val, mode):
        if not dataset_val:
            return ""
        datasets = list_available_datasets(mode)
        sel = next((d for d in datasets if d["value"] == dataset_val), None)
        if not sel:
            return ""
        return (f"Dataset: {sel['label']} · {sel.get('size_hint', '')} · "
                f"{sel.get('source', '')} — {sel.get('description', '')}")

    # ── Dataset preview: passport card + read length histogram ──
    @app.callback(
        Output("minimap2-passport-inner", "children"),
        Output("minimap2-histogram-inner", "children"),
        Output("minimap2-show-read-btn", "style"),
        Output("minimap2-dataset-preview", "style"),
        Input("minimap2-dataset-dd", "value"),
        Input("minimap2-mode-dd", "value"),
    )
    def update_dataset_preview(dataset_val, mode):
        _hidden = {"display": "none"}
        if not dataset_val or not mode:
            return [], [], _hidden, _hidden

        meta = get_dataset_metadata(mode, dataset_val)
        ref_seq, ref_actual_len = sample_reference_for_display(dataset_val, n_bases=200)
        # Passport: no ref strip (ref moves to the sequence preview panel below)
        passport = build_dataset_passport(meta, ref_seq="")

        lengths = sample_read_lengths(mode, dataset_val, max_reads=2000)
        hist_fig = build_read_length_histogram(lengths, mode, dataset_val)
        histogram = dcc.Graph(
            figure=hist_fig,
            config={"displayModeBar": False},
            style={"height": "160px"},
        )

        # Reads at 200 bp preview (head+···+tail shown); ref row first, shared legend
        reads = sample_reads_for_display(mode, dataset_val, n_reads=8, max_bases=200)
        strip = build_base_color_strip(reads, ref_seq=ref_seq, ref_actual_len=ref_actual_len)

        # Stack: histogram on top, then ref+reads (adjacent) below
        right_col = html.Div([
            histogram,
            html.Div(strip, style={"marginTop": "8px"}),
        ])

        outer_style = {
            "display": "block",
            "backgroundColor": AMD_DARK_2,
            "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "4px",
            "padding": "12px 16px",
        }

        return passport, right_col, {"display": "none"}, outer_style

    # ── Dataset preview collapse/expand toggle ───────────────────────────────
    @app.callback(
        Output("minimap2-preview-body", "style"),
        Output("minimap2-preview-toggle", "children"),
        Input("minimap2-preview-toggle", "n_clicks"),
        prevent_initial_call=True,
    )
    def toggle_preview_section(n_clicks):
        collapsed = (n_clicks or 0) % 2 == 1
        return (
            {"display": "none"} if collapsed else {},
            "▶  Expand" if collapsed else "▲  Collapse",
        )

    # ── Mode change → reset stage results, refresh perf panel with ref data ──
    @app.callback(
        Output("minimap2-perf-panel", "children"),
        Output("minimap2-stage1-result", "children"),
        Output("minimap2-stage2-result", "children"),
        Output("minimap2-stage3-result", "children"),
        Output("minimap2-stage1-data", "data"),
        Output("minimap2-stage2-data", "data"),
        Output("minimap2-stage3-data", "data"),
        Output("minimap2-stage2-btn", "disabled"),
        Output("minimap2-stage3-btn", "disabled"),
        Output("mm2-status-dot", "className"),
        Output("mm2-status-text", "children"),
        Input("minimap2-mode-dd", "value"),
    )
    def reset_on_mode_change(mode):
        perf = _build_perf_panel(mode)
        label = next((o["label"] for o in _PRESET_OPTIONS if o["value"] == mode), mode)
        return (perf, html.Div(), html.Div(), html.Div(), None, None, None, True, True,
                "status-dot idle",
                f"Preset changed to {label} — run stages to see live results.")

    # ── Dot plot toggle ──
    @app.callback(
        Output("minimap2-dotplot-graph", "figure"),
        Output("minimap2-dotplot-chains-only", "data"),
        Output("minimap2-dotplot-toggle", "children"),
        Input("minimap2-dotplot-toggle", "n_clicks"),
        State("minimap2-dotplot-chains-only", "data"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-stage1-data", "data"),
        State("minimap2-stage2-data", "data"),
        State("minimap2-stage3-data", "data"),
        prevent_initial_call=True,
    )
    def toggle_dotplot(n, chains_only, mode, s1, s2, s3):
        new_chains_only = not chains_only
        label = "Winning chains only" if new_chains_only else "All anchors"
        viz   = merge_stage_viz(s1, s2, s3)
        fig   = build_chain_dotplot(mode, chains_only=new_chains_only,
                                    live_data=viz, is_reference=viz is None)
        return fig, new_chains_only, label

    # ── GPU pre-warm (fires once on tab load) ──
    @app.callback(
        Output("minimap2-warmup-status", "children"),
        Output("minimap2-warmup-status", "style"),
        Output("minimap2-warmup-done", "data"),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Input("minimap2-warmup-trigger", "n_intervals"),
        State("minimap2-warmup-done", "data"),
        prevent_initial_call=True,
    )
    def run_pre_warm(_, already_done):
        if already_done:
            raise PreventUpdate

        from products.minimap2.benchmark import pre_warm_gpu, gpu_available as _gpu_ok
        if not _gpu_ok():
            result = {"elapsed_s": 0.0, "success": False,
                      "message": "No GPU detected — GPU stages will be unavailable on this node."}
        else:
            result = getattr(app, "_mm2_warmup_cache", None)
            if result is None:
                result = pre_warm_gpu()
                app._mm2_warmup_cache = result

        color = GPU_WARN if not result["success"] else GPU_ACTIVE
        icon  = "⚠" if not result["success"] else "✓"
        banner = html.Div(
            style={
                "backgroundColor": f"rgba({','.join(str(int(color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.12)",
                "border": f"1px solid {color}",
                "borderRadius": "3px", "padding": "5px 10px",
                "fontSize": "0.72rem", "color": AMD_GRAY_L,
                "display": "flex", "gap": "6px", "alignItems": "center",
                "whiteSpace": "nowrap",
            },
            children=[
                html.Span(icon, style={"color": color}),
                html.Span(result["message"]),
            ],
        )
        if result["success"]:
            dot_cls  = "status-dot ok"
            status_t = f"GPU warm-up complete ({result['elapsed_s']:.0f} s) — ready to run."
        else:
            dot_cls  = "status-dot error"
            status_t = result["message"]
        return banner, {}, True, dot_cls, status_t

    # ── Stage 1: CPU Seeding ──────────────────────────────────────────────────
    @app.callback(
        Output("minimap2-stage1-result", "children", allow_duplicate=True),
        Output("minimap2-stage1-data", "data", allow_duplicate=True),
        Output("minimap2-stage2-btn", "disabled", allow_duplicate=True),
        Output("minimap2-stage2-btn", "style"),
        Output("minimap2-perf-panel", "children", allow_duplicate=True),
        Output("minimap2-dotplot-graph", "figure", allow_duplicate=True),
        Output("minimap2-identity-graph", "figure", allow_duplicate=True),
        Output("minimap2-alignment-summary-panel", "children", allow_duplicate=True),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Input("minimap2-stage1-btn", "n_clicks"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-thread-slider", "value"),
        running=[
            (Output("mm2-status-dot", "className", allow_duplicate=True), "status-dot running", "status-dot ok"),
            (Output("mm2-status-text", "children", allow_duplicate=True),
             "⏳ Stage 1 running — CPU baseline alignment in progress…", ""),
            (Output("minimap2-stage1-btn", "disabled"), True, False),
        ],
        prevent_initial_call=True,
    )
    def run_stage1(n_clicks, mode, dataset, threads):
        if not n_clicks:
            raise PreventUpdate

        raw = run_benchmark(
            mode=mode, threads=int(threads),
            run_cpu=True, run_gpu_chain=False,
            dataset_key=dataset or "auto",
        )
        viz = results_to_viz_data(raw)

        result_ui = build_stage1_result(viz)
        perf      = _build_perf_panel(mode, stage1_data=viz)
        # dot_fig and ident_fig are built inside _build_perf_panel/build_alignment_section;
        # these updates keep the graph IDs in sync when callbacks write directly to them.
        dot_fig   = build_chain_dotplot(mode, chains_only=False,
                                        live_data=viz, is_reference=False)
        ident_fig = build_identity_histogram(mode, live_data=viz, is_reference=False)

        # Enable stage 2 button with active style
        btn_style = {
            "marginTop": "12px", "padding": "7px 16px",
            "background": AMD_TEAL, "color": "#00252b",
            "border": f"1px solid {AMD_TEAL}", "borderRadius": "3px",
            "fontSize": "0.78rem", "fontWeight": "700",
            "cursor": "pointer", "whiteSpace": "nowrap", "width": "100%",
        }

        cpu_s   = viz.get("cpu_s", 0)
        n_reads = viz.get("n_aligned", 0)
        status_msg = (f"Stage 1 complete — CPU baseline {cpu_s:.1f} s, "
                      f"{n_reads:,} reads aligned.")
        return (result_ui, viz, False, btn_style, perf, dot_fig, ident_fig,
                html.Div(), "status-dot ok", status_msg)

    # ── Stage 2: GPU Chaining ─────────────────────────────────────────────────
    @app.callback(
        Output("minimap2-stage2-result", "children", allow_duplicate=True),
        Output("minimap2-stage2-data", "data", allow_duplicate=True),
        Output("minimap2-stage3-btn", "disabled", allow_duplicate=True),
        Output("minimap2-stage3-btn", "style"),
        Output("minimap2-perf-panel", "children", allow_duplicate=True),
        Output("minimap2-dotplot-graph", "figure", allow_duplicate=True),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Input("minimap2-stage2-btn", "n_clicks"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-thread-slider", "value"),
        State("minimap2-stage1-data", "data"),
        State("minimap2-gpu-checks", "value"),
        running=[
            (Output("mm2-status-dot", "className", allow_duplicate=True), "status-dot running", "status-dot ok"),
            (Output("mm2-status-text", "children", allow_duplicate=True),
             "⏳ Stage 2 running — GPU chain acceleration in progress…", ""),
            (Output("minimap2-stage2-btn", "disabled"), True, False),
        ],
        prevent_initial_call=True,
    )
    def run_stage2(n_clicks, mode, dataset, threads, stage1_data, gpu_checks):
        if not n_clicks:
            raise PreventUpdate

        gpu_checks = gpu_checks or []
        raw = run_benchmark(
            mode=mode, threads=int(threads),
            run_cpu=False, run_gpu_chain=True,
            dataset_key=dataset or "auto",
        )
        viz = results_to_viz_data(raw)

        result_ui = build_stage2_result(viz, stage1_data)
        perf      = _build_perf_panel(mode, stage1_data=stage1_data, stage2_data=viz)
        merged    = merge_stage_viz(stage1_data, viz, None)
        dot_fig   = build_chain_dotplot(mode, chains_only=True,
                                        live_data=merged, is_reference=False)

        # Enable stage 3 only if gpu_align is checked
        enable_stage3    = "gpu_align" in gpu_checks
        stage3_btn_style = {
            "marginTop": "12px", "padding": "7px 16px",
            "background": GPU_WARN if enable_stage3 else AMD_DARK_4,
            "color": AMD_WHITE if enable_stage3 else AMD_GRAY,
            "border": f"1px solid {GPU_WARN if enable_stage3 else AMD_BORDER}",
            "borderRadius": "3px",
            "fontSize": "0.78rem", "fontWeight": "700",
            "cursor": "pointer" if enable_stage3 else "not-allowed",
            "whiteSpace": "nowrap", "width": "100%",
        }

        cpu_s   = (stage1_data or {}).get("cpu_s")
        chain_s = viz.get("gpu_chain_s")
        speedup = (cpu_s / chain_s) if cpu_s and chain_s else None
        parts = [f"Stage 2 complete — GPU chain {chain_s:.1f} s" if chain_s else "Stage 2 complete"]
        if speedup:
            parts.append(f"{speedup:.2f}× speedup vs CPU")
        status_msg = " · ".join(parts) + "."

        return (result_ui, viz, not enable_stage3, stage3_btn_style, perf, dot_fig,
                "status-dot ok", status_msg)

    # ── Stage 3: GPU Alignment ────────────────────────────────────────────────
    @app.callback(
        Output("minimap2-stage3-result", "children", allow_duplicate=True),
        Output("minimap2-stage3-data", "data", allow_duplicate=True),
        Output("minimap2-perf-panel", "children", allow_duplicate=True),
        Output("minimap2-identity-graph", "figure", allow_duplicate=True),
        Output("minimap2-alignment-summary-panel", "children", allow_duplicate=True),
        Output("minimap2-paf-sample-panel", "children", allow_duplicate=True),
        Output("minimap2-paf-sample-panel", "style", allow_duplicate=True),
        Output("minimap2-pileup-panel", "children", allow_duplicate=True),
        Output("minimap2-pileup-panel", "style", allow_duplicate=True),
        Output("gpu-store", "data", allow_duplicate=True),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Input("minimap2-stage3-btn", "n_clicks"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-thread-slider", "value"),
        State("minimap2-stage1-data", "data"),
        State("minimap2-stage2-data", "data"),
        State("gpu-store", "data"),
        running=[
            (Output("mm2-status-dot", "className", allow_duplicate=True), "status-dot running", "status-dot ok"),
            (Output("mm2-status-text", "children", allow_duplicate=True),
             "⏳ Stage 3 running — GPU base-level alignment in progress…", ""),
            (Output("minimap2-stage3-btn", "disabled"), True, False),
        ],
        prevent_initial_call=True,
    )
    def run_stage3(n_clicks, mode, dataset, threads, stage1_data, stage2_data, gpu_store):
        if not n_clicks:
            raise PreventUpdate

        raw = run_benchmark(
            mode=mode, threads=int(threads),
            run_cpu=False, run_gpu_align=True,
            dataset_key=dataset or "auto",
        )
        viz = results_to_viz_data(raw)

        result_ui = build_stage3_result(viz, stage1_data)
        merged    = merge_stage_viz(stage1_data, stage2_data, viz)
        perf      = _build_perf_panel(mode, stage1_data=stage1_data,
                                       stage2_data=stage2_data, stage3_data=viz)
        ident_fig = build_identity_histogram(mode, live_data=merged, is_reference=False)

        # Update GPU store
        cpu_s     = (stage1_data or {}).get("cpu_s")
        chain_s   = (stage2_data or {}).get("gpu_chain_s")
        align_s   = viz.get("gpu_align_s")
        n_reads   = (merged or {}).get("n_aligned") or 0
        speedup   = (cpu_s / chain_s) if cpu_s and chain_s else None
        chain_thr = int(n_reads / chain_s) if chain_s and n_reads else None
        store     = dict(gpu_store or {})
        store["last_run"] = {
            "product":        "minimap2",
            "mode":           mode,
            "speedup_x":      speedup,
            "throughput_str": f"{chain_thr:,} reads/s" if chain_thr else None,
        }

        cpu_s_v  = (stage1_data or {}).get("cpu_s")
        align_sp = (cpu_s_v / align_s) if cpu_s_v and align_s else None
        parts = [f"Stage 3 complete — GPU align {align_s:.1f} s" if align_s else "Stage 3 complete"]
        if align_sp:
            parts.append(f"{align_sp:.2f}× speedup vs CPU")
        parts.append("Pipeline done.")
        status_msg = " · ".join(parts)

        return (result_ui, viz, perf, ident_fig,
                html.Div(),
                html.Div(), {"display": "none"},
                html.Div(), {"display": "none"},
                store,
                "status-dot ok", status_msg)

    # ── Run All Stages (top-bar button) — starts background thread ───────────
    @app.callback(
        Output("minimap2-stage1-result", "children", allow_duplicate=True),
        Output("minimap2-stage2-result", "children", allow_duplicate=True),
        Output("minimap2-stage3-result", "children", allow_duplicate=True),
        Output("minimap2-stage1-data", "data", allow_duplicate=True),
        Output("minimap2-stage2-data", "data", allow_duplicate=True),
        Output("minimap2-stage3-data", "data", allow_duplicate=True),
        Output("minimap2-perf-panel", "children", allow_duplicate=True),
        Output("minimap2-alignment-summary-panel", "children", allow_duplicate=True),
        Output("minimap2-run-all-poll", "disabled", allow_duplicate=True),
        Output("minimap2-run-btn", "disabled", allow_duplicate=True),
        Output("minimap2-run-btn", "style", allow_duplicate=True),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Output("minimap2-stage1-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage2-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage3-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage1-card", "className", allow_duplicate=True),
        Output("minimap2-stage2-card", "className", allow_duplicate=True),
        Output("minimap2-stage3-card", "className", allow_duplicate=True),
        Input("minimap2-run-btn", "n_clicks"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-thread-slider", "value"),
        State("minimap2-gpu-checks", "value"),
        prevent_initial_call=True,
    )
    def run_all_stages(n_clicks, mode, dataset, threads, gpu_checks):
        if not n_clicks:
            raise PreventUpdate

        # Safety net: if the dropdown handed us NO value at all (init race), pick
        # the best available dataset via auto-fallback. An explicit "synthetic"
        # selection by the user is HONORED — we do NOT silently switch to real
        # data, because that would run a multi-GB scratch dataset under the
        # guise of a 1 MB synthetic preview and balloon wall-clock from
        # "instant" to minutes.
        if not dataset:
            _auto_ref, _auto_reads = _resolve_inputs(mode or "map-ont", "auto")
            if _auto_ref is not None:
                log.info("run_all_stages: dataset empty; auto-resolved to real data on this node")
                dataset = "auto"
            else:
                dataset = "synthetic"

        gpu_checks = gpu_checks or []
        n_stages = 1 + ("gpu_chain" in gpu_checks) + ("gpu_align" in gpu_checks)

        # Debounce: rapid double/triple clicks on Run All would each spawn their
        # own background thread and minimap2 subprocesses that fight for CPU and
        # file I/O. The stale-run_id guard kills state updates from older threads
        # but cannot kill the in-flight subprocesses, so the wall-clock balloons.
        # If a run is already in flight, ignore the new click.
        _start_now = _time.time()
        with _MM2_RUN_LOCK:
            if _MM2_RUN_STATE.get("phase") == "running":
                raise PreventUpdate
            new_id = _MM2_RUN_STATE["run_id"] + 1
            _MM2_RUN_STATE.update(
                run_id=new_id, phase="running", current_stage=1,
                s1=None, s2=None, s3=None, error=None,
                mode=mode, dataset=dataset or "auto",
                threads=int(threads), gpu_checks=gpu_checks,
                stage_start=_start_now,
            )
        _start_ms = int(_start_now * 1000)

        # Start background thread — returns immediately
        t = _threading.Thread(
            target=_mm2_run_all_thread,
            args=(mode, dataset or "auto", int(threads), gpu_checks, new_id),
            daemon=True,
        )
        t.start()

        _waiting_style = {
            "color": AMD_GRAY_L, "fontSize": "0.7rem",
            "fontStyle": "italic", "marginTop": "6px",
        }

        def _queued(label: str) -> html.Div:
            return html.Div([
                html.Span("⏳ ", style={"opacity": "0.4"}),
                html.Span(f"{label} — queued", style=_waiting_style),
            ])

        def _stage1_running_initial() -> html.Div:
            """Immediate running indicator for Stage 1 shown on button click (before poll fires)."""
            return _running_card("Stage 1 · CPU baseline", 0, stage_start_ms=_start_ms)

        # Build a "running" placeholder for the perf panel
        running_perf = [html.Div(
            "⏳  Pipeline running — results will appear here as each stage completes.",
            style={"color": AMD_GRAY_L, "fontSize": "0.8rem", "fontStyle": "italic",
                   "padding": "18px 0", "textAlign": "center"},
        )]

        status = (f"⏳ Stage 1 of {n_stages} — CPU baseline in progress…  "
                  f"GPU results will appear as each stage completes.")

        _spin_hide = {"display": "none"}

        return (
            _stage1_running_initial(),   # Stage 1 shows ⏱ 0 s immediately
            _queued("Stage 2 · GPU chain") if "gpu_chain" in gpu_checks else html.Div(),
            _queued("Stage 3 · GPU align") if "gpu_align" in gpu_checks else html.Div(),
            None, None, None,        # clear stage data stores
            running_perf,            # perf panel placeholder
            html.Div(),              # clear alignment panel
            False,                   # enable poll interval
            True,                    # disable run button
            {**_RUN_ALL_BTN_ACTIVE, "opacity": "0.5", "cursor": "not-allowed"},
            "status-dot running",
            status,
            _spin_hide,   # stage1 spinner — hidden (timer now in result div)
            _spin_hide,   # stage2 spinner — hidden
            _spin_hide,   # stage3 spinner — hidden
            "mm2-stage-running-cpu",  # stage1 card — CPU pulse immediately
            "",                       # stage2 card — idle
            "",                       # stage3 card — idle
        )

    # ── Poll run-all progress — updates UI as each stage completes ────────────
    @app.callback(
        Output("minimap2-stage1-result", "children", allow_duplicate=True),
        Output("minimap2-stage2-result", "children", allow_duplicate=True),
        Output("minimap2-stage3-result", "children", allow_duplicate=True),
        Output("minimap2-stage1-data", "data", allow_duplicate=True),
        Output("minimap2-stage2-data", "data", allow_duplicate=True),
        Output("minimap2-stage3-data", "data", allow_duplicate=True),
        Output("minimap2-perf-panel", "children", allow_duplicate=True),
        # minimap2-dotplot-graph and minimap2-identity-graph are NOT standalone
        # outputs here — they live inside _build_perf_panel → build_alignment_section
        # and are updated via the perf-panel children above. Having them as both
        # standalone Outputs AND nested inside children caused duplicate-ID exceptions
        # that silently crashed every poll cycle, freezing the timer at 0 s.
        Output("minimap2-alignment-summary-panel", "children", allow_duplicate=True),
        Output("minimap2-run-all-poll", "disabled"),
        Output("minimap2-run-btn", "disabled", allow_duplicate=True),
        Output("minimap2-run-btn", "style", allow_duplicate=True),
        Output("minimap2-stage2-btn", "disabled", allow_duplicate=True),
        Output("minimap2-stage3-btn", "disabled", allow_duplicate=True),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Output("gpu-store", "data", allow_duplicate=True),
        Output("minimap2-stage1-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage1-spinner", "children", allow_duplicate=True),
        Output("minimap2-stage2-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage2-spinner", "children", allow_duplicate=True),
        Output("minimap2-stage3-spinner", "style", allow_duplicate=True),
        Output("minimap2-stage3-spinner", "children", allow_duplicate=True),
        Output("minimap2-stage1-card", "className"),
        Output("minimap2-stage2-card", "className"),
        Output("minimap2-stage3-card", "className"),
        Output("llm-context-store", "data", allow_duplicate=True),
        Input("minimap2-run-all-poll", "n_intervals"),
        State("minimap2-mode-dd", "value"),
        State("minimap2-dotplot-chains-only", "data"),
        State("gpu-store", "data"),
        prevent_initial_call=True,
    )
    def poll_run_all(_, mode, chains_only, gpu_store):
        with _MM2_RUN_LOCK:
            phase        = _MM2_RUN_STATE["phase"]
            cur_stg      = _MM2_RUN_STATE["current_stage"]
            s1           = _MM2_RUN_STATE["s1"]
            s2           = _MM2_RUN_STATE["s2"]
            s3           = _MM2_RUN_STATE["s3"]
            gpu_chks     = list(_MM2_RUN_STATE["gpu_checks"])
            err_msg      = _MM2_RUN_STATE.get("error")
            stage_start  = _MM2_RUN_STATE.get("stage_start", 0.0)
            stage_msg    = _MM2_RUN_STATE.get("stage_msg", "")
            _cur_run_id  = _MM2_RUN_STATE.get("run_id", 0)
            _state_mode  = _MM2_RUN_STATE.get("mode") or "map-ont"
            _state_ds    = _MM2_RUN_STATE.get("dataset") or "auto"
            _state_thr   = int(_MM2_RUN_STATE.get("threads") or 4)

        if phase == "idle":
            raise PreventUpdate

        # Sub-second precision so the timer feels alive while the heavy work runs.
        elapsed_s     = max(0.0, _time.time() - stage_start) if stage_start else 0.0
        stage_start_ms = int(stage_start * 1000) if stage_start else int(_time.time() * 1000)

        _wait_style = {"color": AMD_GRAY_L, "fontSize": "0.7rem",
                       "fontStyle": "italic", "marginTop": "6px"}
        _spin_show  = {"display": "block", "marginTop": "10px", "textAlign": "center"}
        _spin_hide  = {"display": "none"}

        def _running_indicator(label: str) -> html.Div:
            return _running_card(label, elapsed_s, stage_start_ms=stage_start_ms,
                                 sub_status=stage_msg)

        def _queued_indicator(label: str) -> html.Div:
            return html.Div([
                html.Span("⏳ ", style={"opacity": "0.4"}),
                html.Span(f"{label} — queued", style=_wait_style),
            ])

        # Build stage result cards based on available data
        r1 = (build_stage1_result(s1) if s1
              else (_running_indicator("Stage 1 · CPU baseline") if cur_stg == 1
                    else _queued_indicator("Stage 1 · CPU baseline")))
        r2 = (build_stage2_result(s2, s1) if s2
              else (_running_indicator("Stage 2 · GPU chain") if cur_stg == 2
                    else (_queued_indicator("Stage 2 · GPU chain") if "gpu_chain" in gpu_chks
                          else html.Div())))
        r3 = (build_stage3_result(s3, s1) if s3
              else (_running_indicator("Stage 3 · GPU align") if cur_stg == 3
                    else (_queued_indicator("Stage 3 · GPU align") if "gpu_align" in gpu_chks
                          else html.Div())))

        # Perf panel — progressively richer as stages complete; running indicator when no data yet
        merged = merge_stage_viz(s1, s2, s3)
        _active_stg = cur_stg if (phase == "running" and not merged) else 0
        perf = _build_perf_panel(
            mode, stage1_data=s1, stage2_data=s2, stage3_data=s3,
            running_stage=_active_stg, elapsed_s=elapsed_s,
        )

        align_sec = html.Div()

        # Status bar
        parts: list[str] = []
        if s1:
            cpu_s = s1.get("cpu_s", 0)
            parts.append(f"Stage 1 ✓ CPU {cpu_s:.1f} s")
        if s2:
            chain_s = s2.get("gpu_chain_s", 0)
            speedup = (s1.get("cpu_s", 0) / chain_s) if s1 and chain_s else None
            sp_str  = f" ({speedup:.2f}×)" if speedup else ""
            parts.append(f"Stage 2 ✓ GPU chain {chain_s:.1f} s{sp_str}")
        if s3:
            align_s = s3.get("gpu_align_s", 0)
            parts.append(f"Stage 3 ✓ GPU align {align_s:.1f} s")

        if phase == "error":
            dot_cls  = "status-dot error"
            status   = f"⚠ Pipeline error: {err_msg or 'unknown'}"
            done     = True
        elif phase == "done":
            dot_cls = "status-dot ok"
            status  = "All stages complete · " + " · ".join(parts) + "."
            done    = True
        else:
            dot_cls = "status-dot running"
            running_label = {1: "CPU baseline", 2: "GPU chain", 3: "GPU align"}.get(cur_stg, "")
            elapsed_txt = (f"{elapsed_s:.1f} s" if elapsed_s < 10 else f"{int(elapsed_s)} s")
            # Status text is a list with an embedded <span> the clientside tick
            # callback updates every 100 ms — keeps the elapsed counter smooth
            # even while the gunicorn worker is busy.
            prefix = " · ".join(parts) + "  ·  " if parts else ""
            status = [
                prefix + f"⏳ Stage {cur_stg} — {running_label} (",
                html.Span(
                    elapsed_txt,
                    className="live-elapsed-timer",
                    **{"data-start-ms": str(stage_start_ms)},
                ),
                " elapsed)…",
            ]
            done    = False

        # Spinner divs are hidden — elapsed timer is now embedded in r1/r2/r3 directly.
        spin1_style = _spin_hide
        spin1_txt   = no_update
        spin2_style = _spin_hide
        spin2_txt   = no_update
        spin3_style = _spin_hide
        spin3_txt   = no_update

        # Update GPU sidebar store when all done
        store = no_update
        if phase == "done" and merged:
            cpu_s   = (s1 or {}).get("cpu_s")
            chain_s = (s2 or {}).get("gpu_chain_s")
            n_reads = merged.get("n_aligned") or 0
            speedup = (cpu_s / chain_s) if cpu_s and chain_s else None
            chain_thr = int(n_reads / chain_s) if chain_s and n_reads else None
            store = dict(gpu_store or {})
            store["last_run"] = {
                "product": "minimap2", "mode": mode,
                "speedup_x": speedup,
                "throughput_str": f"{chain_thr:,} reads/s" if chain_thr else None,
            }

        btn_disabled = not done
        btn_style    = _RUN_ALL_BTN_ACTIVE if done else {**_RUN_ALL_BTN_ACTIVE, "opacity": "0.5", "cursor": "not-allowed"}

        # Card border classes: pulsing while running, solid accent when done, blank when idle/queued
        def _card_cls(stg: int, result, color_suffix: str) -> str:
            if result:
                return f"mm2-stage-done-{color_suffix}"
            if cur_stg == stg:
                return f"mm2-stage-running-{color_suffix}"
            return ""

        card1_cls = _card_cls(1, s1, "cpu")
        card2_cls = _card_cls(2, s2, "gpu-chain")
        card3_cls = _card_cls(3, s3, "gpu-align")

        # Build LLM context on completion
        llm_ctx = no_update
        if phase == "done" and merged:
            _mode     = _state_mode
            _dataset  = _state_ds
            _threads  = _state_thr
            _gpu_mode = (
                "gpu_align" if s3
                else "gpu_chain" if s2
                else "cpu"
            )
            _cpu_s    = (s1 or {}).get("cpu_s")
            _chain_s  = (s2 or {}).get("gpu_chain_s")
            _align_s  = (s3 or {}).get("gpu_align_s")
            used_s    = _align_s or _chain_s
            live_speedup = (_cpu_s / used_s) if _cpu_s and used_s else None
            is_full   = _dataset == "preset_data"
            ref_speedup = _llm_prompts.get_speedup_for_prompt(_mode, _gpu_mode, is_full)
            final_speedup = ref_speedup if is_full else live_speedup
            meta       = get_dataset_metadata(_mode, _dataset)
            snap_done  = _llm_prompts.get_device_snapshot()
            llm_ctx = {
                "context_id":    "minimap2_dynamic",
                "system_prompt": _llm_prompts.MINIMAP2_SYSTEM,
                "user_prompt":   _llm_prompts.minimap2_prompt(
                    preset=_mode,
                    reference=meta.get("reference", "GRCh38"),
                    query_desc=meta.get("query_desc", f"{_dataset} reads"),
                    threads=_threads,
                    gpu_mode=_gpu_mode,
                    elapsed_s=used_s or _cpu_s or 0.0,
                    total_reads=(s1 or {}).get("n_input_reads"),
                    mapped_reads=merged.get("n_aligned"),
                    pct_mapped=(
                        merged["n_aligned"] / (s1 or {})["n_input_reads"] * 100.0
                        if merged.get("n_aligned") and (s1 or {}).get("n_input_reads") else None
                    ),
                    speedup=final_speedup,
                    device_snap=snap_done,
                ),
                "trigger_ts": _time.time(),
            }

        return (
            r1, r2, r3,
            s1, s2, s3,
            perf,
            align_sec,
            done,            # poll interval disabled when done
            btn_disabled,    # run button disabled while running
            btn_style,
            s1 is None,      # stage2 btn: disabled until stage1 done
            s2 is None,      # stage3 btn: disabled until stage2 done
            dot_cls, status,
            store,
            spin1_style, spin1_txt,
            spin2_style, spin2_txt,
            spin3_style, spin3_txt,
            card1_cls, card2_cls, card3_cls,
            llm_ctx,
        )

    # ── Install minimap2 binary → .deb → source build fallback ───────────────
    _INSTALL_BTN_STYLE_DEFAULT = {
        "padding": "4px 12px",
        "background": "rgba(255,179,0,0.15)",
        "color": GPU_WARN,
        "border": f"1px solid {GPU_WARN}",
        "borderRadius": "3px",
        "fontSize": "0.72rem", "fontWeight": "600",
        "cursor": "pointer", "whiteSpace": "nowrap", "flexShrink": "0",
    }
    _INSTALL_BTN_STYLE_DONE = {
        **_INSTALL_BTN_STYLE_DEFAULT,
        "background": "rgba(0,200,83,0.15)",
        "color": GPU_ACTIVE,
        "border": f"1px solid {GPU_ACTIVE}",
        "cursor": "default",
    }

    _STAGE1_BTN_ACTIVE = {
        "marginTop": "12px", "padding": "7px 16px",
        "background": AMD_GRAY_L, "color": AMD_WHITE,
        "border": f"1px solid {AMD_GRAY_L}", "borderRadius": "3px",
        "fontSize": "0.78rem", "fontWeight": "700",
        "cursor": "pointer", "whiteSpace": "nowrap", "width": "100%",
    }

    @app.callback(
        Output("minimap2-install-status", "children"),
        Output("mm2-status-dot", "className", allow_duplicate=True),
        Output("mm2-status-text", "children", allow_duplicate=True),
        Output("minimap2-install-btn", "disabled"),
        Output("minimap2-install-btn", "style"),
        # Enable pipeline buttons in-place — no page reload required
        Output("minimap2-not-installed-banner", "style"),
        Output("minimap2-stage1-btn", "disabled", allow_duplicate=True),
        Output("minimap2-stage1-btn", "style", allow_duplicate=True),
        Output("minimap2-run-btn", "disabled", allow_duplicate=True),
        Output("minimap2-run-btn", "style", allow_duplicate=True),
        Input("minimap2-install-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def install_minimap2(n_clicks):
        if not n_clicks:
            raise PreventUpdate

        import subprocess, shutil, tempfile, os
        from pathlib import Path

        # ── Step 1: use a pre-built GPU binary from nightly CI builds ────────────
        # All three live under the optional shared filesystem (ROCMLS_SCRATCH_ROOT).
        # When that is unset they simply do not exist and we fall through to Step 2.
        _BUILDS     = config.SCRATCH_ROOT / "minimap2/builds"
        _INSTALLERS = config.SCRATCH_ROOT / "installers/minimap2"
        _LEGACY_DEB = config.SCRATCH_ROOT / "debian_pkgs"

        def _find_prebuilt() -> Path | None:
            """
            Find the newest non-mi355x nightly build binary (gfx942-compatible).
            Build dirs: /scratch/.../builds/{timestamp}/out/release/build/bin/minimap2
            Skip -mi355x-suffixed dirs (gfx950-only build).
            """
            if not _BUILDS.exists():
                return None
            candidates = []
            for ts_dir in _BUILDS.iterdir():
                if ts_dir.name.endswith("-mi355x"):
                    continue
                binary = ts_dir / "out" / "release" / "build" / "bin" / "minimap2"
                if binary.is_file() and binary.stat().st_mode & 0o111:
                    candidates.append((ts_dir.name, binary))
            if not candidates:
                return None
            # Sort by timestamp (dir name is ISO8601-like: 20260516T183009Z)
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]

        def _find_deb() -> Path | None:
            # Canonical location: latest symlink → deb/
            canon = _INSTALLERS / "latest" / "deb"
            if canon.exists():
                debs = sorted(canon.glob("*.deb"))
                if debs:
                    return debs[-1]
            # Fallback: ROCm-version-specific from legacy location
            for subdir in ("rocm-7.15", "rocm-7.2", "rocm-7.0", "."):
                p = _LEGACY_DEB / subdir
                debs = sorted(p.glob("*.deb")) if p.exists() else []
                if debs:
                    return debs[-1]
            return None

        def _dpkg_install(deb: Path) -> tuple[bool, str]:
            try:
                r = subprocess.run(["sudo", "dpkg", "-i", str(deb)],
                                   capture_output=True, text=True, timeout=180)
                if r.returncode == 0:
                    return True, ""
                return False, (r.stderr or r.stdout or "").strip()[:300]
            except subprocess.TimeoutExpired:
                return False, "dpkg timed out after 3 minutes"
            except Exception as exc:
                return False, str(exc)

        _BANNER_HIDE = {"display": "none"}
        _BANNER_KEEP = no_update

        # On success: disable install btn (green) + hide banner + enable stage1 + run all
        _OK   = (True,  _INSTALL_BTN_STYLE_DONE,
                 _BANNER_HIDE, False, _STAGE1_BTN_ACTIVE, False, _RUN_ALL_BTN_ACTIVE)
        # On failure: keep install btn enabled, leave everything else as-is
        _FAIL = (False, _INSTALL_BTN_STYLE_DEFAULT,
                 _BANNER_KEEP, no_update, no_update, no_update, no_update)

        # ── Step 1a: fastest path — symlink/copy pre-built nightly binary ────────
        prebuilt = _find_prebuilt()
        if prebuilt:
            dest = Path.home() / ".local" / "bin" / "minimap2"
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.unlink(missing_ok=True)
                dest.symlink_to(prebuilt)
                dest.chmod(0o755)
                return (
                    html.Span(f"✓ Linked pre-built binary ({prebuilt.parent.parent.parent.parent.name})",
                              style={"color": GPU_ACTIVE}),
                    "status-dot ok",
                    f"minimap2 GPU binary linked from nightly build {prebuilt.parent.parent.parent.parent.name}.",
                    *_OK,
                )
            except Exception as exc:
                pass  # fall through to deb

        # ── Step 1b: try organised installer tree (canonical .deb) ────────────
        deb = _find_deb()
        if deb:
            ok, err = _dpkg_install(deb)
            if ok:
                return (
                    html.Span(f"✓ Installed {deb.name}",
                              style={"color": GPU_ACTIVE}),
                    "status-dot ok",
                    f"minimap2 installed from {deb.name}.",
                    *_OK,
                )
            deb_err = err
        else:
            deb_err = "No .deb found"

        # ── Step 2: source build fallback ─────────────────────────────────────
        build_root = Path(tempfile.mkdtemp(prefix="mm2_build_"))
        repo_dir   = build_root / "minimap2"
        # This demo consumes minimap2 as a pre-built GPU binary. Building from source is
        # an opt-in convenience for environments that have a checkout to build from, so
        # the repository is configuration rather than something baked in here.
        remote     = os.environ.get("ROCMLS_MINIMAP2_REPO", "").strip()
        branch     = os.environ.get("ROCMLS_MINIMAP2_BRANCH", "master").strip()
        nproc      = os.cpu_count() or 8
        rocm_home  = os.environ.get("ROCM_HOME", "/opt/rocm")

        if not remote:
            return (
                html.Span("minimap2 GPU binary not found — install it to enable runs",
                          style={"color": AMD_RED}),
                "status-dot error",
                "No pre-built minimap2 GPU binary was found on this machine "
                f"({deb_err}). Install the released minimap2 GPU build, or set "
                "ROCMLS_MINIMAP2_REPO (and optionally ROCMLS_MINIMAP2_BRANCH) to "
                "build it from a source checkout.",
                *_FAIL,
            )

        def _run(cmd, **kw):
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=kw.pop("timeout", 600), **kw)

        r = _run(["git", "clone", "--branch", branch, "--depth", "1",
                  "--recurse-submodules", "--shallow-submodules",
                  remote, str(repo_dir)])
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()[:300]
            return (
                html.Span(f"No .deb ({deb_err}); clone failed: {err}", style={"color": AMD_RED}),
                "status-dot error",
                f"Could not install minimap2. .deb: {deb_err}. Clone: {err}",
                *_FAIL,
            )

        env = {**os.environ, "ROCM_HOME": rocm_home}
        r = _run(["cmake", "--fresh", "--preset", "release", "-DGPUARCH=gfx942;gfx950"],
                 cwd=str(repo_dir), env=env, timeout=120)
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()[:300]
            return (
                html.Span(f"Source configure failed: {err}", style={"color": AMD_RED}),
                "status-dot error", f"cmake configure failed: {err}",
                *_FAIL,
            )

        r = _run(["cmake", "--build", "--preset", "release", f"-j{nproc}"],
                 cwd=str(repo_dir), env=env, timeout=1800)
        binary = repo_dir / "out" / "release" / "build" / "bin" / "minimap2"
        if r.returncode != 0 or not binary.exists():
            err = (r.stderr or r.stdout or "").strip()[:300]
            return (
                html.Span(f"Source build failed: {err}", style={"color": AMD_RED}),
                "status-dot error", f"cmake build failed: {err}",
                *_FAIL,
            )

        dest = Path("/usr/local/bin/minimap2")
        try:
            subprocess.run(["sudo", "cp", str(binary), str(dest)], check=True, timeout=30)
            subprocess.run(["sudo", "chmod", "+x", str(dest)], check=True, timeout=10)
        except Exception:
            local_bin = Path.home() / ".local" / "bin"
            local_bin.mkdir(parents=True, exist_ok=True)
            shutil.copy2(binary, local_bin / "minimap2")
            (local_bin / "minimap2").chmod(0o755)

        return (
            html.Span("✓ Built from source — reload page to enable run buttons",
                      style={"color": GPU_ACTIVE}),
            "status-dot ok",
            "minimap2 built from source (amd-integration-2.24) and installed. "
            "Reload the page to enable the pipeline run buttons.",
            *_OK,
        )

    _register_download_callbacks(app)


# ─────────────────────────────────────────────────────────────────────────────
# Helper panels
# ─────────────────────────────────────────────────────────────────────────────

def _build_paf_panel(paf_text: str) -> html.Div:
    return html.Div([
        html.Div("PAF Output Sample", style={
            "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
            "letterSpacing": "0.1em", "textTransform": "uppercase",
            "marginBottom": "8px",
        }),
        html.Pre(paf_text, style={
            "backgroundColor": AMD_DARK_3,
            "border": f"1px solid {AMD_BORDER}",
            "borderRadius": "3px", "padding": "10px 12px",
            "fontSize": "0.68rem", "color": AMD_GRAY_L,
            "fontFamily": "'JetBrains Mono', monospace",
            "overflowX": "auto", "whiteSpace": "pre",
        }),
    ], style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "4px", "padding": "14px",
    })


def _build_pileup_panel(mode: str, alignments: list) -> html.Div:
    fig = build_coverage_pileup(alignments, mode)
    n_aln = len(alignments)
    source_note = (
        f"{n_aln:,} alignments from live run" if n_aln
        else "Synthetic alignment data (no live run yet)"
    )
    return html.Div([
        html.Div(style={
            "display": "flex", "justifyContent": "space-between",
            "alignItems": "center", "marginBottom": "10px",
            "paddingBottom": "8px", "borderBottom": f"1px solid {AMD_BORDER}",
        }, children=[
            html.Div("Coverage Pileup", style={
                "color": AMD_GRAY_L, "fontSize": "0.65rem", "fontWeight": "700",
                "letterSpacing": "0.1em", "textTransform": "uppercase",
            }),
            html.Div(source_note, style={
                "color": AMD_GRAY, "fontSize": "0.68rem", "fontStyle": "italic",
            }),
        ]),
        dcc.Graph(
            figure=fig,
            config={"displayModeBar": True,
                    "modeBarButtonsToRemove": ["toImage", "lasso2d", "select2d"],
                    "displaylogo": False},
            style={"height": "380px"},
        ),
    ], style={
        "backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
        "borderRadius": "4px", "padding": "16px",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Download callbacks (appended here; registered inside register_callbacks)
# ─────────────────────────────────────────────────────────────────────────────

def _register_download_callbacks(app) -> None:
    from products.minimap2.downloader import get_state, missing_tools, start_download
    from products.minimap2.benchmark import (
        list_available_datasets,
        _INTER_REF_CHR20, _INTER_HIFI,
        _INTER_REF_CHR22, _INTER_ONT,
        _ECOLI_REF, _ECOLI_HIFI, _ECOLI_CLR,
        _YEAST_REF, _YEAST_ONT,
    )

    _BTN_BASE = {
        "display": "inline-block",
        "padding": "5px 14px", "borderRadius": "3px",
        "fontSize": "0.72rem", "fontWeight": "600", "cursor": "pointer",
        "whiteSpace": "nowrap", "border": "none",
    }
    _BTN_HIDE = {"display": "none"}

    # ── 1. Show/hide Download button based on selected dataset ────────────────
    @app.callback(
        Output("minimap2-inter-dl-btn", "style"),
        Output("minimap2-inter-dl-btn", "children"),
        Output("minimap2-inter-dl-btn", "disabled"),
        Input("minimap2-dataset-dd", "value"),
        Input("minimap2-dl-state", "data"),
    )
    def update_dl_btn(dataset_val, dl_state):
        if dataset_val not in _INTER_KEYS:
            return _BTN_HIDE, "⬇ Download", False

        status = (dl_state or {}).get("status", "idle")

        # Already downloaded
        files_ok = {
            "intermediate_hifi": lambda: _INTER_REF_CHR20.exists() and _INTER_HIFI.exists(),
            "intermediate_ont":  lambda: _INTER_REF_CHR22.exists() and _INTER_ONT.exists(),
            "ecoli_hifi":        lambda: _ECOLI_REF.exists() and _ECOLI_HIFI.exists(),
            "ecoli_pb":          lambda: _ECOLI_REF.exists() and _ECOLI_CLR.exists(),
            "yeast_ont":         lambda: _YEAST_REF.exists() and _YEAST_ONT.exists(),
        }.get(dataset_val, lambda: False)()
        if files_ok:
            return {**_BTN_BASE, "background": "rgba(0,200,83,0.15)",
                    "color": GPU_ACTIVE}, "✓ Ready", True

        if status == "running":
            return {**_BTN_BASE, "background": AMD_DARK_3,
                    "color": AMD_GRAY, "cursor": "not-allowed"}, "Downloading…", True

        missing = missing_tools(dataset_val)
        if missing:
            # samtools missing — show button but explain via tooltip-style label
            label = f"⬇ Download  (needs: {', '.join(missing)})"
            return {**_BTN_BASE, "background": "rgba(255,179,0,0.15)",
                    "color": GPU_WARN, "cursor": "not-allowed"}, label, True

        return {**_BTN_BASE, "background": AMD_TEAL,
                "color": "#00252b"}, "⬇ Download", False

    # ── 2. Start download on button click, enable polling interval ────────────
    @app.callback(
        Output("minimap2-dl-state", "data", allow_duplicate=True),
        Output("minimap2-dl-poll", "disabled", allow_duplicate=True),
        Input("minimap2-inter-dl-btn", "n_clicks"),
        State("minimap2-dataset-dd", "value"),
        prevent_initial_call=True,
    )
    def start_dl(n_clicks, dataset_val):
        if not n_clicks or dataset_val not in _INTER_KEYS:
            raise PreventUpdate
        start_download(dataset_val)
        return get_state(), False  # enable polling

    # ── 3. Poll download progress → update status bar + refresh options when done
    @app.callback(
        Output("minimap2-dl-state", "data"),
        Output("minimap2-dl-poll", "disabled"),
        Output("minimap2-dataset-dd", "options", allow_duplicate=True),
        Output("minimap2-dataset-dd", "value",   allow_duplicate=True),
        Output("mm2-status-dot", "className",     allow_duplicate=True),
        Output("mm2-status-text", "children",     allow_duplicate=True),
        Input("minimap2-dl-poll", "n_intervals"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-mode-dd", "value"),
        prevent_initial_call=True,
    )
    def poll_dl(_, dataset_val, mode):
        state = get_state()
        status = state.get("status", "idle")
        step   = state.get("step", "")
        detail = state.get("detail", "")

        opts = _dataset_dropdown_opts(mode)
        cur_val = dataset_val

        if status == "running":
            label = [
                html.Span(f"⏳ {step}"),
                html.Span(f"  {detail}", style={"color": AMD_GRAY, "fontSize": "0.85em"}) if detail else None,
            ]
            return state, False, opts, cur_val, "status-dot warn", label

        if status == "done":
            # Re-select the just-downloaded dataset (now available)
            return state, True, opts, cur_val, "status-dot ok", f"✓ {detail}"

        if status == "error":
            detail_msg = state.get("detail", "unknown error")
            return state, True, opts, cur_val, "status-dot error", f"⚠ Download failed: {detail_msg}"

        raise PreventUpdate

    # ─────────────────────────────────────────────────────────────────────────
    # Build Index button — pre-builds a .mmi for the selected dataset's ref
    # ─────────────────────────────────────────────────────────────────────────
    _IDX_BTN_BASE = {
        "padding": "6px 12px",
        "border": "none", "borderRadius": "3px",
        "fontSize": "0.78rem", "fontWeight": "600",
        "cursor": "pointer", "whiteSpace": "nowrap",
        "height": "32px",
    }
    _IDX_BTN_HIDE = {"display": "none"}

    @app.callback(
        Output("minimap2-build-idx-btn", "style"),
        Output("minimap2-build-idx-btn", "children"),
        Output("minimap2-build-idx-btn", "disabled"),
        Input("minimap2-dataset-dd", "value"),
        Input("minimap2-mode-dd", "value"),
        Input("minimap2-build-idx-state", "data"),
    )
    def update_build_idx_btn(dataset_val, mode_val, idx_state):
        # No reference yet (e.g. synthetic, or dataset files not present) → hide.
        if not dataset_val or dataset_val == "synthetic":
            return _IDX_BTN_HIDE, "⚙ Build Index", True
        ref, _ = _resolve_inputs(mode_val or "map-ont", dataset_val)
        if ref is None:
            return _IDX_BTN_HIDE, "⚙ Build Index", True
        preset = _MODE_FILES[mode_val or "map-ont"]["preset"]
        status = index_cache_status(preset, ref)
        live   = (idx_state or {}).get("phase", "idle")
        if live == "running":
            msg = (idx_state or {}).get("msg") or "Building…"
            return ({**_IDX_BTN_BASE, "background": AMD_DARK_3,
                     "color": AMD_GRAY, "cursor": "not-allowed"},
                    f"⏳ {msg[:38]}", True)
        if status["available"]:
            label = f"✓ Index cached ({status['size_mb']:.0f} MB)"
            return ({**_IDX_BTN_BASE, "background": "rgba(0,200,83,0.15)",
                     "color": GPU_ACTIVE, "cursor": "default"}, label, True)
        return ({**_IDX_BTN_BASE, "background": AMD_TEAL,
                "color": AMD_DARK}, "⚙ Build Index", False)

    @app.callback(
        Output("minimap2-build-idx-state", "data", allow_duplicate=True),
        Output("minimap2-build-idx-poll", "disabled", allow_duplicate=True),
        Input("minimap2-build-idx-btn", "n_clicks"),
        State("minimap2-dataset-dd", "value"),
        State("minimap2-mode-dd", "value"),
        prevent_initial_call=True,
    )
    def start_build_idx(n_clicks, dataset_val, mode_val):
        if not n_clicks or not dataset_val or dataset_val == "synthetic":
            raise PreventUpdate
        with _MM2_IDX_LOCK:
            if _MM2_IDX_STATE.get("phase") == "running":
                raise PreventUpdate
            _MM2_IDX_STATE.update(
                phase="running", mode=mode_val, dataset_key=dataset_val,
                msg="Starting…", error=None, elapsed_s=0.0,
            )
            snapshot = dict(_MM2_IDX_STATE)
        t = _threading.Thread(
            target=_mm2_build_index_thread,
            args=(mode_val or "map-ont", dataset_val),
            daemon=True,
        )
        t.start()
        return snapshot, False

    @app.callback(
        Output("minimap2-build-idx-state", "data"),
        Output("minimap2-build-idx-poll", "disabled"),
        Input("minimap2-build-idx-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_build_idx(_n):
        with _MM2_IDX_LOCK:
            snapshot = dict(_MM2_IDX_STATE)
        # Stop polling once we leave the running phase.
        disable_poll = snapshot.get("phase") != "running"
        return snapshot, disable_poll
