# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
AMD Life Science Demo Application — v2
Dash-based interactive showcase for ROCm-accelerated Life Sciences workflows.
Entry point: python app.py  (or gunicorn app:server)
"""

import logging
import logging.handlers
import os
import sys
import threading
import time

# Suppress ONNX Runtime DRM device-discovery warnings before any import triggers ORT init.
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

# ── Logging setup ─────────────────────────────────────────────────────────────
# Must be first — before any other import that might emit log records.
_LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)
_LOG_FILE = os.path.join(_LOG_DIR, "rocm-ls-demo.log")

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setLevel(logging.INFO)   # terminal: INFO + above (so run_benchmark diagnostics surface)
_console_handler.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
))

_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
_file_handler.setLevel(logging.DEBUG)  # file: full DEBUG detail
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
))

logging.basicConfig(level=logging.DEBUG, handlers=[_file_handler, _console_handler])

# Route Python warnings (including numpy RuntimeWarnings) through the logging system
# so they follow our handler levels instead of printing to stderr unconditionally.
import warnings
logging.captureWarnings(True)
logging.getLogger("py.warnings").setLevel(logging.ERROR)  # terminal stays clean

# Suppress noisy third-party loggers even in the log file
for _noisy in ("werkzeug", "urllib3", "PIL", "matplotlib"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


class _StaleCallbackFilter(logging.Filter):
    """Collapse the stale-tab traceback into one periodic line.

    A browser still holding a PREVIOUS build's page keeps POSTing that build's
    callback signature. Dash cannot match it and raises

        KeyError: Callback function not found for output '..sol-canvas-content...'

    which Flask logs with a full traceback, twice, on EVERY poll. Two such tabs
    produced 118 tracebacks in ten minutes on the live demo and buried everything
    else in the log during the team trial -- which is the real cost, because the log
    is how a genuine fault gets noticed while the owner is away.

    It is not a server fault and there is nothing to fix at the point it is raised:
    that tab predates assets/stale_tab_guard.js, so it will never fetch the guard
    that would reload it, and it recovers the moment the person refreshes. Any
    signature change strands whichever generation holds the other one, so serving
    both is not possible either. Report it once a minute, with the count, and keep
    the traceback out of the way.
    """

    _last = 0.0
    _since = 0

    def filter(self, record: logging.LogRecord) -> bool:
        txt = record.getMessage()
        exc = record.exc_info
        if exc and exc[1] is not None:
            txt += " " + str(exc[1])
        if "Callback function not found for output" not in txt:
            return True
        cls = type(self)
        cls._since += 1
        now = time.time()
        if now - cls._last < 60:
            return False                      # swallow; it is the same stale tab
        cls._last, n = now, cls._since
        cls._since = 0
        logging.getLogger("rocm_ls").warning(
            "%d request(s) in the last minute came from browser tab(s) still on an "
            "older build of this page. Harmless to everyone else; those tabs are "
            "frozen until refreshed. Tabs loaded since v2.42.0 reload themselves.", n)
        return False


logging.getLogger("app").addFilter(_StaleCallbackFilter())

log = logging.getLogger("rocm_ls")
log.info("Starting AMD Life Science Demo — logs → %s", _LOG_FILE)

# ── ROCm environment bootstrap ────────────────────────────────────────────────
# CuPy (amd-cupy) requires ROCM_HOME to be set even when the ROCm runtime is
# present. Auto-detect from standard installation paths before any GPU imports.
if not os.environ.get("ROCM_HOME"):
    _rocm_candidates = [
        "/opt/rocm",
        os.environ.get("ROCM_PATH", ""),
        "/opt/rocm-7.15", "/opt/rocm-7.15.0", "/opt/rocm-10.0",
        "/opt/rocm-7.2", "/opt/rocm-7.2.0", "/opt/rocm-7.0",
    ]
    for _candidate in _rocm_candidates:
        if _candidate and os.path.isdir(os.path.join(_candidate, "bin")):
            os.environ["ROCM_HOME"] = _candidate
            log.info("ROCM_HOME auto-detected: %s", _candidate)
            break
    else:
        log.warning("ROCM_HOME not set and no ROCm installation found in standard paths")
else:
    log.info("ROCM_HOME already set: %s", os.environ["ROCM_HOME"])

# ── CuPy kernel cache — redirect away from root-owned ~/.cupy ─────────────────
# The default ~/.cupy/kernel_cache is often owned by root on shared HPC nodes,
# causing PermissionError on first GPU kernel compilation. Point to /tmp instead.
if not os.environ.get("CUPY_CACHE_DIR"):
    _cupy_cache = f"/tmp/cupy_cache_{os.environ.get('USER', 'rocm_ls')}"
    os.environ["CUPY_CACHE_DIR"] = _cupy_cache
    log.info("CUPY_CACHE_DIR set to %s", _cupy_cache)
else:
    log.info("CUPY_CACHE_DIR already set: %s", os.environ["CUPY_CACHE_DIR"])

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

# Force pandas to initialise HERE, on the main thread, before any callback or
# background thread exists.
#
# Plotly imports pandas lazily, the first time a trace is given array-ish data. On a
# cold process that first touch happened inside a Dash callback, on a request thread,
# while another thread was importing it too -- and the loser got a half-built module:
#
#   AttributeError: partially initialized module 'pandas' has no attribute 'Series'
#   (most likely due to a circular import)
#
# Observed twice on the live demo, each time ~12s after a restart, raised from the GPU
# sidebar's sparkline (gpu_sidebar._sparkline -> go.Scatter). The sidebar polls
# continuously so it self-corrects on the next tick, but the callback that hit it
# returned nothing, and the traceback buries the log. MONAI training already guards
# the same race by pre-importing SlidingWindowInferer before its epoch loop; this is
# the same fix one level up, and it covers every plotly caller rather than one.
# Guarded: pandas is an OPTIONAL plotly dependency. An unguarded import here would
# turn "this environment has no pandas" from a non-event into a dead app at startup.
try:
    import pandas as _pandas_preload       # noqa: F401  (imported for its side effect)
except Exception:                          # noqa: BLE001
    pass

import config
from dash import Input, Output, State, dcc, html

from components.gpu_sidebar import (
    build_sidebar_content,
    build_sidebar_frame,
    initial_store_data,
    poll_and_update,
    start_background_poller,
)
from products.minimap2.layout import (
    build_tab as mm2_build_tab,
    register_callbacks as mm2_register_callbacks,
)
# NOTE: the standalone MONAI Inference tab was retired and merged into Model Zoo
# (Inference). Its layout module is still imported lazily by model_zoo_layout for the
# pathology renderer (_render_pathol); it is no longer built or registered as a tab, so
# its legacy competitive/reference visuals are unreachable in the UI.
from products.monai.training_layout import (
    build_training_tab as monai_build_training_tab,
    register_training_callbacks as monai_register_training_callbacks,
)
from products.monai.model_zoo_layout import (
    build_model_zoo_tab as monai_build_model_zoo_tab,
    register_model_zoo_callbacks as monai_register_model_zoo_callbacks,
)
from products.hipcim.pipeline_layout import (
    build_hipcim_tab,
    register_hipcim_callbacks,
)
from products.monailabel.layout import (
    build_monailabel_tab,
    register_monailabel_callbacks,
)
from solutions.layout import (
    build_solutions_tab,
    register_solutions_callbacks,
)
from solutions.registry import ordered_pillars
from products.federated.layout import (
    build_federated_tab,
    register_federated_callbacks,
)
from products.llm import llm_client, llm_state

# ── Version ──────────────────────────────────────────────────────────────────
try:
    VERSION = open("VERSION").read().strip()
except FileNotFoundError:
    VERSION = "2.0.0-dev"

from components.branding import (
    AMD_RED, AMD_DARK, AMD_DARK_2, AMD_DARK_3, AMD_DARK_4,
    AMD_GRAY, AMD_GRAY_L, AMD_WHITE, AMD_OFF_WHITE, AMD_BORDER,
    GPU_ACTIVE, GPU_WARN as GPU_INACTIVE,
)

# ── App Initialisation ────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="AMD Life Science Demo",
    suppress_callback_exceptions=True,
    update_title=None,
)
server = app.server  # expose Flask server for gunicorn

# Start the GPU/CPU background polling thread immediately so metrics are
# available in the cache before the first Dash callback fires.
start_background_poller()

# Best-effort: bring up the AMD-ported MONAILabel server (the fork with the /gpu
# telemetry endpoint) so the MONAILabel tab connects live. Fire-and-forget — the
# launcher is idempotent, isolated (its own venv), and non-fatal; the demo runs
# with or without it. See scripts/start_monailabel.sh.
def _launch_monailabel_server() -> None:
    import subprocess
    script = os.path.join(os.path.dirname(__file__), "scripts", "start_monailabel.sh")
    if not os.path.isfile(script):
        return
    try:
        env = dict(os.environ, DEMO_PYTHON=sys.executable)      # interpreter with torch+monai
        subprocess.Popen(
            ["bash", script], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        log.info("MONAILabel server launch requested (best-effort, background)")
    except Exception as exc:                                     # noqa: BLE001
        log.warning("MONAILabel server launch skipped: %s", exc)


_launch_monailabel_server()


def _warm_model_zoo() -> None:
    """Pre-build + pre-run the default Model Zoo bundle in the background at startup.

    The first bundle run in a fresh process pays one-off costs later runs don't: building
    the network, loading the checkpoint, and — the big one — MIOpen compiling the 3-D
    convolution kernels on first use. Measured on MI350X: first run 10.8 s, subsequent runs
    0.6–1.0 s. Without this, that 10.8 s lands on the first click of a live demo. Doing it
    here moves the cost to startup, where nobody is watching.

    Best-effort and fully non-fatal: any failure just means the first click is slow again.
    """
    def _run() -> None:
        # Let module imports settle first. MONAI is imported lazily inside the runner, and
        # importing its submodules from a daemon thread while the main thread is still
        # pulling in monai/pandas raises spurious "No module named 'monai.networks'"
        # (the same partial-import race the training tab guards against).
        time.sleep(12)
        try:
            import monai.networks  # noqa: F401  — force a clean, complete import first
            from products.monai.model_zoo_runner import (
                BUNDLES, bundle_weights_present, run_bundle,
            )
        except Exception as exc:                                 # noqa: BLE001
            log.info("Model Zoo warm-up skipped: %s", exc)
            return
        # Warm EVERY bundle that has weights, not just the default one. A cold bundle takes
        # ~10 s on first click (MIOpen compiles its kernels), which is the slow path that
        # falls back to spinner + interval polling; a warm one returns in a single round
        # trip. Warming only the default meant every other bundle's first click was cold.
        # Warm only while there is RAM to spare. Each bundle's network is a large 3-D model,
        # and on a shared node most of the memory may already belong to someone else — this
        # box has 14 GB total with ~4 GB free, and warming the 4th bundle got the container
        # OOM-killed (exit 137). Stopping early is safe: thanks to the long-poll delivery a
        # cold bundle just takes its ~10-25 s with the running panel visible, instead of
        # taking the whole demo down.
        def _avail_gb() -> float:
            try:
                import psutil
                return psutil.virtual_memory().available / 1e9
            except Exception:                                    # noqa: BLE001
                return 99.0

        floor_gb = float(os.environ.get("ROCMLS_WARMUP_MIN_FREE_GB", "2.5") or 2.5)
        for key in BUNDLES:
            try:
                if not bundle_weights_present(key):
                    continue
                avail = _avail_gb()
                if avail < floor_gb:
                    log.info("Model Zoo warm-up stopped before [%s]: only %.1f GB RAM free "
                             "(floor %.1f GB). Remaining bundles stay cold — first click on "
                             "them is slower but the demo is safe.", key, avail, floor_gb)
                    break
                t0 = time.time()
                res = run_bundle(key)
                if res.get("error"):
                    log.info("Model Zoo warm-up [%s] skipped: %s", key, res["error"])
                else:
                    log.info("Model Zoo warm-up [%s] complete in %.1fs", key, time.time() - t0)
                # Release between bundles. Warming all five back-to-back otherwise peaks at
                # five large 3-D networks resident at once, which OOM-killed the container
                # (exit 137) on a node with little free RAM. MIOpen's compiled kernels are
                # cached per-process and survive this, so the warm-up still does its job.
                del res
                from products.monai.model_zoo_runner import _free_memory
                _free_memory()
            except Exception as exc:                             # noqa: BLE001
                log.info("Model Zoo warm-up [%s] skipped: %s", key, exc)
        log.info("Model Zoo warm-up finished — first click on any warmed bundle is fast")

    threading.Thread(target=_run, name="model-zoo-warmup", daemon=True).start()


_warm_model_zoo()

# ── Debug: raw rocm-smi dump ──────────────────────────────────────────────────
# GET /debug/rocm-smi returns the raw JSON that rocm-smi emits for card0,
# so we can see the exact key names and fix the parser without guessing.
# Safe to leave in — returns an empty JSON object on nodes without a GPU.
from flask import jsonify as _jsonify
from components.gpu_sidebar import _run_smi as _raw_smi

@server.route("/solutions/image/<key>.png")
def _solution_image(key: str):
    """Serve a solution-pillar stage image by key.

    Keeps 512x512 overlays OUT of the Dash component tree. Inlined as base64 they were
    re-sent on every poll tick (16.6 KB -> 234.4 KB per tick once a run produced one),
    which is what made the pipeline lag behind the GPU. Keys embed the run id, so the
    URL changes per run and this can be cached hard.
    """
    from flask import Response, abort
    from solutions import orchestrator as _orch
    data = _orch.get_image(key)
    if not data:
        abort(404)
    return Response(data, mimetype="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})


@server.route("/debug/sol-state")
def _debug_sol_state():
    """The orchestrator state the solution surface is rendering, as JSON.

    Added while chasing a band that rendered and then emptied itself three seconds
    later with no interaction. Guessing from the outside cost several runs; one look at
    the real state settled it. Kept for the same reason /debug/rocm-smi is kept.
    Images are elided -- they are URLs or base64 and swamp the output.
    """
    from solutions import orchestrator as _orch
    st = _orch.get_state() or {}
    out = {k: v for k, v in st.items() if k not in ("stages", "outcome")}
    out["stages"] = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("image", "spark", "log")}
        for k, v in (st.get("stages") or {}).items()
    }
    oc = st.get("outcome") or {}
    out["outcome"] = {k: str(v)[:60] for k, v in oc.items() if k not in ("image", "spark")}
    return _jsonify(out)


_BOOT_ID = f"{VERSION}-{int(time.time())}"


@server.route("/debug/app-version")
def _debug_app_version():
    """Version plus a per-process boot id, for the stale-tab guard in assets/.

    A browser that loaded the page before a restart keeps posting the OLD callback
    signature. Dash answers every one with
    `KeyError: Callback function not found for output '...'`, so that tab is dead --
    frozen, no error on screen, fixed only by a hard reload nobody knows to do. That
    was survivable when one presenter drove the demo. With a team on it while we
    deploy, it is the most likely thing anyone reports.
    """
    return _jsonify({"version": VERSION, "boot": _BOOT_ID})


@server.route("/debug/render-stats")
def _debug_render_stats():
    """Which branch the solution renderer takes. Temporary, for the slot-menu bug."""
    from solutions.layout import RENDER_STATS
    return _jsonify(RENDER_STATS)


@server.route("/debug/rocm-smi")
def _debug_rocm_smi():
    raw = (
        _raw_smi("--showallinfo")
        or _raw_smi("-a")
        or _raw_smi("--showuse", "--showmeminfo", "vram",
                    "--showtemp", "--showpower", "--showproductname")
        or {}
    )
    return _jsonify(raw)




# ─────────────────────────────────────────────────────────────────────────────
# Tab content — placeholders
# ─────────────────────────────────────────────────────────────────────────────

def _placeholder_chart(title: str, ylabel: str, series: list[dict]) -> dcc.Graph:
    """Stub Plotly chart with AMD styling."""
    fig = go.Figure()
    colors = [AMD_RED, AMD_GRAY_L, "#F5821E", "#F9A825"]
    for i, s in enumerate(series):
        fig.add_trace(go.Bar(
            name=s["name"],
            x=s["x"],
            y=s["y"],
            marker_color=colors[i % len(colors)],
        ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=AMD_DARK), x=0),
        paper_bgcolor=AMD_WHITE,
        plot_bgcolor=AMD_OFF_WHITE,
        font=dict(family="Inter, Helvetica Neue, Arial", size=11, color=AMD_DARK),
        margin=dict(l=48, r=16, t=48, b=40),
        legend=dict(orientation="h", y=-0.18),
        barmode="group",
        yaxis=dict(title=ylabel, gridcolor="#E8E8E8"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        height=260,
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def tab_hipcim() -> html.Div:
    return html.Div([
        # Hero
        html.Div(className="tab-hero", children=[
            html.Div(className="tab-hero-text", children=[
                html.Div("hipCIM · GPU-Accelerated Imaging", className="tab-hero-eyebrow"),
                html.Div("Computational Imaging & Microscopy", className="tab-hero-title"),
                html.Div(
                    "Build GPU-accelerated transform pipelines on whole-slide images "
                    "and benchmark side-by-side against CPU — all on AMD Instinct GPUs.",
                    className="tab-hero-desc",
                ),
                html.Div(className="tab-hero-badge-row", children=[
                    html.Span("hipCIM 26.06.00",    className="product-badge product-badge-primary"),
                    html.Span("cuCIM-compatible",   className="product-badge"),
                    html.Span("WSI / DICOM / SVS",  className="product-badge"),
                    html.Span("NIfTI / DICOM read", className="product-badge"),
                    html.Span("rocJPEG GPU decode", className="product-badge"),
                ]),
            ]),
            html.Img(
                src="/assets/brand/healthcare/healthcare_option_4.jpeg",
                style={"height": "110px", "borderRadius": "4px",
                       "opacity": "0.75", "objectFit": "cover",
                       "flexShrink": "0"},
            ),
        ]),
        # Phase 4 interactive pipeline
        build_hipcim_tab(),
    ])


def tab_monai() -> html.Div:
    return html.Div([
        html.Div(className="tab-hero", children=[
            html.Div(className="tab-hero-text", children=[
                html.Div("MONAI · Clinical Imaging AI", className="tab-hero-eyebrow"),
                html.Div("Medical Open Network for AI", className="tab-hero-title"),
                html.Div(
                    "Segmentation, classification, and a validated model zoo — the building "
                    "blocks for autonomous imaging, scan planning, and QA workflows. Open and "
                    "portable on AMD Instinct GPUs via ROCm — no single-vendor lock-in.",
                    className="tab-hero-desc",
                ),
                html.Div(className="tab-hero-badge-row", children=[
                    html.Span("MONAI 1.6.0",        className="product-badge product-badge-primary"),
                    html.Span("SwinUNETR SDPA",     className="product-badge"),
                    html.Span("DynUNet GEMM",       className="product-badge"),
                    html.Span("SlidingWindowInferer", className="product-badge"),
                    html.Span("Model Zoo",          className="product-badge"),
                ]),
            ]),
            html.Img(
                src="/assets/brand/healthcare/healthcare_option_7.jpeg",
                style={"height": "110px", "borderRadius": "4px",
                       "opacity": "0.75", "objectFit": "cover",
                       "flexShrink": "0"},
            ),
        ]),

        # Sub-tabs: Training / Model Zoo (Inference). The former standalone "Inference"
        # tab was merged into Model Zoo (validated bundles + pathology tumor detection).
        dcc.Tabs(
            id="monai-subtabs",
            value="monai-training",
            className="amd-tab-bar",
            children=[
                dcc.Tab(label="Training",              value="monai-training",
                        className="custom-tab", selected_className="custom-tab--selected"),
                dcc.Tab(label="Model Zoo (Inference)", value="monai-modelzoo",
                        className="custom-tab", selected_className="custom-tab--selected"),
            ],
        ),
        html.Div(id="monai-subtab-content", style={"marginTop": "20px"}),
    ])


def tab_monailabel() -> html.Div:
    return html.Div([
        html.Div(className="tab-hero", children=[
            html.Div(className="tab-hero-text", children=[
                html.Div("MONAILabel · AI-Assisted Annotation", className="tab-hero-eyebrow"),
                html.Div("Active-Learning Annotation Server", className="tab-hero-title"),
                html.Div(
                    "Interactive and automated segmentation with active learning — the "
                    "annotation and QA layer for autonomous imaging pipelines. Runs on AMD "
                    "Instinct GPUs via PyTorch-ROCm, with the Python API unchanged.",
                    className="tab-hero-desc",
                ),
                html.Div(className="tab-hero-badge-row", children=[
                    html.Span("MONAILabel 0.8.5", className="product-badge product-badge-primary"),
                    html.Span("Early Access",     className="product-badge"),
                    html.Span("PyTorch / ROCm",   className="product-badge"),
                    html.Span("/gpu telemetry",   className="product-badge"),
                ]),
            ]),
            html.Img(
                src="/assets/brand/healthcare/healthcare_option_7.jpeg",
                style={"height": "110px", "borderRadius": "4px",
                       "opacity": "0.75", "objectFit": "cover",
                       "flexShrink": "0"},
            ),
        ]),
        build_monailabel_tab(),
    ])


def tab_federated() -> html.Div:
    return html.Div([
        html.Div(className="tab-hero", children=[
            html.Div(className="tab-hero-text", children=[
                html.Div("Federated Learning · Privacy-Preserving Multi-Site AI",
                         className="tab-hero-eyebrow"),
                html.Div("Open Federated Learning on AMD Instinct", className="tab-hero-title"),
                html.Div(
                    "Train imaging AI across hospitals and research sites without moving any "
                    "data. Open, backend-neutral frameworks (Flower, OpenFL) run on AMD Instinct "
                    "via PyTorch-ROCm today — with a real FedAvg run on this page to prove it.",
                    className="tab-hero-desc",
                ),
                html.Div(className="tab-hero-badge-row", children=[
                    html.Span("Flower / OpenFL",   className="product-badge product-badge-primary"),
                    html.Span("PyTorch / ROCm",    className="product-badge"),
                    html.Span("FedAvg",            className="product-badge"),
                    html.Span("Runs on AMD today", className="product-badge"),
                ]),
            ]),
            html.Img(
                src="/assets/brand/healthcare/healthcare_option_4.jpeg",
                style={"height": "110px", "borderRadius": "4px",
                       "opacity": "0.75", "objectFit": "cover", "flexShrink": "0"},
            ),
        ]),
        build_federated_tab(),
    ])


def tab_minimap2() -> html.Div:
    return mm2_build_tab()


# ─────────────────────────────────────────────────────────────────────────────
# Header & Footer
# ─────────────────────────────────────────────────────────────────────────────

def build_header() -> html.Div:
    return html.Div(className="amd-header", children=[
        html.Img(
            src="/assets/brand/logos/amd_logo_white.png",
            className="amd-header-logo",
            alt="AMD",
        ),
        html.Div(className="amd-header-divider"),
        html.Div(className="amd-header-title", children=[
            html.Div("AMD Life Science Platform"),
            html.Div("Accelerated Imaging · Medical AI · Genomics",
                     className="amd-header-subtitle"),
        ]),
        html.Button(
            "Presenter mode: Off",
            id="presenter-toggle",
            n_clicks=0,
            className="presenter-toggle",
            title="Hide technical chrome and enlarge outcome framing for a customer/BD audience",
        ),
        html.Div(f"v{VERSION}", className="amd-version-badge"),
    ])


# Standard AMD disclaimer shown to external audiences. Covers forward-looking /
# roadmap features (labelled in-app), performance-claim configuration, and trademark
# attribution for AMD marks and third-party names (NVIDIA, Flower, MONAI, etc.).
DISCLAIMER_TEXT = (
    "This demonstration is provided for informational purposes only and is subject to "
    "change without notice. It may include features that are in development, preview, or "
    "on the roadmap (labelled as such) and that are not yet released and may never be "
    "released. Performance and benchmark figures, where shown, are based on internal AMD "
    "testing under specific system configurations; actual results will vary. "
    "AMD, the AMD Arrow logo, AMD Instinct, AMD CDNA, ROCm, and combinations thereof are "
    "trademarks of Advanced Micro Devices, Inc. Other product names, logos, and brands are "
    "the property of their respective owners and are used for identification purposes only."
)


def build_footer() -> html.Div:
    return html.Div([
        html.Div(className="amd-footer", children=[
            html.Div(className="amd-footer-copy", children=[
                html.Div("Copyright © 2025–2026 Advanced Micro Devices, Inc. "
                         "All rights reserved."),
                html.Div([
                    "Licensed under the ",
                    html.A("Apache License 2.0",
                           href="https://www.apache.org/licenses/LICENSE-2.0"),
                    " · ",
                    html.A("ROCm-LSsupport@amd.com", href="mailto:ROCm-LSsupport@amd.com"),
                ]),
            ]),
            html.Img(
                src="/assets/brand/logos/amd_twa_lockup_white.png",
                className="amd-footer-lockup",
                alt="AMD — Together We Advance",
            ),
        ]),
        html.Div(DISCLAIMER_TEXT, className="amd-footer-disclaimer"),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Top-level product tabs
# ─────────────────────────────────────────────────────────────────────────────

def build_tab_bar() -> dcc.Tabs:
    # THE TAB BAR IS THE THREE SOLUTIONS. A customer buys "CT scan → segmentation", not a
    # library, so the top-level navigation is the end-to-end workflow and the individual
    # components appear as blocks inside it.
    tabs = [
        dcc.Tab(
            label=p.title,
            value=f"tab-sol-{p.key}",
            className="custom-tab",
            selected_className="custom-tab--selected",
        )
        for p in ordered_pillars()
    ]
    # Per-product tabs are the technical drill-down — still fully wired, off the bar by
    # default. ROCMLS_SHOW_PRODUCT_TABS=1 appends them for an engineering audience.
    if config.SHOW_PRODUCT_TABS:
        tabs += [
            dcc.Tab(
                label=label,
                value=value,
                className="custom-tab",
                selected_className="custom-tab--selected",
            )
            for label, value in (
                ("hipCIM",     "tab-hipcim"),
                ("MONAI",      "tab-monai"),
                ("MONAILabel", "tab-monailabel"),
                ("Federated",  "tab-federated"),
            )
        ]
    # minimap2 is hidden by default. Its GPU-accelerated binary is not distributed with the
    # demo — it is built per-node — so on a node without it the tab can only report
    # "minimap2 not installed", which is honest but dead weight in front of a customer.
    # Re-enable with ROCMLS_SHOW_MINIMAP2=1 once the binary is present on the node; the tab
    # and all its callbacks remain wired, only the entry point is withheld.
    if config.SHOW_MINIMAP2:
        tabs.append(
            dcc.Tab(
                label="minimap2 (beta)",
                value="tab-minimap2",
                className="custom-tab",
                selected_className="custom-tab--selected",
            ),
        )
    return dcc.Tabs(
        id="product-tabs",
        value=f"tab-sol-{ordered_pillars()[0].key}",
        className="amd-tab-bar",
        children=tabs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# App Layout
# ─────────────────────────────────────────────────────────────────────────────

app.layout = html.Div(
    id="app-root",
    className="app-shell",
    style={"display": "flex", "flexDirection": "column", "minHeight": "100vh"},
    children=[
        dcc.Store(id="presenter-mode-store", data=False),
        build_header(),
        build_tab_bar(),
        html.Div(
            className="amd-main-row",
            style={"flex": "1"},
            children=[
                html.Div(id="tab-content", className="amd-content-panel"),
                build_sidebar_frame(),
            ],
        ),
        build_footer(),
        # Running-context store: product run callbacks write here;
        # refresh_gpu_store merges it into gpu-store on the next poll tick.
        dcc.Store(id="running-context-store", data=None),

        # Global 100 ms tick that drives any <span class="live-elapsed-timer"
        # data-start-ms="…"> in the DOM (minimap2 stage timer, MONAI prep timer,
        # etc.). Lives at app-level so it's always present regardless of which
        # tab is active. The clientside callback registered by mm2's
        # register_callbacks consumes this Input and updates the spans in JS.
        dcc.Interval(id="live-elapsed-tick", interval=100, disabled=False),
    ],
)


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(
    Output("tab-content", "children"),
    Output("llm-context-store", "data", allow_duplicate=True),
    Input("product-tabs", "value"),
    prevent_initial_call="initial_duplicate",
)
def render_tab(tab: str):
    from dash import ctx as _ctx
    # Clear AI Analyst when navigating between tabs (not on initial load)
    if _ctx.triggered_id is not None:
        llm_state.reset("global")
    if tab and tab.startswith("tab-sol-"):
        return build_solutions_tab(tab[len("tab-sol-"):]), {}
    # Per-product tabs. A cached browser layout can still hold one of these values after
    # the flag is turned off, so fall back to the default solution rather than erroring.
    if not config.SHOW_PRODUCT_TABS:
        return build_solutions_tab(), {}
    if tab == "tab-hipcim":
        return tab_hipcim(), {}
    if tab == "tab-monai":
        return tab_monai(), {}
    if tab == "tab-monailabel":
        return tab_monailabel(), {}
    if tab == "tab-federated":
        return tab_federated(), {}
    if tab == "tab-minimap2":
        # Guard the hidden tab: a cached browser layout can still hold this value.
        if not config.SHOW_MINIMAP2:
            return tab_hipcim(), {}
        return tab_minimap2(), {}
    return html.Div("Unknown tab."), {}


@app.callback(
    Output("app-root", "className"),
    Output("presenter-toggle", "children"),
    Output("presenter-toggle", "className"),
    Output("presenter-mode-store", "data"),
    Input("presenter-toggle", "n_clicks"),
    State("presenter-mode-store", "data"),
    prevent_initial_call=True,
)
def toggle_presenter_mode(_n, is_on):
    """Flip presenter/customer mode: adds .presenter-mode to the app root (CSS-driven)."""
    on = not bool(is_on)
    root_cls = "app-shell presenter-mode" if on else "app-shell"
    label = "Presenter mode: On" if on else "Presenter mode: Off"
    btn_cls = "presenter-toggle presenter-toggle--on" if on else "presenter-toggle"
    return root_cls, label, btn_cls, on


@app.callback(
    Output("monai-subtab-content", "children"),
    Input("monai-subtabs", "value"),
)
def render_monai_subtab(subtab: str):
    if subtab == "monai-training":
        return monai_build_training_tab()
    # Model Zoo (Inference) — the merged surface (validated bundles + pathology tumor
    # detection). The standalone Inference tab was retired.
    return monai_build_model_zoo_tab()


@app.callback(
    Output("gpu-store", "data"),
    Input("gpu-poll-interval", "n_intervals"),
    State("gpu-store", "data"),
)
def refresh_gpu_store(_n, current):
    return poll_and_update(current)


@app.callback(
    Output("gpu-store", "data", allow_duplicate=True),
    Input("running-context-store", "data"),
    State("gpu-store", "data"),
    prevent_initial_call=True,
)
def sync_running_context(ctx, current):
    from dash.exceptions import PreventUpdate
    if ctx is None or current is None:
        raise PreventUpdate
    updated = dict(current)
    updated["running_context"] = ctx
    return updated


@app.callback(
    Output("gpu-sidebar-content", "children"),
    Input("gpu-poll-interval", "n_intervals"),
    State("gpu-store", "data"),
)
def render_gpu_sidebar(_n, data):
    """Render the sidebar straight off the interval — NOT chained behind gpu-store.

    It used to take Input("gpu-store", "data"), i.e. interval -> store -> sidebar. With a
    ~425 ms round trip to this node the store callback is essentially always in flight, so
    the dependent sidebar callback never got a turn: measured 28 gpu-store responses in
    15 s, every one carrying MI350X data, and ZERO sidebar renders — the panel sat on
    "Detecting GPU…" forever on a node with eight healthy GPUs.

    Reading the poller's cache directly is cheap (no subprocess) and idempotent, so a
    dropped tick costs nothing: the next one paints current truth.
    """
    return build_sidebar_content(poll_and_update(data))


register_solutions_callbacks(app)
mm2_register_callbacks(app)
# monai_register_inference_callbacks retired — Inference merged into Model Zoo (Inference).
monai_register_training_callbacks(app)
monai_register_model_zoo_callbacks(app)
register_monailabel_callbacks(app)
register_hipcim_callbacks(app)
register_federated_callbacks(app)


# ── LLM: global health check every 30 s ──────────────────────────────────────
@app.callback(
    Output("llm-global-status",        "children"),
    Output("llm-global-status",        "className"),
    Output("llm-global-refresh-btn",   "disabled"),
    Input("llm-health-interval", "n_intervals"),
)
def refresh_llm_health(_n):
    """Poll llama.cpp /health every 30 s; update sidebar Online/Offline chip."""
    available = llm_client.is_available()
    # Only show "Generating…" when the server is actually reachable — otherwise a
    # stuck streaming flag (or a disabled analyst) would falsely read as generating.
    if available and llm_state.is_streaming("global"):
        return "● Generating…", "llm-status-generating", True
    if available:
        return "● Online", "llm-status-online", False
    return "○ Offline", "llm-status-offline", True


# ── LLM: any tab writes llm-context-store → trigger stream ───────────────────
_LLM_CONTEXT_LABELS = {
    "monai_training":   "MONAI · Training",
    "monai_inference":  "MONAI · Inference",
    "monai_model_zoo":  "MONAI · Model Zoo",
    "monailabel":       "MONAILabel · Annotation",
    "minimap2_dynamic": "minimap2 · Alignment",
    "minimap2_static":  "minimap2 · Benchmarks",
    "hipcim":           "hipCIM · WSI Pipeline",
}


@app.callback(
    Output("llm-global-poll-interval", "disabled"),
    Output("llm-context-label", "children"),
    Input("llm-context-store", "data"),
    Input("llm-global-refresh-btn", "n_clicks"),
    Input("llm-auto-refresh-interval", "n_intervals"),
    State("llm-context-store", "data"),
    prevent_initial_call=True,
)
def start_llm_global_stream(context_data, _btn, _auto, btn_context):
    """
    Fire the LLM stream when:
    - llm-context-store is updated by any tab (on action button click or completion)
    - The ↺ refresh icon is clicked (re-fires last context immediately)
    - The 60s auto-refresh interval fires (re-fires if a context exists and not streaming)
    """
    from dash import ctx as dash_ctx
    from dash.exceptions import PreventUpdate

    triggered = dash_ctx.triggered_id
    if triggered in ("llm-global-refresh-btn", "llm-auto-refresh-interval"):
        data = btn_context
    else:
        data = context_data

    if not data:
        raise PreventUpdate

    if triggered == "llm-auto-refresh-interval" and llm_state.is_streaming("global"):
        raise PreventUpdate

    if not llm_client.is_available():
        raise PreventUpdate

    sys_prompt  = data.get("system_prompt", "")
    user_prompt = data.get("user_prompt", "")
    context_id  = data.get("context_id", "unknown")

    if not sys_prompt or not user_prompt:
        raise PreventUpdate

    llm_state.reset("global")
    llm_client.start_stream_thread(sys_prompt, user_prompt, "global")
    label = _LLM_CONTEXT_LABELS.get(context_id, context_id)
    return False, f"Analysing: {label}"


@app.callback(
    Output("llm-global-text", "children"),
    Output("llm-global-poll-interval", "disabled", allow_duplicate=True),
    Output("llm-global-status", "children", allow_duplicate=True),
    Output("llm-global-status", "className", allow_duplicate=True),
    Output("llm-tok-s", "children"),
    Output("llm-tok-s", "style"),
    Input("llm-global-poll-interval", "n_intervals"),
    prevent_initial_call=True,
)
def poll_llm_global_stream(_n):
    """Read from llm_state["global"] and stream to the sidebar analyst panel."""
    s    = llm_state.get("global")
    text = s["text"]
    if s["error"]:
        text = f"_(Error: {s['error']})_"
    done = s["done"]
    tok_s = s.get("tok_s")
    if done:
        status_text = "● Online" if llm_client.is_available() else "○ Offline"
        status_cls  = "llm-status-online" if llm_client.is_available() else "llm-status-offline"
        # Keep the final tok/s visible for one last render after generation finishes
        tok_s_text  = f"{tok_s} tok/s" if tok_s is not None else ""
        tok_s_style = {"display": "inline"} if tok_s is not None else {"display": "none"}
    else:
        status_text = "● Generating…"
        status_cls  = "llm-status-generating"
        tok_s_text  = f"{tok_s} tok/s" if tok_s is not None else ""
        tok_s_style = {"display": "inline"} if tok_s is not None else {"display": "none"}
    return text, done, status_text, status_cls, tok_s_text, tok_s_style


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8501)
