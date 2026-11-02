# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Dash layout + callbacks for the solution pillars. The only place Input/Output are wired.

PAGE SHAPE (three bands, top to bottom):
  1. hero        — the domain, the problem, why AMD. The marketing frame.
  2. flow canvas — the pipeline of component cards. The integration story.
  3. drill-down  — live detail from whichever card is running or selected.

DELIVERY: an always-on ``dcc.Interval`` and ONE idempotent renderer. Deliberately NOT the
``components.longpoll`` pattern, which is the right answer elsewhere in this app but is
wrong here — and the reason is worth keeping:

    A blocking long-poll stops EVERY other callback in the Dash app for its whole
    duration. The front end dispatches nothing else while that XHR is open. Measured on
    the demo node: with the long-poll in place the renderer fired at 0.69 s and then not
    again until 8.59 s, so all four cards snapped from Ready to Done with no throbbing,
    no flowing arrows, and no intermediate state — the animation was simply never sent.

The long-poll exists to guarantee a terminal result reaches a backgrounded window. That
guarantee is met differently here: ``render_pipeline`` is IDEMPOTENT — every tick paints
whatever the orchestrator state currently is, rather than delivering a one-shot result. A
throttled tab therefore loses nothing permanently; the moment it is focused again the next
tick paints the finished run. Nothing to miss, so nothing to long-poll for.

DUPLICATE OUTPUTS: three callbacks write the canvas and drill-down, so EVERY one of them
carries ``allow_duplicate=True`` — including the first to register. Without it the first
silently owns the output and the others never fire, with no error anywhere.
"""

from __future__ import annotations

import logging
import time

from dash import ALL, Input, Output, State, callback_context, dcc, html, no_update
from dash.exceptions import PreventUpdate

from components import explain as xp
from components import flow_canvas as fc
from solutions import explain_content
from solutions import orchestrator as orch
from solutions.imaging_stages import LIVE_STAGES as _IMAGING_LIVE
from solutions.imaging_stages import dataset_status as _imaging_dataset_status
from solutions.genomics_stages import LIVE_STAGES as _GENOMICS_LIVE
from solutions.genomics_stages import dataset_status as _genomics_dataset_status
from solutions.federated_stages import LIVE_STAGES as _FEDERATED_LIVE
from solutions.federated_stages import dataset_status as _federated_dataset_status
from solutions.registry import (Pillar, find_stage, get_pillar, ordered_pillars,
                                resolve_stages)

log = logging.getLogger(__name__)


def _client_id() -> str:
    """Who pressed the button — enough to tell two people apart in the log, no more.

    The demo is open to a team, so "a run was refused" is only actionable if the log
    says whether it was the same person double-clicking or two people colliding. Last
    IP octet plus a short browser hash: no PII, stable per browser, distinct per person.
    """
    try:
        from flask import request
        ip = (request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
              or request.remote_addr or "?")
        ua = request.headers.get("User-Agent", "")
        tail = ip.rsplit(".", 1)[-1] if "." in ip else ip
        import hashlib
        h = hashlib.sha1(f"{ip}|{ua}".encode()).hexdigest()[:4]
        return f"{tail}/{h}"
    except Exception:                                             # noqa: BLE001
        return "?"

# Register the live stage implementations with the orchestrator. Done here, at the UI
# boundary, so ``orchestrator.py`` stays free of product imports. ``imaging_stages`` is
# import-safe — it pulls MONAI/torch inside the stage functions, never at module scope.
orch.register_live_stages("imaging", _IMAGING_LIVE)
orch.register_live_stages("genomics", _GENOMICS_LIVE)
orch.register_live_stages("federated", _FEDERATED_LIVE)

#: pillar key -> callable returning the input-dataset probe (see flow_canvas.pipeline).
#: Lets the input card offer a download when the open dataset is not on this node.
_INPUT_PROBES = {"imaging": _imaging_dataset_status,
                 "genomics": _genomics_dataset_status,
    "federated": _federated_dataset_status,
}


def _dataset_for(pillar_key: str) -> dict | None:
    probe = _INPUT_PROBES.get(pillar_key)
    if probe is None:
        return None
    try:
        return probe()
    except Exception:                                             # noqa: BLE001
        log.debug("dataset probe failed for %s", pillar_key, exc_info=True)
        return None

_DEFAULT_PILLAR = "imaging"
# Poll period. THE CONSTRAINT IS THE NETWORK ROUND TRIP, NOT THE SERVER.
# Measured from a laptop to the demo node: Dash callback round trips median 425 ms,
# p90 649 ms, max 1305 ms. The server render is ~3 ms, so latency is all transport.
# When the period is shorter than the round trip there are always several requests in
# flight, they come back out of order, and Dash applies an OLDER frame after a NEWER
# one — the canvas freezes showing a previous run while the badge says LIVE ON GPU.
#
# Measured history on this node:
#   220 ms -> no DOM updates at all
#   300 ms -> canvas stuck on the PREVIOUS run's finished state for a whole live run
#   500 ms -> intermittent; stuck on stage 1
#   800 ms -> every stage transition renders (sits above p90)
#
# Consequence to be honest about: with a ~425 ms round trip the UI cannot show a
# sub-second stage as its own frame. hipCIM (~280 ms) and MONAI (~725 ms) will often
# pass between frames on a LIVE run. Their measured times are still reported on the
# cards; it is the animation that cannot resolve them, and no poll period fixes that
# from across a network. Replay paces stages at 1.6 s precisely so the chain is
# readable in a room.
_POLL_MS = 800

#: stage key -> ("module path", "builder", "label") for the DEEP DIVE layer.
#: Clicking Deep dive swaps the solution body for that component's classic per-product
#: view. Those product modules and all their callbacks are still registered on the app —
#: only their tab-bar entries were retired — so the full surface works unchanged.
#: Imported lazily inside the callback: several of these pull MONAI/torch at module
#: scope, and the solution page must stay importable on a host with no GPU stack.
_DEEP_DIVE: dict[str, tuple[str, str, str]] = {
    "hipcim":     ("products.hipcim.pipeline_layout", "build_hipcim_tab",
                   "hipCIM — transform pipeline, WSI selector, GPU vs CPU timing"),
    "monai":      ("products.monai.training_layout", "build_training_tab",
                   "MONAI — live training on real MSD Spleen data"),
    "model_zoo":  ("products.monai.model_zoo_layout", "build_model_zoo_tab",
                   "MONAI Model Zoo — all five validated bundles"),
    "monailabel": ("products.monailabel.layout", "build_monailabel_tab",
                   "MONAILabel — study/model/structure selectors and ROCm telemetry"),
    "monai_fl":   ("products.federated.layout", "build_federated_tab",
                   "Federated — a real Flower FedAvg run on ROCm"),
    "flower":     ("products.federated.layout", "build_federated_tab",
                   "Federated — a real Flower FedAvg run on ROCm"),
    "nvflare":    ("products.federated.layout", "build_federated_tab",
                   "Federated — a real Flower FedAvg run on ROCm"),
    "minimap2":   ("products.minimap2.layout", "build_tab",
                   "minimap2 — pipeline explorer and alignment benchmark"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Static sections
# ─────────────────────────────────────────────────────────────────────────────

def _hero(p: Pillar) -> html.Div:
    return html.Div([
        html.Div(className="sol-hero-media",
                 style={"backgroundImage": f"url('{p.hero_image}')"}),
        html.Div([
            html.Div(p.domain, className="sol-hero-eyebrow"),
            html.H1(p.title, className="sol-hero-title"),
            html.Div(p.subtitle, className="sol-hero-sub"),
            html.Div(p.claim, className="sol-hero-claim"),
            html.Div([
                html.Div([html.Div("Input", className="sol-stat-label"),
                          html.Div(p.input_label, className="sol-stat-value")]),
                html.Div([html.Div("Outcome", className="sol-stat-label"),
                          html.Div(p.outcome_title, className="sol-stat-value")]),
                html.Div([html.Div("Open-source components", className="sol-stat-label"),
                          html.Div(str(len(p.stages)), className="sol-stat-value")]),
            ], className="sol-hero-stats"),
        ], className="sol-hero-body"),
    ], className="sol-hero")


def _narrative(p: Pillar) -> html.Div:
    return html.Div([
        html.Div([html.Div("The problem", className="sol-narrative-h"),
                  html.P(p.problem)], className="sol-narrative-col"),
        html.Div([html.Div("Why AMD Instinct", className="sol-narrative-h"),
                  html.P(p.why_amd)], className="sol-narrative-col"),
        html.Div([html.Div("About the numbers", className="sol-narrative-h"),
                  html.P(p.headline)], className="sol-narrative-col"),
    ], className="sol-narrative")


def _unavailable_banner(p: Pillar) -> html.Div:
    """Shown instead of a run surface for a pillar whose stages are not built yet.

    An honest placeholder that still tells the whole story — the chain, the components and
    their repos are all real and readable — beats a tab that pretends it can run.
    """
    return html.Div([
        html.Div("Coming next", className="sol-pill-soon",
                 style={"fontSize": "0.62rem", "marginBottom": "4px"}),
        html.Div(
            f"The {p.title} pipeline is specified and its components are public, but the "
            "run surface is not wired on this node yet. The chain below is the real "
            "integration — every block links to its AMD-Ecosystem repository.",
            className="sol-drill-p", style={"margin": 0}),
    ], className="sol-note", style={"marginBottom": "14px", "marginTop": 0})


def _controls(p: Pillar) -> html.Div:
    has_replay = orch.replay_available(p.key)
    has_live = orch.live_available(p.key)
    # Run (GPU) LEADS and is the primary action. It is the real thing — the whole point
    # of the page is that these numbers are measured on the machine in front of you.
    # Replay is the fallback for an offline room, so it sits second as a peer-weight
    # secondary, not as the default the eye lands on first.
    return html.Div([
        html.Button("▶  Run (GPU)", id="sol-run-live", n_clicks=0,
                    className="sol-btn sol-btn--run", disabled=not has_live,
                    title="Call the real runners on the real GPU — this is live"),
        html.Button("▶  Replay", id="sol-run-replay", n_clicks=0,
                    className="sol-btn sol-btn--secondary", disabled=not has_replay,
                    title="Replay a previous live run recorded on this node"
                          if has_replay else "No recording on this node yet"),
        html.Button("Stop", id="sol-stop", n_clicks=0,
                    className="sol-btn sol-btn--ghost", disabled=True),
        html.Div(id="sol-mode-pill"),
        # Several people share one server and therefore one run (see orchestrator.start).
        # Without this, the second person to press Run just finds the button greyed out
        # and concludes the demo is broken. Sole writer: render_pipeline.
        html.Div(id="sol-busy-note", className="sol-busy-note"),
    ], className="sol-controls")


def _busy_token() -> tuple:
    """What `_busy_note` depends on, for the render signature.

    Deliberately coarse (a 15-second bucket, not a live second count): this feeds `sig`,
    so anything finer re-renders the drill-down on a timer while another person's run is
    going, under the hands of whoever is reading it.
    """
    live = orch.get_state()
    if not live or not live.get("running"):
        return ()
    started = live.get("started") or 0
    return (live.get("pillar"), int((time.time() - started) // 15))


def _busy_note(p: Pillar) -> str:
    """Why the Run buttons are greyed, in one line, for whoever did not start the run."""
    live = orch.get_state()
    if not live or not live.get("running"):
        return ""
    started = live.get("started")
    secs = int(time.time() - started) if started else 0
    secs = (secs // 15) * 15          # coarse on purpose; see _busy_token
    where = live.get("pillar")
    other = get_pillar(where)
    name = other.title if other else where
    mine = (where == p.key)
    ago = (f"over {secs // 60}m" if secs >= 60
           else (f"over {secs}s" if secs else "just started"))
    if mine:
        # In replay the badge beside this already reads "RECORDED (<GPU>)", and
        # "everyone sees it live" flatly contradicts it -- on a recording the two sit
        # side by side and read as a mistake. The badge is the honest statement of
        # what is happening, so say nothing more.
        if live.get("mode") != "live":
            return ""
        return f"A run is in progress here ({ago}). Everyone on the demo sees it live."
    return (f"Someone is running {name} right now ({ago}). The demo shares one GPU, "
            f"so Run is held until that finishes — open that tab to watch it.")


def _canvas(p: Pillar, state: dict | None) -> html.Div:
    return html.Div([
        html.Div([
            html.Div([
                "Typical workflow",
                html.Span("hover or click a card for details"),
            ], className="sol-canvas-title"),
            _controls(p),
        ], className="sol-canvas-head"),
        html.Div(fc.pipeline(p, state, _dataset_for(p.key)), id="sol-canvas-content"),
        fc.legend(),
    ], className="sol-canvas")


# ─────────────────────────────────────────────────────────────────────────────
# Drill-down
# ─────────────────────────────────────────────────────────────────────────────

def _drill(p: Pillar, state: dict | None, selected: str | None) -> html.Div:
    """Live detail for the running stage, or the selected one when nothing runs."""
    state = state or {}
    stages_st = state.get("stages", {})
    key = state.get("active") or selected or (p.stages[0].key if p.stages else None)
    stage = find_stage(p, key)
    if stage is None:
        return html.Div("Select a component.", className="sol-drill")

    st = stages_st.get(stage.key, {})
    status = st.get("status", "idle")
    running = status == "running"
    lines = st.get("log") or []

    sub = {
        "idle": "Ready — not run yet",
        "running": "Running now on this node",
        "done": "Completed",
        "skipped": "Skipped",
        "error": "Failed",
    }.get(status, status)

    log_body: list = [html.Div(ln, className="sol-log-line") for ln in lines] \
        or [html.Div("No output yet. Press Run.", className="sol-log-line")]
    if running:
        log_body.append(html.Span(className="sol-log-cursor"))

    # Plain-language copy for this stage. Everything below degrades to nothing when a
    # stage has no entry yet, so a new stage never renders an empty heading.
    copy = explain_content.stage(stage.key)

    side: list = [
        html.Div("Live output", className="sol-drill-h"),
        html.Div(log_body, className="sol-log"),
    ]
    # The log rail is short and the space under it was blank. "How to read this" belongs
    # beside the chart it teaches, and this is the only column that is beside it.
    # Gated on the chart EXISTING: a stage with no image would otherwise render careful
    # instructions for reading a picture that is not on the page.
    if copy.get("read") and st.get("image"):
        side.append(xp.how_to_read(copy["read"]))
    if copy.get("why"):
        side.append(xp.why_it_matters(copy["why"]))

    main: list = []
    # The chart LEADS the drill-down, and sits in the main column — not the side one.
    # It used to render in `sol-drill-side`, which is a fixed 300px log rail, so a
    # 950px-wide plot was squeezed to a third of its size and could not be read. The
    # result of the stage is the most interesting thing on this panel; prose follows it.
    img = st.get("image")
    if img:
        main += [
            html.Div("Result", className="sol-drill-h"),
            html.Img(src=img, className="sol-drill-image"),
            html.Div(st.get("image_caption", ""), className="sol-drill-cap")
            if st.get("image_caption") else None,
        ]
    main += [
        html.Div("What happens here", className="sol-drill-h",
                 style={"marginTop": "14px"} if img else None),
        # Jargon-free first, technical second. Someone who knows the field skips one
        # line; someone who does not is not stranded on the first sentence.
        xp.in_plain_words(copy.get("plain", "")),
        html.P(stage.narrative, className="sol-drill-p"),
        html.Div([
            html.Div([html.Div("IN", className="sol-io-kind"),
                      html.Div(stage.consumes, className="sol-io-text")], className="sol-io-box"),
            html.Div([html.Div("OUT", className="sol-io-kind"),
                      html.Div(stage.produces, className="sol-io-text")], className="sol-io-box"),
        ], className="sol-drill-io"),
        html.Div("How it integrates", className="sol-drill-h"),
        html.Div(stage.integration, className="sol-integration"),
    ]
    if st.get("note"):
        main.append(html.Div(st["note"], className="sol-note"))
    if copy.get("terms"):
        main.append(xp.glossary_strip(copy["terms"]))

    head_right: list = [
        html.A("Repository ↗", href=stage.repo, target="_blank", rel="noopener",
               className="sol-btn sol-btn--ghost",
               style={"marginLeft": "auto", "textDecoration": "none"}),
    ]
    if stage.key in _DEEP_DIVE:
        head_right.append(html.Button(
            "Deep dive ⤢", id={"type": "sol-deepdive", "stage": stage.key}, n_clicks=0,
            className="sol-btn sol-btn--run",
            title=f"Open the full {stage.name} view — {_DEEP_DIVE[stage.key][2]}"))

    return html.Div([
        html.Div([
            html.Div(f"{stage.name} {stage.version}", className="sol-drill-title"),
            html.Div(sub, className="sol-drill-sub"),
            *head_right,
        ], className="sol-drill-head"),
        html.Div([
            html.Div(main, className="sol-drill-main"),
            html.Div(side, className="sol-drill-side"),
        ], className="sol-drill-body"),
    ], className="sol-drill")


def _outcome(p: Pillar, state: dict | None) -> html.Div:
    state = state or {}
    done = bool(state.get("finished")) and not state.get("running")
    if not done:
        return html.Div()
    if state.get("error"):
        return html.Div([
            html.Div("Run did not complete", className="sol-outcome-h"),
            html.Div(state["error"], className="sol-outcome-p"),
        ], className="sol-outcome")
    oc = state.get("outcome") or {}
    bits = [f"Bundle: {oc['bundle']}"] if oc.get("bundle") else []
    if oc.get("structures"):
        bits.append(f"{oc['structures']} structures")
    if oc.get("shape"):
        bits.append(f"Volume {oc['shape']}")
    # Genomics reports its own facts; the three above are imaging-only, so without
    # this the band summarised a genomics run with an empty line.
    if oc.get("variants"):
        bits.append(f"{oc['variants']:,} variants")
    if oc.get("mapped"):
        bits.append(f"{oc['mapped']:,} reads mapped")
    if oc.get("mean_depth"):
        bits.append(f"{oc['mean_depth']:.0f}× mean depth")
    # Federated reports its own facts for the same reason.
    if oc.get("rounds"):
        bits.append(f"{oc['rounds']} rounds")
    if oc.get("sites"):
        bits.append(f"{oc['sites']} sites")
    if oc.get("accuracy"):
        bits.append(f"{oc['accuracy']:.3f} accuracy on held-out data")
    if oc.get("framework"):
        bits.append(f"aggregated by {oc['framework']}")
    if oc.get("device"):
        bits.append(str(oc["device"]))

    # The outcome card in the chain can only carry a thumbnail — this band is where
    # the run's chart is actually legible, at full width and below the fold.
    img = oc.get("image") or state.get("outcome_image")
    pcopy = explain_content.pillar(p.key)
    # The chart leaves a wide empty column beside it. That is where the explanation
    # belongs: the closing band is the one place a non-specialist is still reading.
    beside: list = []
    # The band's OWN read-copy. It used to borrow the final stage's, which described a
    # different chart entirely — the band shows the outcome figure, not that stage's.
    if pcopy.get("read"):
        beside.append(xp.how_to_read(pcopy["read"]))
    if pcopy.get("why"):
        beside.append(xp.why_it_matters(pcopy["why"], title="Why this matters"))
    if pcopy.get("terms"):
        beside.append(xp.glossary_strip(pcopy["terms"]))

    return html.Div([
        html.Div("Outcome", className="sol-outcome-h"),
        html.Div(p.outcome_title, className="sol-outcome-title"),
        html.Div(p.outcome_detail, className="sol-outcome-p"),
        xp.in_plain_words(pcopy.get("plain", "")),
        html.Div([
            html.Div(html.Img(src=img, className="sol-outcome-image") if img else None,
                     className="sol-outcome-figure"),
            html.Div(beside, className="sol-outcome-beside"),
        ], className="sol-outcome-split") if (img or beside) else None,
        html.Div(" · ".join(bits), className="sol-outcome-p",
                 style={"marginTop": "10px", "opacity": 0.8}) if bits else None,
        html.Div(p.outcome_use, className="sol-outcome-p", style={"marginTop": "14px"}),
        # Stated where someone would actually add the cards up and compare.
        html.Div("Stages were held briefly for readability — each card's time is "
                 "measured; the end-to-end clock is longer by that padding.",
                 className="sol-outcome-p",
                 style={"marginTop": "10px", "opacity": 0.65, "fontSize": "0.75rem"})
        if (state or {}).get("paced") else None,
    ], className="sol-outcome")


def _body(p: Pillar, state: dict | None = None, selected: str | None = None) -> html.Div:
    return html.Div([
        _hero(p),
        _narrative(p),
        _unavailable_banner(p) if not p.available else None,
        _canvas(p, state),
        html.Div(_drill(p, state, selected), id="sol-drill-content"),
        html.Div(_outcome(p, state), id="sol-outcome-content"),
    ])


def build_solutions_tab(pillar_key: str = _DEFAULT_PILLAR) -> html.Div:
    """One pillar, as a top-level tab.

    The three pillars ARE the tab bar (see ``app.build_tab_bar``), so there is no in-page
    pillar picker — the tab bar is the picker. Only one pillar is mounted at a time, so
    the component IDs below are unique on the page despite being shared across pillars.
    """
    p = get_pillar(pillar_key) or get_pillar(_DEFAULT_PILLAR)
    # Seed from live orchestrator state so a page load (or tab switch) during/after a
    # run paints that run, not an empty chain waiting for the first interval tick.
    seed = orch.get_state()
    if seed.get("pillar") != p.key:
        seed = {}
    return html.Div([
        dcc.Store(id="sol-pillar-store", data=p.key),
        dcc.Store(id="sol-selected-stage", data=None),
        dcc.Store(id="sol-dl-tick", data=None),
        # Written on Run/Stop so the renderer repaints IMMEDIATELY rather
        # than up to one poll period later. See render_pipeline.
        dcc.Store(id="sol-kick", data=None),
        # Which variant occupies each slot that has alternatives: {slot_key:
        # stage_key}. The dropdown writes ONLY here; render_pipeline reads it and
        # paints. Rule 1 -- one writer for the canvas.
        dcc.Store(id="sol-choice", data={}),
        # Progress stream — the ONLY thing that draws intermediate state, so it has to be
        # fast enough to catch a live stage that finishes in ~150 ms.
        #
        # NEVER DISABLED. Toggling `disabled` from the click callback does not work here:
        # start_run triggers the blocking long-poll, putting both in one Dash callback
        # chain, and the client defers property writes until the chain settles — so the
        # interval only ever started ticking AFTER the run had finished. An always-on
        # interval sidesteps that entirely; the renderer PreventUpdates when nothing has
        # changed, so an idle page costs one tiny round trip per tick.
        dcc.Interval(id="sol-interval", interval=_POLL_MS),
        html.Div(_body(p, seed), id="sol-body"),
    ], className="amd-tab-body")


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

#: Last painted signature, so an unchanged tick can PreventUpdate. One process
#: serves one demo, so a module-level cache is the right scope here.
#: Last-rendered signature, keyed by (browser, pillar) -- NOT one global slot.
#:
#: It WAS one global slot, and that is a multi-user bug: with two people on different
#: pillars, each poll tick overwrote the other's signature, so every tick compared
#: genomics against imaging, "changed" was always true, and BOTH canvases repainted
#: continuously. Measured at idle: 28 of 40 ticks repainted, 20 canvas rebuilds in 10
#: seconds. Any slot dropdown open at the time was destroyed under the cursor, which
#: dropped selection reliability from ~97% (single user) to 60% (two users).
#:
#: Keying by browser AND pillar is what makes the comparison meaningful: a cache that
#: answers "did anything change?" has to be asked per viewer, because the answer is
#: per viewer.
_LAST_RENDER: dict = {}
_RENDER_SLOTS_MAX = 64


def _render_slot(pillar_key: str) -> dict:
    """Per-(browser, pillar) scratch space for the change-detection caches."""
    key = (_client_id(), pillar_key)
    slot = _LAST_RENDER.get(key)
    if slot is None:
        # Bounded: one entry per browser per pillar, and browsers come and go. Clearing
        # wholesale on overflow costs one extra repaint each, which is harmless.
        if len(_LAST_RENDER) >= _RENDER_SLOTS_MAX:
            _LAST_RENDER.clear()
        slot = _LAST_RENDER[key] = {}
    return slot


#: Which branch render_pipeline takes, served at /debug/render-stats.
#:
#: Kept rather than removed: it is how the repaint storm above was found. Guessing from
#: the outside cost several wrong theories; one look at `field_diff` named the field
#: ("pillar", alternating imaging/genomics) and the cause followed immediately. Pure
#: counters, no behaviour, same reason /debug/sol-state and /debug/rocm-smi are kept.
RENDER_STATS: dict = {"calls": 0, "prevented": 0, "painted": 0, "canvas_written": 0,
                      "trigger": {}, "sig_diff": None}


def _render_signature(state: dict, selected, choices, pillar_key: str) -> tuple:
    """Everything the renderer actually draws, reduced to a comparable value.

    WHY: the renderer repaints unconditionally on every poll tick. That is harmless for
    static content and FATAL for anything interactive inside the canvas -- an open slot
    dropdown is destroyed within 800 ms of the user opening it, because its DOM node is
    replaced. (Playwright surfaced this as "Element is not attached to the DOM"; a human
    sees the menu snap shut under the cursor.)

    So: paint only when something changed. Deliberately conservative -- it includes
    everything the canvas, drill-down and outcome band read, log LENGTHS included, so a
    streaming run still animates on every tick. The failure mode of being too
    conservative is a wasted repaint; the failure mode of missing a field is a UI that
    stops updating, so err towards the former.
    """
    stages = state.get("stages") or {}
    per_stage = tuple(
        (k, v.get("status"), v.get("headline"), v.get("t_ms"), v.get("image"),
         v.get("spark"), v.get("note"), len(v.get("log") or []))
        for k, v in sorted(stages.items())
    )
    outcome = state.get("outcome") or {}
    return (
        pillar_key, selected,
        tuple(sorted((choices or {}).items())),
        bool(state.get("running")), state.get("finished"), state.get("active"),
        state.get("mode"), state.get("error"), state.get("paced"),
        state.get("run_id"),
        per_stage,
        tuple(sorted((k, str(v)) for k, v in outcome.items())),
        tuple(sorted((state.get("input_info") or {}).items())),
    )


def register_solutions_callbacks(app) -> None:

    @app.callback(
        Output("sol-run-replay", "disabled", allow_duplicate=True),
        Output("sol-run-live", "disabled", allow_duplicate=True),
        Output("sol-stop", "disabled", allow_duplicate=True),
        Output("sol-kick", "data"),
        Input("sol-run-replay", "n_clicks"),
        Input("sol-run-live", "n_clicks"),
        State("sol-pillar-store", "data"),
        State("sol-choice", "data"),
        prevent_initial_call=True,
    )
    def start_run(_n_replay, _n_live, pillar_key, choices):
        trig = callback_context.triggered_id
        if trig not in ("sol-run-replay", "sol-run-live"):
            raise PreventUpdate
        p = get_pillar(pillar_key or _DEFAULT_PILLAR)
        if p is None or orch.is_running():
            raise PreventUpdate

        mode = "live" if trig == "sol-run-live" else "replay"
        # The RESOLVED chain, so a slot the user switched runs the caller they
        # picked rather than the slot default.
        ok = orch.start(p.key, [s.key for s in resolve_stages(p, choices)], mode=mode,
                        who=_client_id())
        if not ok:
            raise PreventUpdate

        # Kick the renderer now. Waiting for the next tick meant the first stage could
        # start AND FINISH before the UI ever painted it — the chain then appeared to
        # begin at card 2 or 3 instead of at the data, which reads as cards starting at
        # random. The interval delivers everything after this first frame.
        # NOTE: the mode badge is deliberately NOT written here. render_pipeline is its
        # single writer. When both wrote it, start_run's value stuck and the renderer's
        # never applied — the badge never gained "· PACED" — because the two are in one
        # Dash chain (start_run writes sol-kick, which triggers the renderer) and Dash
        # defers a property a still-pending callback in the chain also writes.
        return True, True, False, {"ts": time.time()}

    # ── ONE WRITER for the canvas / drill / outcome ──────────────────────────
    # This is the fix for "no throbbing, every card snaps to Done at the end".
    #
    # Previously the interval callback AND the blocking long-poll both wrote
    # sol-canvas-content.children. Dash holds an output while any callback that writes it
    # is in flight, so for the whole run the long-poll owned the canvas and every interval
    # tick's result was discarded. Measured: 69 poll requests completed during an 8.8 s
    # replay and the DOM went straight from 4 ready to 3 done with no state in between.
    #
    # So: exactly one callback renders. The long-poll no longer paints anything — it just
    # writes a token into a Store, which is one more Input to the renderer. Blocking a
    # Store nobody else writes blocks nothing.
    @app.callback(
        Output("sol-canvas-content", "children"),
        Output("sol-drill-content", "children"),
        Output("sol-outcome-content", "children"),
        Output("sol-run-replay", "disabled", allow_duplicate=True),
        Output("sol-run-live", "disabled", allow_duplicate=True),
        Output("sol-stop", "disabled", allow_duplicate=True),
        Output("sol-mode-pill", "children", allow_duplicate=True),
        Input("sol-interval", "n_intervals"),
        Input("sol-kick", "data"),
        Input("sol-selected-stage", "data"),
        Input("sol-choice", "data"),
        State("sol-pillar-store", "data"),
        prevent_initial_call=True,
    )
    def render_pipeline(_n, _kick, selected, choices, pillar_key):
        """The single writer of everything that changes during a run.

        Deliberately minimal: three outputs, no change detection, no control-state. Every
        extra output on this callback is a property some other callback also writes, and
        each one is a chance for Dash to defer or drop the whole response -- which is
        exactly how the animation was lost twice while debugging this. Re-rendering on
        every tick is cheap next to a GPU run, and idempotent.
        """
        p = get_pillar(pillar_key or _DEFAULT_PILLAR)
        if p is None:
            raise PreventUpdate
        state = orch.get_state()
        if not state or state.get("pillar") != p.key:
            state = {}

        # Repaint ONLY when something changed. An unconditional repaint every 800 ms
        # destroys any open slot dropdown inside the canvas. See _render_signature.
        # _busy_token, not just `state`: when the run belongs to another pillar `state`
        # is blanked above, so without this the note and the disabled controls on THIS
        # tab would never update when someone else starts or finishes a run.
        RENDER_STATS["calls"] += 1
        _trig = str(callback_context.triggered_id)
        RENDER_STATS["trigger"][_trig] = RENDER_STATS["trigger"].get(_trig, 0) + 1
        sig = (_render_signature(state, selected, choices, p.key), _busy_token())
        # The CANVAS does not depend on which card is selected -- only the drill-down
        # does. That distinction matters because the slot dropdown's menu renders INSIDE
        # sol-canvas-content, and the dropdown sits inside a card Div that carries
        # n_clicks: opening the menu bubbles a card click, which changes
        # `sol-selected-stage`, which rebuilt the canvas and destroyed the menu the user
        # had just opened. Rebuilding the canvas for a selection change is wasted work
        # even without that.
        canvas_sig = _render_signature(state, None, choices, p.key)
        _slot = _render_slot(p.key)
        canvas_unchanged = canvas_sig == _slot.get("canvas_sig")
        _slot["canvas_sig"] = canvas_sig
        if sig == _slot.get("sig"):
            # MUST be `raise PreventUpdate`. Returning `(no_update,) * 7` looks
            # equivalent and is NOT: on this callback's `allow_duplicate=True` outputs
            # Dash does not suppress the write, so the outcome band was cleared about a
            # second after it appeared. A/B measured on the node -- PreventUpdate: band
            # present in 10/10 samples; no_update: 1/10.
            #
            # The cost of PreventUpdate is two extra "Callback function not found" lines
            # per page load (it is an exception, which the client treats as a failed
            # request). That log noise is harmless and long-standing; a disappearing
            # outcome band is not. Do not "tidy" this back to no_update.
            RENDER_STATS["prevented"] += 1
            raise PreventUpdate
        # Record WHAT differed, so a changing field is named rather than hunted for.
        _prev = _slot.get("sig")
        if _prev is not None and len(_prev) == len(sig):
            RENDER_STATS["sig_diff"] = [i for i, (a, b) in enumerate(zip(_prev, sig))
                                        if a != b]
            # Index 0 is the render signature itself; name the FIELD inside it that
            # moved, and show both values, or this is still a guessing game.
            if RENDER_STATS["sig_diff"] == [0]:
                names = ["pillar", "selected", "choices", "running", "finished",
                         "active", "mode", "error", "paced", "run_id", "per_stage",
                         "outcome", "input_info"]
                a, b = _prev[0], sig[0]
                RENDER_STATS["field_diff"] = [
                    {"field": names[i] if i < len(names) else str(i),
                     "was": str(x)[:120], "now": str(y)[:120]}
                    for i, (x, y) in enumerate(zip(a, b)) if x != y]
        RENDER_STATS["painted"] += 1
        _slot["sig"] = sig

        running = bool(state.get("running"))
        if running:
            mode = state.get("mode", "replay")
            if mode == "live":
                label = "LIVE ON GPU · PACED" if state.get("paced") else "LIVE ON GPU"
            else:
                dev = orch.replay_device(p.key)
                label = f"RECORDED ({dev})" if dev else "RECORDED RUN"
            pill = html.Span(
                label, className=f"sol-mode-pill sol-mode--{mode}",
                title=("Each stage is held briefly so it can be read. The time on every "
                       "card is the measured one; only the end-to-end clock is longer. "
                       "Set ROCMLS_STAGE_MIN_S=0 to run unpaced."
                       if state.get("paced") else "Running on the GPU right now"))
            ctl = (True, True, False, pill)
        elif orch.is_running():
            # A run on ANOTHER pillar. `state` was blanked for this tab, so without this
            # branch Run looks available here, the click is refused inside start(), and
            # nothing at all happens on screen. One GPU, one run: hold the buttons and
            # say why (the note below).
            ctl = (True, True, True, None)
        else:
            # Idle or finished: run buttons back, Stop off, badge cleared. Without this
            # nothing ever re-enabled the controls and Stop stayed active forever.
            ctl = (not orch.replay_available(p.key),
                   not orch.live_available(p.key), True, None)

        # `no_update` is safe on the canvas: it is the ONLY writer of that output. It is
        # NOT safe on the outputs below that carry allow_duplicate -- there Dash does not
        # suppress the write and the band gets cleared (see v2.37.0).
        if not canvas_unchanged:
            RENDER_STATS["canvas_written"] += 1
        canvas = (no_update if canvas_unchanged
                  else fc.pipeline(p, state, _dataset_for(p.key), choices))
        return (canvas, _drill(p, state, selected), _outcome(p, state), *ctl)

    # The busy note gets its OWN callback rather than riding on render_pipeline, and
    # that is not a style preference -- it is what keeps a tab alive across a deploy.
    #
    # Dash keys every request by the callback's full output list. Adding an eighth
    # output to render_pipeline changed that key, so every browser still holding the
    # seven-output page answered with
    #   KeyError: Callback function not found for output '..sol-canvas-content...'
    # on every poll: frozen page, no error on screen, only a hard reload fixes it.
    # Measured on the live demo with the team on it -- 118 failures in 10 minutes from
    # one person's tab. assets/stale_tab_guard.js reloads such a tab, but it can only
    # help pages loaded AFTER the guard shipped; a tab older than that never fetches it.
    #
    # Sole writer of sol-busy-note, so the single-writer rule still holds. The note is
    # advisory, so it costing a tick to agree with the buttons is harmless.
    @app.callback(
        Output("sol-busy-note", "children"),
        Input("sol-interval", "n_intervals"),
        State("sol-pillar-store", "data"),
        prevent_initial_call=True,
    )
    def render_busy_note(_n, pillar_key):
        p = get_pillar(pillar_key or _DEFAULT_PILLAR)
        if p is None:
            raise PreventUpdate
        note = _busy_note(p)
        _slot = _render_slot(p.key)
        if note == _slot.get("busy_note"):
            raise PreventUpdate
        _slot["busy_note"] = note
        return note

    @app.callback(
        Output("sol-choice", "data"),
        Input({"type": "sol-variant", "slot": ALL}, "value"),
        State("sol-choice", "data"),
        prevent_initial_call=True,
    )
    def pick_variant(values, current):
        """Record which option occupies each slot. Writes the Store and NOTHING else.

        render_pipeline takes sol-choice as an Input, so the canvas repaints from the
        single writer. A dropdown that painted the canvas itself would be a second
        writer on the same output -- the failure that cost three debugging cycles.
        """
        ids = callback_context.inputs_list[0] if callback_context.inputs_list else []
        out = dict(current or {})
        for meta, val in zip(ids, values or []):
            slot = (meta.get("id") or {}).get("slot")
            if slot and val:
                out[slot] = val
        if out == (current or {}):
            raise PreventUpdate
        return out

    @app.callback(
        Output("sol-stop", "disabled", allow_duplicate=True),
        Output("sol-kick", "data", allow_duplicate=True),
        Input("sol-stop", "n_clicks"),
        prevent_initial_call=True,
    )
    def stop_run(n):
        if not n:
            raise PreventUpdate
        orch.stop(who=_client_id())
        return True, {"ts": time.time()}

    @app.callback(
        Output("sol-body", "children", allow_duplicate=True),
        Input({"type": "sol-deepdive", "stage": ALL}, "n_clicks"),
        State("sol-pillar-store", "data"),
        prevent_initial_call=True,
    )
    def open_deep_dive(clicks, pillar_key):
        """Swap the solution body for the component's classic per-product view.

        The product layouts and their callbacks are registered on the app exactly as
        before — this mounts the same layout tree the retired tab used to mount, so every
        control inside it keeps working.
        """
        trig = callback_context.triggered_id
        if not trig or not any(clicks or []):
            raise PreventUpdate
        key = trig.get("stage")
        entry = _DEEP_DIVE.get(key)
        if entry is None:
            raise PreventUpdate
        if orch.is_running():
            raise PreventUpdate          # never swap the page out from under a live run

        mod_path, builder, blurb = entry
        try:
            import importlib
            built = getattr(importlib.import_module(mod_path), builder)()
        except Exception as exc:                                  # noqa: BLE001
            log.exception("deep dive failed for %s", key)
            built = html.Div(
                f"Could not open the {key} view on this node: {type(exc).__name__}: {exc}",
                className="sol-note")

        return html.Div([
            html.Div([
                html.Button("←  Back to the solution", id="sol-deepdive-back", n_clicks=0,
                            className="sol-btn sol-btn--ghost"),
                html.Div(blurb, className="sol-drill-sub",
                         style={"marginLeft": "12px"}),
            ], className="sol-drill-head",
                style={"borderRadius": "8px", "marginBottom": "14px",
                       "border": "1px solid #E4E4E4"}),
            built,
        ])

    @app.callback(
        Output("sol-body", "children", allow_duplicate=True),
        Input("sol-deepdive-back", "n_clicks"),
        State("sol-pillar-store", "data"),
        State("sol-selected-stage", "data"),
        prevent_initial_call=True,
    )
    def close_deep_dive(n, pillar_key, selected):
        if not n:
            raise PreventUpdate
        p = get_pillar(pillar_key or _DEFAULT_PILLAR)
        if p is None:
            raise PreventUpdate
        state = orch.get_state()
        if state.get("pillar") != p.key:
            state = {}
        return _body(p, state, selected)

    @app.callback(
        Output("sol-dl-tick", "data"),
        Input({"type": "sol-dl", "key": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def start_dataset_download(clicks):
        """Kick off the open-dataset download. Progress is picked up by the always-on
        renderer via the dataset probe, so this writes only a throwaway tick."""
        trig = callback_context.triggered_id
        if not trig or not any(clicks or []):
            raise PreventUpdate
        from products.monai import data_manager
        key = trig.get("key")
        if not key:
            raise PreventUpdate
        started = data_manager.start_download(key)
        log.info("dataset download %s: %s", key, "started" if started else "already running")
        return {"key": key, "started": started}

    @app.callback(
        Output("sol-selected-stage", "data"),
        Input({"type": "fc-card", "stage": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def select_stage(clicks):
        """Record the selection only. ``render_pipeline`` takes this Store as an Input and
        does the drawing — it is the single writer of the drill-down."""
        trig = callback_context.triggered_id
        if not trig or not any(clicks or []):
            raise PreventUpdate
        return trig.get("stage")


__all__ = ["build_solutions_tab", "register_solutions_callbacks"]
