# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Flow canvas — the pipeline of component cards that is the heart of the solution view.

Pure Dash/HTML + CSS, deliberately NOT Plotly: these cards carry real anchor tags to the
AMD-Ecosystem repos, hover tooltips and focus states, and a Plotly figure gives you none of
that for free.

FOUR VISUAL STATES, because a page that reads as alive is doing real work:

    ready    subdued — dimmed border, muted text. Waiting its turn.
    running  throbbing — a pulse on the card plus animated flow down the inbound
             connector, so the eye follows the data through the pipeline.
    done     lit — teal glow, solid border, check mark, measured numbers on the face.
    skipped  muted amber — ran, could not do the full thing, and says why.
    error    red-amber, with the exception on the face.

The state classes are applied here; the motion lives in ``assets/solutions.css`` so the
browser animates it on the compositor instead of round-tripping through a callback.
"""

from __future__ import annotations

from dash import dcc, html

from components.branding import AMD_TEAL

_STATE_CLASS = {
    "idle":    "fc-card--ready",
    "ready":   "fc-card--ready",
    "running": "fc-card--running",
    "done":    "fc-card--done",
    "skipped": "fc-card--skipped",
    "error":   "fc-card--error",
}

_STATE_BADGE = {
    "idle":    ("Ready", "fc-badge--ready"),
    "ready":   ("Ready", "fc-badge--ready"),
    "running": ("Running", "fc-badge--running"),
    "done":    ("Done", "fc-badge--done"),
    "skipped": ("Skipped", "fc-badge--skipped"),
    "error":   ("Failed", "fc-badge--error"),
}


def _icon_for(state: str) -> str:
    return {"done": "✓", "running": "", "skipped": "—", "error": "!"}.get(state, "")


def stage_card(stage, st: dict | None, *, index: int, active: bool = False,
               slot: str | None = None, options: list | None = None,
               choice_label: str = "", locked: bool = False) -> html.Div:
    """One component card.

    ``stage`` is a ``solutions.registry.Stage``; ``st`` is that stage's live entry from the
    orchestrator state (``None`` before any run).

    When ``options`` holds more than one Stage the card grows an inline dropdown that
    swaps which one occupies this slot. ``slot`` is the slot's key (the default stage's),
    which is what the choice Store is keyed by. ``locked`` disables it mid-run — changing
    the chain while it is executing would leave the canvas describing a run that is not
    the one in flight.
    """
    st = st or {}
    state = st.get("status", "idle")
    cls = _STATE_CLASS.get(state, "fc-card--ready")
    badge_text, badge_cls = _STATE_BADGE.get(state, _STATE_BADGE["idle"])

    # Measured numbers replace the static role line once the stage has run — the card
    # face always shows the most specific true thing available.
    headline = st.get("headline") or ""
    t_ms = st.get("t_ms")

    face: list = [
        html.Div([
            html.Span(stage.name, className="fc-card-name"),
            html.Span(stage.version, className="fc-card-version"),
        ], className="fc-card-title"),
        html.Div(stage.role, className="fc-card-role"),
    ]

    # The slot selector, when this slot has more than one implementation. It sits high
    # on the card so it reads as "this card is a choice", not as a result.
    if options and len(options) > 1 and slot:
        face.append(html.Div([
            html.Div(choice_label or "Choose", className="fc-choice-label"),
            dcc.Dropdown(
                id={"type": "sol-variant", "slot": slot},
                options=[{"label": o.name, "value": o.key} for o in options],
                value=stage.key, clearable=False, searchable=False,
                disabled=locked,
                className="dash-dropdown-wrapper fc-choice-dd",
            ),
        ], className="fc-choice"))

    # A label-free miniature of what this stage produced. Deliberately NOT the full
    # chart: a plot with axes and 8pt labels is illegible in a ~140px card. The readable
    # version is in the drill-down.
    if st.get("spark"):
        face.append(html.Img(src=st["spark"], className="fc-card-spark"))
    if headline:
        face.append(html.Div(headline, className="fc-card-headline"))
    if t_ms is not None:
        face.append(html.Div(
            f"{t_ms / 1000:.2f} s" if t_ms >= 1000 else f"{t_ms:.0f} ms",
            className="fc-card-timing"))

    # Compact metric chips — at most four, so the card stays readable at a glance.
    metrics = st.get("metrics") or []
    if metrics:
        face.append(html.Div([
            html.Div([
                html.Span(m.get("label", ""), className="fc-metric-label"),
                html.Span(str(m.get("value", "")), className="fc-metric-value"),
            ], className="fc-metric")
            for m in metrics[:4]
        ], className="fc-card-metrics"))

    if state == "running":
        face.append(html.Div([html.Span(className="fc-dot"),
                              html.Span(className="fc-dot"),
                              html.Span(className="fc-dot")], className="fc-working"))

    footer = html.Div([
        html.A("Repo ↗", href=stage.repo, target="_blank", rel="noopener",
               className="fc-card-link", title=f"{stage.name} on AMD-Ecosystem"),
        # An upstream link is labelled as such — a reader must never think they are on an
        # AMD-maintained page when they are not.
        html.A("Upstream docs ↗" if stage.docs_upstream else "Docs ↗",
               href=stage.docs, target="_blank", rel="noopener",
               className="fc-card-link",
               title=("Upstream project documentation (not AMD-maintained)"
                      if stage.docs_upstream else "AMD documentation")) if stage.docs else None,
        html.Span("GPU" if stage.gpu else "CPU",
                  className=f"fc-card-chip {'fc-chip--gpu' if stage.gpu else 'fc-chip--cpu'}"),
    ], className="fc-card-footer")

    # Hover detail as a DOM node, NOT the native `title` attribute. A native tooltip is
    # drawn by the OS, so it never appears in a Playwright recording or screenshot — and
    # it is unstyled and ~1 s late in front of an audience. This one is pure CSS :hover:
    # no callback, no round trip, so it pops instantly even mid-run.
    tip = html.Div([
        html.Div([
            html.Span(stage.name, className="fc-tip-name"),
            html.Span(stage.version, className="fc-tip-version"),
        ], className="fc-tip-head"),
        html.Div(stage.role, className="fc-tip-role"),
        html.Div(stage.narrative, className="fc-tip-body"),
        html.Div([
            html.Div([html.Span("IN", className="fc-tip-kind"),
                      html.Span(stage.consumes, className="fc-tip-io-text")],
                     className="fc-tip-io-row"),
            html.Div([html.Span("OUT", className="fc-tip-kind"),
                      html.Span(stage.produces, className="fc-tip-io-text")],
                     className="fc-tip-io-row"),
        ], className="fc-tip-io"),
        html.Div("Click for the full detail below", className="fc-tip-hint"),
    ], className="fc-tip")

    return html.Div(
        [
            html.Div([
                html.Span(_icon_for(state), className="fc-card-state-icon"),
                html.Span(badge_text, className=f"fc-badge {badge_cls}"),
            ], className="fc-card-badges"),
            html.Div(f"{index}", className="fc-card-index"),
            *face,
            footer,
            tip,
        ],
        id={"type": "fc-card", "stage": stage.key},
        className=f"fc-card {cls}" + (" fc-card--active" if active else ""),
        n_clicks=0,
    )


def connector(label: str = "", flowing: bool = False, lit: bool = False) -> html.Div:
    """The arrow between two cards. THREE states, and only ever one animating.

        grey     the data has not got here yet
        flowing  animated — the data is moving across this edge RIGHT NOW
        lit      solid teal — the data has already passed through

    An earlier version animated an edge when EITHER of its ends was active, which lit
    two arrows at once: while the last card ran, so did the arrow pointing into the
    outcome — an animated transfer into a card that was still dashed and empty. An edge
    only animates for the card it is feeding, so exactly one is ever in motion.

    The caption sits INSIDE the arrow's own column (shaft + head stacked above it) rather
    than floating absolutely over the gap. The absolute version drifted out of alignment
    as the flex row compressed and collided with the neighbouring cards.
    """
    cls = "fc-conn"
    if flowing:
        cls += " fc-conn--flowing"
    elif lit:
        cls += " fc-conn--lit"
    return html.Div(
        [
            html.Div([
                html.Div(className="fc-conn-shaft"),
                html.Div(className="fc-conn-tip"),
            ], className="fc-conn-arrow"),
            html.Div(label, className="fc-conn-label", title=label) if label else None,
        ],
        className=cls,
    )


def _dataset_block(ds: dict) -> list:
    """Download affordance for a missing open dataset.

    A node without the study set should offer to fetch it, not fail at stage 1 with a
    path the viewer cannot act on. Licence and size are shown because this pulls ~GB
    from a public mirror and the viewer should know what they are starting.
    """
    status = ds.get("status", "idle")
    if status == "running":
        pct = int(ds.get("progress") or 0)
        return [
            html.Div("Downloading…", className="fc-term-dl-label"),
            html.Div(html.Div(className="fc-term-dl-fill",
                              style={"width": f"{max(2, min(100, pct))}%"}),
                     className="fc-term-dl-bar"),
            html.Div(f"{pct}% · {ds.get('detail', '')}"[:60], className="fc-term-dl-note"),
        ]
    out: list = [
        html.Button("⬇  Download open dataset",
                    id={"type": "sol-dl", "key": ds.get("dl_key", "")},
                    n_clicks=0, className="fc-term-dl-btn"),
        html.Div(" · ".join(x for x in (ds.get("label"), ds.get("size")) if x),
                 className="fc-term-dl-note"),
    ]
    if ds.get("license"):
        out.append(html.Div(f"{ds['license']} · {ds.get('citation', '')}".strip(" ·"),
                            className="fc-term-dl-note"))
    if status == "error" and ds.get("error"):
        out.append(html.Div(str(ds["error"])[:120], className="fc-term-dl-err"))
    return out


def _dataset_count(dataset: dict) -> str:
    """"3 studies available" / "1 dataset available" — never "1 studies available"."""
    n = dataset.get("n") or 0
    if not n:
        return ""
    noun = dataset.get("noun", "studies")
    if n == 1:
        noun = dataset.get("noun_one") or (noun[:-1] if noun.endswith("s") else noun)
    return f"{n} {noun} available"


def terminal_card(title: str, detail: str, *, kind: str = "input",
                  state: str = "idle", image: str | None = None,
                  sub: str = "", dataset: dict | None = None,
                  help_text: str = "", help_title: str = "",
                  image_is_chart: bool = False) -> html.Div:
    """The input chip at the head of the pipeline and the outcome card at the tail.

    Once a run has read the data, the input card shows WHAT THE DATA IS — filename,
    dimensions, size, spacing. Those facts describe the input, not the library that
    opened it, so they live here rather than on the hipCIM card.
    """
    lit = state in ("done", "running")
    return html.Div(
        [
            html.Div("INPUT" if kind == "input" else "OUTCOME", className="fc-term-kind"),
            html.Div(title, className="fc-term-title"),
            html.Img(src=image,
                     className="fc-term-image"
                               + (" fc-term-image--chart" if image_is_chart else ""),
                     ) if image else None,
            html.Div(detail, className="fc-term-detail"),
            html.Div(sub, className="fc-term-sub") if sub else None,
            html.Div(_dataset_block(dataset), className="fc-term-dl") if dataset else None,
            # Same hover detail the component cards get — the ends of the chain need
            # explaining at least as much as the middle, especially to someone who does
            # not know the domain's file formats.
            html.Div([
                html.Div([
                    html.Span(help_title or title, className="fc-tip-name"),
                    html.Span("INPUT" if kind == "input" else "OUTCOME",
                              className="fc-tip-version"),
                ], className="fc-tip-head"),
                html.Div(help_text, className="fc-tip-body"),
            ], className="fc-tip") if help_text else None,
        ],
        className=f"fc-term fc-term--{kind}" + (" fc-term--lit" if lit else ""),
    )


def pipeline(pillar, state: dict | None, dataset: dict | None = None,
             choices: dict | None = None) -> html.Div:
    """Render the whole chain: input → cards → outcome.

    ``dataset`` is the input-data probe (see solutions.imaging_stages.dataset_status).
    When it reports the study set is absent, the input card offers to download it.

    ``choices`` maps a slot key to the variant chosen for it (see
    ``registry.resolve_stages``). The chain rendered here is therefore the RESOLVED one,
    not ``pillar.stages`` — a slot with a dropdown shows whichever option is selected.
    """
    from solutions.registry import resolve_stages, slot_options   # registry has no UI imports
    state = state or {}
    chain = resolve_stages(pillar, choices)
    stages_st = state.get("stages", {})
    active = state.get("active")
    running = bool(state.get("running"))
    # "finished" must mean SUCCEEDED, not merely "stopped running". A stopped or failed
    # run also sets `finished`, and lighting the outcome on that told the audience a VCF
    # had been produced when the presenter had just cancelled the run and nothing had
    # been written. The outcome is the one card that must never overstate.
    finished = (bool(state.get("finished")) and not running
                and not state.get("error"))

    # The input chip lights as soon as anything starts; the outcome only at the end.
    info = state.get("input_info") or {}
    missing = bool(dataset) and not dataset.get("present")
    nodes: list = [terminal_card(
        info.get("name") or pillar.input_label,
        info.get("detail") or ("Not on this node yet." if missing
                               else getattr(pillar, "input_tagline", "")
                               or "The one thing the user supplies."),
        # "studies" is imaging's vocabulary; a federated pillar counts SITES and a
        # genomics one counts DATASETS. The probe names its own unit, singular included,
        # so no pillar is described in another one's language and nothing reads
        # "1 studies available".
        sub=info.get("sub", "") or (_dataset_count(dataset) if dataset else ""),
        kind="input",
        state="done" if (running or finished) else "idle",
        # Only offer the download when the data is actually absent — an always-visible
        # button on a node that already has 41 studies is noise.
        dataset=dataset if missing else None,
        help_title=pillar.input_label,
        help_text=getattr(pillar, "input_help", ""),
    )]

    def _status(i: int) -> str:
        if i < 0 or i >= len(chain):
            return ""
        return stages_st.get(chain[i].key, {}).get("status", "")

    _TERMINAL = ("done", "skipped", "error")

    for i, stage in enumerate(chain):
        st = stages_st.get(stage.key, {})
        # An edge belongs to the card it FEEDS: it animates while that card is running
        # (the data is crossing into it now) and goes solid once that card is finished
        # (the data has passed). Never keyed off the upstream card — that lit the edge
        # before anything had been produced, and lit two edges at once at the tail.
        nodes.append(connector(stage.consumes,
                               flowing=_status(i) == "running",
                               lit=_status(i) in _TERMINAL))
        opts = slot_options(pillar.stages[i]) if i < len(pillar.stages) else [stage]
        nodes.append(stage_card(
            stage, st, index=i + 1, active=(active == stage.key),
            slot=pillar.stages[i].key if i < len(pillar.stages) else stage.key,
            options=opts,
            choice_label=pillar.stages[i].choice_label if i < len(pillar.stages) else "",
            locked=running,
        ))

    # The final edge feeds the OUTCOME, so it only lights once the run has actually
    # produced one — not while the last card is still working.
    last = chain[-1] if chain else None
    nodes.append(connector(last.produces if last else "", flowing=False, lit=finished))

    outcome = state.get("outcome") or {}
    nodes.append(terminal_card(
        pillar.outcome_title,
        pillar.outcome_detail,
        kind="outcome",
        state="done" if finished else "idle",
        # Prefer the sparkline: this card is ~140px wide, where a full chart is a smudge.
        # Falls back to the image for pillars (imaging) whose outcome IS a picture.
        image=outcome.get("spark") or outcome.get("image"),
        # A plot must not be cropped to fill the thumbnail box the way a photo can.
        image_is_chart=bool(outcome.get("image_is_chart")),
        help_title=pillar.outcome_title,
        help_text=getattr(pillar, "outcome_help", ""),
    ))

    return html.Div(nodes, className="fc-pipeline")


def legend() -> html.Div:
    """Tiny state key — four words, so nobody has to ask what the colours mean."""
    return html.Div([
        html.Span([html.Span(className="fc-key fc-key--ready"), "Ready"], className="fc-legend-item"),
        html.Span([html.Span(className="fc-key fc-key--running"), "Running"], className="fc-legend-item"),
        html.Span([html.Span(className="fc-key fc-key--done"), "Done"], className="fc-legend-item"),
        html.Span([html.Span(className="fc-key fc-key--skipped"), "Skipped"], className="fc-legend-item"),
    ], className="fc-legend")


__all__ = ["stage_card", "connector", "terminal_card", "pipeline", "legend", "AMD_TEAL"]
