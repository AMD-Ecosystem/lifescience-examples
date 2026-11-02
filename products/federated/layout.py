# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Federated Learning tab — Dash layout + callbacks.

Framing (approved 2026-09-09): "runs on AMD today (teaser)". Flower and OpenFL are
backend-neutral and run on PyTorch-ROCm now; the tab backs this with a REAL Flower
FedAvg micro-run on the Instinct GPU (products/federated/fed_train.py). Only Flower and
OpenFL are shown — no other frameworks are forward-promised on this external surface.
The topology + a small illustrative convergence curve explain the concept; the illustrative
curve is clearly labelled and is NOT a measured benchmark.

Entry points:
  build_federated_tab()               -> html.Div
  register_federated_callbacks(app)   -> call once from app.py at startup
"""

from __future__ import annotations

from dash import Input, Output, State, dcc, html, no_update
from components.longpoll import longpoll_token, wait_until

from components.branding import (
    AMD_BORDER, AMD_DARK_2, AMD_DARK_3, AMD_GRAY, AMD_GRAY_L, AMD_TEAL,
    AMD_WHITE, GPU_ACTIVE, GPU_WARN,
)
from products.federated import runner, viz

_REAL_SITES = 2      # micro-run client count (kept small so it's fast + robust)
_REAL_ROUNDS = 6


def _panel(children, extra=None) -> html.Div:
    style = {"backgroundColor": AMD_DARK_2, "border": f"1px solid {AMD_BORDER}",
             "borderRadius": "6px", "padding": "16px 18px"}
    if extra:
        style.update(extra)
    return html.Div(style=style, children=children)


def _eyebrow(text) -> html.Div:
    return html.Div(text, style={
        "fontSize": "0.7rem", "color": AMD_GRAY, "textTransform": "uppercase",
        "letterSpacing": "0.06em", "marginBottom": "10px"})


def _teaser_pill() -> html.Span:
    return html.Span("RUNS ON AMD TODAY · TEASER", style={
        "backgroundColor": AMD_TEAL, "color": "#00252b", "fontWeight": "800",
        "fontSize": "0.62rem", "letterSpacing": "0.06em", "padding": "3px 9px",
        "borderRadius": "10px"})


def _why_panel() -> html.Div:
    def _row(title, body):
        return html.Div(style={"marginBottom": "10px"}, children=[
            html.Div(title, style={"fontSize": "0.74rem", "fontWeight": "700",
                                   "color": AMD_WHITE, "marginBottom": "2px"}),
            html.Div(body, style={"fontSize": "0.72rem", "color": AMD_GRAY_L,
                                  "lineHeight": "1.45"}),
        ])
    return _panel([
        _eyebrow("Why federated learning"),
        _row("Train across sites, move no data",
             "Hospitals and research sites keep imaging data local. Only model updates are "
             "shared and averaged (FedAvg) into a stronger global model — addressing privacy, "
             "residency, and governance constraints head-on."),
        _row("Open and portable — on AMD today",
             "Flower and OpenFL are framework-agnostic and run on PyTorch-ROCm now. No "
             "proprietary, single-vendor federated stack required to get started on Instinct."),
        _row("Built for imaging AI",
             "Composes with the MONAI segmentation and MONAILabel annotation surfaces in this "
             "demo — an open, federated path toward autonomous imaging models."),
    ])


def _stack_panel() -> html.Div:
    rows = []
    for name, desc, status in runner.FL_STACK:
        runs_now = status == "Runs on ROCm"
        chip_color = GPU_ACTIVE if runs_now else (GPU_WARN if status == "In flight" else AMD_GRAY_L)
        rows.append(html.Div(
            style={"display": "flex", "justifyContent": "space-between",
                   "alignItems": "flex-start", "gap": "10px", "marginBottom": "9px"},
            children=[
                html.Div([
                    html.Div(name, style={"fontSize": "0.75rem", "fontWeight": "700",
                                          "color": AMD_WHITE}),
                    html.Div(desc, style={"fontSize": "0.68rem", "color": AMD_GRAY_L,
                                          "lineHeight": "1.4"}),
                ]),
                html.Span(status, style={
                    "flexShrink": "0", "fontSize": "0.6rem", "fontWeight": "700",
                    "color": chip_color, "border": f"1px solid {chip_color}",
                    "borderRadius": "9px", "padding": "2px 8px", "whiteSpace": "nowrap"}),
            ]))
    return _panel([_eyebrow("The open AMD federated stack"), *rows])


def _real_run_panel() -> html.Div:
    btn_primary = {"backgroundColor": AMD_TEAL, "color": "#00252b", "fontWeight": "700",
                   "border": f"1px solid {AMD_TEAL}", "borderRadius": "4px",
                   "padding": "9px 16px", "fontSize": "0.8rem", "cursor": "pointer"}
    return _panel([
        html.Div(style={"display": "flex", "justifyContent": "space-between",
                        "alignItems": "center", "marginBottom": "8px"}, children=[
            _eyebrow("Real Flower FedAvg on ROCm"),
            html.Span("live · runs on GPU", style={"fontSize": "0.64rem",
                      "color": GPU_ACTIVE, "fontStyle": "italic"}),
        ]),
        html.Div(
            f"Runs a genuine {_REAL_SITES}-client Flower FedAvg job — real PyTorch training "
            "on the AMD Instinct GPU, aggregated by Flower's own FedAvg. Proof it runs on AMD today.",
            style={"fontSize": "0.7rem", "color": AMD_GRAY_L, "lineHeight": "1.45",
                   "marginBottom": "10px"}),
        html.Button("▶ Run real Flower round on ROCm", id="fed-real-btn", n_clicks=0,
                    style=btn_primary),
        dcc.Graph(id="fed-real-graph",
                  figure=viz.convergence_figure([], _REAL_SITES, y_title="Validation accuracy"),
                  config={"displayModeBar": False},
                  style={"marginTop": "12px"}),
        html.Div(id="fed-real-headline", children=runner.real_headline({"phase": "idle"}),
                 style={"fontSize": "0.72rem", "color": AMD_GRAY_L, "marginTop": "6px",
                        "lineHeight": "1.45"}),
        # Interval drives smooth per-round progress; the Store below drives a long-poll
        # that GUARANTEES the final result lands even if the browser throttles timers
        # (backgrounded/occluded window). See components/longpoll.py.
        dcc.Store(id="fed-real-longpoll", data=None),
        dcc.Interval(id="fed-real-interval", interval=1200, n_intervals=0, disabled=True),
    ], extra={"marginBottom": "14px", "borderColor": AMD_TEAL})


def build_federated_tab() -> html.Div:
    init = runner.default_state(3)

    left_col = html.Div(className="monai-left-col", children=[
        html.Div(style={"marginBottom": "14px"}, children=[_why_panel()]),
        _stack_panel(),
        html.Div(style={"marginTop": "14px"}, children=[_panel([
            html.Div("What's shown here", style={
                "fontSize": "0.72rem", "fontWeight": "700", "color": AMD_WHITE,
                "marginBottom": "4px"}),
            html.Div(
                "Flower and OpenFL run FedAvg on PyTorch-ROCm today — the run panel on the "
                "right executes on the GPU. The convergence curve below is an illustrative "
                "concept animation, not a measured benchmark.",
                style={"fontSize": "0.68rem", "color": AMD_GRAY_L, "lineHeight": "1.45",
                       "fontStyle": "italic"}),
        ])]),
    ])

    # Illustrative controls (secondary explainer)
    btn = {"backgroundColor": AMD_DARK_3, "color": AMD_WHITE,
           "border": f"1px solid {AMD_BORDER}", "borderRadius": "4px",
           "padding": "7px 12px", "fontSize": "0.75rem", "cursor": "pointer"}
    illustrative_controls = html.Div(
        style={"display": "flex", "alignItems": "center", "gap": "8px",
               "flexWrap": "wrap", "marginBottom": "10px"},
        children=[
            html.Button("▶ Simulate round", id="fed-simulate-btn", n_clicks=0, style=btn),
            html.Button("↺ Reset", id="fed-reset-btn", n_clicks=0, style=btn),
            html.Div(style={"display": "flex", "alignItems": "center", "gap": "6px"}, children=[
                html.Span("Sites", style={"fontSize": "0.72rem", "color": AMD_GRAY_L}),
                dcc.Dropdown(id="fed-nsites",
                             options=[{"label": str(n), "value": n} for n in (2, 3, 4, 5)],
                             value=3, clearable=False, className="dash-dropdown-wrapper",
                             style={"width": "72px"}),
            ]),
        ])

    _expl_title = {"fontSize": "0.74rem", "fontWeight": "700", "color": AMD_WHITE,
                   "marginBottom": "6px"}
    _expl_body  = {"fontSize": "0.72rem", "color": AMD_GRAY_L, "lineHeight": "1.55"}
    _expl_pane  = {"flex": "0 0 38%", "minWidth": "220px", "paddingRight": "6px"}
    _graph_pane = {"flex": "1 1 55%", "minWidth": "300px"}

    right_col = html.Div(className="monai-right-col", children=[
        _real_run_panel(),
        # ── Topology: explanation beside a narrower graph ───────────────────────
        _panel([
            html.Div(style={"display": "flex", "justifyContent": "space-between",
                            "alignItems": "center", "marginBottom": "8px"}, children=[
                _eyebrow("Multi-site topology"),
                html.Span("data stays local", style={"fontSize": "0.64rem",
                          "color": AMD_TEAL, "fontStyle": "italic"}),
            ]),
            html.Div(style={"display": "flex", "gap": "16px", "flexWrap": "wrap",
                            "alignItems": "center"}, children=[
                html.Div(style=_expl_pane, children=[
                    html.Div("What this shows", style=_expl_title),
                    html.Div([
                        "Each hospital / site keeps its own patient data behind its own "
                        "firewall. Sites train locally on AMD Instinct GPUs and send only "
                        "model updates — never data — to the central aggregator, which "
                        "averages them (FedAvg) into a shared global model. ",
                        html.Span("No patient data ever leaves a site.",
                                  style={"color": AMD_TEAL}),
                    ], style=_expl_body),
                ]),
                html.Div(style=_graph_pane, children=[
                    dcc.Graph(id="fed-topology-graph",
                              figure=viz.topology_figure(3, aggregating=False),
                              config={"displayModeBar": False}),
                ]),
            ]),
        ], extra={"marginBottom": "14px"}),
        # ── Convergence: explanation + controls beside a narrower graph ─────────
        _panel([
            _eyebrow("Concept animation — illustrative FedAvg"),
            html.Div(style={"display": "flex", "gap": "16px", "flexWrap": "wrap",
                            "alignItems": "flex-start"}, children=[
                html.Div(style=_expl_pane, children=[
                    html.Div("What this shows", style=_expl_title),
                    html.Div(
                        "Each FedAvg round, the sites train a little on their own data and "
                        "the aggregator averages their updates. Watch the global model's "
                        "validation accuracy (bold line) climb as rounds accumulate, with the "
                        "per-site curves (faint) converging toward it — the payoff of "
                        "federation without pooling data. Click ▶ Simulate round to advance.",
                        style=_expl_body),
                    html.Div(illustrative_controls, style={"marginTop": "12px"}),
                ]),
                html.Div(style=_graph_pane, children=[
                    dcc.Graph(id="fed-convergence-graph",
                              figure=viz.convergence_figure([], 3),
                              config={"displayModeBar": False}),
                    html.Div(id="fed-headline", children=runner.headline(init),
                             style={"fontSize": "0.72rem", "color": AMD_GRAY_L,
                                    "marginTop": "8px", "lineHeight": "1.45"}),
                ]),
            ]),
        ]),
    ])

    return html.Div([
        html.Div(className="hipcim-status-bar", children=[
            html.Div(className="status-dot idle"),
            html.Span("Federated Learning on ROCm — open, portable, runs on AMD today"),
            html.Span(_teaser_pill(), style={"marginLeft": "auto"}),
        ]),
        dcc.Store(id="fed-state", data=init),
        html.Div(className="monai-two-col", style={"marginTop": "14px"}, children=[
            left_col, right_col,
        ]),
    ])


def register_federated_callbacks(app) -> None:

    # ── Illustrative concept animation ────────────────────────────────────────
    @app.callback(
        Output("fed-state",             "data"),
        Output("fed-topology-graph",    "figure"),
        Output("fed-convergence-graph", "figure"),
        Output("fed-headline",          "children"),
        Input("fed-simulate-btn", "n_clicks"),
        Input("fed-reset-btn",    "n_clicks"),
        Input("fed-nsites",       "value"),
        State("fed-state",        "data"),
        prevent_initial_call=True,
    )
    def _update(_sim, _reset, n_sites, state):
        from dash import ctx
        trigger = ctx.triggered_id
        n_sites = int(n_sites or 3)
        if trigger in ("fed-reset-btn", "fed-nsites"):
            state = runner.default_state(n_sites)
        else:
            if not state or int(state.get("n_sites", 0)) != n_sites:
                state = runner.default_state(n_sites)
            state = runner.simulate_round(state)
        topo = viz.topology_figure(state["n_sites"], aggregating=bool(state.get("aggregating")))
        conv = viz.convergence_figure(state.get("history", []), state["n_sites"])
        return state, topo, conv, runner.headline(state)

    # ── Real Flower-on-ROCm run: start ────────────────────────────────────────
    @app.callback(
        Output("fed-real-interval", "disabled", allow_duplicate=True),
        Output("fed-real-btn",      "disabled", allow_duplicate=True),
        Output("fed-real-headline", "children", allow_duplicate=True),
        Output("fed-real-longpoll", "data",     allow_duplicate=True),
        Input("fed-real-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _start_real(n_clicks):
        from dash.exceptions import PreventUpdate
        if not n_clicks:
            raise PreventUpdate
        runner.start_real_run(_REAL_SITES, _REAL_ROUNDS)
        return False, True, "Starting real FedAvg on ROCm…", longpoll_token()

    # ── Real Flower-on-ROCm run: poll ─────────────────────────────────────────
    @app.callback(
        Output("fed-real-graph",    "figure"),
        Output("fed-real-headline", "children"),
        Output("fed-real-interval", "disabled", allow_duplicate=True),
        Output("fed-real-btn",      "disabled", allow_duplicate=True),
        Input("fed-real-interval", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_real(_n):
        rs = runner.get_real_state()
        fig = viz.convergence_figure(rs.get("history", []), _REAL_SITES,
                                     y_title="Validation accuracy")
        line = runner.real_headline(rs)
        done = rs.get("phase") in ("done", "error")
        # disable interval + re-enable button when finished
        return fig, line, done, (not done)

    # ── Real run: guaranteed terminal delivery (throttle-immune) ──────────────
    @app.callback(
        Output("fed-real-graph",    "figure",   allow_duplicate=True),
        Output("fed-real-headline", "children", allow_duplicate=True),
        Output("fed-real-interval", "disabled", allow_duplicate=True),
        Output("fed-real-btn",      "disabled", allow_duplicate=True),
        Input("fed-real-longpoll", "data"),
        prevent_initial_call=True,
    )
    def _deliver_real(token):
        from dash.exceptions import PreventUpdate
        if not token:
            raise PreventUpdate
        if not wait_until(lambda: runner.get_real_state().get("phase") in ("done", "error"),
                          timeout_s=300):
            return no_update, no_update, no_update, no_update
        rs = runner.get_real_state()
        fig = viz.convergence_figure(rs.get("history", []), _REAL_SITES,
                                     y_title="Validation accuracy")
        return fig, runner.real_headline(rs), True, False
