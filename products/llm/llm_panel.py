# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
AI Analyst persistent sidebar panel component.

The analyst panel lives in the GPU sidebar (above the GPU metrics cards) and
is always visible regardless of which demo tab is active.

Architecture
------------
- dcc.Store(id="llm-context-store")  — global store written by any tab when
  a run starts or completes.  Shape:
      {
        "context_id": "monai_training" | "monai_inference" | "minimap2_dynamic" | ...,
        "system_prompt": "...",
        "user_prompt": "...",
        "trigger_ts": <unix float>,   # forces callback re-fire even on same context
      }

- The sidebar renders analyst_sidebar_section() which contains:
    - dcc.Interval(id="llm-global-poll-interval")   — 300ms, enabled while streaming
    - dcc.Interval(id="llm-auto-refresh-interval")  — 60s, always on; re-fires context
    - The streaming text display
    - The ↺ refresh icon button (id="llm-global-refresh-btn")

- app.py registers three global callbacks:
    refresh_llm_health         — 30s health ping
    start_llm_global_stream    — watches llm-context-store + refresh btn + auto-interval
    poll_llm_global_stream     — watches llm-global-poll-interval, streams text
"""

from dash import dcc, html

from products.llm.llm_client import is_available

_POLL_MS         = 300
_AUTO_REFRESH_MS = 60_000   # re-fire analyst every 60 s while a context is set


def analyst_sidebar_section() -> html.Div:
    """
    Persistent AI Analyst section at the top of the GPU sidebar.
    Gracefully grayed-out when LLM server is offline.
    """
    online = is_available()

    return html.Div(id="llm-analyst-sidebar", className="llm-analyst-sidebar", children=[

        # ── Streaming poll interval — 300ms, enabled only while generating ────
        dcc.Interval(
            id="llm-global-poll-interval",
            interval=_POLL_MS,
            disabled=True,
            n_intervals=0,
        ),

        # ── Auto-refresh interval — 60s, always ticking ───────────────────────
        dcc.Interval(
            id="llm-auto-refresh-interval",
            interval=_AUTO_REFRESH_MS,
            disabled=False,
            n_intervals=0,
        ),

        # ── Header ───────────────────────────────────────────────────────────
        html.Div(className="analyst-header-row", children=[
            html.Div(className="analyst-header-left", children=[
                html.Span("AI Analyst", className="analyst-title"),
                html.Span("llama.cpp · MI300X", className="analyst-subtitle"),
            ]),
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "8px"},
                children=[
                    # ↺ refresh icon — replaces "Analyse" button
                    html.Button(
                        "↺",
                        id="llm-global-refresh-btn",
                        className="btn-analyst-refresh",
                        disabled=not online,
                        title="Force refresh analysis" if online else "LLM server offline",
                        n_clicks=0,
                    ),
                    html.Span(
                        id="llm-tok-s",
                        children="",
                        className="analyst-tok-s",
                        style={"display": "none"},
                    ),
                    html.Span(
                        id="llm-global-status",
                        children="● Online" if online else "○ Offline",
                        className="llm-status-online" if online else "llm-status-offline",
                    ),
                ],
            ),
        ]),

        # ── Context label — which demo is being narrated ─────────────────────
        html.Div(id="llm-context-label", children="", className="analyst-context-label"),

        # ── Streaming text ────────────────────────────────────────────────────
        html.Div(
            id="llm-global-text",
            children="" if online else "LLM server offline.",
            className="analyst-text" if online else "analyst-text analyst-text--offline",
        ),

        # ── Fine-print disclaimer ─────────────────────────────────────────────
        html.Div(
            "AI-generated commentary. May be inaccurate — verify all figures independently.",
            className="analyst-disclaimer",
        ),

        # Divider before GPU metrics
        html.Hr(style={"borderColor": "#1e1e1e", "margin": "8px 0 4px 0"}),
    ])
