# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Long-poll helpers for delivering background-job results to the browser.

WHY THIS EXISTS
---------------
Dash's natural pattern for "kick work onto a thread, then show the result" is a
``dcc.Interval`` that polls until the job finishes. That pattern is unreliable in front of
a customer: browsers throttle ``setInterval`` hard when a page is backgrounded, and Chrome
also throttles when the window is merely *occluded* by another window. The poll stops
firing, the finished result sits on the server, and the UI keeps showing its spinner until
the user switches away and back — which fires ``visibilitychange`` and resumes timers.

An in-flight ``fetch`` is NOT throttled that way. So instead of polling on a timer, the
click callback writes a token into a ``dcc.Store`` and a second callback takes that token
as its ``Input`` and simply does not return until the work is done. One request, held open,
delivered regardless of window focus.

Blocking is cheap here: it holds one Flask thread (the server runs threaded) and no GPU —
the job itself is already on its own daemon thread.

USAGE
-----
    # layout
    dcc.Store(id="x-longpoll", data=None),
    dcc.Interval(id="x-interval", interval=2000, disabled=True),   # fallback only

    # click callback: start the thread, hand delivery to the long-poll
    return running_panel(), True, True, longpoll_token()
    #                      ^ interval stays DISABLED

    # delivery callback
    @app.callback(..., Input("x-longpoll", "data"), prevent_initial_call=True)
    def _deliver(token):
        if not token:
            raise PreventUpdate
        if wait_until(lambda: not is_running(), timeout_s=180):
            return render(result()), True, False
        return no_update, False, no_update      # overran -> let the interval fallback take over

Keep the ``dcc.Interval`` in the layout, disabled, as a safety net for the rare case where
the long-poll request itself is dropped (proxy timeout, laptop sleep).
"""

from __future__ import annotations

import time
from typing import Callable

# Default ceiling on how long a delivery callback will hold its request open. Long enough
# to cover a cold run (model build + MIOpen kernel compilation), short enough that a wedged
# job eventually hands back to the interval fallback instead of hanging forever.
DEFAULT_TIMEOUT_S = 180.0


def longpoll_token(key: str | None = None) -> dict:
    """Token to write into the trigger Store. The timestamp makes every click distinct, so
    a second run on the same key still re-fires the delivery callback."""
    tok = {"ts": time.time()}
    if key is not None:
        tok["key"] = key
    return tok


def wait_until(done: Callable[[], bool],
               timeout_s: float = DEFAULT_TIMEOUT_S,
               poll_s: float = 0.05) -> bool:
    """Block until ``done()`` is true. Returns True if it became true, False on timeout.

    ``poll_s`` is a server-side sleep, not a browser timer — it is not subject to any
    throttling and costs nothing but one idle thread.
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if done():
                return True
        except Exception:                                        # noqa: BLE001
            return False
        time.sleep(poll_s)
    return False


def wait_for_change(snapshot: Callable[[], object],
                    timeout_s: float = 20.0,
                    poll_s: float = 0.05) -> bool:
    """Block until ``snapshot()`` differs from its initial value, or timeout.

    For PROGRESS streams (e.g. training epochs) rather than a single terminal result: the
    callback returns as soon as something actually changed, so the UI updates promptly
    without a timer, and re-arms itself for the next change.
    """
    try:
        first = snapshot()
    except Exception:                                            # noqa: BLE001
        return False
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(poll_s)
        try:
            if snapshot() != first:
                return True
        except Exception:                                        # noqa: BLE001
            return False
    return False
