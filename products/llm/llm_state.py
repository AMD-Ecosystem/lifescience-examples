# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Shared in-memory state for streaming LLM responses.
Keyed by context ID (e.g. "monai_training", "minimap2_align").
Thread-safe reads/writes via a per-key lock.
"""

import threading
import time as _time

_STATE: dict = {}
_LOCK = threading.Lock()

_EMPTY = {"text": "", "done": True, "error": None, "tok_s": None}


def _blank() -> dict:
    return {"text": "", "done": False, "error": None,
            "tok_s": None, "_toks": 0, "_t0": None}


def init(key: str):
    with _LOCK:
        _STATE[key] = _blank()


def get(key: str) -> dict:
    with _LOCK:
        s = _STATE.get(key)
        if s is None:
            return dict(_EMPTY)
        return {k: v for k, v in s.items() if not k.startswith("_")}


def reset(key: str):
    with _LOCK:
        _STATE[key] = _blank()


def append_text(key: str, chunk: str):
    with _LOCK:
        if key in _STATE:
            _STATE[key]["text"] += chunk


def count_token(key: str):
    """Increment token counter and recompute rolling tok/s."""
    with _LOCK:
        s = _STATE.get(key)
        if s is None:
            return
        now = _time.monotonic()
        if s["_t0"] is None:
            s["_t0"] = now
        s["_toks"] += 1
        elapsed = now - s["_t0"]
        s["tok_s"] = round(s["_toks"] / elapsed, 1) if elapsed > 0.5 else None


def mark_done(key: str, error: str | None = None):
    with _LOCK:
        if key in _STATE:
            _STATE[key]["done"] = True
            _STATE[key]["error"] = error


def is_streaming(key: str) -> bool:
    with _LOCK:
        s = _STATE.get(key)
        return s is not None and not s["done"]
