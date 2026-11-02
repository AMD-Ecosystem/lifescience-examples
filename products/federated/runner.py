# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Federated Learning surface — runner (compute only, NO UI imports).

This module produces ONLY the purely ILLUSTRATIVE FedAvg-style convergence trajectory so
the demo can animate how a global model improves as it aggregates updates from multiple
sites — without moving any data. (The real Flower/OpenFL FedAvg micro-run lives in
fed_train.py.) Every number here is synthetic and deterministic; it must never be presented
as a measured benchmark.

Entry points:
  default_state(n_sites)      -> dict           (fresh simulation state)
  simulate_round(state)       -> dict           (advance one FedAvg round)
"""

from __future__ import annotations

import math

# Generic, non-identifying site labels (external-safe — never real customer/hospital names).
SITE_LABELS = ["Site A", "Site B", "Site C", "Site D", "Site E"]

# The open federated-learning frameworks this surface represents. Flower / OpenFL are
# backend-neutral and run on PyTorch-ROCm TODAY — the only frameworks shown here.
FL_STACK = [
    ("Flower (flwr)",       "Framework-agnostic FL — runs on PyTorch-ROCm today", "Runs on ROCm"),
    ("OpenFL",              "Intel/LF Open Federated Learning — PyTorch-ROCm backend", "Runs on ROCm"),
]

# Convergence shape parameters for the illustrative curve.
_CEILING = 0.93       # asymptotic global validation Dice the toy model trends toward
_FLOOR = 0.42         # round-0 starting quality
_RATE = 0.28          # how fast it approaches the ceiling per round


def default_state(n_sites: int = 3) -> dict:
    """Fresh simulation state: no rounds completed yet."""
    n_sites = max(2, min(n_sites, len(SITE_LABELS)))
    return {
        "n_sites": n_sites,
        "sites": SITE_LABELS[:n_sites],
        "round": 0,
        # history[i] = {"round": r, "global": g, "sites": [d0, d1, ...]}
        "history": [],
        "aggregating": False,
    }


def _global_dice(round_n: int) -> float:
    """Illustrative FedAvg global-model validation Dice after `round_n` rounds."""
    val = _CEILING - (_CEILING - _FLOOR) * math.exp(-_RATE * round_n)
    return round(val, 4)


def _site_dice(global_val: float, site_idx: int, round_n: int) -> float:
    """Per-site local model sits slightly below the aggregated global model."""
    # Deterministic per-site offset so the animation is stable across reruns.
    spread = 0.05 - 0.006 * round_n            # sites converge toward global over time
    spread = max(spread, 0.012)
    offset = spread * (0.5 + 0.5 * math.cos(site_idx * 1.7))
    return round(max(0.0, global_val - offset), 4)


def simulate_round(state: dict) -> dict:
    """Advance one FedAvg round: local training on each site → secure aggregation → global."""
    state = dict(state or default_state())
    r = int(state.get("round", 0)) + 1
    n = int(state.get("n_sites", 3))
    g = _global_dice(r)
    sites = [_site_dice(g, i, r) for i in range(n)]
    history = list(state.get("history", []))
    history.append({"round": r, "global": g, "sites": sites})
    state["round"] = r
    state["history"] = history
    state["aggregating"] = True
    return state


def headline(state: dict) -> str:
    """One-line status describing the current simulation position."""
    r = int((state or {}).get("round", 0))
    if r == 0:
        return "Illustrative FedAvg — click ▶ Simulate round, or run the real ROCm job above."
    g = state["history"][-1]["global"]
    n = int(state.get("n_sites", 3))
    return (f"Round {r} (illustrative) — global model at {g:.3f} val Dice, "
            f"aggregated from {n} sites without moving any data.")


# ── Real Flower-on-ROCm micro-run (threaded, poll-driven like MONAI training) ─────
import threading as _threading

_REAL_LOCK = _threading.Lock()
_REAL: dict = {
    "phase": "idle",      # idle | running | done | error
    "history": [],        # [{round, global, sites}]
    "backend": {},        # {device, gpu_name, flwr, aggregator, metric}
    "round": 0,
    "n_rounds": 0,
    "error": None,
}


def get_real_state() -> dict:
    with _REAL_LOCK:
        return {
            "phase": _REAL["phase"],
            "history": list(_REAL["history"]),
            "backend": dict(_REAL["backend"]),
            "round": _REAL["round"],
            "n_rounds": _REAL["n_rounds"],
            "error": _REAL["error"],
        }


def _real_worker(n_sites: int, n_rounds: int) -> None:
    from products.federated import fed_train

    def _progress(p):
        with _REAL_LOCK:
            _REAL["history"] = p["history"]
            _REAL["round"] = p["round"]
            _REAL["n_rounds"] = p["n_rounds"]

    try:
        result = fed_train.run_fedavg(n_sites, n_rounds, progress_cb=_progress)
        with _REAL_LOCK:
            _REAL["history"] = result["history"]
            _REAL["backend"] = result["backend"]
            _REAL["phase"] = "done"
    except Exception as e:  # noqa: BLE001 — surface any backend failure to the UI
        with _REAL_LOCK:
            _REAL["phase"] = "error"
            _REAL["error"] = f"{type(e).__name__}: {e}"


def start_real_run(n_sites: int = 2, n_rounds: int = 5) -> None:
    """Kick off the real FedAvg run in a daemon thread (idempotent while running)."""
    with _REAL_LOCK:
        if _REAL["phase"] == "running":
            return
        _REAL["phase"] = "running"
        _REAL["history"] = []
        _REAL["backend"] = {}
        _REAL["round"] = 0
        _REAL["n_rounds"] = n_rounds
        _REAL["error"] = None
    t = _threading.Thread(target=_real_worker, args=(n_sites, n_rounds),
                          name="fed-real-run", daemon=True)
    t.start()


def real_headline(rs: dict) -> str:
    """Human status line for the real run."""
    phase = rs.get("phase")
    if phase == "idle":
        return "Not run yet — click ▶ Run real Flower round on ROCm."
    if phase == "running":
        return f"Running on ROCm… round {rs.get('round', 0)}/{rs.get('n_rounds', 0)}"
    if phase == "error":
        return f"Run failed: {rs.get('error')}"
    b = rs.get("backend", {})
    dev = "AMD Instinct GPU (ROCm)" if b.get("device") == "cuda" else "CPU"
    gpu = f" — {b['gpu_name']}" if b.get("gpu_name") else ""
    agg = b.get("aggregator", "FedAvg")
    flwr = f"Flower {b['flwr']}" if b.get("flwr") else "Flower not installed (NumPy fallback)"
    g = rs["history"][-1]["global"] if rs.get("history") else 0.0
    return (f"Real run complete on {dev}{gpu} · {flwr} · {agg} · "
            f"global {b.get('metric', 'accuracy')} {g:.3f}.")
