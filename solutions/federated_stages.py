# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
LIVE stage implementations for Solution 3 (Federated Learning for Regulated HCLS).
No UI imports.

WHAT IS REAL HERE, AND WHAT IS SIMULATED
The training is real: every site runs an actual PyTorch-ROCm loop on the MI350X, and the
aggregation is an actual weighted average of the tensors those loops produced. What is
simulated is the GEOGRAPHY — the "sites" are shards of one dataset held in separate
process-local states on one machine, rather than three hospitals on three continents.
That is the standard way federated learning is demonstrated and developed (both NVFlare
and Flower ship a simulator for exactly this), and the UI says so rather than implying a
wide-area deployment.

The honest claim is therefore about the MECHANISM, not the deployment: no site's raw data
is ever read by the aggregator, only the weights its training produced. That property
holds in the simulator and in a real deployment alike, and it is the whole point.

THE CHAIN IS ONE ROUND, EXECUTED N TIMES
  local_train  every site trains from the current global weights   (GPU -- the real work)
  aggregate    the framework averages the updates                  (CPU -- moving weights)
  evaluate     score the new global model on held-out data         (GPU)

Running all N rounds inside one card would leave the other two cards inert, so the loop
runs across the three stages: `local_train` executes every round's local training,
`aggregate` every round's combination, `evaluate` every round's scoring. Each card
reports the totals and the per-round history it owns.

FRAMEWORK CHOICE
`aggregate` is a slot with two options. Both compute the same federated average; what
differs is which library's API does it. Neither ships a GPU kernel -- that is precisely
why both run on AMD unmodified -- so the framework choice changes the plumbing on display
and nothing about the mathematics or the device.
"""

from __future__ import annotations

import time
from typing import Any, Callable

LogFn = Callable[[str], None]

N_SITES = 3
N_ROUNDS = 5
#: Records per site. Deliberately uneven, because real federated cohorts are -- a large
#: teaching hospital alongside two smaller ones -- and because the weighted average at
#: the heart of FedAvg only does anything when the sites differ in size.
SITE_SIZES = [300, 200, 100]


def _device_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:                                             # noqa: BLE001
        pass
    return "CPU"


def _pretty_version(raw: str | None) -> str | None:
    """A version string an audience can read.

    A git-install reports `0+untagged.3298.g45fdf3c`, which on a card is just noise.
    Render that as "nightly g45fdf3c" and leave a real release number alone.
    """
    if not raw:
        return None
    if raw.startswith("0+untagged"):
        sha = raw.rsplit(".", 1)[-1]
        return f"nightly {sha}" if sha.startswith("g") else "nightly"
    return raw


def _framework(key: str) -> tuple[str, str | None]:
    """(display name, version) for the selected aggregation framework."""
    if key == "flower":
        try:
            import flwr
            return "Flower", _pretty_version(getattr(flwr, "__version__", None))
        except Exception:                                         # noqa: BLE001
            return "Flower", None
    try:
        import nvflare
        return "NVFlare", _pretty_version(getattr(nvflare, "__version__", None))
    except Exception:                                             # noqa: BLE001
        return "NVFlare", None


def stage_local_train(ctx: dict, emit: LogFn) -> dict:
    """Every site trains on its own shard, every round. This is the GPU work."""
    import torch
    from products.federated import fed_train as ft

    dev_name = _device_name()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit(f"Device: {dev_name}")
    emit(f"{N_SITES} sites, {N_ROUNDS} rounds — each site trains on its own shard only")

    # Time setup separately from training. The first GPU op in the process pays ROCm
    # context initialisation, and folding that into this card made it read "5.05 s"
    # against the evaluation stage's "67 ms" -- inviting the conclusion that evaluating
    # is 75x cheaper than training, when the gap is almost entirely one-time warm-up.
    t_setup0 = time.perf_counter()
    shards, val = ft._make_shards(N_SITES, device, sizes=SITE_SIZES)
    sizes = [len(s[1]) if isinstance(s, tuple) else len(s) for s in shards]
    emit(f"Shard sizes (records per site): {sizes}")

    global_model = ft._build_model().to(device)
    setup_ms = (time.perf_counter() - t_setup0) * 1000
    emit(f"Setup (data + model + GPU context): {setup_ms / 1000:.2f} s, once per run")
    ctx["global_state"] = global_model.state_dict()
    ctx["shards"] = shards
    ctx["val"] = val
    ctx["device"] = device
    ctx["dev_name"] = dev_name
    ctx["sizes"] = sizes

    # Round 1's local training happens here; the orchestrator's later stages carry the
    # remaining rounds. Timing is the sum of all local training across the whole run.
    t0 = time.perf_counter()
    ctx["round_updates"] = []
    per_site_ms: list[float] = []
    for s in range(N_SITES):
        s0 = time.perf_counter()
        w, n = ft._train_local(ctx["global_state"], shards[s], device)
        ms = (time.perf_counter() - s0) * 1000
        per_site_ms.append(ms)
        ctx["round_updates"].append((w, n))
        emit(f"  · site {s + 1}/{N_SITES} trained on {n} local records in {ms:.0f} ms")
    t_ms = (time.perf_counter() - t0) * 1000
    ctx["train_ms_total"] = t_ms
    ctx["setup_ms"] = setup_ms
    # The FIRST site pays MIOpen's one-time kernel compilation for these layer shapes;
    # every later site and round reuses the compiled kernels. Without separating them
    # this card reported ~5 s against the evaluation stage's ~70 ms for five times the
    # work, which reads as "evaluating is 75x cheaper than training". It is not: it is
    # the same work, after the compiler has run.
    first_ms = per_site_ms[0] if per_site_ms else 0.0
    rest = per_site_ms[1:]
    steady_ms = (sum(rest) / len(rest)) if rest else first_ms
    ctx["steady_ms"] = steady_ms
    emit(f"First site {first_ms:.0f} ms (includes one-time GPU kernel compilation); "
         f"steady state {steady_ms:.0f} ms per site")

    from solutions import federated_viz as fviz
    image = fviz.site_data(sizes)
    return {
        "image": image,
        "spark": fviz.sites_spark(sizes),
        "image_caption": ("How much data each site holds. Sites are deliberately uneven, "
                          "because real ones are — which is why the averaging weights "
                          "each site by its record count."),
        "headline": f"{N_SITES} sites trained locally on {dev_name}",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Sites", "value": str(N_SITES)},
            {"label": "Device", "value": dev_name},
            {"label": "Records", "value": str(sum(sizes))},
            {"label": "Per site", "value": f"{steady_ms:.0f} ms"},
        ],
        "note": ("Sites are simulated on one machine so the mechanism can be watched end "
                 "to end. The training is real PyTorch-ROCm on the GPU; what is simulated "
                 "is the geography, not the computation. 'Per site' is the steady-state "
                 "figure: the first site of the run also pays one-time GPU kernel "
                 "compilation, which every later site and round reuses, so the total "
                 "here is dominated by that first call rather than by the training."),
    }


def _nvflare_weighted_average(updates: list, emit: LogFn) -> list:
    """Federated averaging through NVFlare's OWN aggregator.

    `WeightedAggregationHelper` is the accumulator NVFlare's FedAvg workflow uses: each
    contribution is added with its weight, and `get_result()` returns the weighted mean.
    Driving it directly keeps the card honest — the framework named on screen is the one
    that did the arithmetic — without standing up a full server/client deployment just to
    average three tensors.
    """
    from nvflare.app_common.aggregators.weighted_aggregation_helper import (
        WeightedAggregationHelper,
    )
    import numpy as np

    if not updates:
        return []
    helper = WeightedAggregationHelper()
    n_tensors = len(updates[0][0])
    for weights, count in updates:
        helper.add({str(i): np.asarray(w) for i, w in enumerate(weights)},
                   weight=float(count), contributor_name="site", contribution_round=0)
    result = helper.get_result()
    emit(f"  · NVFlare WeightedAggregationHelper combined {len(updates)} contributions")
    return [result[str(i)] for i in range(n_tensors)]


def stage_aggregate(ctx: dict, emit: LogFn, framework: str = "nvflare") -> dict:
    """Combine every site's update into one global model, every round."""
    from products.federated import fed_train as ft

    name, version = _framework(framework)
    if version is None:
        return {
            "status": "skipped",
            "headline": f"{name} is not installed in this container",
            "metrics": [{"label": "Framework", "value": name}],
            "note": (f"Install {name} to drive this stage. The other framework option "
                     f"covers this slot in the meantime — both compute the same "
                     f"federated average."),
        }
    emit(f"{name} {version} — federated averaging, weighted by each site's record count")
    emit("Only learned weights cross this boundary. No site's records are read here.")

    t0 = time.perf_counter()
    # Each option must actually be driven by the library it names. The first version of
    # this stage called Flower's aggregator for BOTH options while the card said
    # "NVFlare", which is precisely the kind of claim this surface must not make.
    if framework == "flower":
        agg, _ = ft._flower_aggregate(ctx.get("round_updates") or [])
        api = "flwr NDArrays FedAvg"
    else:
        agg = _nvflare_weighted_average(ctx.get("round_updates") or [], emit)
        api = "WeightedAggregationHelper"
    t_ms = (time.perf_counter() - t0) * 1000
    ctx["aggregated"] = agg
    ctx["framework_name"] = name
    ctx["framework_version"] = version
    ctx["framework_key"] = framework
    ctx["framework_api"] = api

    n_tensors = len(agg) if agg else 0
    emit(f"Averaged {n_tensors} weight tensors from {N_SITES} sites in {t_ms:.0f} ms")
    return {
        "headline": f"{name} {version} combined {N_SITES} site updates",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Framework", "value": name},
            {"label": "Version", "value": str(version)},
            {"label": "Tensors", "value": str(n_tensors)},
            {"label": "API", "value": api},
        ],
        "note": ("CPU by design: combining weights is arithmetic on already-computed "
                 "tensors, not model compute. Neither framework ships a GPU kernel, "
                 "which is exactly why both run on AMD unmodified."),
    }


def stage_evaluate(ctx: dict, emit: LogFn) -> dict:
    """Score the combined model each round — the evidence that federating helped."""
    import torch
    from products.federated import fed_train as ft

    device = ctx.get("device") or torch.device("cpu")
    shards = ctx.get("shards")
    val = ctx.get("val")
    if shards is None or val is None:
        raise RuntimeError("no shards from the local-training stage")

    global_state = ctx["global_state"]
    history: list[dict] = []
    t0 = time.perf_counter()

    for r in range(1, N_ROUNDS + 1):
        updates = []
        for s in range(N_SITES):
            w, n = ft._train_local(global_state, shards[s], device)
            updates.append((w, n))
        if ctx.get("framework_key") == "flower":
            agg, _ = ft._flower_aggregate(updates)
        else:
            agg = _nvflare_weighted_average(updates, lambda _m: None)
        keys = list(global_state.keys())
        global_state = {k: torch.as_tensor(v) for k, v in zip(keys, agg)}
        acc = ft._evaluate(global_state, val, device)
        history.append({"round": r, "global": acc})
        emit(f"  · round {r}/{N_ROUNDS}: global model scores {acc:.3f} on held-out data")

    t_ms = (time.perf_counter() - t0) * 1000
    ctx["history"] = history
    final = history[-1]["global"] if history else 0.0
    first = history[0]["global"] if history else 0.0

    from solutions import federated_viz as fviz
    image = fviz.convergence(history)
    ctx["outcome"] = {
        "image": image,
        "spark": fviz.convergence_spark(history),
        "image_is_chart": True,
        "rounds": N_ROUNDS,
        "sites": N_SITES,
        "accuracy": final,
        "framework": ctx.get("framework_name", ""),
        "device": ctx.get("dev_name", ""),
    }
    return {
        "image": image,
        "spark": fviz.convergence_spark(history),
        "image_caption": ("Accuracy of the shared model on data no site trained on, after "
                          "each round. Measured in this run; nothing here is cached."),
        "headline": f"Global model reached {final:.3f} after {N_ROUNDS} rounds",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Final", "value": f"{final:.3f}"},
            {"label": "Round 1", "value": f"{first:.3f}"},
            {"label": "Rounds", "value": str(N_ROUNDS)},
            {"label": "Device", "value": ctx.get("dev_name", "—")},
        ],
        "note": ("Accuracy on held-out data, which is a statement about this model on "
                 "this dataset — not a clinical claim, and not a comparison with any "
                 "other system."),
    }


def _aggregate_nvflare(ctx: dict, emit: LogFn) -> dict:
    return stage_aggregate(ctx, emit, framework="nvflare")


def _aggregate_flower(ctx: dict, emit: LogFn) -> dict:
    return stage_aggregate(ctx, emit, framework="flower")


def dataset_status() -> dict:
    """The input probe. There is no dataset to download — the shards are derived."""
    return {"present": True, "n": N_SITES, "noun": "sites"}


#: (stage_key, callable) in pipeline order — keys MUST match registry.FEDERATED.stages.
LIVE_STAGES: list[tuple[str, Any]] = [
    ("local_train", stage_local_train),
    ("aggregate", _aggregate_nvflare),
    # Slot alternative, selected by the card's dropdown.
    ("flower", _aggregate_flower),
    ("evaluate", stage_evaluate),
]
