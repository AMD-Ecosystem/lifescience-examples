# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Runs a solution pillar's stages and publishes live per-stage state. NO UI imports.

THE RULE THIS FILE EXISTS TO ENFORCE
------------------------------------
A card lights up because a runner returned, and it shows that run's real numbers. This is
an orchestrator over the same functions the product tabs call -- never an animation on a
timer. If the GPU is busy, the card sits on "running" and the viewer watches the GPU
sidebar climb; that honesty is the demo.

Two modes, both real, clearly labelled in the UI:

``live``    calls the real runners on the real GPU. Minutes, not seconds. What you switch
            to when someone in the room asks whether this is actually running.
``replay``  replays the artefacts of a previous live run from ``replay/<pillar>.json``,
            paced so the stages are readable. Every number shown was measured on an AMD
            Instinct GPU -- it is a recording, not a mock-up, and the UI says "REPLAY" the
            whole time it is on screen.

State is a plain dict behind a lock, polled by the layer above through ``get_state()``.
Delivery of the terminal state uses ``components.longpoll``: a dcc.Interval alone will
not deliver it, because browsers throttle timers in a backgrounded or occluded tab.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

_REPLAY_DIR = Path(__file__).parent / "replay"
# Replay chart bytes are written here instead of into the in-memory image registry.
# The registry is PER PROCESS, so a replay JSON holding a /solutions/image/... URL points
# at bytes that died with the process that made them — the charts came back blank after a
# restart. Dash serves assets/ statically, so a file here survives anything. Gitignored:
# it is a regenerable artefact of a real run, not a repo asset.
_REPLAY_ASSETS = Path(__file__).resolve().parent.parent / "assets" / "replay"

# Pacing for replay mode. Long enough that a viewer can read the stage guide, short enough
# that the whole pillar lands in well under a minute.
# Minimum time a LIVE stage stays on screen before the pipeline advances, so an audience
# can actually read a card. This is PRESENTATION PACING ONLY:
#   * the time reported on each card is the MEASURED one and is never touched;
#   * the hold happens AFTER the stage is published as done, so "running" never lies —
#     the card the viewer is looking at really has finished, with its real numbers up;
#   * only the end-to-end wall clock is longer than the sum of the stage timings, and the
#     canvas says so while pacing is on.
# Needed because a sub-second stage cannot otherwise be seen at all: the round trip to a
# demo node is ~425 ms and the poll period is 800 ms, so hipCIM (~280 ms) and MONAI
# (~725 ms) complete between frames. Set ROCMLS_STAGE_MIN_S=0 for unpaced, true-speed runs.
LIVE_MIN_STAGE_S = float(os.environ.get("ROCMLS_STAGE_MIN_S", "2.5") or 0)

_REPLAY_MIN_STAGE_S = 1.6
_REPLAY_MAX_STAGE_S = 3.2

# ── Image registry ───────────────────────────────────────────────────────────
# Stage images (segmentation overlays) are 512x512 PNGs. Inlined as base64 in the
# component tree they cost ~215 KB and were re-sent on EVERY poll tick for the rest of
# the session: measured 16.6 KB -> 234.4 KB per tick the moment MONAILabel finished.
# The server render is only ~3 ms, so that payload — not Python — is what made the UI
# lag behind the run and a 5.5 s stage feel far longer. Images are now registered once
# and referenced by URL, so the tree stays small and the browser caches the bytes.
_IMAGES: dict[str, str] = {}

_LOCK = threading.RLock()
# Held between "nobody is running" and reset() setting running=True, so two callers
# racing on start() cannot both pass the check. A plain bool in a dict so it is
# mutable from the nested helpers without another `global`.
_CLAIM = {"held": False}
_STATE: dict[str, Any] = {}
_THREAD: threading.Thread | None = None


# ─────────────────────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────────────────────

def register_image(key: str, value: str | None) -> str | None:
    """Store an image and return a URL for it. Pass-through for things already URLs."""
    if not value:
        return None
    v = str(value)
    if v.startswith(("/", "http://", "https://")):
        return v                                   # already served from somewhere
    if v.startswith("data:"):
        v = v.split(",", 1)[-1]
    with _LOCK:
        _IMAGES[key] = v
    return f"/solutions/image/{key}.png"


def _freeze_image(pillar_key: str, name: str, url: str | None) -> str | None:
    """Copy a run's chart out of the in-memory registry into assets/, return its path.

    Returns None (leaving the caller's URL untouched) for anything already served from
    disk — an /assets/... path, or an image this process no longer holds.
    """
    if not url:
        return None
    u = str(url)
    if u.startswith("/assets/"):
        return u                                   # already a file
    if not u.startswith("/solutions/image/"):
        return None
    raw = get_image(u.rsplit("/", 1)[-1].removesuffix(".png"))
    if not raw:
        return None
    try:
        dest = _REPLAY_ASSETS / pillar_key
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{name}.png").write_bytes(raw)
        return f"/assets/replay/{pillar_key}/{name}.png"
    except Exception as exc:                                      # noqa: BLE001
        log.warning("could not freeze replay image %s/%s: %s", pillar_key, name, exc)
        return None


def get_image(key: str) -> bytes | None:
    """Raw PNG bytes for a registered image, for the Flask route to serve."""
    import base64
    with _LOCK:
        b64 = _IMAGES.get(key)
    if not b64:
        return None
    try:
        return base64.b64decode(b64)
    except Exception:                                             # noqa: BLE001
        return None


def _blank_stage() -> dict:
    return {"status": "idle", "t_ms": None, "headline": "", "metrics": [],
            "note": "", "image": None, "image_caption": "", "spark": None, "log": []}


#: Monotonic run counter. Every run carries its id; a worker whose id is no longer the
#: current one is STALE and its writes are dropped. Without this, a thread left over
#: from a stopped run keeps writing into the next run's state and cards light up out of
#: order — reproduced: stop() mid-run leaves the worker alive, the next start() is
#: accepted, and two threads then mutate the same stages dict.
_RUN_SEQ = 0


def reset(pillar_key: str, mode: str, stage_keys: list[str]) -> int:
    """Begin a new run. Returns its run id, which the worker must carry."""
    global _RUN_SEQ
    with _LOCK:
        _RUN_SEQ += 1
        rid = _RUN_SEQ
        _STATE.clear()
        _STATE.update({
            "run_id": rid,
            "pillar": pillar_key,
            "mode": mode,
            "running": True,
            "active": None,
            "started": time.time(),
            "finished": None,
            "error": None,
            "seq": 0,
            "stages": {k: _blank_stage() for k in stage_keys},
            "paced": bool(mode == "live" and LIVE_MIN_STAGE_S > 0),
            "outcome": None,
        })
    return rid


def _is_current(rid: int) -> bool:
    """False once a newer run has started — the caller is a stale worker."""
    with _LOCK:
        return _STATE.get("run_id") == rid


def get_state() -> dict:
    """Deep-enough copy for the UI. Callbacks must never mutate orchestrator state."""
    with _LOCK:
        if not _STATE:
            return {}
        snap = dict(_STATE)
        snap["stages"] = {k: dict(v) for k, v in _STATE["stages"].items()}
        return snap


def is_running() -> bool:
    with _LOCK:
        return bool(_STATE.get("running"))


def _bump() -> None:
    """Monotonic counter -- lets the UI detect "something changed" without diffing."""
    _STATE["seq"] = _STATE.get("seq", 0) + 1


def _set_stage(key: str, rid: int, **kw: Any) -> None:
    # Swap any inline image for a URL before it ever enters the state the UI renders.
    # Doing it here means every stage benefits without having to remember to.
    if kw.get("image"):
        kw["image"] = register_image(f"{rid}-{key}", kw["image"])
    if kw.get("spark"):
        kw["spark"] = register_image(f"{rid}-{key}-spark", kw["spark"])
    with _LOCK:
        if _STATE.get("run_id") != rid or key not in _STATE.get("stages", {}):
            return
        # Once the user has stopped this run, a straggler finishing its GPU call must
        # not write back into the canvas. The thread cannot be killed mid-kernel, so it
        # returns at its next checkpoint -- but without this guard its completion write
        # lands afterwards and re-lights a card the presenter has already stopped.
        if _STATE.get("stop_requested"):
            return
        _STATE["stages"][key].update(kw)
        _bump()


def _set_active(key: str | None, rid: int) -> None:
    with _LOCK:
        if _STATE.get("run_id") != rid:
            return
        _STATE["active"] = key
        _bump()


def _log(key: str, msg: str, rid: int) -> None:
    """Append a line to a stage's live log. This is the 'window onto the system' -- it is
    what the drill-down panel streams while the stage is still running."""
    with _LOCK:
        if _STATE.get("run_id") != rid:
            return
        st = _STATE.get("stages", {}).get(key)
        if st is None:
            return
        st["log"] = (st.get("log") or [])[-40:] + [msg]
        _bump()
    log.info("[solution:%s] %s", key, msg)


def _finish(rid: int, error: str | None = None, outcome: dict | None = None) -> None:
    with _LOCK:
        if _STATE.get("run_id") != rid:
            return
        _STATE["running"] = False
        _STATE["active"] = None
        _STATE["finished"] = time.time()
        _STATE["error"] = error
        if outcome is not None:
            if isinstance(outcome, dict) and (outcome.get("image") or outcome.get("spark")):
                outcome = dict(outcome)
                if outcome.get("image"):
                    outcome["image"] = register_image(f"{rid}-outcome", outcome["image"])
                if outcome.get("spark"):
                    outcome["spark"] = register_image(f"{rid}-outcome-spark",
                                                      outcome["spark"])
            _STATE["outcome"] = outcome
        _bump()


# ─────────────────────────────────────────────────────────────────────────────
# Replay
# ─────────────────────────────────────────────────────────────────────────────

def replay_available(pillar_key: str) -> bool:
    return (_REPLAY_DIR / f"{pillar_key}.json").is_file()


def replay_device(pillar_key: str) -> str:
    """The GPU the recording was made on, for the REPLAY badge.

    "Recorded (MI350X)" tells a viewer what hardware produced these numbers; a bare
    "REPLAY" leaves them guessing, and "recorded on this node" is wrong the moment the
    recording is copied to a different machine.
    """
    return (load_replay(pillar_key) or {}).get("device", "")


def load_replay(pillar_key: str) -> dict:
    path = _REPLAY_DIR / f"{pillar_key}.json"
    try:
        with path.open() as fh:
            return json.load(fh)
    except Exception as exc:                                      # noqa: BLE001
        log.warning("replay load failed for %s: %s", pillar_key, exc)
        return {}


def save_replay(pillar_key: str, state: dict) -> bool:
    """Persist a completed LIVE run as the new replay artefact.

    This is how replay stays honest: the cached numbers are literally the last real run on
    this node, not hand-written constants. Called from the UI's "Save as replay" action
    after a successful live run.
    """
    if state.get("error") or state.get("running"):
        return False
    # Capture the GPU this ran on so the REPLAY badge can name it. Read from the stage
    # metrics the run itself produced rather than re-probing — the recording must say
    # what it was actually measured on, even if replayed elsewhere later.
    # Prefer a metric that names the actual part ("AMD Instinct MI350X") over a generic
    # one ("GPU (ROCm)") -- "Recorded (GPU (ROCm))" tells a viewer nothing.
    device = ""
    generic = ""
    for st in (state.get("stages") or {}).values():
        for m in st.get("metrics") or []:
            label, value = str(m.get("label", "")).lower(), str(m.get("value") or "")
            if label not in ("device", "gpu") or not value:
                continue
            if any(tok in value for tok in ("Instinct", "MI3", "MI2", "Radeon")):
                device = value
            elif not generic:
                generic = value
        if device:
            break
    device = device or generic

    # Freeze any chart this run produced to disk, and rewrite the URL to the frozen copy,
    # so a replay after a restart still has its pictures. See _REPLAY_ASSETS.
    stages = {k: dict(v) for k, v in (state.get("stages") or {}).items()}
    outcome = dict(state.get("outcome") or {}) or None
    for name, holder in [*stages.items(), ("outcome", outcome)]:
        if not holder or not (holder.get("image") or holder.get("spark")):
            continue
        frozen = _freeze_image(pillar_key, name, holder["image"])
        if frozen:
            holder["image"] = frozen
        if holder.get("spark"):
            fs = _freeze_image(pillar_key, f"{name}-spark", holder["spark"])
            if fs:
                holder["spark"] = fs

    payload = {
        "pillar": pillar_key,
        "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode_recorded_in": "live",
        "device": device,
        "stages": stages,
        "input_info": state.get("input_info"),
        "outcome": outcome,
        "total_s": round((state.get("finished") or 0) - (state.get("started") or 0), 2),
    }
    try:
        _REPLAY_DIR.mkdir(parents=True, exist_ok=True)
        with (_REPLAY_DIR / f"{pillar_key}.json").open("w") as fh:
            json.dump(payload, fh, indent=2)
        return True
    except Exception as exc:                                      # noqa: BLE001
        log.warning("replay save failed for %s: %s", pillar_key, exc)
        return False


def _run_replay(pillar_key: str, stage_keys: list[str], rid: int) -> None:
    """Replay a recorded run, paced for readability. Numbers come from the recording."""
    data = load_replay(pillar_key)
    rec = data.get("stages", {})
    # The input card's facts live at state level, not on a stage, so restore them too —
    # otherwise a replay shows a generic input chip while a live run shows the filename,
    # dimensions and size, and the two modes look like different products.
    if data.get("input_info"):
        with _LOCK:
            if _STATE.get("run_id") == rid:
                _STATE["input_info"] = data["input_info"]
                _bump()
    for key in stage_keys:
        if not _is_current(rid) or stop_requested():
            return                                  # superseded or stopped: wind down
        _set_active(key, rid)
        _set_stage(key, rid, status="running", log=[])
        saved = rec.get(key, {})
        lines = saved.get("log") or ["(no log recorded)"]
        # Pace the recorded log lines across the stage's display budget so the drill-down
        # reads like a live run rather than appearing all at once.
        budget = max(_REPLAY_MIN_STAGE_S,
                     min(_REPLAY_MAX_STAGE_S, 0.35 * len(lines)))
        per = budget / max(1, len(lines))
        shown: list[str] = []
        for line in lines:
            if not _is_current(rid) or stop_requested():
                return
            shown.append(line)
            _set_stage(key, rid, log=list(shown))
            time.sleep(per)
        _set_stage(
            key, rid,
            status=saved.get("status", "done"),
            t_ms=saved.get("t_ms"),
            headline=saved.get("headline", ""),
            metrics=saved.get("metrics", []),
            note=saved.get("note", ""),
            image=saved.get("image"),
            image_caption=saved.get("image_caption", ""),
            spark=saved.get("spark"),
            log=lines,
        )
    _set_active(None, rid)
    _finish(rid, outcome=data.get("outcome"))


# ─────────────────────────────────────────────────────────────────────────────
# Live
# ─────────────────────────────────────────────────────────────────────────────

#: pillar key -> list of (stage_key, callable(ctx, log_fn) -> dict)
#: Registered by the pillar's own module so this file stays free of product imports.
_LIVE_STAGES: dict[str, list[tuple[str, Callable[[dict, Callable[[str], None]], dict]]]] = {}


def register_live_stages(
    pillar_key: str,
    stages: list[tuple[str, Callable[[dict, Callable[[str], None]], dict]]],
) -> None:
    _LIVE_STAGES[pillar_key] = stages


def live_available(pillar_key: str) -> bool:
    return bool(_LIVE_STAGES.get(pillar_key))


def _hold(rid: int, started: float) -> None:
    """Keep a just-completed stage on screen for LIVE_MIN_STAGE_S before advancing.

    Sleeps only the REMAINDER, so a slow stage is never delayed — a 10 s Model Zoo run
    holds for nothing. Woken in slices so Stop and supersession stay responsive.
    """
    remaining = LIVE_MIN_STAGE_S - (time.perf_counter() - started)
    while remaining > 0:
        if not _is_current(rid) or stop_requested():
            return
        time.sleep(min(0.1, remaining))
        remaining -= 0.1


def _run_live(pillar_key: str, options: dict, rid: int,
              stage_keys: list[str] | None = None) -> None:
    """Run the requested chain -- NOT every stage registered for the pillar.

    Registration is a CATALOGUE: it includes slot alternatives (clair3 AND deepvariant,
    nvflare AND flower) that must never both execute. Iterating the catalogue ran the
    unselected variant too, which wasted a full Clair3 run on every DeepVariant run and
    -- worse -- let the loser overwrite shared ctx, so the federated outcome reported
    "Flower" after an NVFlare run. The chain the caller asked for is the contract.
    """
    catalogue = _LIVE_STAGES.get(pillar_key) or []
    if stage_keys:
        by_key = dict(catalogue)
        stages = [(k, by_key[k]) for k in stage_keys if k in by_key]
    else:
        stages = list(catalogue)
    ctx: dict[str, Any] = {"options": dict(options or {})}
    for key, fn in stages:
        if not _is_current(rid) or stop_requested():
            return                                  # superseded or stopped: wind down
        _set_active(key, rid)
        _set_stage(key, rid, status="running", log=[])
        t0 = time.perf_counter()
        try:
            out = fn(ctx, lambda m, _k=key: _log(_k, m, rid)) or {}
        except Exception as exc:                                  # noqa: BLE001
            log.exception("stage %s failed", key)
            _set_stage(key, rid, status="error", note=f"{type(exc).__name__}: {exc}",
                       t_ms=round((time.perf_counter() - t0) * 1000, 1))
            _set_active(None, rid)
            _finish(rid, error=f"Stage '{key}' failed: {exc}")
            return
        _set_stage(
            key, rid,
            status=out.get("status", "done"),
            t_ms=out.get("t_ms", round((time.perf_counter() - t0) * 1000, 1)),
            headline=out.get("headline", ""),
            metrics=out.get("metrics", []),
            note=out.get("note", ""),
            image=out.get("image"),
            image_caption=out.get("image_caption", ""),
            spark=out.get("spark"),
        )
        # A stage may describe the pipeline's INPUT (what the data actually is) rather
        # than its own work; that belongs on the input card, not the stage card.
        if out.get("input_info"):
            with _LOCK:
                if _STATE.get("run_id") == rid:
                    _STATE["input_info"] = out["input_info"]
                    _bump()
        # Presentation pacing — the card is already published as done with its measured
        # time; this only delays moving on so the audience can read it.
        _hold(rid, t0)
    _set_active(None, rid)
    _finish(rid, outcome=ctx.get("outcome"))


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def start(pillar_key: str, stage_keys: list[str], mode: str = "replay",
          options: dict | None = None, who: str = "?") -> bool:
    """Kick a pillar run onto a daemon thread. Returns False if one is already running.

    SINGLE RUN PER PROCESS, ON PURPOSE. Orchestrator state is module-global: every
    browser connected to this server watches the same run. With several people on the
    demo at once that is the only safe arrangement — two concurrent runs would fight
    over one GPU and interleave their writes into one state dict — but it does mean a
    second person's Run is refused while someone else's is in flight. Tell them so;
    see `_busy_note` in solutions/layout.py.
    """
    global _THREAD
    # The busy-check and the claim must be ONE atomic step. They used to be two: two
    # people pressing Run inside the same ~millisecond both saw running=False, both
    # called reset(), and the first run's worker was orphaned mid-GPU-call while its
    # cards sat throbbing forever. _CLAIM is released once reset() has taken the slot, or
    # below if the mode checks reject the run.
    with _LOCK:
        if _STATE.get("running") or _CLAIM["held"]:
            log.info("run REFUSED for %s (%s/%s): a run is already in flight (%s)",
                     who, pillar_key, mode, _STATE.get("pillar"))
            return False
        _CLAIM["held"] = True

    def _release() -> None:
        with _LOCK:
            _CLAIM["held"] = False

    if mode == "live" and not live_available(pillar_key):
        _release()
        log.warning("live mode requested for %s but no stages registered", pillar_key)
        return False
    if mode == "replay" and not replay_available(pillar_key):
        _release()
        log.warning("replay requested for %s but no recording exists", pillar_key)
        return False

    # A previous worker can still be alive here -- stop() does not kill it, it only
    # marks the run finished, and a stage mid-flight runs to its next checkpoint. Give
    # it a moment to notice. It cannot corrupt the new run either way: reset() issues a
    # new run id and every mutator drops writes that do not carry it.
    prev = _THREAD
    if prev is not None and prev.is_alive():
        with _LOCK:
            _STATE["stop_requested"] = True
        prev.join(timeout=1.5)
        if prev.is_alive():
            log.info("previous run still winding down; its writes will be ignored")

    rid = reset(pillar_key, mode, stage_keys)
    _release()                     # reset() now holds the slot via running=True
    log.info("run START rid=%s %s/%s by %s stages=%s", rid, pillar_key, mode, who,
             ",".join(stage_keys))
    target = (lambda: _run_live(pillar_key, options or {}, rid, stage_keys)) \
        if mode == "live" \
        else (lambda: _run_replay(pillar_key, stage_keys, rid))

    def _wrapped() -> None:
        try:
            target()
        except Exception as exc:                                  # noqa: BLE001
            log.exception("pillar run crashed")
            _finish(rid, error=str(exc))

    _THREAD = threading.Thread(target=_wrapped, name=f"solution-{pillar_key}-{rid}",
                               daemon=True)
    _THREAD.start()
    return True


def stop(who: str = "?") -> None:
    """Co-operative stop: the loops check between stages (and between replay log lines)
    and wind down. A GPU call already in flight runs to completion -- we never kill a
    thread mid-kernel -- but its writes are dropped once a newer run supersedes it."""
    with _LOCK:
        if not _STATE.get("running"):
            return
        _STATE["stop_requested"] = True
        rid = _STATE.get("run_id")
        log.info("run STOP rid=%s %s by %s", rid, _STATE.get("pillar"), who)
        # The stage caught mid-flight keeps status="running" unless we say otherwise:
        # the worker simply returns at its next checkpoint and never marks it. The card
        # then throbs on screen for the rest of the session, after the presenter has
        # visibly stopped the run. `skipped` with a reason is the house vocabulary for
        # "this stage did not do the full thing, and here is why".
        for st in (_STATE.get("stages") or {}).values():
            if st.get("status") == "running":
                st["status"] = "skipped"
                st["note"] = ("Stopped by user before this stage finished. Work already "
                              "sent to the GPU runs to completion — a thread is never "
                              "killed mid-kernel — but nothing further is reported.")
    _finish(rid, error="Stopped by user.")


def stop_requested() -> bool:
    with _LOCK:
        return bool(_STATE.get("stop_requested"))
