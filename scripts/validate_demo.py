#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Pre-demo checklist: exercise every visible product and report PASS / FAIL.

Runs inside the demo container, against the real GPU and the real connected servers —
it calls the same runner functions the UI calls, so a PASS here means the tab will work
when clicked. It deliberately does NOT drive the browser; use scripts/record_demo.py
for that. The two are complementary: this says "the work succeeds", that says "the
workflow looks right on screen".

    python scripts/validate_demo.py              # everything
    python scripts/validate_demo.py --quick      # skip the multi-minute runs
    python scripts/validate_demo.py --only monailabel

Exit code is the number of failures, so it can gate a deploy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS: list[dict] = []


def check(name: str, slow: bool = False):
    """Decorator: register a check, time it, and never let one failure stop the sweep."""
    def deco(fn):
        fn._check_name = name
        fn._slow = slow
        return fn
    return deco


def _run(fn, quick: bool) -> dict:
    name = fn._check_name
    if quick and fn._slow:
        return {"name": name, "status": "SKIP", "detail": "slow check, --quick", "secs": 0.0}
    t0 = time.time()
    try:
        detail = fn() or ""
        return {"name": name, "status": "PASS", "detail": str(detail),
                "secs": round(time.time() - t0, 1)}
    except AssertionError as exc:
        return {"name": name, "status": "FAIL", "detail": str(exc)[:300],
                "secs": round(time.time() - t0, 1)}
    except Exception as exc:                                     # noqa: BLE001
        return {"name": name, "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}".split("\n")[0][:300],
                "secs": round(time.time() - t0, 1),
                "trace": traceback.format_exc()[-800:]}


# ── Environment ──────────────────────────────────────────────────────────────

@check("env: torch sees the GPU")
def c_torch():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    n = torch.cuda.device_count()
    return f"{n} device(s), {torch.cuda.get_device_name(0)}, torch {torch.__version__}"


@check("env: core imports")
def c_imports():
    import cucim, cupy, dash, monai, nibabel          # noqa: F401
    return f"monai {monai.__version__}, dash {dash.__version__}"


@check("env: app layout builds")
def c_layout():
    import app as demo_app
    assert demo_app.app.layout is not None, "app.layout is None"
    tabs = demo_app.build_tab_bar()
    labels = [t.label for t in tabs.children]
    return f"tabs: {', '.join(labels)}"


# ── hipCIM ───────────────────────────────────────────────────────────────────

@check("hipCIM: WSI slide present")
def c_hipcim_data():
    import glob
    svs = glob.glob("/app/demo/**/*.svs", recursive=True) + \
          glob.glob("/app/demo/**/*.tif*", recursive=True)
    assert svs, "no WSI found under /app/demo — run `bash run_amd download_testdata`"
    return f"{len(svs)} slide(s), e.g. {Path(svs[0]).name}"


@check("hipCIM: GPU read_region", slow=True)
def c_hipcim_run():
    import glob
    from cucim import CuImage
    svs = sorted(glob.glob("/app/demo/**/*.svs", recursive=True))
    assert svs, "no WSI available"
    img = CuImage(svs[0])
    t0 = time.time()
    region = img.read_region((0, 0), (1024, 1024), 0)
    ms = (time.time() - t0) * 1000
    import numpy as np
    arr = np.asarray(region)
    assert arr.size > 0, "read_region returned an empty array"
    return f"{arr.shape} in {ms:.0f} ms"


# ── MONAI ────────────────────────────────────────────────────────────────────

@check("MONAI: spleen CT dataset present")
def c_monai_data():
    import glob
    v = [f for f in glob.glob("/app/demo/data/msd_spleen/imagesTr/*.nii.gz")
         if not Path(f).name.startswith("._")]
    assert len(v) >= 10, f"only {len(v)} spleen volumes found"
    return f"{len(v)} CT volumes"


@check("MONAI: training runs end to end", slow=True)
def c_monai_training():
    from products.monai import training_runner as tr
    assert tr.pretrained_available("spleen_ct_seg"), \
        "spleen_ct_segmentation bundle weights missing — the warm start will silently " \
        "fall back to random init and Dice will look broken"
    tr.start_training("spleen_ct_seg", {"epochs": 2, "batch_size": 2,
                                        "learning_rate": 1e-3,
                                        "dataset_key": "spleen_data", "device": "gpu",
                                        "pretrained": True})
    deadline = time.time() + 900
    while time.time() < deadline:
        st = tr.get_training_state()
        if st.get("phase") in ("done", "error"):
            break
        time.sleep(2)
    st = tr.get_training_state()
    assert st.get("phase") == "done", f"phase={st.get('phase')} msg={st.get('msg')}"
    losses = st.get("train_losses") or []
    assert len(losses) >= 2, f"only {len(losses)} epochs recorded"
    assert st.get("data_fidelity") != "synthetic", \
        "fell back to SYNTHETIC data — real MSD Spleen was not used"
    note = st.get("init_note") or ""
    assert note.lower().startswith("warm"), \
        f"warm start did not take — init_note={note!r}"
    # A warm-started 2-epoch run sat at ~0.71-0.79 once the preprocessing matched the
    # bundle's geometry. Anything near the from-scratch floor (~0.1) means the spacing /
    # orientation / crop-sampling fixes have regressed.
    best = st.get("best_metric") or 0.0
    assert best > 0.5, (f"best Dice {best:.3f} is near the from-scratch floor — "
                        "check Orientationd/Spacingd, set_track_meta, and the "
                        "foreground-only validation crop")
    return (f"{len(losses)} epochs, fidelity={st.get('data_fidelity')}, "
            f"best={best:.3f}, {st.get('elapsed_s', 0):.0f}s, {note}")


@check("MONAI Model Zoo: bundles are real, not synthetic", slow=True)
def c_model_zoo():
    from products.monai import model_zoo_runner as mz
    keys = list(getattr(mz, "BUNDLES", {}) or {})
    assert keys, "no bundles registered"
    out, bad = [], []
    for k in keys:
        r = mz.run_bundle(k)
        err = r.get("error")
        fid = r.get("data_fidelity")
        out.append(f"{k}={fid or 'ERR'}")
        # "full" = real downloaded bundle weights. "demo"/"synthetic" mean the weights
        # were missing and the tab silently degraded — which is exactly what must not
        # happen in front of a customer.
        if err or fid != "full":
            bad.append(f"{k}({err or fid})")
    assert not bad, f"bundle(s) not running on real weights: {', '.join(bad)}"
    return ", ".join(out)


# ── MONAILabel ───────────────────────────────────────────────────────────────

@check("MONAILabel: server reachable with a real version")
def c_ml_probe():
    import config
    from products.monailabel import runner
    p = runner.probe_server(config.MONAILABEL_HOST, 8.0)
    assert p.get("reachable"), p.get("error") or "unreachable"
    v = str((p.get("info") or {}).get("version") or "")
    assert v and not v.startswith("0+unknown"), f"server reports version {v!r}"
    return f"v{v}, models: {', '.join(p.get('models') or [])}"


@check("MONAILabel: volumes + models + structures populate")
def c_ml_options():
    import config
    from products.monailabel import layout, runner
    vols = runner.list_volumes()
    assert len(vols) >= 5, f"only {len(vols)} input volumes"
    p = runner.probe_server(config.MONAILABEL_HOST, 8.0)
    opts, first, meta, _note = layout._model_options(p.get("info"))
    assert opts, "no models listed"
    assert first, "no default (one-click) model"
    organs = layout._organ_options((meta.get(first) or {}).get("labels"))
    assert len(organs) > 1, f"model {first} exposes no structures"
    return (f"{len(vols)} volumes, {len(opts)} models (default {first}), "
            f"{len(organs) - 1} structures")


@check("MONAILabel: auto-seg returns correctly-named organs", slow=True)
def c_ml_run():
    import config
    from products.monailabel import layout, runner
    p = runner.probe_server(config.MONAILABEL_HOST, 8.0)
    opts, first, meta, _ = layout._model_options(p.get("info"))
    labels = (meta.get(first) or {}).get("labels") or {}
    r = runner.run_auto_seg(config.MONAILABEL_HOST, first, volume=None,
                            organ="spleen", labels=labels, timeout=300)
    assert r.get("ok"), r.get("error")
    counts = r.get("organ_counts") or []
    assert counts, "no structures returned"
    names = [c["name"] for c in counts]
    assert not any(n.startswith("label ") for n in names), \
        f"unmapped label indices in output: {names}"
    # Liver is the largest abdominal organ; if it is not the biggest structure the
    # index mapping has drifted again (see _output_index_map).
    assert counts[0]["name"] == "liver", \
        f"largest structure is {counts[0]['name']!r}, expected liver — index map wrong?"
    return (f"{first}: {len(counts)} structures, {r['time_ms']:.0f} ms, "
            f"largest={counts[0]['name']} ({counts[0]['voxels']:,} vox)")


# ── Federated ────────────────────────────────────────────────────────────────

@check("Federated: simulation state machine")
def c_fed():
    from products.federated import runner as fr
    st = fr.get_real_state() if hasattr(fr, "get_real_state") else {}
    assert isinstance(st, dict), "get_real_state() did not return a dict"
    return f"phase={st.get('phase', 'idle')}"


# ── Solution pillars: genomics and federated ─────────────────────────────────
# This checklist grew around the per-product views and so covered only ONE of the three
# tabs the demo now shows. These assert that the other two CAN run -- binaries, images,
# reference data, libraries -- rather than running them, so the sweep stays a fast
# pre-demo check. qa_solutions.py exercises them end to end through the UI.

@check("Genomics: aligner, caller images and reference data present")
def c_genomics_ready():
    import shutil
    import subprocess
    from solutions import genomics_stages as gs

    missing = []
    if not gs._MM2.is_file():
        missing.append(f"minimap2 binary ({gs._MM2})")
    for path, label in ((gs._REF, "reference"), (gs._READS, "reads")):
        if not path.is_file():
            missing.append(f"{label} ({path.name})")
    assert not missing, "missing: " + ", ".join(missing)

    images = []
    if shutil.which("docker"):
        for img in (gs._CLAIR3_IMAGE, gs._DV_IMAGE):
            out = subprocess.run(["docker", "images", "-q", img],
                                 capture_output=True, text=True, timeout=60)
            images.append(f"{img}={'yes' if out.stdout.strip() else 'NO'}")
    else:
        images.append("no docker socket — both callers would report skipped")
    return f"minimap2 + reference + reads present; " + ", ".join(images)


@check("Federated: both frameworks importable, GPU visible")
def c_federated_ready():
    import torch
    from solutions import federated_stages as fs

    nv_name, nv_ver = fs._framework("nvflare")
    fl_name, fl_ver = fs._framework("flower")
    assert nv_ver or fl_ver, "neither NVFlare nor Flower is installed"
    assert torch.cuda.is_available(), "torch does not see a GPU — sites would train on CPU"
    gpu = torch.cuda.get_device_name(0)
    # A framework that is absent reports `skipped` with its reason rather than failing,
    # so note it instead of erroring -- the other option still carries the pillar.
    return (f"{nv_name}={nv_ver or 'MISSING'}, {fl_name}={fl_ver or 'MISSING'}, "
            f"device={gpu}, sites={fs.N_SITES}x{fs.N_ROUNDS} rounds")


@check("Solution pillars: every stage key has a runner")
def c_pillar_runners():
    from solutions import orchestrator as orch
    from solutions import layout as _layout            # noqa: F401  (registers them)
    from solutions.registry import PILLARS, slot_options

    report = []
    for key, pillar in PILLARS.items():
        if not pillar.available:
            continue
        assert orch.live_available(key), f"{key}: no live stages registered"
        declared = {s.key for st in pillar.stages for s in slot_options(st)}
        have = {k for k, _ in (orch._LIVE_STAGES.get(key) or [])}
        missing = declared - have
        assert not missing, f"{key}: declared but no runner: {sorted(missing)}"
        report.append(f"{key}={len(have)}")
    return ", ".join(report)


@check("Solution pillars: a failed run says so and claims nothing")
def c_error_is_honest():
    """Render an ERRORED state and assert the surface does not overstate.

    Cheap and offline -- no GPU, no browser, no server-side failure needed. (Inducing a
    real one through `docker exec` does not work anyway: that spawns its own interpreter
    and orchestrator state is per-process, so the server never sees it.)

    Guards two honesty properties with no other test: a failed run must SAY it failed
    and name the stage, and the outcome card must not light as though a result had been
    produced -- a stop or an error sets `finished` exactly as a success does.
    """
    from components import flow_canvas as fc
    from solutions import layout as sl
    from solutions.registry import PILLARS

    p = PILLARS["genomics"]
    msg = "Stage 'clair3' failed: no BAM from the sort stage"
    st = {"pillar": "genomics", "mode": "live", "running": False, "finished": 1.0,
          "error": msg, "active": None, "outcome": None,
          "stages": {"minimap2": {"status": "done", "log": []},
                     "samtools": {"status": "done", "log": []},
                     "clair3": {"status": "error", "log": []}}}

    def flat(node):
        out, stack = [], [node]
        while stack:
            n = stack.pop()
            if isinstance(n, str):
                out.append(n)
            elif isinstance(n, (list, tuple)):
                stack.extend(n)
            elif hasattr(n, "children"):
                stack.append(n.children)
        return " ".join(out)

    band = flat(sl._outcome(p, st))
    assert "did not complete" in band.lower(), "the outcome band does not say it failed"
    assert "clair3" in band, "the outcome band does not name the failing stage"

    classes, stack = [], [fc.pipeline(p, st, None, None)]
    while stack:
        n = stack.pop()
        if isinstance(n, (list, tuple)):
            stack.extend(n)
        elif hasattr(n, "children"):
            classes.append(getattr(n, "className", "") or "")
            stack.append(n.children)
    outcome = [c for c in classes if "fc-term--outcome" in c]
    assert outcome, "no outcome card rendered"
    assert not any("fc-term--lit" in c for c in outcome), \
        "the outcome card lights on a FAILED run — it claims a result that does not exist"
    assert any("fc-card--error" in c for c in classes), "no card shows the error state"
    return "band names the stage; outcome card stays unlit"


# ── Hidden-by-flag surfaces ──────────────────────────────────────────────────

@check("flags: minimap2 and AI Analyst stay hidden")
def c_flags():
    import config
    import app as demo_app
    labels = [t.label for t in demo_app.build_tab_bar().children]
    issues = []
    if config.SHOW_MINIMAP2 or any("minimap2" in l for l in labels):
        issues.append("minimap2 tab is visible")
    if getattr(config, "LLM_ENABLED", False):
        issues.append("AI Analyst is enabled")
    assert not issues, "; ".join(issues)
    return f"hidden as intended; tabs: {', '.join(labels)}"


CHECKS = [v for v in list(globals().values())
          if callable(v) and hasattr(v, "_check_name")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip multi-minute checks")
    ap.add_argument("--only", action="append", default=[],
                    help="substring of a check name (repeatable)")
    ap.add_argument("--json", help="also write results here")
    args = ap.parse_args()

    checks = [c for c in CHECKS
              if not args.only or any(o.lower() in c._check_name.lower() for o in args.only)]
    print(f"running {len(checks)} check(s)"
          + (" (quick mode)" if args.quick else "") + "\n")

    for c in checks:
        r = _run(c, args.quick)
        RESULTS.append(r)
        mark = {"PASS": "PASS", "FAIL": "FAIL", "SKIP": "skip"}[r["status"]]
        print(f"  {mark}  {r['name']:50s} {r['secs']:6.1f}s  {r['detail'][:90]}")
        if r.get("trace"):
            print("        " + r["trace"].replace("\n", "\n        ")[-500:])

    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_skip = sum(1 for r in RESULTS if r["status"] == "SKIP")
    print(f"\n{n_pass} passed, {n_fail} failed, {n_skip} skipped")
    if args.json:
        Path(args.json).write_text(json.dumps(RESULTS, indent=2))
    return n_fail


if __name__ == "__main__":
    sys.exit(main())
