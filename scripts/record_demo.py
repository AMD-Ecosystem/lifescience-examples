#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Record the AMD Life Science demo by driving the real app in a real browser.

WHY
---
The demo workflow was being captured by screen-recording a human clicking through it:
slow, unrepeatable, and it has to be redone from scratch whenever a tab changes. This
drives the live Dash app with Playwright instead, so a recording is a command, not an
afternoon. Every frame is the real app doing real GPU work on the connected node — the
script only supplies the clicks and the on-screen captions.

Each scene produces its own video, so you get one clip per product that can be shown
standalone or cut together. Captions are injected into the page as a banner, so the
footage explains itself without a voice-over (you can still add one).

USAGE
-----
    python scripts/record_demo.py --url http://localhost:8501         # every scene
    python scripts/record_demo.py --only monailabel --only hipcim     # a subset
    python scripts/record_demo.py --list                              # what exists
    python scripts/record_demo.py --headed                            # watch it drive
    python scripts/record_demo.py --out recordings/2026-10-12

Output: <out>/<scene>.webm (+ .mp4 when ffmpeg is present) and <out>/<scene>-NN.png
stills, plus <out>/manifest.json recording what ran, how long each step took, and
whether it passed — so a failed scene is obvious without watching the video.

SETUP (once, wherever you run it — host or container)
    pip install playwright && playwright install chromium

NOTE ON TIMING
    Waits are selector-based, never bare sleeps, because GPU work varies by minutes
    between a cold and a warm bundle. `pause` steps exist only to let a viewer read
    what is on screen.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:
    from playwright.sync_api import TimeoutError as PWTimeout
    from playwright.sync_api import sync_playwright
except ImportError:                                              # pragma: no cover
    # Deferred so --list and --help still work on a machine without the dep.
    PWTimeout = sync_playwright = None

VIEWPORT = {"width": 1920, "height": 1080}

# Generous because a cold run includes model build + MIOpen kernel compilation. These are
# ceilings on a selector wait, not dwell times — a fast run does not sit here.
T_SHORT = 30_000
T_RUN   = 420_000


# ── Scene description ────────────────────────────────────────────────────────

@dataclass
class Scene:
    key: str
    title: str
    steps: list[tuple] = field(default_factory=list)


def _s(*steps) -> list[tuple]:
    return list(steps)


# Step vocabulary:
#   ("tab", label)            click a top-level tab by its visible label
#   ("subtab", label)         click a MONAI subtab by its visible label
#   ("click", selector)       click a CSS selector
#   ("select", sel, label)    choose an option in a Dash dropdown by visible text
#   ("wait", selector, ms)    wait for a selector to be visible
#   ("wait_text", txt, ms)    wait for text to appear anywhere on the page
#   ("wait_gone", txt, ms)    wait for text to DISAPPEAR (proves a stale state cleared)
#   ("caption", text)         replace the on-screen caption banner
#   ("pause", seconds)        dwell so a viewer can read the screen
#   ("scroll", selector)      smooth-scroll a selector into view
#   ("shot", name)            save a still
SCENES: list[Scene] = [
    Scene("hipcim", "hipCIM — GPU whole-slide imaging", _s(
        ("tab", "hipCIM"),
        ("caption", "hipCIM 26.06 — whole-slide transform pipeline on AMD Instinct"),
        ("pause", 3),
        ("shot", "overview"),
        ("caption", "Run the selected transforms on the GPU, timed against CPU"),
        ("click", "#hipcim-run-btn"),
        # #hipcim-results is always in the DOM (it holds the "run to see results"
        # placeholder) and the word "transform" is in the static copy, so both would
        # pass instantly. A Plotly chart inside the results panel exists only after a
        # real run, so that is the honest marker.
        ("wait", "#hipcim-results .js-plotly-plot", T_RUN),
        ("pause", 6),
        ("shot", "results"),
        ("caption", "GPU vs CPU per transform — measured on this slide, not quoted"),
        ("scroll", "#hipcim-results"),
        ("pause", 7),
        ("shot", "comparison"),
    )),

    Scene("monai-training", "MONAI — live training on ROCm", _s(
        ("tab", "MONAI"),
        ("subtab", "Training"),
        ("caption", "MONAI 1.6 — training a 3D UNet on real MSD Spleen CT, live on ROCm"),
        ("pause", 4),
        ("shot", "config"),
        ("click", "#monai-train-start-btn"),
        ("caption", "Training runs on the AMD Instinct GPU — epochs stream in live"),
        ("wait_text", "Epoch", T_SHORT),
        ("pause", 20),
        ("shot", "mid-training"),
        ("wait_text", "Training complete", T_RUN),
        ("caption", "Complete — predictions, Dice curves and timing, all measured"),
        ("pause", 8),
        ("shot", "complete"),
    )),

    Scene("monai-modelzoo", "MONAI Model Zoo — validated bundles", _s(
        ("tab", "MONAI"),
        ("subtab", "Model Zoo (Inference)"),
        ("caption", "MONAI Model Zoo — five validated bundles running on ROCm"),
        ("pause", 4),
        ("shot", "bundles"),
        ("click", "#mz-run-btn"),
        ("caption", "Real bundle inference on the AMD Instinct GPU"),
        ("wait", "#mz-result", T_RUN),
        ("pause", 8),
        ("shot", "result"),
    )),

    Scene("monailabel", "MONAILabel — auto-segmentation", _s(
        ("tab", "MONAILabel"),
        ("caption", "MONAILabel 0.8.5 — the first ROCm-enabled release"),
        # The server takes ~30 s to load its models. Without this the footage opens on
        # "No MONAILabel server connected" and then contradicts itself when the run works.
        ("wait_text", "Connected — MONAILabel", 120_000),
        ("pause", 4),
        ("shot", "connected"),
        ("caption", "Pick a study, a model, and the structure to segment"),
        ("pause", 3),
        ("select", "#monailabel-organ-dd", "Spleen"),
        ("pause", 2),
        ("shot", "configured"),
        ("click", "#monailabel-run-btn"),
        ("caption", "Auto-segmentation runs on the GPU via the connected server"),
        ("wait_text", "Auto-segmentation complete", T_RUN),
        ("pause", 8),
        ("shot", "segmentation"),
        ("caption", "Live ROCm GPU telemetry, read from the serving GPU itself"),
        ("scroll", "#monailabel-gpu-card"),
        ("pause", 7),
        ("shot", "telemetry"),
    )),

    Scene("federated", "Federated learning on ROCm", _s(
        ("tab", "Federated"),
        ("caption", "Federated learning — Flower FedAvg across simulated sites on ROCm"),
        ("pause", 4),
        ("shot", "overview"),
        ("click", "#fed-real-btn"),
        ("caption", "A real FedAvg run — each round trains on the AMD Instinct GPU"),
        # The runner keeps one process-global state, so a previous run's "complete"
        # headline is still on screen and waiting for it would pass without anything
        # having run (#fed-reset-btn only clears the illustrative simulation). Wait for
        # the stale headline to go first — that proves THIS click started a new run —
        # then wait for the new one.
        ("wait_gone", "Real run complete", T_SHORT),
        ("wait_text", "Real run complete", T_RUN),
        ("pause", 10),
        ("shot", "complete"),
    )),
]

CAPTION_JS = """
(text) => {
  let el = document.getElementById('__rec_caption');
  if (!el) {
    el = document.createElement('div');
    el.id = '__rec_caption';
    Object.assign(el.style, {
      position: 'fixed', left: '0', right: '0', bottom: '0', zIndex: '2147483647',
      background: 'linear-gradient(0deg, rgba(9,12,14,0.97), rgba(9,12,14,0.80))',
      color: '#FFFFFF', font: '600 22px/1.45 "Inter",system-ui,sans-serif',
      padding: '18px 36px', borderTop: '3px solid #00C2E1',
      letterSpacing: '0.01em', transition: 'opacity .25s',
    });
    document.body.appendChild(el);
  }
  el.textContent = text;
}
"""


# ── Driving ──────────────────────────────────────────────────────────────────

def _click_tab(page, label: str, timeout: int = T_SHORT) -> None:
    """Dash renders tab labels as plain divs, so match on the visible text.

    Scoped to the tab bar and exact-matched: 'MONAI' would otherwise also match
    'MONAILabel', and the first hit wins.
    """
    bar = page.locator(".amd-tab-bar").first
    bar.get_by_text(label, exact=True).first.click(timeout=timeout)
    page.wait_for_timeout(900)          # let the tab's layout mount


def _click_subtab(page, label: str, timeout: int = T_SHORT) -> None:
    page.locator("#monai-subtabs").get_by_text(label, exact=True).first.click(timeout=timeout)
    page.wait_for_timeout(900)


def _select_dropdown(page, selector: str, label: str, timeout: int = T_SHORT) -> None:
    """Pick an option in a Dash (react-select) dropdown by its visible text."""
    page.locator(selector).click(timeout=timeout)
    page.wait_for_timeout(300)
    page.get_by_text(label, exact=True).last.click(timeout=timeout)
    page.wait_for_timeout(400)


def run_scene(ctx, scene: Scene, url: str, out: Path) -> dict:
    page = ctx.new_page()
    rec = {"scene": scene.key, "title": scene.title, "ok": True,
           "steps": [], "error": None}
    shot_n = 0
    t_scene = time.time()
    try:
        page.goto(url, wait_until="networkidle", timeout=T_SHORT)
        page.wait_for_timeout(1500)
        page.evaluate(CAPTION_JS, scene.title)

        prev_kind = None
        for step in scene.steps:
            kind, *args = step
            t0 = time.time()
            if kind == "tab":
                _click_tab(page, args[0])
            elif kind == "subtab":
                _click_subtab(page, args[0])
            elif kind == "click":
                page.locator(args[0]).first.click(timeout=T_SHORT)
            elif kind == "select":
                _select_dropdown(page, args[0], args[1])
            elif kind == "wait":
                page.locator(args[0]).first.wait_for(state="visible", timeout=args[1])
            elif kind == "wait_text":
                page.get_by_text(args[0], exact=False).first.wait_for(
                    state="visible", timeout=args[1])
            elif kind == "wait_gone":
                page.get_by_text(args[0], exact=False).first.wait_for(
                    state="detached", timeout=args[1])
            elif kind == "caption":
                page.evaluate(CAPTION_JS, args[0])
            elif kind == "pause":
                page.wait_for_timeout(int(args[0] * 1000))
            elif kind == "scroll":
                page.locator(args[0]).first.scroll_into_view_if_needed(timeout=T_SHORT)
                page.wait_for_timeout(900)          # let the smooth scroll settle
            elif kind == "shot":
                shot_n += 1
                page.screenshot(path=str(out / f"{scene.key}-{shot_n:02d}-{args[0]}.png"))
            else:
                raise ValueError(f"unknown step kind {kind!r}")
            elapsed = time.time() - t0
            if kind in ("wait", "wait_text", "wait_gone") and prev_kind == "click" and elapsed < 0.25:
                warn = (f"{kind} {args[0]!r} resolved in {elapsed:.2f}s right after a "
                        "click — the marker was almost certainly already on screen, so "
                        "this scene may have recorded nothing happening")
                rec.setdefault("warnings", []).append(warn)
                print(f"    WARNING: {warn}")
            prev_kind = kind
            rec["steps"].append({"step": kind, "args": [str(a) for a in args],
                                 "secs": round(elapsed, 1)})
            print(f"    {kind:10s} {' '.join(str(a) for a in args)[:54]:54s} "
                  f"{time.time() - t0:6.1f}s")
    except (PWTimeout, Exception) as exc:                        # noqa: BLE001
        rec["ok"] = False
        rec["error"] = f"{type(exc).__name__}: {exc}".split("\n")[0][:300]
        print(f"    FAILED: {rec['error']}")
        try:
            page.screenshot(path=str(out / f"{scene.key}-FAILED.png"))
        except Exception:                                        # noqa: BLE001
            pass

    rec["secs"] = round(time.time() - t_scene, 1)
    video = page.video
    page.close()                                                 # flushes the video file
    if video:
        try:
            dest = out / f"{scene.key}.webm"
            video.save_as(str(dest))
            rec["video"] = dest.name
        except Exception as exc:                                 # noqa: BLE001
            rec["video_error"] = str(exc)[:200]
    return rec


def to_mp4(webm: Path) -> bool:
    """Transcode for sharing. PowerPoint and Teams will not play webm."""
    if not shutil.which("ffmpeg"):
        return False
    mp4 = webm.with_suffix(".mp4")
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm),
         "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)],
        capture_output=True)
    return r.returncode == 0 and mp4.exists()


def _write_index(pub: Path, results: list[dict]) -> None:
    """A plain index page so the recordings can be reviewed without downloading them."""
    rows = []
    for r in results:
        key = r["scene"]
        mp4 = f"{key}.mp4" if (pub / f"{key}.mp4").exists() else None
        webm = f"{key}.webm" if (pub / f"{key}.webm").exists() else None
        src = mp4 or webm
        shots = sorted(p.name for p in pub.glob(f"{key}-*.png"))
        badge = ("#00C2E1" if r["ok"] else "#ED1C24")
        rows.append(f"""
  <section>
    <h2>{r['title']}
      <span style="color:{badge};font-size:.7em">{'PASS' if r['ok'] else 'FAIL'}
      · {r['secs']:.0f}s</span></h2>
    {'<video controls preload="metadata" src="%s"></video>' % src if src else
     '<p>no video</p>'}
    <div class="shots">{''.join(f'<a href="{s}"><img src="{s}" alt="{s}"></a>'
                                for s in shots)}</div>
  </section>""")
    (pub / "index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>AMD Life Science demo — recordings</title>
<style>
 body{{background:#0b0e10;color:#e8eaed;font:15px/1.5 Inter,system-ui,sans-serif;
      margin:0;padding:32px 40px;max-width:1100px}}
 h1{{font-size:1.4rem;margin:0 0 4px}} .sub{{color:#9aa0a6;font-size:.85rem;margin-bottom:28px}}
 h2{{font-size:1rem;margin:0 0 10px;border-top:1px solid #2a2f33;padding-top:22px}}
 video{{width:100%;border:1px solid #2a2f33;border-radius:6px;border-top:3px solid #00C2E1}}
 .shots{{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}}
 .shots img{{height:96px;border:1px solid #2a2f33;border-radius:4px}}
 a{{color:#00C2E1}}
</style>
<h1>AMD Life Science demo — recorded workflows</h1>
<div class="sub">Recorded from the live app by <code>scripts/record_demo.py</code>.
Every frame is real GPU work on this node; click a still to open it full size.</div>
{''.join(rows)}
""")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8501", help="running demo app")
    ap.add_argument("--out", default="recordings", help="output directory")
    ap.add_argument("--only", action="append", default=[],
                    help="scene key to record (repeatable); default is all")
    ap.add_argument("--headed", action="store_true", help="show the browser")
    ap.add_argument("--list", action="store_true", help="list scenes and exit")
    ap.add_argument("--no-mp4", action="store_true", help="keep webm only")
    ap.add_argument("--publish", metavar="DIR", nargs="?", const="assets/recordings",
                    help="also copy the finished videos and stills into the app's assets "
                         "dir so they are reviewable in a browser at "
                         "http://<host>:8501/assets/recordings/<file> "
                         "(default: assets/recordings)")
    args = ap.parse_args()

    if args.list:
        for s in SCENES:
            print(f"  {s.key:16s} {s.title}  ({len(s.steps)} steps)")
        return 0

    if sync_playwright is None:
        print("playwright is not installed:\n"
              "  pip install playwright && playwright install chromium", file=sys.stderr)
        return 3

    scenes = [s for s in SCENES if not args.only or s.key in args.only]
    if not scenes:
        print(f"no scene matches {args.only}; --list to see the keys", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"recording {len(scenes)} scene(s) from {args.url} → {out}/")

    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed,
                                     args=["--force-device-scale-factor=1"])
        for scene in scenes:
            print(f"\n── {scene.key}: {scene.title}")
            # A context per scene so each gets its own video file.
            ctx = browser.new_context(viewport=VIEWPORT,
                                      record_video_dir=str(out / "_raw"),
                                      record_video_size=VIEWPORT)
            try:
                results.append(run_scene(ctx, scene, args.url, out))
            finally:
                ctx.close()
        browser.close()

    shutil.rmtree(out / "_raw", ignore_errors=True)

    if not args.no_mp4:
        for r in results:
            if r.get("video"):
                r["mp4"] = to_mp4(out / r["video"])

    if args.publish:
        pub = Path(args.publish)
        pub.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in sorted(out.iterdir()):
            if f.is_file() and f.suffix in (".mp4", ".webm", ".png", ".json"):
                shutil.copy2(f, pub / f.name)
                copied += 1
        _write_index(pub, results)
        print(f"\npublished {copied} file(s) → {pub}/  "
              f"(browse /assets/recordings/index.html on the running app)")

    (out / "manifest.json").write_text(json.dumps(
        {"url": args.url, "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
         "scenes": results}, indent=2))

    print("\n── summary")
    for r in results:
        warns = r.get("warnings") or []
        status = "PASS" if r["ok"] and not warns else ("WARN" if r["ok"] else "FAIL")
        print(f"  {status}  {r['scene']:16s} {r['secs']:7.1f}s  "
              f"{r.get('video', '(no video)')}"
              + ("" if r["ok"] else f"\n        {r['error']}")
              + "".join(f"\n        ! {w}" for w in warns))
    n_fail = sum(1 for r in results if not r["ok"])
    print(f"\n{len(results) - n_fail}/{len(results)} scenes recorded → {out}/")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
