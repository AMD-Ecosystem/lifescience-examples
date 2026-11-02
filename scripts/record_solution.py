#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Record a short solution-pillar walkthrough from the REAL app in a real browser.

One video per solution vertical, ~1-2 minutes each, in the order a presenter would
narrate it:

  1. The frame      hero, the problem, the chain at rest.
  2. The run        click Run and follow the work: as each card becomes active the
                    cursor rests on it so its hover detail is on screen while it is
                    the one doing something.
  3. The detail     click each card in turn so the lower pane visibly changes, ending
                    on the outcome.

    docker exec rocmls-demo python3 -u /app/scripts/record_solution.py --publish

RUN IT ON THE NODE, NOT OVER THE NETWORK. Round trips from a laptop to a demo node are
~425 ms, which makes the capture stutter and the paced run look broken. Inside the
container the app is localhost and the video is smooth.

Needs playwright + chromium + ffmpeg in the container; a freshly built image has none of
them (see the node notes). Always run with `python3 -u` — buffered output looks exactly
like a hang on a multi-minute capture.

Two things are deliberately NOT hardcoded, because hardcoding them is what made the
previous version imaging-only:

  * The stage list is read from the DOM after the tab is open, so a pillar whose slot
    carries a variant (Clair3 vs DeepVariant, NVFlare vs Flower) records whichever one
    is actually selected rather than whichever one was true when this was written.
  * The caption text comes from the pillar registry — the same strings the page itself
    renders. There is no second copy of the marketing claims in this file to drift.

Default mode is `replay`: a canned demo wants a deterministic length and an identical
result every take, and replay is labelled REPLAY on screen throughout, so it never
passes a cached run off as a live one. Use `--mode live` to record real GPU work.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

VIEWPORT = {"width": 1680, "height": 1050}
DEFAULT_URL = "http://localhost:8501/"

#: Seconds. Multiplied by --pace, so the whole video can be tightened or loosened
#: without touching any individual wait.
HOLD_TITLE    = 3.0
HOLD_CLAIM    = 3.4
HOLD_PRE_RUN  = 1.5
HOLD_HOVER    = 2.2
HOLD_DONE     = 2.5
HOLD_DRILL    = 3.0
HOLD_OUTCOME  = 3.6
HOLD_ENV      = 3.4


# ─────────────────────────────────────────────────────────────────────────────
# Caption banner — burned into the DOM so the footage explains itself
# ─────────────────────────────────────────────────────────────────────────────

_CAPTION_JS = """
(text) => {
  let el = document.getElementById('__rec_caption');
  if (!el) {
    el = document.createElement('div');
    el.id = '__rec_caption';
    el.style.cssText = [
      'position:fixed', 'left:0', 'right:0', 'bottom:0', 'z-index:99999',
      'background:linear-gradient(0deg,rgba(0,0,0,.92),rgba(0,0,0,.72))',
      'color:#fff', 'font:600 19px/1.45 Inter,Helvetica Neue,Arial,sans-serif',
      'padding:15px 30px', 'borderTop:2px solid #00C2E1',
      'border-top:2px solid #00C2E1', 'letter-spacing:.01em',
      'transition:opacity .25s', 'pointer-events:none',
    ].join(';');
    document.body.appendChild(el);
  }
  el.textContent = text || '';
  el.style.opacity = text ? '1' : '0';
}
"""

#: Every .fc-card carries its stage key inside its Dash pattern-matching id.
_STAGE_KEYS_JS = """
()=>[...document.querySelectorAll('.fc-card')].map(e=>{
  const m = /"stage":"([^"]+)"/.exec(e.id || '');
  return m ? m[1] : null;
}).filter(Boolean)
"""

_STATUS_JS = """
()=>[...document.querySelectorAll('.fc-card')].map(e=>
  e.className.includes('--running')?'R':
  e.className.includes('--done')?'D':
  e.className.includes('--skipped')?'S':
  e.className.includes('--error')?'E':'.')
"""


def caption(page, text: str) -> None:
    page.evaluate(_CAPTION_JS, text)


def _card(page, stage: str):
    return page.locator(f'[id*=\'"stage":"{stage}"\']').first


def _stage_keys(page) -> list[str]:
    return page.evaluate(_STAGE_KEYS_JS)


def _statuses(page) -> list[str]:
    return page.evaluate(_STATUS_JS)


def _slug(text: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", text.lower())).strip("-")


# ─────────────────────────────────────────────────────────────────────────────
# The walkthrough
# ─────────────────────────────────────────────────────────────────────────────

def _focus_env(page, hold, caption, step) -> None:
    """Rest on the sidebar Environment card so the real software stack is readable.

    The versions on screen (ROCm, PyTorch, hipCIM, MONAI, CuPy) are read from the
    running process, so this is the one shot that shows what actually produced the
    numbers rather than asserting it in a caption.
    """
    try:
        title = page.locator("div.sidebar-card-title", has_text="Environment").first
        card = title.locator("xpath=..")
        card.scroll_into_view_if_needed(timeout=5000)
        page.wait_for_timeout(500)
        card.hover(timeout=4000)
        caption(page, "The stack this ran on — read live from the running process")
        step("env_focus", text=" ".join((card.inner_text() or "").split())[:160])
        hold(HOLD_ENV)
        page.mouse.move(840, 240)
    except Exception as exc:                                       # noqa: BLE001
        step("env_focus_failed", error=str(exc)[:120])


def record(page, url: str, pillar, mode: str, pace: float, steps: list,
           presenter: bool = True) -> None:
    """Record one pillar. `pillar` is a registry Pillar; captions come from it."""

    def step(name: str, **extra):
        steps.append({"pillar": pillar.key, "step": name,
                      "t": round(time.time() - t0, 2), **extra})

    def hold(seconds: float):
        page.wait_for_timeout(int(seconds * pace * 1000))

    t0 = time.time()
    page.goto(url, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_selector(".sol-hero-title", timeout=60_000)
    page.wait_for_timeout(2000)

    # ── Open this pillar's tab ──────────────────────────────────────────────
    # Tabs are labelled with the pillar title, so match on that rather than on a
    # position that changes when the tab order changes.
    tab = page.locator(".custom-tab", has_text=pillar.title).first
    try:
        tab.click(timeout=15_000)
    except Exception:                                              # noqa: BLE001
        # Already selected, or the bar renders it differently — carry on and let the
        # hero-title assertion below decide whether we are actually on the right page.
        pass
    page.wait_for_timeout(1800)

    shown = (page.inner_text(".sol-hero-title") or "").strip()
    if pillar.title.lower() not in shown.lower():
        raise RuntimeError(f"wanted pillar {pillar.title!r}, page shows {shown!r}")
    step("tab_open", title=shown)

    # ── Presenter mode ──────────────────────────────────────────────────────
    # Hides the internal build badge and other technical chrome and enlarges the
    # hero copy — which is what a recorded walkthrough wants. It deliberately does
    # NOT hide the sidebar Environment card, so the software stack is still on
    # screen for the focus beat below.
    if presenter:
        try:
            btn = page.locator("#presenter-toggle")
            if "Off" in (btn.inner_text() or ""):
                btn.click(timeout=8000)
                page.wait_for_timeout(900)
            step("presenter_mode", label=btn.inner_text().strip())
        except Exception as exc:                                   # noqa: BLE001
            step("presenter_mode_failed", error=str(exc)[:120])

    # Everything above this line is setup the viewer must never see: the page loads
    # on the DEFAULT pillar, so a genomics or federated take opens on the imaging
    # tab, and presenter mode is toggled a beat later. Both were visible in the cut
    # (an imaging flash after the chapter card, and the toggle flipping mid-scene).
    # Mark the moment the pillar is actually presentable; the assembler trims to it.
    step("ready")

    # ── Act 1: the frame ────────────────────────────────────────────────────
    caption(page, f"AMD Life Science — {pillar.title}")
    hold(HOLD_TITLE)
    caption(page, pillar.subtitle)
    hold(HOLD_CLAIM)
    step("framed")

    stages = _stage_keys(page)
    if not stages:
        raise RuntimeError("no .fc-card stages found on the canvas")
    step("stages", stages=stages)

    # ── Act 2: the run, following the active card ───────────────────────────
    btn = "#sol-run-live" if mode == "live" else "#sol-run-replay"
    caption(page, "Running it now on the GPU in this machine"
                  if mode == "live" else "Replaying a run measured on this machine")
    hold(HOLD_PRE_RUN)
    page.click(btn)
    step("run_clicked", mode=mode)

    seen: set[str] = set()
    deadline = time.time() + 420
    while time.time() < deadline:
        st = _statuses(page)
        if len(st) != len(stages):
            page.wait_for_timeout(200)
            continue
        # Rest on whichever card is working, so its hover detail is up while it runs.
        for i, s in enumerate(st):
            if s == "R" and stages[i] not in seen:
                seen.add(stages[i])
                try:
                    _card(page, stages[i]).hover(timeout=4000)
                except Exception:                                  # noqa: BLE001
                    break
                caption(page, f"Stage {i + 1} of {len(stages)} — hover shows what this "
                              f"component does and what it hands on")
                step("hover_running", stage=stages[i])
                hold(HOLD_HOVER)
                page.mouse.move(840, 240)                          # release the tip
                break
        if st.count("D") + st.count("S") + st.count("E") == len(stages):
            break
        page.wait_for_timeout(250)

    page.wait_for_timeout(1200)
    caption(page, "Done — each card reports the time it actually measured")
    step("run_complete", statuses="".join(_statuses(page)))
    hold(HOLD_DONE)

    # ── Act 3: click each card, lower pane follows ──────────────────────────
    caption(page, "Click any card and the panel below switches to that component")
    hold(2.0)
    for i, key in enumerate(stages):
        try:
            _card(page, key).click(timeout=5000)
        except Exception:                                          # noqa: BLE001
            continue
        page.wait_for_timeout(1100)
        try:
            title = page.inner_text(".sol-drill-title").strip()
        except Exception:                                          # noqa: BLE001
            title = key
        caption(page, f"{title} — what happens here, what goes in and out, "
                      f"and its own live output")
        step("drill", stage=key, title=title)
        page.evaluate("()=>document.querySelector('.sol-drill')"
                      "?.scrollIntoView({behavior:'smooth',block:'center'})")
        hold(HOLD_DRILL)
        page.evaluate("()=>window.scrollTo({top:0,behavior:'smooth'})")
        page.wait_for_timeout(700)

    # ── The stack it ran on ─────────────────────────────────────────────────
    _focus_env(page, hold, caption, step)

    # ── Close on the outcome ────────────────────────────────────────────────
    page.evaluate("()=>document.querySelector('.sol-outcome')"
                  "?.scrollIntoView({behavior:'smooth',block:'center'})")
    caption(page, f"The outcome: {pillar.outcome_title}")
    step("outcome", outcome=pillar.outcome_title)
    hold(HOLD_OUTCOME)
    caption(page, "")
    page.wait_for_timeout(800)


# ─────────────────────────────────────────────────────────────────────────────

def to_mp4(webm: Path) -> Path | None:
    """webm -> mp4. Teams and PowerPoint will not play webm."""
    if not shutil.which("ffmpeg"):
        return None
    mp4 = webm.with_suffix(".mp4")
    cmd = ["ffmpeg", "-y", "-i", str(webm), "-c:v", "libx264", "-preset", "medium",
           "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return mp4 if r.returncode == 0 and mp4.exists() else None


def _index_html(entries: list[dict], recorded: str) -> str:
    blocks = "\n".join(
        f"""<section style="margin:0 0 42px">
<h2 style="font-size:1.15rem;margin:0 0 4px">{e['title']}</h2>
<p style="color:#9e9e9e;font-size:.82rem;margin:0 0 10px">
mode: {e['mode']} · {e['duration_s']} s · stages: {', '.join(e['stages'])}</p>
<video src="{e['file']}" controls style="width:100%;border:1px solid #333;border-radius:6px"></video>
</section>"""
        for e in entries
    )
    return f"""<!doctype html><meta charset=utf-8>
<title>AMD Life Science — solution walkthroughs</title>
<body style="margin:0;background:#111;color:#eee;font-family:Inter,Arial,sans-serif">
<div style="max-width:1200px;margin:0 auto;padding:28px">
<h1 style="font-size:1.4rem;border-bottom:2px solid #00C2E1;padding-bottom:10px">
AMD Life Science — solution walkthroughs</h1>
<p style="color:#9e9e9e;font-size:.85rem">recorded {recorded}</p>
{blocks}
</div></body>"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--pillar", default="all",
                    help="pillar key(s): imaging|genomics|federated, comma-separated, or "
                         "'all' (default). Append ':live' or ':replay' to one to override "
                         "--mode for it, e.g. 'imaging:live,genomics:replay,federated:replay'")
    ap.add_argument("--mode", choices=("live", "replay"), default="replay",
                    help="replay = deterministic canned take (default, labelled REPLAY "
                         "on screen); live = real GPU run")
    ap.add_argument("--no-presenter", action="store_true",
                    help="record with presenter mode OFF (default is ON: hides the "
                         "internal build badge and enlarges hero copy)")
    ap.add_argument("--pace", type=float, default=1.0,
                    help="multiplier on every hold; <1 tightens the cut")
    ap.add_argument("--out", default="/app/recordings/solution",
                    help="output directory")
    ap.add_argument("--publish", action="store_true",
                    help="copy into assets/recordings/ so it is reviewable at "
                         "http://<node>:8501/assets/recordings/")
    args = ap.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright missing. In the container:\n"
              "  pip install playwright && playwright install --with-deps chromium",
              file=sys.stderr)
        return 2

    # The registry lives at the repo root; make the import work whether this is invoked as
    # `python scripts/record_solution.py` (scripts/ on the path, root not) or `-m`.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from solutions.registry import PILLARS, ordered_pillars
    except ImportError as exc:
        print(f"cannot import the pillar registry ({exc}). Run this from the repo root "
              f"(e.g. /app inside the container).", file=sys.stderr)
        return 2

    # A pillar may carry a per-pillar mode as "key:mode" (e.g. imaging:live), which
    # overrides --mode for that one. This is why the batch can mix a live imaging run
    # (its replay seed has no segmentation overlay) with replay genomics/federated (whose
    # frozen assets are intact) in a single invocation and one merged index.
    def _parse(token: str) -> tuple[str, str]:
        if ":" in token:
            k, m = token.split(":", 1)
            return k.strip(), m.strip()
        return token.strip(), args.mode

    if args.pillar.strip().lower() == "all":
        wanted = [(p.key, args.mode) for p in ordered_pillars()]
    else:
        wanted = [_parse(t) for t in args.pillar.split(",") if t.strip()]
    unknown = [k for k, _ in wanted if k not in PILLARS]
    bad_mode = [m for _, m in wanted if m not in ("live", "replay")]
    if unknown:
        print(f"unknown pillar(s): {', '.join(unknown)}. "
              f"known: {', '.join(PILLARS)}", file=sys.stderr)
        return 2
    if bad_mode:
        print(f"bad mode(s): {', '.join(bad_mode)}. use live or replay", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    all_steps: list = []
    all_errors: list = []

    for key, mode in wanted:
        pillar = PILLARS[key]
        print(f"\n=== {pillar.title} ({key}, {mode}) ===", flush=True)
        raw = out / "_raw" / key
        if raw.exists():
            shutil.rmtree(raw)
        raw.mkdir(parents=True, exist_ok=True)
        steps: list = []
        errors: list = []
        t_start = time.time()
        failed = None

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(viewport=VIEWPORT, record_video_dir=str(raw),
                                      record_video_size=VIEWPORT)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            try:
                record(page, args.url, pillar, mode, args.pace, steps,
                       presenter=not args.no_presenter)
            except Exception as exc:                               # noqa: BLE001
                failed = str(exc)
                print(f"  FAILED: {exc}", file=sys.stderr)
            finally:
                page.close()
                ctx.close()
                browser.close()

        vids = sorted(raw.glob("*.webm"))
        if not vids:
            print(f"  no video produced for {key}", file=sys.stderr)
            continue
        webm = out / f"{_slug(pillar.title)}.webm"
        shutil.move(str(vids[-1]), webm)
        mp4 = to_mp4(webm)
        dur = round(time.time() - t_start, 1)
        stages = next((s["stages"] for s in steps if s["step"] == "stages"), [])

        entries.append({
            "pillar": key,
            "title": pillar.title,
            "mode": mode,
            "duration_s": dur,
            "stages": stages,
            "file": (mp4 or webm).name,
            "webm": webm.name,
            "mp4": mp4.name if mp4 else None,
            "failed": failed,
            "page_errors": errors,
        })
        all_steps += steps
        all_errors += errors
        size = (mp4 or webm).stat().st_size / 1e6
        print(f"  {(mp4 or webm).name}  {dur:.0f}s  {size:.1f} MB  "
              f"stages={','.join(stages) or '?'}"
              f"{'  [FAILED]' if failed else ''}")

    if not entries:
        print("nothing recorded", file=sys.stderr)
        return 1

    recorded = time.strftime("%Y-%m-%d %H:%M:%S")
    # Per-pillar mode lives on each entry; the top level records only the default, since
    # the batch can mix modes.
    manifest = {"recorded": recorded, "default_mode": args.mode, "pace": args.pace,
                "pillars": entries, "steps": all_steps}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n{len(entries)} video(s) in {out}")
    for e in entries:
        flag = "FAILED" if e["failed"] else "ok"
        print(f"  {flag:6} {e['duration_s']:>5.0f}s  {e['title']}")
    if all_errors:
        print(f"page errors: {len(all_errors)}")

    if args.publish:
        pub = Path("/app/assets/recordings")
        pub.mkdir(parents=True, exist_ok=True)
        for e in entries:
            for name in (e["webm"], e["mp4"]):
                if name and (out / name).exists():
                    shutil.copy2(out / name, pub / name)
        shutil.copy2(out / "manifest.json", pub / "solution-manifest.json")
        (pub / "index.html").write_text(_index_html(entries, recorded))
        print(f"published → http://<node>:8501/assets/recordings/index.html")

    return 1 if any(e["failed"] for e in entries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
