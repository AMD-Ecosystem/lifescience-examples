#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
The interactive controls a presenter actually touches. Run ON THE NODE:

    docker exec rocmls-demo python3 -u /app/scripts/qa_controls.py

`qa_solutions.py` drives the happy path: press Run, watch it finish. It never presses
Stop, never opens a Deep dive, and never switches pillar mid-run -- all of which a
presenter will do live, and none of which anything has exercised.

  1. STOP mid-run. The run must actually stop, and the controls must come back. "Stop
     stayed active forever" has been a real defect on this surface before.
  2. DEEP DIVE and back. The per-product views are still registered and reachable from
     a card's drill-down; a dead button in front of an audience is worse than no button.
  3. SWITCHING PILLAR MID-RUN. The tab must render, and must not show another pillar's
     state as if it were its own.

Exits non-zero on failure.
"""

from __future__ import annotations

import asyncio
import sys

from playwright.async_api import async_playwright

URL = "http://localhost:8501"
FAILS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


async def goto_pillar(pg, name: str) -> None:
    for t in await pg.query_selector_all(".sol-tab, .tab, [role=tab]"):
        if name.lower() in ((await t.inner_text()) or "").lower():
            await t.click()
            break
    await pg.wait_for_timeout(2500)


async def click_text(pg, text: str, selector: str = "button") -> bool:
    for el in await pg.query_selector_all(selector):
        if text.lower() in ((await el.inner_text()) or "").lower():
            await el.click(force=True)
            return True
    return False


async def btn_state(pg) -> dict:
    return await pg.evaluate("""() => {
        const g = id => { const e = document.getElementById(id);
                          return e ? !e.disabled : null; };
        return {run: g('sol-run-live'), replay: g('sol-run-replay'), stop: g('sol-stop')};
    }""")


async def test_stop(pg) -> None:
    print("\n=== Stop mid-run (Genomics, live) ===")
    await goto_pillar(pg, "Genomics")
    assert await click_text(pg, "Run (GPU)"), "no Run button"
    await pg.wait_for_timeout(6000)                     # let it get going
    during = await btn_state(pg)
    check(during.get("stop") is True, "Stop is enabled while running", str(during))

    assert await click_text(pg, "Stop"), "no Stop button"
    # Give the orchestrator a few poll periods to wind the run down.
    settled = None
    for _ in range(25):
        await pg.wait_for_timeout(1000)
        settled = await btn_state(pg)
        if settled.get("stop") is False:
            break
    check(settled and settled.get("stop") is False,
          "Stop disables itself after stopping", str(settled))
    check(settled and settled.get("run") is True,
          "Run is re-enabled after a stop", str(settled))

    running_cards = await pg.evaluate(
        """() => document.querySelectorAll('.fc-card--running').length""")
    check(running_cards == 0, "no card is left throbbing after a stop",
          f"{running_cards} running")

    # The outcome card must NOT light on a stopped run. A stop sets `finished` just as a
    # success does, so lighting on `finished` alone told the audience a result had been
    # produced when the presenter had just cancelled the run and nothing was written.
    lit = await pg.evaluate("""() => {
        const t = Array.from(document.querySelectorAll('.fc-term'))
            .find(e => (e.innerText || '').includes('OUTCOME'));
        return t ? t.className.includes('fc-term--lit') : null;
    }""")
    check(lit is False, "the outcome card does NOT light after a stop",
          f"lit={lit}")


async def test_deep_dive(pg) -> None:
    print("\n=== Deep dive and back (Imaging) ===")
    await goto_pillar(pg, "Imaging")
    before = await pg.evaluate(
        """() => {const e=document.getElementById('sol-body');
                  return e ? e.innerHTML.length : -1;}""")
    opened = await click_text(pg, "Deep dive")
    if not opened:
        check(False, "a Deep dive button exists", "none found on the drill-down")
        return
    await pg.wait_for_timeout(4000)
    after = await pg.evaluate(
        """() => {const e=document.getElementById('sol-body');
                  return e ? e.innerHTML.length : -1;}""")
    check(after != before and after > 500, "Deep dive opens a different view",
          f"body {before} -> {after}")

    back = await click_text(pg, "back") or await click_text(pg, "←")
    await pg.wait_for_timeout(3000)
    restored = await pg.evaluate(
        """() => !!document.querySelector('.fc-pipeline')""")
    check(restored, "the chain comes back from a Deep dive",
          "found the pipeline again" if restored else f"back-button found={back}")


async def test_tab_switch_midrun(pg) -> None:
    print("\n=== Switching pillar mid-run ===")
    await goto_pillar(pg, "Federated")
    assert await click_text(pg, "Run (GPU)"), "no Run button"
    await pg.wait_for_timeout(4000)
    await goto_pillar(pg, "Genomics")
    await pg.wait_for_timeout(2500)

    state = await pg.evaluate("""() => {
        const cards = Array.from(document.querySelectorAll('.fc-card'))
            .map(c => (c.innerText || '').split('\\n')[0].trim());
        return {cards, hasPipeline: !!document.querySelector('.fc-pipeline')};
    }""")
    check(state["hasPipeline"], "the switched-to pillar still renders its chain")
    # Genomics must not be showing federated's stages.
    bleed = [c for c in state["cards"]
             if any(x in c for x in ("Local training", "NVFlare", "Global evaluation"))]
    check(not bleed, "no other pillar's stages bleed into this one",
          f"found {bleed}" if bleed else "clean")

    await goto_pillar(pg, "Federated")
    await pg.wait_for_timeout(2000)
    back = await pg.evaluate("""() => !!document.querySelector('.fc-pipeline')""")
    check(back, "returning to the running pillar still renders")


async def main() -> int:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1600, "height": 1100})
        await pg.goto(URL, wait_until="networkidle")
        await test_stop(pg)
        await test_deep_dive(pg)
        await test_tab_switch_midrun(pg)
        await b.close()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S): " + "; ".join(FAILS))
        return 1
    print("all control checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
