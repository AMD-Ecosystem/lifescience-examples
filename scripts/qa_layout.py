#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Layout budget check for the solution surface. Run ON THE NODE, in the demo container:

    docker exec rocmls-demo python3 -u /app/scripts/qa_layout.py

Two constraints, both silently breakable by adding anything to a card:

  1. NO HORIZONTAL SCROLL. The whole chain -- input, every stage, the outcome -- has to
     fit the viewport. A card that grows pushes the outcome off-screen, and the one
     thing the audience must see is the end of the pipeline.
  2. THE CANVAS ENDS ABOVE THE FOLD. The chain is the first thing a viewer looks at; if
     it runs under the fold they scroll past the hero to find it, or worse, do not
     realise there is more chain to the right.

Slot dropdowns and sparklines have both been added to cards since the budget was last
measured, which is exactly the kind of change that eats it.

Captures a full-page screenshot per pillar alongside the numbers, because a measurement
that passes can still look wrong.
"""

from __future__ import annotations

import asyncio
import pathlib
import sys

from playwright.async_api import async_playwright

URL = "http://localhost:8501"
VIEWPORT = {"width": 1600, "height": 1050}       # a typical presenter laptop
PILLARS = ["Imaging", "Genomics", "Federated"]
FAILS: list[str] = []


def check(ok: bool, label: str, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {label:46s} {detail}")
    if not ok:
        FAILS.append(label)


async def goto_pillar(pg, pillar: str) -> None:
    for t in await pg.query_selector_all(".sol-tab, .tab, [role=tab]"):
        if pillar.lower() in ((await t.inner_text()) or "").lower():
            await t.click()
            break
    await pg.wait_for_timeout(2500)


async def measure(pg, pillar: str) -> None:
    await goto_pillar(pg, pillar)

    m = await pg.evaluate("""() => {
        const pipe = document.querySelector('.fc-pipeline');
        const canv = document.querySelector('.sol-canvas');
        const r = canv ? canv.getBoundingClientRect() : null;
        return {
            pipeScroll: pipe ? pipe.scrollWidth : -1,
            pipeClient: pipe ? pipe.clientWidth : -1,
            canvasBottom: r ? Math.round(r.bottom + window.scrollY) : -1,
            viewport: window.innerHeight,
            docScroll: document.documentElement.scrollWidth,
            docClient: document.documentElement.clientWidth,
            cards: document.querySelectorAll('.fc-card').length,
        };
    }""")

    overflow = m["pipeScroll"] - m["pipeClient"]
    check(overflow <= 2, f"{pillar}: chain fits without horizontal scroll",
          f"{m['pipeScroll']}px content in {m['pipeClient']}px (overflow {overflow}px)")
    check(m["docScroll"] <= m["docClient"] + 2, f"{pillar}: page has no horizontal scroll",
          f"{m['docScroll']} vs {m['docClient']}")
    check(0 < m["canvasBottom"] <= m["viewport"],
          f"{pillar}: canvas ends above the fold",
          f"canvas bottom {m['canvasBottom']}px, viewport {m['viewport']}px")

    await pg.screenshot(path=f"/app/_layout_{pillar.lower()}.png", full_page=False)
    print(f"      ({m['cards']} cards; screenshot /app/_layout_{pillar.lower()}.png)")


async def check_version(pg) -> None:
    """The badge must match the VERSION file the container is serving.

    A deploy that syncs code but forgets VERSION leaves the header advertising an old
    build. Harmless to the demo and quietly misleading to whoever is watching it -- the
    node sat on 2.29.0 for four releases before this check existed.
    """
    try:
        on_disk = pathlib.Path("/app/VERSION").read_text().strip()
    except Exception:
        print("SKIP  version badge (no /app/VERSION — not running in the container)")
        return
    shown = await pg.evaluate(r"""() => {
        const m = document.body.innerText.match(/v(\d+\.\d+\.\d+)/);
        return m ? m[1] : null;
    }""")
    check(shown == on_disk, "version badge matches VERSION",
          f"badge {shown!r} vs file {on_disk!r}")


#: Widths to sweep for horizontal overflow. Testing ONE width is what let a real
#: defect reach a user: the imaging chain fitted at 1600 and 1280 but was clipped at
#: every common laptop width in between, because the sum of the flex min-width floors
#: (1182px) exceeded the canvas once the GPU sidebar took its share, and the
#: overflow-x escape hatch only applied below 1280. It was reported from the live
#: demo as a scrollbar under the workflow panel with the last card cut off mid-word.
SWEEP_WIDTHS = [1920, 1600, 1536, 1440, 1366, 1280]


async def sweep_widths(b) -> None:
    """The whole chain must fit at every width, not just the presenter's."""
    print("\n=== horizontal fit across widths ===")
    for w in SWEEP_WIDTHS:
        pg = await b.new_page(viewport={"width": w, "height": 900})
        await pg.goto(URL, wait_until="networkidle")
        worst = []
        for name in PILLARS:
            await goto_pillar(pg, name)
            # CLIPPED is the failure, not "wider than the box". Below 1280px the
            # design deliberately falls back to overflow-x:auto, so the chain is
            # scrollable and nothing is lost -- that is fine. Above it, overflow has
            # nowhere to go and the last card is simply cut off, which is the defect
            # that was reported. So: overflow is only a failure when it cannot scroll.
            m = await pg.evaluate("""() => {
                const c = document.querySelector('.fc-pipeline');
                if (!c) return null;
                const ox = getComputedStyle(c).overflowX;
                return {over: Math.max(0, c.scrollWidth - c.clientWidth),
                        scrollable: ox === 'auto' || ox === 'scroll'};
            }""")
            if m and m["over"] and not m["scrollable"]:
                worst.append(f"{name} +{m['over']}px clipped")
        check(not worst, f"chain is never clipped at {w}px",
              ", ".join(worst) if worst else "all three pillars fit or scroll")
        await pg.close()


async def main() -> int:
    async with async_playwright() as pw:
        b = await pw.chromium.launch(args=["--no-sandbox"])
        pg = await b.new_page(viewport=VIEWPORT)
        await pg.goto(URL, wait_until="networkidle")
        await check_version(pg)
        for name in PILLARS:
            print(f"\n=== {name} ===")
            await measure(pg, name)
        await pg.close()
        await sweep_widths(b)
        await b.close()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S): " + "; ".join(FAILS))
        return 1
    print("layout budget holds on every pillar")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
