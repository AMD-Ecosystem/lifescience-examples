#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run ON THE NODE:

    docker exec rocmls-demo python3 -u /app/scripts/qa_stale_tab.py

The stale-tab guard, tested without needing to kill the server under the browser.

Three things must hold: the guard is actually loaded on the page; it polls the boot
endpoint; and when the boot id changes it reloads exactly once. The third is driven by
stubbing fetch, which is the only part a container restart would have exercised anyway
-- and a restart kills the test process along with the server.
"""
import asyncio, sys
from playwright.async_api import async_playwright
URL = "http://localhost:8501"
FAILS = []
def check(ok, label, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f" — {detail}" if detail else ""))
    if not ok: FAILS.append(label)

async def main():
    async with async_playwright() as pw:
        br = await pw.chromium.launch(args=["--no-sandbox"])
        pg = await br.new_page(viewport={"width": 1600, "height": 1100})
        msgs = []
        pg.on("console", lambda m: msgs.append(m.text))
        reqs = []
        pg.on("request", lambda r: reqs.append(r.url))
        await pg.goto(URL, wait_until="networkidle")

        loaded = await pg.evaluate(
            """() => Array.from(document.scripts).some(
                 s => (s.src||'').includes('stale_tab_guard'))""")
        check(loaded, "the guard script is served and attached to the page")

        await pg.wait_for_timeout(12000)
        polled = [u for u in reqs if "app-version" in u]
        check(len(polled) >= 2, "it polls /debug/app-version on a timer",
              f"{len(polled)} request(s) in 12s")

        # Make the endpoint answer with a DIFFERENT boot id, as a restarted server would.
        await pg.route("**/debug/app-version", lambda route: asyncio.ensure_future(
            route.fulfill(status=200, content_type="application/json",
                          body='{"version":"9.9.9","boot":"restarted-under-you"}')))
        reloaded = False
        for _ in range(20):
            await pg.wait_for_timeout(1000)
            if any("server restarted" in m for m in msgs):
                reloaded = True; break
        check(reloaded, "a changed boot id makes the tab reload itself",
              next((m for m in msgs if "server restarted" in m), "no console line"))

        await pg.wait_for_timeout(4000)
        n = sum("server restarted" in m for m in msgs)
        check(n <= 1, "and it reloads ONCE, not in a loop", f"{n} reload(s)")
        alive = await pg.evaluate(
            """() => !!document.querySelector('.sol-tab, [role=tab], .fc-pipeline')""")
        check(alive, "the page is still usable afterwards")
        await br.close()
    print()
    if FAILS: print(f"{len(FAILS)} FAILURE(S): " + "; ".join(FAILS)); return 1
    print("stale-tab guard works"); return 0
sys.exit(asyncio.run(main()))
