#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two people on the demo at once. Run ON THE NODE:

    docker exec rocmls-demo python3 -u /app/scripts/qa_multiuser.py

The demo is shared with a team, and nothing before this exercised more than one
browser. Every other suite drives a single session, so the entire class of defect
that only appears when two people share one server went untested.

A: opens Genomics, presses Run (GPU).
B: a SEPARATE browser context (own cookies/session) on the Federated tab.

B must (a) not be able to start a second run on the one GPU, and (b) be told why
rather than finding a dead button. Then A stops, and B must get its buttons back.
"""
import asyncio, json, sys, urllib.request
from playwright.async_api import async_playwright

URL = "http://localhost:8501"
FAILS = []

def check(ok, label, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f" — {detail}" if detail else ""))
    if not ok: FAILS.append(label)

async def tab(pg, name):
    for t in await pg.query_selector_all(".sol-tab, .tab, [role=tab]"):
        if name.lower() in ((await t.inner_text()) or "").lower():
            await t.click(); break
    await pg.wait_for_timeout(2500)

async def click(pg, txt):
    for b in await pg.query_selector_all("button"):
        if txt.lower() in ((await b.inner_text()) or "").lower():
            await b.click(force=True); return True
    return False

async def btns(pg):
    return await pg.evaluate("""() => {const g=i=>{const e=document.getElementById(i);
        return e? !e.disabled : null};
        const n=document.getElementById('sol-busy-note');
        return {run:g('sol-run-live'), replay:g('sol-run-replay'), stop:g('sol-stop'),
                note:(n&&n.innerText||'').trim()};}""")

def server():
    with urllib.request.urlopen(f"{URL}/debug/sol-state", timeout=5) as r:
        return json.load(r)

async def test_no_idle_repaint(br):
    """Two sessions on DIFFERENT pillars must not repaint each other's canvas.

    The change-detection cache behind render_pipeline was one module-global slot. With
    two viewers on different pillars each tick overwrote the other's signature, every
    comparison said "changed", and both canvases rebuilt ~2x/second while completely
    idle. The visible symptom was the slot dropdown snapping shut under the cursor:
    selection reliability measured 60% with two sessions against ~97% with one.

    Asserting on the DOM rather than on the dropdown, because this is the cause and the
    dropdown is only the most noticeable casualty.
    """
    print("\n=== two sessions, different pillars, both idle ===")
    B = await (await br.new_context()).new_page()
    await B.goto(URL, wait_until="networkidle")
    await tab(B, "Imaging")

    A = await (await br.new_context()).new_page()
    await A.set_viewport_size({"width": 1600, "height": 1100})
    await A.goto(URL, wait_until="networkidle")
    await tab(A, "Genomics")

    await A.evaluate("""() => {
        window.__n = 0;
        const c = document.getElementById('sol-canvas-content');
        if (c) new MutationObserver(ms => {
            for (const m of ms) if (m.type === 'childList') window.__n++;
        }).observe(c, {childList: true});
    }""")
    await A.wait_for_timeout(10000)          # a dozen poll ticks, no interaction
    n = await A.evaluate("() => window.__n")
    check(n == 0, "idle canvas is not repainted while another session is on a "
                  "different pillar", f"{n} rebuild(s) in 10 idle seconds")

    # And the casualty, directly: the menu must survive being opened.
    await tab(A, "Genomics")
    dd = await A.query_selector(".fc-choice-dd")
    opened = 0
    if dd is not None:
        for _ in range(5):
            await dd.click()
            await A.wait_for_timeout(350)
            opts = await A.query_selector_all('[role="option"]')
            opened += bool(opts)
            await A.keyboard.press("Escape")
            await A.wait_for_timeout(250)
    check(opened == 5, "slot menu stays open with a second session polling",
          f"{opened}/5 opens still had options after 350ms")
    await A.close()
    await B.close()


async def main():
    async with async_playwright() as pw:
        br = await pw.chromium.launch(args=["--no-sandbox"])
        ca, cb = await br.new_context(), await br.new_context()   # separate sessions
        A = await ca.new_page(); B = await cb.new_page()
        await A.goto(URL, wait_until="networkidle")
        await B.goto(URL, wait_until="networkidle")
        await tab(A, "Genomics"); await tab(B, "Federated")

        print("\n=== A starts a run; B is on another pillar ===")
        assert await click(A, "Run (GPU)"), "A: no Run button"
        await A.wait_for_timeout(5000)
        st = server()
        check(st.get("running") is True, "server has exactly one run in flight",
              f"pillar={st.get('pillar')}")

        await B.wait_for_timeout(3500)
        b = await btns(B)
        check(b["run"] is False, "B's Run is held while A's run is in flight", str(b["run"]))
        check(bool(b["note"]), "B is TOLD why, not just greyed out", repr(b["note"][:90]))
        check("running" in b["note"].lower(), "B's note names what is running",
              repr(b["note"][:90]))

        print("\n=== B hammers Run anyway (double-click race) ===")
        rid_before = server().get("run_id")
        for _ in range(4):
            await click(B, "Run (GPU)"); await B.wait_for_timeout(120)
        await B.wait_for_timeout(2000)
        st = server()
        check(st.get("run_id") == rid_before,
              "B cannot displace A's run by clicking", f"{rid_before} -> {st.get('run_id')}")

        print("\n=== A stops; B gets the surface back ===")
        await click(A, "Stop")
        ok = False
        for _ in range(20):
            await B.wait_for_timeout(1000)
            b = await btns(B)
            if b["run"] is True and not b["note"]:
                ok = True; break
        check(ok, "B's controls and note clear once the run ends", str(b))
        await test_no_idle_repaint(br)
        await br.close()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S): " + "; ".join(FAILS)); return 1
    print("multi-user behaviour is correct"); return 0

sys.exit(asyncio.run(main()))
