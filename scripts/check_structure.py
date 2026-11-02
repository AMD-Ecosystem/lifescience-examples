#!/usr/bin/env python3
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Static checks for the failure modes that do NOT show up as a crash.

Run it before any deploy. It imports nothing and needs no GPU, so it is cheap enough to
run on every change:

    python3 scripts/check_structure.py

WHY EACH CHECK EXISTS -- every one of these shipped at least once:

1. ORPHANED CALLBACKS. Inserting a module-level helper into the middle of
   `register_*_callbacks` silently ends that function; every `@app.callback` after the
   insertion point moves inside the new helper and is never registered. The app still
   imports and still serves HTTP 200. The only symptom is "Callback function not found
   for output ..." in the log when a user touches the control.

2. DUPLICATE DICT KEYS in the explanation copy. A later duplicate silently wins, so an
   edited entry appears to have no effect.

3. STAGE KEYS that the registry declares but no runner implements (or vice versa). The
   stage simply never runs, and the card sits at "ready" forever with no error.
"""

from __future__ import annotations

import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAILURES: list[str] = []


SKIP_DIRS = {".git", "__pycache__", "vendor", "demo", "node_modules", ".venv",
             "assets", "recordings", "logs"}


def _py_files():
    """Project sources only. Pruning during the walk, not after -- rglob over demo/ and
    vendor/ takes minutes on a node that holds gigabytes of model weights."""
    stack = [ROOT]
    while stack:
        d = stack.pop()
        for entry in sorted(d.iterdir()):
            if entry.is_dir():
                if entry.name not in SKIP_DIRS:
                    stack.append(entry)
            elif entry.suffix == ".py":
                yield entry


def fail(msg: str) -> None:
    FAILURES.append(msg)
    print(f"FAIL  {msg}")


def ok(msg: str) -> None:
    print(f"ok    {msg}")


def check_callbacks_registered() -> None:
    """Every @app.callback must sit inside a register_*_callbacks function."""
    for path in _py_files():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError as exc:
            fail(f"{path.relative_to(ROOT)} does not parse: {exc}")
            continue

        # A registrar may be private (`_register_llm_training_callbacks`) or terse
        # (`register_callbacks`); both are legitimate and both were false-positived by
        # a stricter pattern.
        registrars = [n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef)
                      and n.name.lstrip("_").startswith("register")
                      and n.name.endswith("callbacks")]
        if not registrars:
            continue
        covered = set()
        for reg in registrars:
            for node in ast.walk(reg):
                for dec in getattr(node, "decorator_list", []) or []:
                    covered.add(id(dec))

        stray = 0
        for node in ast.walk(tree):
            for dec in getattr(node, "decorator_list", []) or []:
                src = ast.unparse(dec)
                if "app.callback" in src and id(dec) not in covered:
                    stray += 1
        rel = path.relative_to(ROOT)
        if stray:
            fail(f"{rel}: {stray} @app.callback outside any register_*_callbacks "
                 f"function — they will never be registered")
        else:
            ok(f"{rel}: all callbacks inside a registrar")


def check_no_duplicate_keys() -> None:
    """A duplicated dict key silently discards the earlier entry."""
    for rel in ("solutions/explain_content.py", "solutions/registry.py"):
        path = ROOT / rel
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text())
        dupes: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            seen: set[str] = set()
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if k.value in seen:
                        dupes.append(f"{k.value!r} (line {k.lineno})")
                    seen.add(k.value)
        if dupes:
            fail(f"{rel}: duplicate dict keys — the later one silently wins: "
                 + ", ".join(dupes))
        else:
            ok(f"{rel}: no duplicate dict keys")


def check_stage_keys() -> None:
    """Registry stage keys and runner keys must agree, alternatives included."""
    reg = ast.parse((ROOT / "solutions/registry.py").read_text())
    declared: dict[str, set[str]] = {}
    for node in ast.walk(reg):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            continue
        if getattr(node.value.func, "id", "") != "Pillar":
            continue
        pillar_key = ""
        keys: set[str] = set()
        for kw in node.value.keywords:
            if kw.arg == "key" and isinstance(kw.value, ast.Constant):
                pillar_key = kw.value.value
            if kw.arg == "stages":
                for st in ast.walk(kw.value):
                    if isinstance(st, ast.Call) and getattr(st.func, "id", "") == "Stage":
                        for skw in st.keywords:
                            if skw.arg == "key" and isinstance(skw.value, ast.Constant):
                                keys.add(skw.value.value)
        if pillar_key:
            declared[pillar_key] = keys

    for pillar, module in (("genomics", "solutions/genomics_stages.py"),
                           ("federated", "solutions/federated_stages.py"),
                           ("imaging", "solutions/imaging_stages.py")):
        path = ROOT / module
        if not path.is_file() or pillar not in declared:
            continue
        tree = ast.parse(path.read_text())
        implemented: set[str] = set()
        for node in ast.walk(tree):
            # `LIVE_STAGES: list[...] = [...]` is an AnnAssign, not an Assign. Matching
            # only Assign found nothing, so every declared stage looked unimplemented --
            # the checker's own false positive.
            if isinstance(node, ast.AnnAssign):
                targets = [node.target]
            elif isinstance(node, ast.Assign):
                targets = node.targets
            else:
                continue
            if any(getattr(t, "id", "") == "LIVE_STAGES" for t in targets) and node.value:
                for el in ast.walk(node.value):
                    if isinstance(el, ast.Tuple) and el.elts:
                        first = el.elts[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            implemented.add(first.value)
        missing = declared[pillar] - implemented
        extra = implemented - declared[pillar]
        if missing:
            fail(f"{pillar}: declared in registry but no runner: {sorted(missing)} "
                 f"— those cards would sit at 'ready' forever")
        if extra:
            fail(f"{pillar}: runner exists but not declared in registry: {sorted(extra)}")
        if not missing and not extra:
            ok(f"{pillar}: {len(implemented)} stage keys match the registry")


def main() -> int:
    check_callbacks_registered()
    check_no_duplicate_keys()
    check_stage_keys()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURE(S)")
        return 1
    print("all structural checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
