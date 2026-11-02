#!/bin/bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Best-effort AMD MONAILabel server for the AMD Life Science demo.
#
# Brings up the ROCm-ported MONAILabel server (the AMD fork with the /gpu telemetry
# endpoint) on :8000 so the MONAILabel tab connects live. Designed to be:
#   - idempotent: safe to run repeatedly (no-ops if the server is already up),
#   - non-fatal:  every failure path exits 0; the demo must run with or without it.
#
# It installs into an ISOLATED venv (never the demo's python): MONAILabel's requirements
# pin older numpy/pydantic which, if installed into the demo python, would break dash/cupy.
# The venv is built --system-site-packages from the demo interpreter so it reuses torch+monai,
# and monailabel is installed NON-editable so its import survives start_server's PYTHONPATH
# reset when it re-execs (an -e install does not).
#
# Source is vendored at /app/vendor/MONAILabel (instinct-moat-port fork, with
# sample-apps/radiology). See products/monai/MONAILABEL_SERVER.md.
set -u

ML=${ML_SRC:-/app/vendor/MONAILabel}
VENV=${ML_VENV:-/app/vendor/ml-venv}
PORT=${ML_PORT:-8000}
LOG=/app/logs/monailabel.log
mkdir -p /app/logs
log() { echo "[monailabel] $*"; }

[ -d "$ML" ] || { log "no source at $ML — MONAILabel tab stays client-only"; exit 0; }

# Already up?
if curl -sf -o /dev/null "http://localhost:${PORT}/info/" 2>/dev/null; then
    log "server already running on :${PORT}"; exit 0
fi

# Interpreter that has torch+monai (a bare `python` in a non-login shell may not).
PYBIN=""
for c in "${DEMO_PYTHON:-}" /opt/venv/bin/python "$(command -v python)" "$(command -v python3)"; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    if "$c" -c "import monai, torch" >/dev/null 2>&1; then PYBIN="$c"; break; fi
done
[ -n "$PYBIN" ] || { log "no python with torch+monai found — skipping"; exit 0; }
log "using interpreter $PYBIN"

# One-time install of monailabel (editable) + its server deps into the demo python.
# Build the ISOLATED venv once. Notes on the recipe (all learned the hard way):
#  - --system-site-packages on a venv-of-a-venv does NOT inherit the parent venv's packages,
#    so we add a .pth pointing at the demo python's site-packages → the venv sees torch+monai.
#  - MONAILabel's requirements pull numpy<2 (needed by numpymaxflow's C-ext ABI) and, via a
#    dep, a CUDA torch; we drop that torch so the venv falls back to the demo's ROCm torch.
#  - Non-editable install so monailabel's import survives start_server's PYTHONPATH reset.
VPY="$VENV/bin/python"
if [ ! -x "$VPY" ] || ! "$VPY" -c "import monailabel.main, torch, numpymaxflow" >/dev/null 2>&1; then
    log "building isolated MONAILabel venv (first run — takes a couple minutes)…"
    rm -rf "$VENV"
    "$PYBIN" -m venv --system-site-packages "$VENV" 2>>"$LOG" || { log "venv create failed"; exit 0; }
    # .pth so the venv can import the demo python's torch+monai
    DEMO_SP="$("$PYBIN" -c 'import site;print(site.getsitepackages()[0])' 2>/dev/null)"
    VENV_SP="$("$VPY" -c 'import site;print(site.getsitepackages()[0])' 2>/dev/null)"
    [ -n "$DEMO_SP" ] && [ -n "$VENV_SP" ] && echo "$DEMO_SP" > "$VENV_SP/_demo_site.pth"
    "$VPY" -m pip install -q --upgrade pip >>"$LOG" 2>&1
    "$VPY" -m pip install -q -r "$ML/requirements.txt" >>"$LOG" 2>&1
    # Drop the CUDA torch a dep pulled in → use the demo's ROCm torch (cuda True).
    "$VPY" -m pip uninstall -y torch torchvision torchaudio triton >>"$LOG" 2>&1
    # Drop build artifacts left by a previous install. setuptools does not overwrite an
    # existing wheel staging dir, so a rebuild dies with
    #   error: [Errno 17] File exists: 'build/.../amd_monailabel-0+unknown.dist-info'
    # and the server never starts. Makes the venv rebuild idempotent.
    rm -rf "$ML/build" "$ML"/*.egg-info >>"$LOG" 2>&1
    # MONAILabel versions itself with versioneer, which reads git metadata. The vendored
    # source is an export of the tagged branch with no .git, so versioneer falls back to
    # "0+unknown" and the server then reports itself as
    #   "MONAILabel - Radiology (0+unknown)" v0+unknown
    # Expand the git-archive keyword the same way `git archive` of that tag would, so the
    # real version is reported. ML_VERSION tracks the vendored branch/tag.
    ML_VERSION=${ML_VERSION:-0.8.5}
    VERFILE="$ML/monailabel/_version.py"
    if [ -f "$VERFILE" ] && grep -q '\$Format:%d\$' "$VERFILE"; then
        sed -i "s|\$Format:%d\$|tag: ${ML_VERSION}|" "$VERFILE"
        log "stamped MONAILabel version ${ML_VERSION} (versioneer has no git metadata here)"
    fi
    "$VPY" -m pip install -q "$ML" --no-deps >>"$LOG" 2>&1
fi
"$VPY" -c "import monailabel.main, torch, numpymaxflow" >/dev/null 2>&1 \
    || { log "isolated env not ready (see $LOG)"; exit 0; }

STUDIES=/app/demo/data/msd_spleen/imagesTr
[ -d "$STUDIES" ] || STUDIES=/app/demo/data/msd_spleen
# NOTE: do NOT set HSA_XNACK here. The Dash app runs with XNACK off (the default), and
# mixing xnack-on and xnack-off processes on one gfx9xx GPU oversubscribes the HW runlist:
#   amdgpu: "Runlist is getting oversubscribed due to xnack on/off processes mixed on gfx9"
# In practice that wedges the GPU for BOTH processes — a trivial matmul stalls indefinitely
# and Model Zoo inference never completes. Keep XNACK consistent across every process that
# touches the GPU in this container.
log "starting server on :${PORT} (app=radiology, studies=${STUDIES})"
# Editable install does not create the `monailabel` console script → invoke the CLI module.
exec "$VPY" -m monailabel.main start_server \
    --app "$ML/sample-apps/radiology" \
    --studies "$STUDIES" \
    --conf models deepedit \
    --host 0.0.0.0 --port "${PORT}"
