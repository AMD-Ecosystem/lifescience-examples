#!/usr/bin/env bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ─────────────────────────────────────────────────────────────────────────────
# start_demo.sh — ROCm-LS demo startup script
#
# Starts the llama.cpp AI Analyst server (if available) and the Dash app.
# Designed to be run directly on the compute node, or via:
#   ssh <node> "bash ~/work/rocm-ls-examples/scripts/start_demo.sh"
#
# Usage:
#   bash scripts/start_demo.sh              # start both llama + dash
#   bash scripts/start_demo.sh --gpus 2    # restrict sidebar to 2 GPUs (devices 0,1)
#   bash scripts/start_demo.sh --no-llm    # skip llama, start dash only
#   bash scripts/start_demo.sh --stop      # kill both processes
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${REPO_DIR}/.venv"

# ── Paths ─────────────────────────────────────────────────────────────────────
LLAMA_BIN="${ROCMLS_LLAMA_BIN:-${REPO_DIR}/vendor/llama-cpp-build/build/bin/llama-server}"
MODEL_PATH="${ROCMLS_LLM_MODEL:-${REPO_DIR}/demo/models/llm/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf}"
LLAMA_PORT=8080
LLAMA_LOG="/tmp/llama-server-$(hostname -s).log"
LLAMA_PID_FILE="/tmp/llama-server-$(hostname -s).pid"
APP_PORT=8501
APP_LOG="/tmp/rocmls-demo-$(hostname -s).log"
APP_PID_FILE="/tmp/rocmls-demo-$(hostname -s).pid"

# ── Colours ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'
YELLOW='\033[0;33m'; BOLD='\033[1m'; RESET='\033[0m'
info()  { echo -e "${CYAN}[demo]${RESET} $*"; }
ok()    { echo -e "${GREEN}[demo]${RESET} $*"; }
warn()  { echo -e "${YELLOW}[demo]${RESET} $*"; }
err()   { echo -e "${RED}[demo ERROR]${RESET} $*" >&2; }
banner(){ echo -e "\n${BOLD}${CYAN}$*${RESET}\n"; }

# ── Parse args ────────────────────────────────────────────────────────────────
NO_LLM=0
STOP=0
GPUS_ARG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-llm) NO_LLM=1; shift ;;
        --stop)   STOP=1;   shift ;;
        --gpus)
            [[ -z "${2:-}" ]] && { err "--gpus requires a number (e.g. --gpus 2)"; exit 1; }
            GPUS_ARG="$2"; shift 2 ;;
        --gpus=*)
            GPUS_ARG="${1#--gpus=}"; shift ;;
        *) err "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Stop mode ─────────────────────────────────────────────────────────────────
if [[ $STOP -eq 1 ]]; then
    banner "Stopping ROCm-LS demo processes"
    if [[ -f "$APP_PID_FILE" ]]; then
        APP_PID=$(cat "$APP_PID_FILE")
        if kill -0 "$APP_PID" 2>/dev/null; then
            kill "$APP_PID" && ok "Dash app stopped (PID $APP_PID)"
        else
            warn "Dash app PID $APP_PID not running"
        fi
        rm -f "$APP_PID_FILE"
    else
        warn "No Dash app PID file found"
    fi
    if [[ -f "$LLAMA_PID_FILE" ]]; then
        LLAMA_PID=$(cat "$LLAMA_PID_FILE")
        if kill -0 "$LLAMA_PID" 2>/dev/null; then
            kill "$LLAMA_PID" && ok "llama-server stopped (PID $LLAMA_PID)"
        else
            warn "llama-server PID $LLAMA_PID not running"
        fi
        rm -f "$LLAMA_PID_FILE"
    else
        pkill -f "llama-server" 2>/dev/null && ok "llama-server killed (via pkill)" || warn "No llama-server running"
    fi
    exit 0
fi

# ─────────────────────────────────────────────────────────────────────────────
banner "ROCm-LS Demo — $(hostname) — $(date '+%Y-%m-%d %H:%M')"

# ── Git pull ───────────────────────────────────────────────────────────────────
info "Pulling latest from feat/v2-revamp…"
cd "$REPO_DIR"
git pull origin feat/v2-revamp --ff-only 2>&1 | tail -3

# ── GPU check ─────────────────────────────────────────────────────────────────
info "GPU check:"
rocminfo 2>/dev/null | grep "Marketing Name" | grep -i instinct | \
    sed 's/.*Marketing Name:\s*/  /' || warn "  (rocminfo not available)"
ROCM_VER=$(cat /opt/rocm/.info/version 2>/dev/null || echo "unknown")
info "ROCm version: $ROCM_VER"

# ── Activate venv ──────────────────────────────────────────────────────────────
if [[ ! -f "${VENV}/bin/activate" ]]; then
    err "venv not found at ${VENV} — run pip install first"
    exit 1
fi
source "${VENV}/bin/activate"
TORCH_VER=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "not installed")
info "torch: $TORCH_VER"

# ── Kill stale app processes (PID file + anything holding the port) ───────────
if [[ -f "$APP_PID_FILE" ]]; then
    OLD_PID=$(cat "$APP_PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        info "Stopping existing Dash app (PID $OLD_PID)…"
        kill "$OLD_PID" 2>/dev/null || true
        sleep 1
    fi
    rm -f "$APP_PID_FILE"
fi
# Also kill anything still holding the app port (handles orphaned processes)
PORT_PIDS=$(fuser "${APP_PORT}/tcp" 2>/dev/null || true)
if [[ -n "$PORT_PIDS" ]]; then
    info "Killing orphaned process(es) on port ${APP_PORT}: ${PORT_PIDS}"
    fuser -k "${APP_PORT}/tcp" 2>/dev/null || true
    sleep 1
fi

# ── Launch llama-server ────────────────────────────────────────────────────────
HOST_IP=$(hostname -I | awk '{print $1}')

if [[ $NO_LLM -eq 1 ]]; then
    warn "Skipping llama-server (--no-llm)"
elif [[ ! -x "$LLAMA_BIN" ]]; then
    warn "llama-server binary not found at $LLAMA_BIN — AI Analyst will show Offline"
    warn "Run scripts/build_and_launch_llama.sh to build it first"
elif [[ ! -f "$MODEL_PATH" ]]; then
    warn "GGUF model not found at $MODEL_PATH — AI Analyst will show Offline"
else
    # Kill any existing llama-server
    if pgrep -f "llama-server" > /dev/null; then
        info "Stopping existing llama-server…"
        pkill -f "llama-server" || true
        sleep 2
    fi

    info "Starting llama-server…"
    info "  Model : $(basename "$MODEL_PATH")"
    info "  Port  : $LLAMA_PORT"
    info "  Log   : $LLAMA_LOG"

    LD_LIBRARY_PATH="${ROCM_HOME:-/opt/rocm}/lib/llvm/lib:${LD_LIBRARY_PATH:-}" \
    nohup "$LLAMA_BIN" \
        --model "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$LLAMA_PORT" \
        --ctx-size 4096 \
        --n-gpu-layers 99 \
        --threads 4 \
        --parallel 4 \
        >> "$LLAMA_LOG" 2>&1 &
    LLAMA_PID=$!
    echo "$LLAMA_PID" > "$LLAMA_PID_FILE"
    info "llama-server started (PID $LLAMA_PID) — waiting for /health…"

    # Wait up to 300s for health endpoint
    # llama.cpp returns 503 while loading model (normal); 200 = ready
    ELAPSED=0
    while true; do
        HTTP=$(curl -s -o /dev/null -w "%{http_code}" \
               "http://localhost:${LLAMA_PORT}/health" 2>/dev/null || echo "000")
        [[ "$HTTP" == "200" ]] && break
        if [[ $ELAPSED -ge 300 ]]; then
            warn "llama-server not healthy after 300s — AI Analyst will show Offline"
            warn "Check: tail -30 $LLAMA_LOG"
            break
        fi
        # 503 = still loading (normal); 000 = not yet accepting connections
        sleep 5; ELAPSED=$((ELAPSED + 5)); echo -n "."
    done
    echo ""
    [[ "$HTTP" == "200" ]] && ok "llama-server healthy (${ELAPSED}s)" || true

    export ROCMLS_LLM_HOST="http://${HOST_IP}:${LLAMA_PORT}"
    info "ROCMLS_LLM_HOST=$ROCMLS_LLM_HOST"
fi

# ── MIOpen cache (prevents miopenStatusInternalError on shared nodes) ─────────
MIOPEN_CACHE="/tmp/miopen-${USER}"
mkdir -p "$MIOPEN_CACHE"
export MIOPEN_USER_DB_PATH="$MIOPEN_CACHE"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_CACHE"
info "MIOpen cache: $MIOPEN_CACHE"

# Suppress ONNX Runtime's harmless "[W] Failed to detect devices under /sys/class/drm/cardN"
# spam — these appear on shared nodes where most DRM entries are inaccessible to this process.
export ORT_LOGGING_LEVEL=3

# ── GPU visibility — propagate SLURM allocation into nohup'd app process ──────
# Priority: --gpus N flag > ROCM_VISIBLE_DEVICES > SLURM_JOB_GPUS > SLURM_GPUS_ON_NODE
# nohup inherits the current shell env; export explicitly so the sidebar filter sees it.
if [[ -n "$GPUS_ARG" ]]; then
    # Build "0,1,...,N-1" from the --gpus count
    _gpu_list=$(seq -s, 0 $(( GPUS_ARG - 1 )))
    export ROCM_VISIBLE_DEVICES="$_gpu_list"
    info "ROCM_VISIBLE_DEVICES=$ROCM_VISIBLE_DEVICES  (set via --gpus $GPUS_ARG)"
elif [[ -n "${ROCM_VISIBLE_DEVICES:-}" ]]; then
    export ROCM_VISIBLE_DEVICES
    info "ROCM_VISIBLE_DEVICES=$ROCM_VISIBLE_DEVICES"
elif [[ -n "${SLURM_JOB_GPUS:-}" ]]; then
    export SLURM_JOB_GPUS
    info "SLURM_JOB_GPUS=$SLURM_JOB_GPUS  (will be used to count allocated GPUs)"
elif [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
    export SLURM_GPUS_ON_NODE
    info "SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE  (count-only fallback)"
else
    warn "No GPU allocation env var found — sidebar will show all physical GPUs"
    warn "  Tip: use --gpus N to restrict to N GPUs (e.g. --gpus 2)"
fi

# ── Launch Dash app ────────────────────────────────────────────────────────────
info "Starting Dash app on port $APP_PORT…"
info "  Log : $APP_LOG"

nohup python app.py >> "$APP_LOG" 2>&1 &
APP_PID=$!
echo "$APP_PID" > "$APP_PID_FILE"

# Wait for app to bind
sleep 4
if ! kill -0 "$APP_PID" 2>/dev/null; then
    err "Dash app failed to start — check: tail -30 $APP_LOG"
    exit 1
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
ok "══════════════════════════════════════════════════════════════"
ok "  ROCm-LS Demo running on $(hostname)"
ok ""
ok "  Dash app  : http://${HOST_IP}:${APP_PORT}   (PID $APP_PID)"
if [[ $NO_LLM -eq 0 ]] && [[ -x "$LLAMA_BIN" ]] && [[ -f "$MODEL_PATH" ]]; then
ok "  AI server : http://${HOST_IP}:${LLAMA_PORT}  (PID $LLAMA_PID)"
fi
ok ""
ok "  App log   : tail -f $APP_LOG"
ok "  LLM log   : tail -f $LLAMA_LOG"
ok ""
ok "  To stop   : bash scripts/start_demo.sh --stop"
ok "══════════════════════════════════════════════════════════════"
