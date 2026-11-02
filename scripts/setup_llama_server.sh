#!/usr/bin/env bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ─────────────────────────────────────────────────────────────────────────────
# setup_llama_server.sh — Download GGUF model and launch llama.cpp server
#
# Usage (run on a GPU compute node or submit via srun):
#   bash scripts/setup_llama_server.sh [--model-dir DIR] [--port PORT]
#
# Requirements:
#   - ROCm 7.x + HIP   (GPU node)
#   - Docker with /dev/kfd access, OR llama-server binary in PATH
#   - wget or curl for model download
#
# The script:
#   1. Checks for an existing GGUF model; downloads if absent
#   2. Attempts to start llama.cpp via Docker (preferred); falls back to binary
#   3. Waits for /health to return 200
#   4. Prints a summary
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Defaults ─────────────────────────────────────────────────────────────────
MODEL_DIR="${ROCMLS_MODEL_DIR:-${PWD}/demo/models/llm}"
MODEL_FILE="Llama-3.1-8B-Instruct.Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/${MODEL_FILE}"
PORT="${ROCMLS_LLM_PORT:-8080}"
CTX_SIZE=4096
GPU_LAYERS=99
PARALLEL=2
CONTAINER_NAME="rocmls-llama-server"

# llama.cpp server image. Defaults to the public ROCm build; set
# ROCMLS_LLAMA_IMAGE to use a different (e.g. locally cached) one.
LLAMA_IMAGE_PRIMARY="${ROCMLS_LLAMA_IMAGE:-rocm/llama.cpp:latest}"
LLAMA_IMAGE_ALT="rocm/llama.cpp:latest"

# ── Colours ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; RESET='\033[0m'
info()  { echo -e "${CYAN}[llama-setup]${RESET} $*"; }
ok()    { echo -e "${GREEN}[llama-setup]${RESET} $*"; }
err()   { echo -e "${RED}[llama-setup ERROR]${RESET} $*" >&2; }

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --port)      PORT="$2";      shift 2 ;;
        --model)     MODEL_FILE="$2"; shift 2 ;;
        *) err "Unknown argument: $1"; exit 1 ;;
    esac
done

MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"

# ── Step 1: Model download ────────────────────────────────────────────────────
info "Model directory: ${MODEL_DIR}"
mkdir -p "${MODEL_DIR}"

if [[ -f "${MODEL_PATH}" ]]; then
    ok "Model already present: ${MODEL_PATH}"
else
    info "Downloading ${MODEL_FILE} (~4.9 GB) from HuggingFace…"
    info "URL: ${MODEL_URL}"
    if command -v wget &>/dev/null; then
        wget -q --show-progress -O "${MODEL_PATH}.part" "${MODEL_URL}" \
            && mv "${MODEL_PATH}.part" "${MODEL_PATH}"
    elif command -v curl &>/dev/null; then
        curl -L --progress-bar -o "${MODEL_PATH}.part" "${MODEL_URL}" \
            && mv "${MODEL_PATH}.part" "${MODEL_PATH}"
    else
        err "Neither wget nor curl found. Install one and retry."
        exit 1
    fi
    ok "Download complete: ${MODEL_PATH}"
fi

# ── Step 2: Kill any existing container ──────────────────────────────────────
if docker ps -q --filter "name=${CONTAINER_NAME}" | grep -q .; then
    info "Stopping existing container ${CONTAINER_NAME}…"
    docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker rm   "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

# ── Step 3: Determine launch method ──────────────────────────────────────────
DOCKER_AVAILABLE=false
BINARY_AVAILABLE=false

if command -v docker &>/dev/null && docker info &>/dev/null 2>&1; then
    DOCKER_AVAILABLE=true
fi
if command -v llama-server &>/dev/null; then
    BINARY_AVAILABLE=true
fi

# ── Step 4a: Launch via Docker ────────────────────────────────────────────────
if $DOCKER_AVAILABLE; then
    info "Attempting Docker launch…"

    # Try the configured image first, then the public fallback
    IMAGE=""
    if docker manifest inspect "${LLAMA_IMAGE_PRIMARY}" &>/dev/null 2>&1; then
        IMAGE="${LLAMA_IMAGE_PRIMARY}"
    elif docker manifest inspect "${LLAMA_IMAGE_ALT}" &>/dev/null 2>&1; then
        IMAGE="${LLAMA_IMAGE_ALT}"
    fi

    if [[ -n "${IMAGE}" ]]; then
        info "Using image: ${IMAGE}"
        docker run -d \
            --name "${CONTAINER_NAME}" \
            --device=/dev/kfd \
            --device=/dev/dri \
            --group-add video \
            --ipc=host \
            -p "${PORT}:${PORT}" \
            -v "${MODEL_DIR}:/models" \
            "${IMAGE}" \
            --model "/models/${MODEL_FILE}" \
            --host 0.0.0.0 \
            --port "${PORT}" \
            --ctx-size "${CTX_SIZE}" \
            --n-gpu-layers "${GPU_LAYERS}" \
            --parallel "${PARALLEL}"
        LAUNCH_METHOD="docker (${IMAGE})"
    else
        info "No llama.cpp Docker image found in registry — will try binary fallback"
        DOCKER_AVAILABLE=false
    fi
fi

# ── Step 4b: Launch via binary ────────────────────────────────────────────────
if ! $DOCKER_AVAILABLE && $BINARY_AVAILABLE; then
    info "Launching via llama-server binary…"
    nohup llama-server \
        --model "${MODEL_PATH}" \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --ctx-size "${CTX_SIZE}" \
        --n-gpu-layers "${GPU_LAYERS}" \
        --threads 4 \
        --parallel "${PARALLEL}" \
        >> /tmp/llama-server.log 2>&1 &
    echo $! > /tmp/llama-server.pid
    LAUNCH_METHOD="binary (PID $(cat /tmp/llama-server.pid))"
fi

if ! $DOCKER_AVAILABLE && ! $BINARY_AVAILABLE; then
    err "Neither Docker image nor llama-server binary is available."
    err "Options:"
    err "  1. Pull a llama.cpp server image:"
    err "     docker pull '${LLAMA_IMAGE_PRIMARY}'"
    err "  2. Build llama.cpp from source:"
    err "     git clone https://github.com/ROCm/llama.cpp && cd llama.cpp"
    err "     cmake -B build -DGGML_HIP=ON && cmake --build build -j\$(nproc) --target llama-server"
    err "  3. Install via pip (CPU fallback, no GPU):"
    err "     pip install llama-cpp-python[server]"
    exit 1
fi

# ── Step 5: Wait for /health ──────────────────────────────────────────────────
info "Waiting for llama.cpp server on http://localhost:${PORT}/health…"
MAX_WAIT=120
ELAPSED=0
while true; do
    STATUS=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}/health" 2>/dev/null || echo "000")
    if [[ "${STATUS}" == "200" ]]; then
        break
    fi
    if [[ ${ELAPSED} -ge ${MAX_WAIT} ]]; then
        err "Server did not become healthy within ${MAX_WAIT}s (last status: ${STATUS})"
        err "Check logs: docker logs ${CONTAINER_NAME}  OR  /tmp/llama-server.log"
        exit 1
    fi
    sleep 2
    ELAPSED=$((ELAPSED + 2))
    echo -n "."
done
echo ""

# ── Step 6: Quick smoke test ──────────────────────────────────────────────────
ok "Server healthy after ${ELAPSED}s (${LAUNCH_METHOD})"
info "Running smoke test…"

RESPONSE=$(curl -s -X POST "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are a test. Reply with one word only."},
            {"role": "user",   "content": "Say: OK"}
        ],
        "max_tokens": 5,
        "stream": false
    }' 2>/dev/null)

if echo "${RESPONSE}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['choices'][0]['message']['content'])" 2>/dev/null; then
    ok "Smoke test passed."
else
    err "Smoke test failed. Raw response:"
    echo "${RESPONSE}" | head -20
fi

# ── Summary ────────────────────────────────────────────────────────────────────
echo ""
ok "════════════════════════════════════════════════"
ok "  llama.cpp server RUNNING"
ok "  Endpoint : http://localhost:${PORT}"
ok "  Model    : ${MODEL_FILE}"
ok "  Context  : ${CTX_SIZE} tokens"
ok "  GPU      : ${GPU_LAYERS} layers offloaded"
ok "  Method   : ${LAUNCH_METHOD}"
ok ""
ok "  Set in your shell before running the Dash app:"
ok "  export ROCMLS_LLM_HOST=http://localhost:${PORT}"
ok "════════════════════════════════════════════════"
