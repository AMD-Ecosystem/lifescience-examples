#!/usr/bin/env bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ─────────────────────────────────────────────────────────────────────────────
# build_and_launch_llama.sh
# Builds llama.cpp from ROCm source, downloads a GGUF model, and starts
# the llama-server HTTP endpoint on port 8080.
#
# Run on a machine with an AMD GPU and ROCm installed:
#   bash scripts/build_and_launch_llama.sh
#
# Override the build and model locations with ROCMLS_LLAMA_BUILD_DIR and
# ROCMLS_MODEL_DIR; both default to directories under the repo.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Config ────────────────────────────────────────────────────────────────────
ROCM_HOME="${ROCM_HOME:-/opt/rocm}"
BUILD_DIR="${ROCMLS_LLAMA_BUILD_DIR:-${PWD}/vendor/llama-cpp-build}"
MODEL_DIR="${ROCMLS_MODEL_DIR:-${PWD}/demo/models/llm}"
MODEL_FILE="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
MODEL_URL="https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/${MODEL_FILE}"
PORT=8080
CTX_SIZE=4096
GPU_LAYERS=99
PARALLEL=4
NPROC=$(nproc)
LLAMA_REPO="https://github.com/ROCm/llama.cpp"
LLAMA_BRANCH="amd-integration"
LOG="/tmp/llama-server.log"

RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; RESET='\033[0m'
info() { echo -e "${CYAN}[llama]${RESET} $*"; }
ok()   { echo -e "${GREEN}[llama]${RESET} $*"; }
err()  { echo -e "${RED}[llama ERROR]${RESET} $*" >&2; }

# ── Verify GPU ────────────────────────────────────────────────────────────────
info "GPU check:"
"${ROCM_HOME}/bin/rocminfo" 2>/dev/null | grep "Marketing Name" | head -2 || true

# ── Step 1: Build llama.cpp (if not already built) ───────────────────────────
LLAMA_BIN="${BUILD_DIR}/build/bin/llama-server"

if [[ -x "${LLAMA_BIN}" ]]; then
    ok "llama-server binary already present: ${LLAMA_BIN}"
else
    info "Cloning ROCm/llama.cpp (branch: ${LLAMA_BRANCH})…"
    mkdir -p "${BUILD_DIR}"
    if [[ ! -d "${BUILD_DIR}/.git" ]]; then
        git clone --depth 1 --branch "${LLAMA_BRANCH}" "${LLAMA_REPO}" "${BUILD_DIR}"
    else
        info "Repo already cloned; pulling latest…"
        git -C "${BUILD_DIR}" pull --ff-only
    fi

    info "Configuring cmake with HIP backend (ROCM_HOME=${ROCM_HOME})…"
    cmake -S "${BUILD_DIR}" -B "${BUILD_DIR}/build" \
        -DGGML_HIP=ON \
        -DCMAKE_C_COMPILER="${ROCM_HOME}/lib/llvm/bin/clang" \
        -DCMAKE_CXX_COMPILER="${ROCM_HOME}/lib/llvm/bin/clang++" \
        -DAMDGPU_TARGETS="gfx942" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CURL=OFF

    info "Building llama-server (${NPROC} threads)…"
    cmake --build "${BUILD_DIR}/build" -j"${NPROC}" --target llama-server

    ok "Build complete: ${LLAMA_BIN}"
fi

# ── Step 2: Download GGUF model ────────────────────────────────────────────────
mkdir -p "${MODEL_DIR}"
MODEL_PATH="${MODEL_DIR}/${MODEL_FILE}"

if [[ -f "${MODEL_PATH}" ]]; then
    ok "Model already present: ${MODEL_PATH} ($(du -h "${MODEL_PATH}" | cut -f1))"
else
    info "Downloading ${MODEL_FILE} (~4.9 GB)…"
    wget -q --show-progress -O "${MODEL_PATH}.part" "${MODEL_URL}" \
        && mv "${MODEL_PATH}.part" "${MODEL_PATH}"
    ok "Download complete: ${MODEL_PATH}"
fi

# ── Step 3: Kill any existing server ─────────────────────────────────────────
if pgrep -f "llama-server" > /dev/null; then
    info "Killing existing llama-server process…"
    pkill -f "llama-server" || true
    sleep 1
fi

# ── Step 4: Launch server ─────────────────────────────────────────────────────
info "Starting llama-server on port ${PORT}…"
info "  Model:      ${MODEL_FILE}"
info "  Context:    ${CTX_SIZE} tokens"
info "  GPU layers: ${GPU_LAYERS}"
info "  Parallel:   ${PARALLEL} slots"
info "  Log:        ${LOG}"

nohup "${LLAMA_BIN}" \
    --model "${MODEL_PATH}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --ctx-size "${CTX_SIZE}" \
    --n-gpu-layers "${GPU_LAYERS}" \
    --threads 4 \
    --parallel "${PARALLEL}" \
    >> "${LOG}" 2>&1 &

LLAMA_PID=$!
echo "${LLAMA_PID}" > /tmp/llama-server.pid
info "llama-server started (PID ${LLAMA_PID})"

# ── Step 5: Wait for /health ──────────────────────────────────────────────────
info "Waiting for health endpoint at http://localhost:${PORT}/health …"
MAX_WAIT=120
ELAPSED=0
while true; do
    HTTP=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}/health" 2>/dev/null || echo "000")
    if [[ "${HTTP}" == "200" ]]; then
        break
    fi
    if [[ ${ELAPSED} -ge ${MAX_WAIT} ]]; then
        err "Server not healthy after ${MAX_WAIT}s. Last HTTP: ${HTTP}"
        err "Check log: tail -50 ${LOG}"
        exit 1
    fi
    sleep 2; ELAPSED=$((ELAPSED + 2)); echo -n "."
done
echo ""
ok "Server healthy (${ELAPSED}s startup)"

# ── Step 6: Smoke test ────────────────────────────────────────────────────────
info "Smoke test (non-streaming)…"
REPLY=$(curl -s -X POST "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "local",
        "messages": [
            {"role": "system", "content": "Reply with exactly one word."},
            {"role": "user",   "content": "GPU?"}
        ],
        "max_tokens": 8, "stream": false
    }' | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null || echo "PARSE_FAIL")

ok "Smoke test reply: '${REPLY}'"

# ── Step 7: Streaming latency test ────────────────────────────────────────────
info "Streaming latency test…"
T0=$(date +%s%N)
FIRST_TOKEN=""
while IFS= read -r line; do
    if [[ "${line}" == data:* ]] && [[ "${line}" != "data: [DONE]" ]]; then
        CHUNK=$(echo "${line:6}" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['choices'][0]['delta'].get('content',''))" 2>/dev/null || echo "")
        if [[ -n "${CHUNK}" && -z "${FIRST_TOKEN}" ]]; then
            T1=$(date +%s%N)
            FIRST_TOKEN="${CHUNK}"
            TTFT=$(( (T1 - T0) / 1000000 ))
            break
        fi
    fi
done < <(curl -s -N -X POST "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "local",
        "messages": [
            {"role": "system", "content": "You are a test assistant."},
            {"role": "user",   "content": "Say hello in exactly 10 words."}
        ],
        "max_tokens": 20, "stream": true
    }' 2>/dev/null)

ok "Time-to-first-token: ${TTFT} ms"

# ── Summary ───────────────────────────────────────────────────────────────────
HOST_IP=$(hostname -I | awk '{print $1}')
echo ""
ok "══════════════════════════════════════════════════════════"
ok "  llama.cpp server RUNNING on $(hostname)"
ok "  PID      : ${LLAMA_PID}"
ok "  Port     : ${PORT}"
ok "  Model    : ${MODEL_FILE}"
ok "  TTFT     : ${TTFT} ms"
ok ""
ok "  From login node / app node:"
ok "  export ROCMLS_LLM_HOST=http://${HOST_IP}:${PORT}"
ok ""
ok "  To stop:"
ok "  kill \$(cat /tmp/llama-server.pid)"
ok "══════════════════════════════════════════════════════════"
