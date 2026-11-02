# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Central configuration for the ROCm-LS Demo App.
All values are overridable via environment variables.
"""

import os
from pathlib import Path

# ── Optional high-fidelity data tier ──────────────────────────────────────────
# Some lab environments mount a shared filesystem holding full research datasets and
# pre-staged model weights. It is strictly OPTIONAL and is only ever the first of
# several tiers: when it is absent, every lookup falls through to the in-repo demo/
# tier and then to the public download URLs, which is the normal path for any clone.
#
# Unset by default, so a fresh clone never looks for a filesystem it cannot have. Point
# it at the mount root to use one:  ROCMLS_SCRATCH_ROOT=/mnt/shared/life-sciences
#
# The default is a path that cannot exist, so the existing `.exists()` checks at every
# call site stay correct with no extra None-handling.
_SCRATCH_UNSET = "/nonexistent/rocm-ls-scratch-not-configured"
SCRATCH_ROOT = Path(os.environ.get("ROCMLS_SCRATCH_ROOT", _SCRATCH_UNSET))
SCRATCH_CONFIGURED = os.environ.get("ROCMLS_SCRATCH_ROOT", "").strip() != ""

# ── LLM / AI Analyst ──────────────────────────────────────────────────────────
# AI Analyst is OFF by default: it needs a llama.cpp server and a 4.9 GB Llama-3.1-8B
# checkout that most nodes do not have, and a panel that is present but dead is worse in
# front of a customer than one that is absent. Opt in with ROCMLS_LLM_ENABLED=1 on a node
# where the server is actually running (mirrors ROCMLS_SHOW_MINIMAP2).
LLM_ENABLED       = os.environ.get("ROCMLS_LLM_ENABLED", "0") not in ("0", "false", "no")

# ── Product tabs ──────────────────────────────────────────────────────────────
# minimap2 ships as a per-node binary that is not part of the demo image, so on most
# nodes the tab can only say "minimap2 not installed". Hidden by default; set
# ROCMLS_SHOW_MINIMAP2=1 on a node where the binary is installed.
SHOW_MINIMAP2 = os.environ.get("ROCMLS_SHOW_MINIMAP2", "0") not in ("0", "false", "no")

# The customer-facing tab bar is the three SOLUTIONS — a customer buys
# "CT scan → segmentation", not a library. The per-product tabs (hipCIM, MONAI, MONAILabel,
# Federated) still exist and are fully wired; they are the technical drill-down for an
# engineering audience that asks to see inside a component. Set ROCMLS_SHOW_PRODUCT_TABS=1
# to append them to the tab bar.
SHOW_PRODUCT_TABS = os.environ.get("ROCMLS_SHOW_PRODUCT_TABS", "0") not in ("0", "false", "no")

LLM_HOST          = os.environ.get("ROCMLS_LLM_HOST",       "http://localhost:8080")
LLM_MODEL_PATH    = os.environ.get("ROCMLS_LLM_MODEL",      "/models/Llama-3.1-8B-Instruct.Q4_K_M.gguf")
LLM_MAX_TOKENS    = int(os.environ.get("ROCMLS_LLM_MAX_TOKENS", "400"))
LLM_TEMPERATURE   = float(os.environ.get("ROCMLS_LLM_TEMP",     "0.7"))
LLM_STREAM_POLL_MS = int(os.environ.get("ROCMLS_LLM_POLL_MS",  "300"))

# ── MONAILabel (ROCm-LS 26.08, EA) ──────────────────────────────────────────────
# Optional live connection to a MONAILabel annotation server on ROCm. When set to a
# reachable host, the MONAILabel tab shows live server info + ROCm GPU telemetry
# (the /gpu endpoint added in 0.8.5). When unreachable, the tab shows how to launch it.
MONAILABEL_HOST    = os.environ.get("ROCMLS_MONAILABEL_HOST", "http://localhost:8000")
MONAILABEL_TIMEOUT = float(os.environ.get("ROCMLS_MONAILABEL_TIMEOUT", "2.5"))

# ── Demo App ───────────────────────────────────────────────────────────────────
APP_PORT  = int(os.environ.get("ROCMLS_PORT", "8501"))
APP_DEBUG = os.environ.get("ROCMLS_DEBUG", "0") in ("1", "true", "yes")
