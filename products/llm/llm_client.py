# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
HTTP client for the llama.cpp OpenAI-compatible REST server.
Supports health check, streaming completions, and background thread streaming.

The server is expected at LLM_HOST (default: http://localhost:8080).
Override via ROCMLS_LLM_HOST environment variable.
"""

import json
import logging
import os
import threading
from typing import Generator, Optional

import requests

from products.llm import llm_state

log = logging.getLogger("rocm_ls.llm_client")

# ── Configuration ─────────────────────────────────────────────────────────────
LLM_HOST         = os.environ.get("ROCMLS_LLM_HOST",       "http://localhost:8080")
LLM_MAX_TOKENS   = int(os.environ.get("ROCMLS_LLM_MAX_TOKENS", "400"))
LLM_TEMPERATURE  = float(os.environ.get("ROCMLS_LLM_TEMP",     "0.7"))

TIMEOUT_HEALTH = 2    # seconds — fast fail for health checks
TIMEOUT_STREAM = 120  # seconds — total timeout for a streaming response


# ── Health check ──────────────────────────────────────────────────────────────
def is_available() -> bool:
    """Return True if llama.cpp server is reachable and healthy."""
    try:
        r = requests.get(f"{LLM_HOST}/health", timeout=TIMEOUT_HEALTH)
        return r.status_code == 200
    except Exception:
        return False


# ── Streaming completion ───────────────────────────────────────────────────────
def stream_completion(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = LLM_TEMPERATURE,
) -> Generator[str, None, None]:
    """
    Yield text chunks from llama.cpp streaming completion.
    Raises requests.RequestException on connection/HTTP errors.
    """
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "max_tokens":  max_tokens,
        "temperature": temperature,
        "stream":      True,
    }
    with requests.post(
        f"{LLM_HOST}/v1/chat/completions",
        json=payload,
        stream=True,
        timeout=TIMEOUT_STREAM,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or line == b"data: [DONE]":
                continue
            if line.startswith(b"data: "):
                try:
                    chunk = json.loads(line[6:])
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


# ── Background streaming thread ────────────────────────────────────────────────
def start_stream_thread(
    system_prompt: str,
    user_prompt: str,
    context_key: str,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = LLM_TEMPERATURE,
) -> threading.Thread:
    """
    Launch a background daemon thread that streams a completion into llm_state.
    Caller must call llm_state.reset(context_key) before this.
    """
    def _run():
        try:
            for chunk in stream_completion(system_prompt, user_prompt, max_tokens, temperature):
                llm_state.append_text(context_key, chunk)
                llm_state.count_token(context_key)
            llm_state.mark_done(context_key)
        except Exception as exc:
            log.warning("LLM stream error for %s: %s", context_key, exc)
            llm_state.mark_done(context_key, error=str(exc))

    t = threading.Thread(target=_run, daemon=True, name=f"llm-stream-{context_key}")
    t.start()
    return t


# ── One-shot (non-streaming) completion ───────────────────────────────────────
def complete(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = LLM_MAX_TOKENS,
    temperature: float = LLM_TEMPERATURE,
) -> Optional[str]:
    """
    Blocking completion — returns the full text or None on error.
    Use stream_completion for demo contexts; this is for offline/testing use.
    """
    try:
        payload = {
            "model": "local",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "max_tokens":  max_tokens,
            "temperature": temperature,
            "stream":      False,
        }
        r = requests.post(
            f"{LLM_HOST}/v1/chat/completions",
            json=payload,
            timeout=TIMEOUT_STREAM,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        log.warning("LLM complete error: %s", exc)
        return None
