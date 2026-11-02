# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
GPU telemetry sidebar — Phase 1.

Public API
----------
initial_store_data()        → dict  seed value for dcc.Store("gpu-store")
poll_and_update(current)    → dict  called every dcc.Interval tick; returns
                                    new store data (metrics + rolling history)
build_sidebar_content(data) → list  Dash component tree for sidebar inner div
build_sidebar_frame()       → Div   outer sidebar shell (static, never re-rendered)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any

log = logging.getLogger("rocm_ls.sidebar")

import plotly.graph_objects as go
from dash import dcc, html

import config
from components.branding import (
    AMD_BORDER,
    AMD_DARK_2,
    AMD_DARK_3,
    AMD_DARK_4,
    AMD_GRAY,
    AMD_GRAY_L,
    AMD_RED,
    AMD_TEAL,
    AMD_WHITE,
    CPU_IMAGE_MAP,
    GPU_ACTIVE,
    GPU_ARCH_MAP,
    GPU_ERROR,
    GPU_IMAGE_MAP,
    GPU_WARN,
    FONT_MONO,
)

# ── Constants ─────────────────────────────────────────────────────────────────
_HISTORY_LEN     = 360   # 360 × 0.5 s = 3 minutes of sparkline history
_SMI_TIMEOUT     = 4     # seconds before rocm-smi call is abandoned
_FAST_INTERVAL   = 0.5   # background thread: cheap GPU-util poll interval (s)
_SLOW_INTERVAL   = 3.0   # background thread: full metrics refresh interval (s)

# ── Background polling cache ───────────────────────────────────────────────────
# The background thread writes here; Dash callbacks read from here.
# All access must hold _CACHE_LOCK.
_CACHE_LOCK: threading.Lock = threading.Lock()
_CACHE: dict = {
    "devices":    None,   # list[dict] | None; None = not yet polled
    "cpu":        {},
    "history":    [],
    "env":        {},
    "ts":         0.0,
    "gpu_found":  False,
}
_POLLER_STARTED = False


# ─────────────────────────────────────────────────────────────────────────────
# rocm-smi parsing
# ─────────────────────────────────────────────────────────────────────────────

def _run_smi(*args: str) -> dict | None:
    """Run rocm-smi with *args and return parsed JSON, or None on failure."""
    if not shutil.which("rocm-smi"):
        return None
    try:
        r = subprocess.run(
            ["rocm-smi", *args, "--json"],
            capture_output=True, text=True, timeout=_SMI_TIMEOUT,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return None
        return json.loads(r.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def _pct(raw: Any) -> int | None:
    """Parse '72%', '72.0', 72 → 72 (int 0-100), else None."""
    if raw is None:
        return None
    s = str(raw).replace("%", "").strip()
    try:
        return min(100, max(0, int(float(s))))
    except (ValueError, TypeError):
        return None


def _float(raw: Any) -> float | None:
    s = str(raw).replace("%", "").replace("W", "").replace("C", "").replace("MHz", "").strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def _first(d: dict, *keys: str, default=None) -> Any:
    """Return first value found in dict for any of *keys."""
    for k in keys:
        if k in d:
            return d[k]
    return default


def _parse_card(card_data: dict) -> dict:
    """Extract normalised metrics from one rocm-smi card dict."""
    gpu_util = _pct(_first(card_data,
        "GPU use (%)", "GPU Activity",
        "gfx_activity", "GPU Utilization (%)"))

    vram_pct = _pct(_first(card_data,
        "GPU Memory Allocated (VRAM%)", "GPU memory use (%)",
        "mem_activity", "Memory Activity", "VRAM%"))

    vram_used_b = _float(_first(card_data, "GPU Used Memory (B)", "VRAM Used (B)"))
    vram_total_b = _float(_first(card_data, "GPU Total Memory (B)", "VRAM Total (B)"))
    vram_used_gb  = round(vram_used_b  / 1e9, 1) if vram_used_b  else None
    vram_total_gb = round(vram_total_b / 1e9, 1) if vram_total_b else None
    if vram_pct is None and vram_used_gb and vram_total_gb and vram_total_gb > 0:
        vram_pct = int(100 * vram_used_gb / vram_total_gb)

    temp = _float(_first(card_data,
        "Temperature (Sensor edge) (C)", "Temperature (Sensor junction) (C)",
        "Edge Temperature (C)", "Junction Temperature (C)", "temp_edge"))

    pwr = _float(_first(card_data,
        "Average Graphics Package Power (W)", "Current Socket Graphics Package Power (W)",
        "Average Package Power (W)", "power_average"))
    pwr_cap = _float(_first(card_data,
        "Max Graphics Package Power (W)", "Socket Power Cap (W)",
        "Default Socket Power Cap (W)", "power_cap"))

    fan = _pct(_first(card_data, "Fan Speed (%)", "fan_speed"))

    name_raw = _first(card_data,
                      "Card Series", "Card series",      # rocm-smi --showallinfo
                      "Device Name",                     # rocm-smi 7.x alternate key
                      "Card model", "Card Model",
                      "GPU ID", "Product Name", "") or ""
    # Shorten to the Instinct model token: "Instinct MI300X" → "MI300X"
    name = name_raw.strip()
    for prefix in ("AMD Instinct ", "Instinct ", "Radeon Pro "):
        if prefix.lower() in name.lower():
            idx = name.lower().index(prefix.lower()) + len(prefix)
            name = name[idx:].strip()
            break
    if not name:
        name = "AMD GPU"

    arch = GPU_ARCH_MAP.get(name.split()[0] if name else "", "")
    img  = GPU_IMAGE_MAP.get(name.split()[0] if name else "",
                             GPU_IMAGE_MAP["_default"])

    return {
        "name":        name,
        "arch":        arch,
        "image":       img,
        "gpu_util":    gpu_util,
        "vram_pct":    vram_pct,
        "vram_used_gb":  vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "temp_c":      temp,
        "power_w":     pwr,
        "power_cap_w": pwr_cap,
        "fan_pct":     fan,
    }


def _query_gpu() -> list[dict] | None:
    """Return list of parsed GPU dicts, or None if no GPU found."""
    # Try --showallinfo for the fullest picture
    data = _run_smi("--showallinfo") or _run_smi("-a") or _run_smi("--showuse", "--showmeminfo", "vram", "--showtemp", "--showpower")
    if data is None:
        return None
    log.debug("rocm-smi top-level keys: %s", list(data.keys()))

    cards = []
    for key, val in data.items():
        if not isinstance(val, dict):
            continue
        if key.lower().startswith("card") or key.lower().startswith("gpu"):
            log.debug("rocm-smi raw card[%s] keys: %s", key, list(val.keys()))
            log.debug("rocm-smi raw card[%s] data: %s", key, val)
            parsed = _parse_card(val)
            log.debug("parsed card[%s]: util=%s vram=%s temp=%s pwr=%s name=%s",
                      key, parsed["gpu_util"], parsed["vram_pct"],
                      parsed["temp_c"], parsed["power_w"], parsed["name"])
            # Accept any card that has at least one metric (temp/power count too)
            if any(parsed[k] is not None for k in
                   ("gpu_util", "vram_pct", "temp_c", "power_w")):
                cards.append(parsed)

    # Filter to SLURM-allocated GPUs only.
    # Priority: ROCM_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES → SLURM_STEP_GPUS →
    # SLURM_JOB_GPUS (all give device indices) → SLURM_GPUS_ON_NODE (count only).
    # Returns (indices_or_None, count_only: bool)
    def _gpu_indices_from_env() -> tuple[list[int] | None, bool]:
        # Explicit ROCm/HIP/ROCR visibility (set by user or SLURM ROCm plugin)
        for var in ("ROCM_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                    "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            val = os.environ.get(var, "").strip()
            if val and val.upper() not in ("NODEVFILES", ""):
                try:
                    return [int(x.strip()) for x in val.split(",")], False
                except ValueError:
                    pass
        # SLURM device-index vars (authoritative — give exact physical indices)
        for var in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
            val = os.environ.get(var, "").strip()
            if val:
                try:
                    indices: list[int] = []
                    for token in val.split(","):
                        token = token.strip()
                        if "-" in token:
                            lo, hi = token.split("-", 1)
                            indices.extend(range(int(lo), int(hi) + 1))
                        else:
                            indices.append(int(token))
                    if indices:
                        return indices, False
                except ValueError:
                    pass
        # SLURM_GPUS_ON_NODE — count only; we know how many but not which ones.
        # Mark as count_only so the UI can show a disclaimer.
        val = os.environ.get("SLURM_GPUS_ON_NODE", "").strip()
        if val:
            try:
                n = int(val)
                if 0 < n < len(cards):
                    return list(range(n)), True   # count_only=True
            except ValueError:
                pass
        return None, False

    indices, _count_only = _gpu_indices_from_env()
    if indices is not None:
        filtered = [cards[i] for i in indices if i < len(cards)]
        if filtered:
            cards = filtered
        log.debug("GPU filter: %s (count_only=%s) → %d cards", indices, _count_only, len(cards))
    else:
        _count_only = False

    # Tag each card so _gpu_card can show a disclaimer when metrics may not
    # belong to the allocated GPUs (count-only SLURM filter).
    for c in cards:
        c["_count_only"] = _count_only

    # Fall back: try to get product names via a separate call
    if cards:
        prod = _run_smi("--showproductname") or {}
        for i, (key, val) in enumerate(
            ((k, v) for k, v in prod.items()
             if isinstance(v, dict) and k.lower().startswith("card"))
        ):
            if i >= len(cards):
                break
            name_raw = _first(val,
                              "Card Series", "Card series",
                              "Device Name", "Card model", "Card Model", "") or ""
            name_raw = name_raw.strip()
            if name_raw:
                for prefix in ("AMD Instinct ", "Instinct "):
                    if prefix.lower() in name_raw.lower():
                        idx = name_raw.lower().index(prefix.lower()) + len(prefix)
                        name_raw = name_raw[idx:].strip()
                        break
                if name_raw:
                    cards[i]["name"] = name_raw
                    cards[i]["arch"] = GPU_ARCH_MAP.get(name_raw.split()[0], cards[i]["arch"])
                    img_key = name_raw.split()[0]
                    cards[i]["image"] = GPU_IMAGE_MAP.get(img_key, GPU_IMAGE_MAP["_default"])

    # If rocm-smi didn't give us a human-readable GPU name, fall back to rocminfo.
    # rocm-smi on ROCm 7.x often returns hex IDs ("0x74a1") or SKU strings ("D7470100")
    # rather than product names — any name that doesn't contain an Instinct model token
    # is considered non-human-readable and triggers the override.
    if cards and any(not _is_instinct_name(c["name"]) for c in cards):
        # Prefer rocminfo marketing names; if rocminfo is unavailable (e.g. a
        # pytorch-only container), fall back to torch.cuda.get_device_name, which
        # reports the true product (e.g. "AMD Instinct MI355X") on ROCm.
        rmi_names = _get_gpu_names_rocminfo() or _get_gpu_names_torch()
        if rmi_names:
            for i, card in enumerate(cards):
                if i >= len(rmi_names):
                    break
                if not _is_instinct_name(card["name"]):
                    name = rmi_names[i]
                    cards[i]["name"]  = name
                    tok = name.split()[0]
                    cards[i]["arch"]  = GPU_ARCH_MAP.get(tok, cards[i]["arch"])
                    cards[i]["image"] = GPU_IMAGE_MAP.get(tok, GPU_IMAGE_MAP["_default"])
                    log.debug("GPU name override [%d]: %s → %s",
                              i, card["name"], name)

    return cards if cards else None


def _get_gpu_names_torch() -> list[str]:
    """
    GPU marketing names via torch.cuda (ROCm reports as cuda). Returns short tokens
    like ["MI355X", ...] with the "AMD Instinct " prefix stripped, or [] if torch/GPU
    is unavailable. Used as a fallback when rocminfo is not installed in the container.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        out: list[str] = []
        for i in range(torch.cuda.device_count()):
            n = torch.cuda.get_device_name(i).strip()
            for pfx in ("AMD Instinct ", "Instinct "):
                if n.startswith(pfx):
                    n = n[len(pfx):].strip()
                    break
            out.append(n)
        return out
    except Exception as e:  # noqa: BLE001 — telemetry helper must never raise
        log.debug("torch GPU name fallback failed: %s", e)
        return []


def _is_instinct_name(name: str) -> bool:
    """Return True if the name looks like a real AMD Instinct product token (MI300X etc.)."""
    if not name or name == "AMD GPU":
        return False
    # Reject hex IDs, SKU codes, bare integers
    import re
    if re.fullmatch(r"0x[0-9a-fA-F]+", name):     # "0x74a1"
        return False
    if re.fullmatch(r"[A-Z0-9]{6,}", name):         # "D7470100"
        return False
    # Accept if it contains a known Instinct model pattern
    return bool(re.search(r"MI\d{3}", name, re.IGNORECASE))


def _get_gpu_names_rocminfo() -> list[str]:
    """
    Parse GPU marketing names from rocminfo output.
    Returns a list (one entry per AMD Instinct GPU found), e.g. ["MI300X", "MI300X"].
    Falls back to [] if rocminfo is unavailable or no GPUs found.
    Mirrors the proven logic in components/utility.py::get_gpu_info().
    """
    import re
    rocminfo_bin = shutil.which("rocminfo") or "/opt/rocm/bin/rocminfo"
    if not os.path.isfile(rocminfo_bin) and not shutil.which("rocminfo"):
        log.debug("rocminfo not found")
        return []
    try:
        out = subprocess.check_output(
            [rocminfo_bin], text=True, timeout=10,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.SubprocessError, OSError) as e:
        log.debug("rocminfo failed: %s", e)
        return []

    names: list[str] = []
    current_marketing: str | None = None
    for line in out.splitlines():
        m = re.search(r"Marketing Name:\s*(.+)", line)
        if m:
            current_marketing = m.group(1).strip()
        n = re.search(r"Name:\s*(gfx\d+)", line)
        if n and current_marketing:
            if "Instinct" in current_marketing:
                # Strip "AMD Instinct " prefix → "MI300X", "MI350X", …
                short = current_marketing
                for pfx in ("AMD Instinct ", "Instinct "):
                    if short.startswith(pfx):
                        short = short[len(pfx):]
                        break
                names.append(short.strip())
            current_marketing = None
    return names


def _get_cpu_model() -> str:
    """Read CPU model name from /proc/cpuinfo (Linux) or sysctl (macOS)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    raw = line.split(":", 1)[1].strip()
                    # Shorten: drop redundant repetitions and trailing freq
                    # e.g. "AMD EPYC 9654 96-Core Processor" → "EPYC 9654"
                    # e.g. "Intel(R) Xeon(R) Platinum 8480+ @ 2.00GHz" → "Xeon Platinum 8480+"
                    for strip in ("(R)", "(TM)", "Processor", "CPU"):
                        raw = raw.replace(strip, "")
                    if "@" in raw:
                        raw = raw.split("@")[0]
                    raw = " ".join(raw.split())  # collapse whitespace
                    return raw
    except OSError:
        pass
    try:
        import subprocess
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                           capture_output=True, text=True, timeout=2)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "CPU"


def _query_cpu() -> dict:
    """CPU and RAM metrics via psutil, plus model name."""
    model = _get_cpu_model()
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=0.2)
        vm  = psutil.virtual_memory()
        return {
            "cpu_util":    int(cpu),
            "ram_used_gb": round(vm.used / 1e9, 1),
            "ram_total_gb": round(vm.total / 1e9, 1),
            "ram_pct":     vm.percent,
            "model":       model,
        }
    except ImportError:
        return {"cpu_util": None, "ram_used_gb": None, "ram_total_gb": None,
                "ram_pct": None, "model": model}


def _get_env_versions() -> dict:
    """Collect installed library versions."""
    def _ver(pkg: str) -> str:
        """Installed version, or "" when absent.

        Must return a FALSY miss: these are chained as `_ver("amd-monai") or _ver("monai")`
        and a "—" placeholder here short-circuits the chain, so MONAI rendered as "—" even
        though monai 1.6.0 was installed. The placeholder belongs at the call site.
        """
        try:
            from importlib.metadata import version as _v
            return _v(pkg)
        except Exception:
            return ""

    def _rocm_ver() -> str:
        for path in ("/opt/rocm/.info/version", "/opt/rocm/include/rocm-core/rocm_version.h"):
            try:
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            return line.strip()
            except OSError:
                pass
        # Fallback for pip-installed ROCm (no /opt/rocm). Prefer the launch/marketing
        # version from the wheel tag (e.g. torch 2.13.0+rocm10.0.0 → "10.0.0"), which is
        # the anniversary name customers recognise; ROCm 10.0 == HIP 7.15 under the hood,
        # so torch.version.hip ("7.15.x") is only a last resort.
        try:
            import torch, re
            m = re.search(r"\+rocm([0-9.]+)", torch.__version__)
            if m:
                return m.group(1)
            hip = getattr(torch.version, "hip", None)
            if hip:
                return hip.split("-")[0]
        except Exception:
            pass
        return "—"

    def _llama_ver() -> str:
        import re, os as _os
        host = _os.environ.get("ROCMLS_LLM_HOST", "http://localhost:8080").rstrip("/")

        # 1. Parse build info from startup log — always printed as:
        #    "build: N (commithash) with Clang ..."
        try:
            import socket as _sock
            log_path = f"/tmp/llama-server-{_sock.gethostname().split('.')[0]}.log"
            with open(log_path) as f:
                for line in f:
                    m = re.search(r"\bbuild:\s*(\d+)\s*\(([0-9a-f]{6,})\)", line, re.IGNORECASE)
                    if m:
                        build_n, commit = m.group(1), m.group(2)
                        # build counter is 1 when compiled without git tags — show commit instead
                        return f"b{build_n} ({commit[:7]})" if int(build_n) > 1 else commit[:7]
                    # fallback: "version bNNNN" format
                    m2 = re.search(r"\bversion\s+b?(\d{3,})", line, re.IGNORECASE)
                    if m2:
                        return f"b{m2.group(1)}"
        except Exception:
            pass

        # 2. /v1/models — check if server is alive; id field may contain build info
        try:
            import urllib.request, json as _json
            req = urllib.request.Request(
                f"{host}/v1/models", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=2) as r:
                data = _json.loads(r.read())
            # If reachable, server is running — report as "running" if no version found
            models = data.get("data", [])
            if models:
                model_id = models[0].get("id", "")
                m = re.search(r"b(\d{3,})", model_id)
                if m:
                    return f"b{m.group(1)}"
            return "running"
        except Exception:
            pass

        return "—"

    import sys
    return {
        "rocm":      _rocm_ver() or "—",
        "python":    f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch":     _ver("torch") or "—",
        "hipcim":    _ver("amd-hipcim") or _ver("hipcim") or _ver("cucim") or "—",
        "monai":     _ver("amd-monai")  or _ver("monai") or "—",
        "cupy":      _ver("amd-cupy")   or _ver("cupy") or "—",
        "minimap2":  "v2.24.0a3",
        "llama_cpp": _llama_ver() or "—",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Background polling thread
# ─────────────────────────────────────────────────────────────────────────────

def _poll_loop() -> None:
    """
    Daemon thread: polls GPU util every _FAST_INTERVAL seconds and full metrics
    every _SLOW_INTERVAL seconds. Results written to _CACHE under _CACHE_LOCK.
    Dash callbacks read from _CACHE — no subprocess calls on the callback thread.
    """
    global _CACHE
    last_full: float = 0.0
    env = _get_env_versions()
    _llama_ver_resolved = env.get("llama_cpp", "—") != "—"

    while True:
        try:
            now = time.time()
            do_full = (now - last_full) >= _SLOW_INTERVAL

            if do_full:
                devices = _query_gpu()
                cpu     = _query_cpu()
                last_full = now
                # Re-probe llama.cpp version on every slow cycle until resolved.
                # The server may still be loading at app startup (takes ~3 min).
                if not _llama_ver_resolved:
                    fresh = _get_env_versions()
                    if fresh.get("llama_cpp", "—") != "—":
                        env = fresh
                        _llama_ver_resolved = True
                    else:
                        env = fresh  # refresh other versions regardless
            else:
                # Cheap path: patch GPU util into cached device entries only
                with _CACHE_LOCK:
                    prev_devices = list(_CACHE.get("devices") or [])
                    cpu = dict(_CACHE.get("cpu") or {})

                devices = prev_devices  # will be patched in-place copy below
                if shutil.which("rocm-smi"):
                    fast_data = _run_smi("--showuse")
                    if fast_data:
                        card_vals = [v for k, v in fast_data.items()
                                     if isinstance(v, dict)
                                     and k.lower().startswith(("card", "gpu"))]
                        # Clamp to the number of allocated GPUs (determined by the
                        # full-path SLURM filter) so the fast path never expands
                        # the device list beyond what _query_gpu() returned.
                        if prev_devices:
                            card_vals = card_vals[:len(prev_devices)]
                        if card_vals:
                            devices = []
                            for idx, val in enumerate(card_vals):
                                base = prev_devices[idx].copy() if idx < len(prev_devices) else {}
                                util = _pct(_first(val, "GPU use (%)", "GPU Activity",
                                                   "gfx_activity", "GPU Utilization (%)"))
                                if util is not None:
                                    base["gpu_util"] = util
                                devices.append(base)

            # CPU util always fresh on fast path too (psutil is cheap)
            if not do_full:
                try:
                    import psutil
                    cpu["cpu_util"] = int(psutil.cpu_percent(interval=None))
                except Exception:
                    pass

            gpu_util_val = (devices[0].get("gpu_util") if devices else None)
            cpu_util_val = cpu.get("cpu_util")

            with _CACHE_LOCK:
                history = list(_CACHE.get("history", []))
                entry: dict = {"ts": now}
                if gpu_util_val is not None:
                    entry["gpu_util"] = gpu_util_val
                if cpu_util_val is not None:
                    entry["cpu_util"] = cpu_util_val
                if len(entry) > 1:
                    history.append(entry)
                history = history[-_HISTORY_LEN:]

                _CACHE.update({
                    "devices":   devices,
                    "cpu":       cpu,
                    "history":   history,
                    "env":       env,
                    "ts":        now,
                    "gpu_found": bool(devices),
                })

        except Exception as exc:
            log.debug("_poll_loop error: %s", exc)

        time.sleep(_FAST_INTERVAL)


def start_background_poller() -> None:
    """
    Start the background GPU/CPU polling thread. Call once at app startup.
    Safe to call multiple times — subsequent calls are no-ops.
    """
    global _POLLER_STARTED
    if _POLLER_STARTED:
        return
    _POLLER_STARTED = True
    t = threading.Thread(target=_poll_loop, daemon=True, name="gpu-sidebar-poller")
    t.start()
    log.info("GPU sidebar background poller started (fast=%.1fs, full=%.1fs)",
             _FAST_INTERVAL, _SLOW_INTERVAL)


# ─────────────────────────────────────────────────────────────────────────────
# Store management
# ─────────────────────────────────────────────────────────────────────────────

def initial_store_data() -> dict:
    """Seed value for dcc.Store('gpu-store') on app startup."""
    return {
        "ts":              time.time(),
        # False until the background poller has actually completed a probe. Without
        # this the seeded sidebar asserted "No GPU Active" on a node that has eight —
        # a confident negative rendered before anything had looked.
        "probed":          False,
        "gpu_found":       False,
        "devices":         [],
        "cpu":             {},
        "history":         [],    # list of {"ts": float, "util": int}
        "env":             _get_env_versions(),
        "last_run":        None,
        "running_context": None,  # {"product": str, "stage": str, "ts": float}
    }


def poll_and_update(current: dict | None) -> dict:
    """
    Called on every dcc.Interval tick. Reads from the background-thread cache
    (no subprocess calls on the callback thread) and merges with store state.
    """
    if current is None:
        current = initial_store_data()

    with _CACHE_LOCK:
        devices  = _CACHE.get("devices")
        cpu      = dict(_CACHE.get("cpu") or {})
        history  = list(_CACHE.get("history") or [])
        env      = _CACHE.get("env") or current.get("env") or _get_env_versions()

    return {
        "ts":              time.time(),
        # _CACHE["devices"] is None until the first probe completes; [] means probed
        # and genuinely none present. Only the latter justifies "No GPU Active".
        "probed":          devices is not None,
        "gpu_found":       bool(devices),
        "devices":         devices or [],
        "cpu":             cpu,
        "history":         history,
        "env":             env,
        "last_run":        current.get("last_run"),
        "running_context": current.get("running_context"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar HTML builders
# ─────────────────────────────────────────────────────────────────────────────

def _progress_row(label: str, value_str: str, pct: int | None,
                  bar_color: str = AMD_TEAL, tooltip: str = "") -> html.Div:
    bar = html.Div(
        className="sidebar-progress-wrap",
        children=html.Div(
            className="sidebar-progress-fill",
            style={"width": f"{pct}%", "background": bar_color}
        ),
    ) if pct is not None else html.Span()

    label_el = html.Span(
        label, className="sidebar-metric-label",
        title=tooltip, style={"cursor": "help"} if tooltip else {},
    )
    return html.Div([
        label_el,
        bar,
        html.Span(value_str, className="sidebar-metric-value"),
    ], className="sidebar-metric-row")


def _env_row(key: str, val: str) -> html.Div:
    return html.Div([
        html.Span(key, className="env-key"),
        html.Span(val, className="env-val"),
    ], className="env-row")


def _sparkline(history: list[dict], gpu_found: bool = True) -> dcc.Graph:
    """
    Combined GPU + CPU utilisation chart matching the main chart colour scheme:
      GPU → AMD Red  (#ED1C24) with red fill
      CPU → Amber    (#FFB300) with amber fill
    When no GPU is present only the CPU trace is drawn.
    Both traces are left-padded to keep the chart a consistent 20-point width.
    """
    MIN_PTS = 20

    def _pad(vals: list, length: int) -> list:
        pad = max(0, length - len(vals))
        return [None] * pad + vals

    gpu_y = _pad([h.get("gpu_util") for h in history], MIN_PTS) if history else [None] * MIN_PTS
    cpu_y = _pad([h.get("cpu_util") for h in history], MIN_PTS) if history else [None] * MIN_PTS

    # Build traces as plain dicts to bypass the plotly per-property validator that
    # probes pd.Series — which fails when pandas is partially initialized in a
    # background thread (e.g. during MONAI/torch import).
    traces = []
    if gpu_found:
        traces.append({
            "type": "scatter", "name": "GPU",
            "y": list(gpu_y), "mode": "lines",
            "line": {"color": AMD_TEAL, "width": 1.5},
            "fill": "tozeroy", "fillcolor": "rgba(0,194,225,0.10)",
            "connectgaps": False,
        })
    traces.append({
        "type": "scatter", "name": "CPU",
        "y": list(cpu_y), "mode": "lines",
        "line": {"color": GPU_WARN, "width": 1.2},
        "fill": "tozeroy", "fillcolor": "rgba(255,179,0,0.07)",
        "connectgaps": False,
    })

    fig = go.Figure({
        "data": traces,
        "layout": {
            "margin": {"l": 0, "r": 0, "t": 6, "b": 22 if gpu_found else 0},
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor":  "rgba(0,0,0,0)",
            "height": 82 if gpu_found else 60,
            "xaxis": {"visible": False},
            "yaxis": {"visible": False, "range": [0, 100]},
            "showlegend": gpu_found,
            "legend": {
                "orientation": "h", "x": 0, "y": -0.08, "yanchor": "top",
                "font": {"size": 8, "color": AMD_GRAY_L},
                "bgcolor": "rgba(0,0,0,0)",
                "itemwidth": 30,
            },
        },
    })
    h = "82px" if gpu_found else "60px"
    return dcc.Graph(figure=fig, config={"displayModeBar": False},
                     style={"height": h})


def _gpu_card(devices: list[dict]) -> html.Div:
    """Single consolidated GPU status card for all allocated GPUs."""
    if not devices:
        return html.Div()

    n     = len(devices)
    first = devices[0]
    name  = first.get("name", "AMD GPU")
    arch  = first.get("arch", "")
    image = first.get("image", GPU_IMAGE_MAP["_default"])

    # Aggregate metrics: max util, sum VRAM, max temp, sum power
    def _vals(key):    return [d[key] for d in devices if d.get(key) is not None]
    def _sum(key):     v = _vals(key); return sum(v) if v else None
    def _max(key):     v = _vals(key); return max(v) if v else None
    def _avg(key):     v = _vals(key); return sum(v) / len(v) if v else None

    gpu_util  = _max("gpu_util")   # highest util across GPUs
    vram_used = _sum("vram_used_gb")
    vram_tot  = _sum("vram_total_gb")
    vram_pct  = _avg("vram_pct")
    temp      = _max("temp_c")
    pwr       = _sum("power_w")
    pwr_cap   = _sum("power_cap_w")

    count_only = any(d.get("_count_only") for d in devices)

    name_label = f"{name} × {n}" if n > 1 else name
    vram_str   = (f"{vram_used:.0f} / {vram_tot:.0f} GB" if vram_used and vram_tot
                  else f"{vram_pct:.0f} %" if vram_pct is not None else "—")
    temp_str   = f"{int(temp)} °C"     if temp is not None else "—"
    pwr_str    = (f"{int(pwr)} / {int(pwr_cap)} W" if pwr and pwr_cap
                  else f"{int(pwr)} W" if pwr is not None else "—")

    # When SLURM only told us a count (not which GPU indices), metrics from rocm-smi
    # may belong to other users' GPUs — show "—" for util and a disclaimer.
    if count_only:
        gpu_util_display = "—"
        util_bar_pct     = None
    else:
        gpu_util_display = f"{gpu_util} %" if gpu_util is not None else "—"
        util_bar_pct     = gpu_util

    # Check whether the AI Analyst LLM is actively generating tokens — if so,
    # surface that as the most likely cause of high GPU util when no demo
    # workload is running (avoids the "why is GPU at 89% during CPU baseline?"
    # confusion from a shared MI300X).
    llm_streaming = False
    try:
        from products.llm import llm_state as _llm_state
        llm_streaming = bool(_llm_state.is_streaming("global"))
    except Exception:
        pass

    children = [
        html.Div("GPU Status", className="sidebar-card-title"),

        html.Div([
            html.Div(className="gpu-dot gpu-dot-active"),
            html.Span(name_label, className="gpu-device-name"),
            html.Span(arch, className="gpu-arch-tag") if arch else html.Span(),
        ], className="sidebar-metric-row", style={"marginBottom": "10px"}),

        html.Img(src=image, className="sidebar-hw-img",
                 style={"marginBottom": "10px"}),

        _progress_row("GPU Util", gpu_util_display, util_bar_pct, AMD_TEAL,
                      tooltip=("Whole-GPU compute utilisation — covers every active demo "
                               "workload on this allocation."
                               + (" Includes the AI Analyst (llama.cpp)."
                                  if config.LLM_ENABLED else ""))),
    ]

    # Inline "AI Analyst running" annotation just below the GPU Util bar. Gated on the
    # feature flag too — with the analyst hidden, a stale streaming flag would otherwise
    # blame GPU utilisation on a panel that is not even on screen.
    if llm_streaming and config.LLM_ENABLED:
        children.append(html.Div([
            html.Span("⬤ ", style={"color": AMD_TEAL, "fontSize": "0.55rem"}),
            html.Span("AI Analyst generating — counts toward GPU util",
                      style={"fontSize": "0.62rem", "color": AMD_TEAL,
                             "fontStyle": "italic"}),
        ], style={"marginTop": "-4px", "marginBottom": "6px", "paddingLeft": "2px"}))

    children.extend([
        _progress_row("VRAM",      vram_str,   vram_pct, AMD_TEAL),
        _progress_row("Temp",      temp_str,   None),
        _progress_row("Power",     pwr_str,    None),
    ])

    if count_only:
        children.append(html.Div(
            "⚠ GPU index unknown — util may reflect other jobs on this node.",
            style={
                "fontSize": "0.62rem", "color": "#888", "fontStyle": "italic",
                "marginTop": "8px", "lineHeight": "1.4",
            },
        ))

    return html.Div(className="sidebar-card", children=children)


def _cpu_image_src(model: str) -> str:
    """Pick the right CPU image from CPU_IMAGE_MAP based on the CPU model string."""
    if "EPYC" in model.upper():
        return CPU_IMAGE_MAP["EPYC"]
    return CPU_IMAGE_MAP["_default"]


def _cpu_card(cpu: dict, no_gpu: bool = False, probing: bool = False) -> html.Div:
    """CPU metrics card. Shows model name, EPYC/CPU image, util, RAM."""
    util      = cpu.get("cpu_util")
    ram_used  = cpu.get("ram_used_gb")
    ram_tot   = cpu.get("ram_total_gb")
    ram_pct   = cpu.get("ram_pct")
    model     = cpu.get("model", "CPU")
    util_str  = f"{util} %" if util is not None else "—"
    ram_str   = (f"{ram_used} / {ram_tot} GB" if ram_used and ram_tot
                 else f"{ram_pct} %"         if ram_pct  is not None else "—")

    children: list = [html.Div("CPU / System", className="sidebar-card-title")]

    if probing:
        # Truthful interim state: rocm-smi has not answered yet. Claiming no GPU here
        # is simply wrong on a GPU node and is the first thing a viewer sees.
        children.append(html.Div(className="cpu-warning-banner cpu-banner--probing",
                                 style={"marginBottom": "10px"}, children=[
            html.Span("◴", className="cpu-warning-icon"),
            html.Div([
                html.Span("Detecting GPU…", className="cpu-warning-title"),
                "Querying ROCm for attached AMD Instinct devices.",
            ], className="cpu-warning-text"),
        ]))
    elif no_gpu:
        children.append(html.Div(className="cpu-warning-banner",
                                 style={"marginBottom": "10px"}, children=[
            html.Span("⚠", className="cpu-warning-icon"),
            html.Div([
                html.Span("No GPU Active", className="cpu-warning-title"),
                "AMD Instinct GPU not detected.",
            ], className="cpu-warning-text"),
        ]))

    # Model name row + CPU product image
    children.append(html.Div(style={"display": "flex", "alignItems": "center",
                                    "gap": "10px", "marginBottom": "10px"}, children=[
        html.Img(src=_cpu_image_src(model),
                 className="sidebar-hw-img",
                 style={"width": "80px", "height": "80px",
                        "objectFit": "contain", "flexShrink": "0"}),
        html.Span(model, style={"color": AMD_WHITE, "fontSize": "0.72rem",
                                "fontWeight": "600", "lineHeight": "1.3",
                                "wordBreak": "break-word"}),
    ]))

    children += [
        _progress_row("CPU Util", util_str, util, GPU_WARN),
        _progress_row("RAM",      ram_str,  ram_pct, GPU_WARN),
    ]

    return html.Div(className="sidebar-card", children=children)


def _last_run_card(last_run: dict | None) -> html.Div:
    if not last_run:
        body = html.Div("No benchmark run yet.",
                        style={"color": AMD_GRAY_L, "fontSize": "0.72rem",
                               "fontStyle": "italic"})
    else:
        speedup  = last_run.get("speedup_x")
        throughput = last_run.get("throughput_str")
        product  = last_run.get("product", "")
        mode     = last_run.get("mode", "")
        rows = []
        if product:
            rows.append(_env_row("Product", product))
        if mode:
            rows.append(_env_row("Mode", mode))
        if speedup:
            rows.append(_env_row("Speedup", f"{speedup:.2f}×"))
        if throughput:
            rows.append(_env_row("Throughput", throughput))
        body = html.Div(rows)

    return html.Div(className="sidebar-card", children=[
        html.Div("Last Run", className="sidebar-card-title"),
        body,
    ])


def _env_card(env: dict) -> html.Div:
    # Only list what the demo actually shows. A minimap2 or llama.cpp version beside a tab
    # that is hidden by flag reads as a broken feature rather than an absent one.
    rows = [
        _env_row("ROCm",       env.get("rocm",       "—")),
        _env_row("Python",     env.get("python",     "—")),
        _env_row("PyTorch",    env.get("torch",      "—")),
        _env_row("hipCIM",     env.get("hipcim",     "—")),
        _env_row("MONAI",      env.get("monai",      "—")),
        _env_row("CuPy",       env.get("cupy",       "—")),
    ]
    if config.SHOW_MINIMAP2:
        rows.append(_env_row("minimap2", env.get("minimap2", "—")))
    if config.LLM_ENABLED:
        rows.append(_env_row("llama.cpp", env.get("llama_cpp", "—")))
    return html.Div(className="sidebar-card", children=[
        html.Div("Environment", className="sidebar-card-title"),
        *rows,
    ])


_CALLOUT_TTL = 45  # seconds before the running-context callout auto-clears


def _activity_callout_card(ctx: dict | None) -> html.Div | None:
    """
    Returns an AMD_RED callout card when a product is actively running,
    or None when idle / stale (> _CALLOUT_TTL seconds old).
    """
    if not ctx:
        return None
    age = time.time() - ctx.get("ts", 0)
    if age > _CALLOUT_TTL:
        return None
    product = ctx.get("product", "")
    stage   = ctx.get("stage", "")
    label   = f"{product}  ·  {stage}" if stage else product
    # Teal left-border callout card
    return html.Div(
        style={
            "backgroundColor": "rgba(0,194,225,0.08)",
            "border": f"1px solid {AMD_TEAL}",
            "borderLeft": f"3px solid {AMD_TEAL}",
            "borderRadius": "5px",
            "padding": "8px 12px",
            "marginBottom": "8px",
        },
        children=[
            html.Div(style={"display": "flex", "alignItems": "center",
                            "gap": "7px"}, children=[
                html.Div(className="gpu-dot gpu-dot-active",
                         style={"flexShrink": "0"}),
                html.Span("GPU Active", style={
                    "color": AMD_TEAL, "fontSize": "0.65rem",
                    "fontWeight": "700", "textTransform": "uppercase",
                    "letterSpacing": "0.09em",
                }),
            ]),
            html.Div(label, style={
                "color": AMD_WHITE, "fontSize": "0.75rem",
                "marginTop": "4px", "fontWeight": "500", "lineHeight": "1.3",
            }),
            html.Div(f"↑ GPU utilisation spike caused by this run",
                     style={"color": AMD_GRAY_L, "fontSize": "0.68rem",
                            "marginTop": "3px", "fontStyle": "italic"}),
        ],
    )


def build_sidebar_content(data: dict) -> list:
    """
    Build the list of Dash components that populate the live sidebar div.
    Called by the Dash callback whenever gpu-store changes.
    GPU card shown only when a GPU is detected; CPU card always shown.
    """
    gpu_found       = data.get("gpu_found", False)
    devices         = data.get("devices",   [])
    cpu             = data.get("cpu",       {})
    history         = data.get("history",   [])
    env             = data.get("env",       {})
    last_run        = data.get("last_run")
    running_context = data.get("running_context")

    cards = []

    # Activity callout — shown above GPU card when a product is actively running
    callout = _activity_callout_card(running_context)
    if callout is not None:
        cards.append(callout)

    # GPU card — single consolidated card for all allocated GPUs
    if gpu_found and devices:
        cards.append(_gpu_card(devices))

    # CPU card — always shown; show "no GPU" notice when no GPU detected
    probing = not data.get("probed", True)
    cards.append(_cpu_card(cpu, no_gpu=not gpu_found and not probing,
                           probing=probing))

    # Combined GPU + CPU utilisation sparkline
    sparkline_title = "GPU + CPU Activity — last 3 min" if gpu_found else "CPU Activity — last 3 min"
    cards.append(html.Div(className="sidebar-card", children=[
        html.Div(sparkline_title, className="sidebar-card-title"),
        _sparkline(history, gpu_found=gpu_found),
    ]))

    # (Last-run card removed — see _last_run_card, kept for potential reuse.)

    # Environment
    cards.append(_env_card(env))

    return cards


def build_sidebar_frame() -> html.Div:
    """
    Static outer shell of the sidebar. The inner content div is populated
    dynamically by the render_gpu_sidebar() callback in app.py.
    The AI Analyst section sits above the GPU metrics, unless it is disabled.
    """
    import config
    from products.llm.llm_panel import analyst_sidebar_section
    # When the AI Analyst is disabled there is no llama.cpp server behind it, so showing
    # the panel would just park a dead widget at the top of the sidebar. Hide it rather
    # than drop it: several callbacks declare its children as Outputs, and removing the
    # components outright makes Dash raise "a nonexistent object was used in an Output".
    analyst = analyst_sidebar_section()
    if not config.LLM_ENABLED:
        analyst = html.Div(analyst, style={"display": "none"})
    return html.Div(
        id="amd-sidebar",
        className="amd-sidebar",
        children=[
            # Global stores + intervals
            dcc.Store(id="gpu-store", data=initial_store_data()),
            dcc.Store(id="llm-context-store", data=None),
            # 1 s, not 500 ms. The round trip to a demo node is ~425 ms median, so a 500 ms
            # telemetry poll keeps a request permanently in flight and competes with the
            # solution renderer for the browser's callback queue. Telemetry does not need
            # sub-second resolution; the pipeline animation does.
            dcc.Interval(id="gpu-poll-interval", interval=1000, n_intervals=0),
            dcc.Interval(id="llm-health-interval", interval=30_000, n_intervals=0),
            # AI Analyst persistent panel (hidden when the analyst is disabled)
            analyst,
            # GPU/CPU metrics (dynamically updated).
            # SEEDED server-side rather than left empty. With no initial children the
            # sidebar is blank until the first gpu-poll tick completes a round trip, so
            # any delay to that callback — a competing poller on the page, a blocking
            # callback elsewhere — shows the customer an empty panel. Rendering the seed
            # here means the panel is populated in the first HTML response and the poll
            # only ever refreshes it.
            html.Div(id="gpu-sidebar-content",
                     children=build_sidebar_content(initial_store_data())),
        ],
    )
