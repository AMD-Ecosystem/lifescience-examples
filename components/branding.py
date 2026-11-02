# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AMD brand constants shared across all components."""

# ── Color palette (AMD Brand Guidelines 2026) ─────────────────────────────────
AMD_TEAL      = "#00C2E1"   # Instinct / ROCm / AI — primary accent for AMD Life Science
AMD_TEAL_MUTED = "rgba(0,194,225,0.15)"
AMD_RED       = "#ED1C24"   # Radeon-only — use only for pathology/TUMOR labels in MONAI
AMD_RED_HOVER = "#C41019"
AMD_RED_MUTED = "rgba(237,28,36,0.15)"
AMD_DARK      = "#111111"
AMD_DARK_2    = "#1A1A1A"
AMD_DARK_3    = "#242424"
AMD_DARK_4    = "#2E2E2E"
AMD_GRAY      = "#6B6B6B"
AMD_GRAY_L    = "#9E9E9E"
AMD_WHITE     = "#FFFFFF"
AMD_OFF_WHITE = "#F5F5F5"
AMD_BORDER    = "#333333"

# ── Semantic colours ──────────────────────────────────────────────────────────
GPU_ACTIVE    = "#00C853"   # green  — GPU detected and running
GPU_WARN      = "#FFB300"   # amber  — CPU-only / GPU idle
GPU_ERROR     = "#FF6D00"   # orange — GPU error state

# ── GPU product → GFX architecture map ───────────────────────────────────────
GPU_ARCH_MAP: dict[str, str] = {
    "MI300X":  "gfx942",
    "MI300A":  "gfx942",
    "MI325X":  "gfx942",
    "MI350X":  "gfx950",
    "MI355X":  "gfx950",
    "MI210":   "gfx90a",
    "MI250":   "gfx90a",
    "MI250X":  "gfx90a",
}

# ── Hardware image map (served from assets/) ──────────────────────────────────
GPU_IMAGE_MAP: dict[str, str] = {
    # Exploded/beauty shots (existing)
    "MI300X":  "/assets/brand/hardware/mi300x.png",
    "MI300A":  "/assets/brand/hardware/mi300a.png",
    # MI350-AC-Series beauty shot (AMD brand kit, 2026-05) — exposed-die OAM render
    "MI350":   "/assets/brand/hardware/mi350_series_beauty.png",
    "MI350X":  "/assets/brand/hardware/mi350_series_beauty.png",
    "MI355X":  "/assets/brand/hardware/mi350_series_beauty.png",
    # Face shots from AMD official brand kit (Instinct.zip 2026-05-16)
    "MI300X_face":  "/assets/brand/hardware/mi300x_delidded.png",
    "MI300A_face":  "/assets/brand/hardware/mi300a_face.png",
    "_default": "/assets/brand/hardware/mi300x.png",
}

# ── CPU image map (served from assets/) ───────────────────────────────────────
CPU_IMAGE_MAP: dict[str, str] = {
    # AMD EPYC — from official brand kit (EPYC.zip 2026-05-16)
    "EPYC":     "/assets/brand/cpu/epyc_genoa_face.png",
    "_default": "/assets/brand/cpu/epyc_genoa_face.png",
}

FONT_STACK = "'Inter', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO  = "'JetBrains Mono', 'Fira Code', 'Courier New', monospace"
