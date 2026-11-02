# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
System and user prompt templates for the AI Analyst panel.
One system prompt base + per-context specializations.
One user prompt builder per context (training, inference, minimap2).
"""

from typing import Optional


# ── Device metrics snapshot ───────────────────────────────────────────────────

def get_device_snapshot() -> dict:
    """
    Read current GPU/CPU metrics from the sidebar polling cache.
    Returns empty dict if sidebar poller hasn't started yet.
    """
    try:
        from components.gpu_sidebar import _CACHE, _CACHE_LOCK
        with _CACHE_LOCK:
            devices = list(_CACHE.get("devices") or [])
            cpu     = dict(_CACHE.get("cpu", {}))
        gpu = devices[0] if devices else {}
        return {
            "gpu_util_pct":  gpu.get("gpu_util"),
            "vram_used_gb":  gpu.get("vram_used_gb"),
            "vram_total_gb": gpu.get("vram_total_gb"),
            "vram_pct":      gpu.get("vram_pct"),
            "gpu_temp_c":    gpu.get("temp_c"),
            "gpu_power_w":   gpu.get("power_w"),
            "gpu_name":      gpu.get("name"),
            "cpu_pct":       cpu.get("pct"),
        }
    except Exception:
        return {}


def _device_clause(snap: dict) -> str:
    """Build a short device-metrics sentence from a snapshot dict."""
    parts = []
    if snap.get("gpu_util_pct") is not None:
        parts.append(f"GPU utilisation {snap['gpu_util_pct']}%")
    if snap.get("vram_used_gb") is not None and snap.get("vram_total_gb") is not None:
        parts.append(f"VRAM {snap['vram_used_gb']:.1f} / {snap['vram_total_gb']:.0f} GB")
    if snap.get("gpu_temp_c") is not None:
        parts.append(f"{snap['gpu_temp_c']}°C")
    if snap.get("gpu_power_w") is not None:
        parts.append(f"{snap['gpu_power_w']:.0f} W")
    if snap.get("cpu_pct") is not None:
        parts.append(f"CPU {snap['cpu_pct']:.0f}%")
    if not parts:
        return ""
    return "Live device telemetry: " + ", ".join(parts) + ". "


# ── Shared base ───────────────────────────────────────────────────────────────
_BASE_SYSTEM = (
    "You are an AMD ROCm AI performance analyst delivering accurate, technically credible live commentary "
    "during a GPU-accelerated demo on AMD Instinct hardware for a technical audience. "
    "Your output MUST be exactly two short paragraphs — four to six sentences total. "
    "Sentence 1: state the most significant performance fact from the data provided — accurately. "
    "Remaining sentences: technical interpretation and GPU relevance. "
    "CRITICAL ACCURACY RULES: "
    "A speedup ratio less than 1.0× (e.g. 0.18×, 0.27×) means the GPU is SLOWER than the CPU — "
    "NEVER describe such a value as a 'speedup', 'acceleration', 'impressive', or any positive framing. "
    "If the GPU is slower than CPU for the current run, explain why honestly (e.g. fixed init overhead, small dataset). "
    "Only claim GPU advantage when the data shows a ratio strictly greater than 1.0×. "
    "Do NOT use markdown, bullet lists, headers, or code blocks. "
    "Do NOT pad with qualifications, 'it is worth noting', filler phrases, or vague future tense. "
    "Do NOT start with 'I' or 'As an AI'. "
    "Omit pleasantries. Be direct, honest, and data-driven."
)


# ── MONAI Training ─────────────────────────────────────────────────────────────
MONAI_TRAINING_SYSTEM = _BASE_SYSTEM + (
    " You have deep expertise in medical image segmentation and pathology AI."
)


def monai_training_starting_prompt(
    model_name: str,
    dataset: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: str,
    gpu_name: str,
    device_snap: Optional[dict] = None,
) -> str:
    dev_clause = _device_clause(device_snap or {})
    return (
        f"Training {model_name} on '{dataset}' is launching now on {gpu_name} via ROCm. "
        f"Run: {epochs} epochs, batch size {batch_size}, learning rate {learning_rate:.0e}. "
        f"{dev_clause}"
        "In two short paragraphs: (1) what this model does clinically and why it matters; "
        "(2) what kind of workload this is for a GPU (memory bandwidth vs compute bound, batch patterns). "
        "Do NOT cite any speedup numbers or performance figures — training results are not yet available. "
        "Lead with clinical impact. Be specific and concise — no filler."
    )


def monai_training_running_prompt(
    model_name: str,
    dataset: str,
    epoch: int,
    total_epochs: int,
    current_loss: float,
    best_dice: float,
    elapsed_s: float,
    gpu_name: str,
    device_snap: Optional[dict] = None,
) -> str:
    dev_clause = _device_clause(device_snap or {})
    pct = int(100 * epoch / total_epochs) if total_epochs else 0
    secs_per_epoch = f"{elapsed_s/epoch:.0f} s/epoch" if epoch > 0 else ""
    return (
        f"{model_name} mid-training on {gpu_name}: epoch {epoch}/{total_epochs} "
        f"({pct}% done) in {elapsed_s:.0f} s ({secs_per_epoch}). "
        f"Training loss {current_loss:.4f}, best val Dice {best_dice:.4f}. "
        f"{dev_clause}"
        "In two short paragraphs: (1) interpret whether the loss/Dice trajectory shows healthy convergence; "
        "(2) what the elapsed-time-per-epoch figure says about MI300X throughput for this model. "
        "Be specific and direct — no filler."
    )


def monai_training_prompt(
    model_name: str,
    dataset: str,
    final_loss: float,
    best_dice: float,
    epochs_completed: int,
    elapsed_s: float,
    batch_time_ms: float,
    gpu_name: str,
    device_snap: Optional[dict] = None,
) -> str:
    dev_clause = _device_clause(device_snap or {})
    secs_per_epoch = f"{elapsed_s/epochs_completed:.0f}" if epochs_completed > 0 else "?"
    return (
        f"{model_name} training complete on {gpu_name} via ROCm: "
        f"{epochs_completed} epochs in {elapsed_s:.0f} s ({secs_per_epoch} s/epoch), "
        f"avg batch time {batch_time_ms:.1f} ms, "
        f"final loss {final_loss:.4f}, best val Dice {best_dice:.4f}. "
        f"{dev_clause}"
        "In exactly two short paragraphs: "
        "(1) interpret the Dice coefficient — what segmentation quality this represents clinically; "
        "(2) what the throughput (s/epoch, batch time) reveals about MI300X performance on this workload. "
        "Lead with the most impressive number. No filler, no hedging."
    )


# ── MONAI Inference ────────────────────────────────────────────────────────────
MONAI_INFERENCE_SYSTEM = _BASE_SYSTEM + (
    " You have deep expertise in medical image inference and model evaluation."
)


def monai_inference_starting_prompt(
    model_name: str,
    dataset: str,
    gpu_name: str,
    device_snap: Optional[dict] = None,
    amd_ms: Optional[float] = None,
) -> str:
    dev_clause = _device_clause(device_snap or {})
    # AMD-measured reference only. The model must never be handed another vendor's
    # number, because it will happily build a comparative claim out of it.
    ref_clause = ""
    if amd_ms is not None:
        ref_clause = (
            f"AMD CI reference latency for this model on MI300X: {amd_ms:.2f} ms. "
        )
    return (
        f"{model_name} inference launching on {dataset} on {gpu_name} via ROCm. "
        f"{ref_clause}"
        f"{dev_clause}"
        "In two short paragraphs: (1) what this model predicts and its clinical significance; "
        "(2) what to watch for in the results. Lead with impact. No filler."
    )


def monai_inference_prompt(
    model_name: str,
    dataset: str,
    inference_time_s: float,
    gpu_name: str,
    device_snap: Optional[dict] = None,
    amd_ms: Optional[float] = None,
) -> str:
    dev_clause = _device_clause(device_snap or {})
    perf_clause = ""
    if amd_ms is not None:
        perf_clause = (
            f"The AMD CI reference latency for this model on MI300X is {amd_ms:.2f} ms. "
        )
    return (
        f"{model_name} inference done on {dataset} on {gpu_name} via ROCm "
        f"in {inference_time_s:.2f} s. "
        f"{perf_clause}"
        f"{dev_clause}"
        "In two short paragraphs: (1) what the result means clinically — quality, confidence; "
        "(2) the GPU performance story. Lead with the most impressive fact. No filler."
    )


# ── minimap2 Alignment ─────────────────────────────────────────────────────────
MINIMAP2_SYSTEM = _BASE_SYSTEM + (
    " You have deep expertise in genomics, DNA sequence alignment, "
    "and high-performance computing for bioinformatics."
)

MINIMAP2_PRESET_CONTEXT: dict[str, str] = {
    "map-ont": (
        "Oxford Nanopore Technology (ONT) long reads — ultra-long sequencing reads "
        "used for structural variant detection, methylation analysis, and phasing. "
        "This is the highest-impact preset for GPU acceleration."
    ),
    "map-hifi": (
        "PacBio HiFi (CCS) long reads — highly accurate long reads (>99.9%) used "
        "for de novo genome assembly and clinical variant calling."
    ),
    "map-pb": (
        "PacBio CLR (continuous long reads) — raw PacBio reads with higher error rates; "
        "used for large structural variant calling."
    ),
    "sr": (
        "Short reads (Illumina) — paired-end reads used for germline variant calling "
        "and population genomics studies."
    ),
    "splice": (
        "Spliced alignment — maps RNA-seq long reads to a reference genome, "
        "handling exon-intron boundaries for transcriptomics."
    ),
    "asm5": (
        "Assembly-to-reference alignment — aligns whole genome assemblies "
        "for comparative genomics and structural variant discovery."
    ),
}

MINIMAP2_KNOWN_SPEEDUPS: dict[str, dict[str, Optional[float]]] = {
    "map-ont":  {"gpu_chain": 2.3,  "gpu_align": None},
    "map-hifi": {"gpu_align": 1.39, "gpu_chain": None},
    "map-pb":   {"gpu_align": 1.71, "gpu_chain": None},
}

MINIMAP2_GPU_MODE_DESC: dict[str, str] = {
    "gpu_align": (
        "GPU-accelerated alignment (--gpu-align) — base-pair-level extension of candidate "
        "alignments using AMD HIP kernels, the most computationally intensive step"
    ),
    "gpu_chain": (
        "GPU-accelerated chaining (--gpu-chain) — identifies optimal chains of k-mer anchors "
        "across each read using AMD HIP kernels, enabling the CPU aligner to process only "
        "high-confidence candidates"
    ),
}


def get_speedup_for_prompt(
    preset: str, gpu_mode: str, is_full_dataset: bool
) -> Optional[float]:
    """Return the known speedup for this preset+mode only at full human genome scale."""
    if not is_full_dataset:
        return None
    return MINIMAP2_KNOWN_SPEEDUPS.get(preset, {}).get(gpu_mode)


def minimap2_starting_prompt(
    preset: str,
    reference: str,
    query_desc: str,
    threads: int,
    gpu_mode: str,
    device_snap: Optional[dict] = None,
) -> str:
    preset_ctx = MINIMAP2_PRESET_CONTEXT.get(preset, "")
    mode_desc  = MINIMAP2_GPU_MODE_DESC.get(gpu_mode, gpu_mode)
    return (
        f"minimap2 {preset} alignment pipeline has just started on AMD Instinct: "
        f"{mode_desc}, {threads} threads, aligning {query_desc} to {reference}. "
        f"Stage 1 (CPU baseline) is now running — no GPU results are available yet. "
        f"Preset context: {preset_ctx} "
        "In two short paragraphs: (1) what this preset is used for clinically or in research; "
        "(2) why GPU acceleration is the key advantage for this workload. "
        "Do NOT cite any speedup numbers or performance figures — results are not yet available. "
        "Lead with biological or clinical impact. No filler."
    )


def minimap2_prompt(
    preset: str,
    reference: str,
    query_desc: str,
    threads: int,
    gpu_mode: str,
    elapsed_s: float,
    total_reads: Optional[int] = None,
    mapped_reads: Optional[int] = None,
    pct_mapped: Optional[float] = None,
    speedup: Optional[float] = None,
    device_snap: Optional[dict] = None,
) -> str:
    preset_ctx = MINIMAP2_PRESET_CONTEXT.get(preset, "")
    mode_desc  = MINIMAP2_GPU_MODE_DESC.get(gpu_mode, gpu_mode)
    dev_clause = _device_clause(device_snap or {})

    stats_clause = ""
    if total_reads and mapped_reads and pct_mapped is not None:
        stats_clause = (
            f"Out of {total_reads:,} reads, {mapped_reads:,} "
            f"({pct_mapped:.1f}%) were successfully mapped. "
        )

    speedup_clause = ""
    if speedup is not None:
        if speedup >= 1.0:
            speedup_clause = (
                f"This run achieves a {speedup:.2f}× end-to-end speedup over "
                f"upstream lh3/minimap2 v2.24 running on CPU. "
            )
        else:
            # GPU is slower than CPU — HIP init overhead dominates small datasets.
            # Do NOT send this number to the model as a "speedup" — it will misframe it.
            speedup_clause = (
                f"IMPORTANT CONTEXT: The measured GPU/CPU wall-time ratio is {speedup:.2f}× "
                f"— this means the GPU pipeline is currently SLOWER than the CPU baseline on this dataset. "
                f"This is expected: HIP GPU context initialisation adds a fixed overhead (~60–100 s) that "
                f"dominates small or synthetic datasets. At full human genome scale the GPU is faster. "
                f"Do NOT describe {speedup:.2f}× as a 'speedup', 'acceleration', or any positive framing. "
                f"Explain honestly that this overhead is expected at this scale and that real gains appear on larger data. "
            )

    perf_instruction = (
        "In two short paragraphs: (1) interpret the alignment results — mapping rate and what it means biologically; "
        "(2) explain the GPU performance result accurately — if the GPU was faster, quantify the benefit; "
        "if it was slower (ratio < 1×), explain the HIP initialisation overhead and when GPU shines. "
        "Never describe a value less than 1× as a speedup, acceleration, or improvement. Be honest and direct."
    )

    return (
        f"minimap2 {preset} alignment done in {elapsed_s:.0f} s using {mode_desc} "
        f"on AMD Instinct: {query_desc} aligned to {reference}, {threads} threads. "
        f"{stats_clause}"
        f"{speedup_clause}"
        f"{dev_clause}"
        f"Preset context: {preset_ctx} "
        f"{perf_instruction}"
    )
