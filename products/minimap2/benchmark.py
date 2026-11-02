# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
minimap2 benchmark runner.

All subprocess calls are isolated here; viz.py and layout.py stay I/O-free.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import config

log = logging.getLogger(__name__)

# ── Data paths ────────────────────────────────────────────────────────────────
_SCRATCH_INPUT   = config.SCRATCH_ROOT / "minimap2/input"
_SCRATCH_1PCT    = _SCRATCH_INPUT / "preset_data_1pct"
_SCRATCH_FULL    = _SCRATCH_INPUT / "preset_data"
_REF_SCRATCH     = _SCRATCH_INPUT / "ref.fa"
_DEMO_BASE       = Path("demo/data/minimap2")
_REF_DEMO        = _DEMO_BASE / "ref-chr1.fa"

# Intermediate public datasets (downloaded via scripts/download_intermediate_datasets.sh)
_INTER_BASE      = Path("demo/data/minimap2/intermediate")
_INTER_REF_CHR20 = _INTER_BASE / "ref-chr20.fa"    # GRCh38 chr20, ~64 MB
_INTER_REF_CHR22 = _INTER_BASE / "ref-chr22.fa"    # GRCh38 chr22, ~51 MB
_INTER_HIFI      = _INTER_BASE / "hg002-chr20-hifi.fastq.gz"   # ~130k PacBio HiFi reads
_INTER_ONT       = _INTER_BASE / "hg002-chr22-ont.fastq.gz"    # ~50k ONT R10.4 reads

# Open BLEND benchmark datasets (Zenodo, CC-BY 4.0 — direct HTTP download, no samtools needed)
_ECOLI_REF       = _INTER_BASE / "ecoli-k12.fa"                # E. coli K-12 MG1655 reference
_ECOLI_HIFI      = _INTER_BASE / "ecoli-hifi.fastq.gz"         # E. coli HiFi 100× (Zenodo 5781418)
_ECOLI_CLR       = _INTER_BASE / "ecoli-clr.fastq.gz"          # E. coli CLR 112× (Zenodo 6326923)
_YEAST_REF       = _INTER_BASE / "yeast-s288c.fa"              # S. cerevisiae S288C reference
_YEAST_ONT       = _INTER_BASE / "yeast-ont.fastq.gz"          # Yeast ONT simulated (Zenodo 6326964)

_MODE_FILES: dict[str, dict] = {
    "map-ont": {
        "reads_scratch": "10_10_23_R1041_HPRC_NA18565_1_dorado0.6.0_sup4.3.0_5mCG_5hmCG.fastq",
        "reads_demo":    "map-ont-1pct.fastq",
        "preset":        "map-ont",
        "label":         "Nanopore (map-ont)",
        "sample_id":     "HPRC NA18565",
        "tech_desc":     "Oxford Nanopore long reads (~12 kb, R10.4.1 kit)",
    },
    "map-hifi": {
        "reads_scratch": "HG02486.m64076_200211_192227.dc.q20.fastq",
        "reads_demo":    "map-hifi-1pct.fastq",
        "preset":        "map-hifi",
        "label":         "PacBio HiFi (map-hifi)",
        "sample_id":     "HPRC HG02486",
        "tech_desc":     "PacBio HiFi long reads (~15 kb, >99.5% accuracy)",
    },
    "map-pb": {
        "reads_scratch": "m141224_220915_42177.subreads.fasta",
        "reads_demo":    "map-pb-1pct.fasta",
        "preset":        "map-pb",
        "label":         "PacBio CLR (map-pb)",
        "sample_id":     "PBCCS m141224",
        "tech_desc":     "PacBio CLR long reads (~8 kb, ~88% accuracy)",
    },
}

# GPU run modes available in this build
GPU_MODES = {
    "gpu_chain": {"label": "GPU Chain (--gpu-chain)",      "args": ["--gpu-chain"]},
    "gpu_align": {"label": "GPU Align (--gpu-align)",      "args": ["--gpu-align"]},
    "gpu_both":  {"label": "GPU Chain+Align",              "args": ["--gpu-chain", "--gpu-align"]},
}


def _ensure_minimap2_on_path() -> None:
    """
    If minimap2 is not on PATH, try to symlink the newest non-mi355x nightly
    build binary into ~/.local/bin so that minimap2_available() returns True
    without requiring the user to click the install button.
    """
    if shutil.which("minimap2"):
        return
    builds = config.SCRATCH_ROOT / "minimap2/builds"
    if not builds.exists():
        return
    candidates = []
    try:
        ts_dirs = list(builds.iterdir())
    except OSError:
        return
    for ts_dir in ts_dirs:
        if ts_dir.name.endswith("-mi355x"):
            continue
        binary = ts_dir / "out" / "release" / "build" / "bin" / "minimap2"
        try:
            if binary.is_file() and binary.stat().st_mode & 0o111:
                candidates.append((ts_dir.name, binary))
        except OSError:
            continue
    if not candidates:
        return
    candidates.sort(key=lambda x: x[0], reverse=True)
    prebuilt = candidates[0][1]
    dest = Path.home() / ".local" / "bin" / "minimap2"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        dest.symlink_to(prebuilt)
    except Exception:
        pass


_ensure_minimap2_on_path()


def minimap2_available() -> bool:
    return shutil.which("minimap2") is not None


def gpu_available() -> bool:
    """Return True if at least one ROCm GPU is visible via rocm-smi or /dev/kfd."""
    import os
    if os.path.exists("/dev/kfd"):
        return True
    try:
        r = subprocess.run(
            ["rocm-smi", "--showid", "--json"],
            capture_output=True, text=True, timeout=5,
        )
        return r.returncode == 0 and "card" in r.stdout.lower()
    except Exception:
        return False


# ── Dataset discovery ─────────────────────────────────────────────────────────

def list_available_datasets(mode: str) -> list[dict]:
    """
    Return dataset options for the given preset, with availability flags.
    Used to populate the dataset selector dropdown in the UI.
    """
    info = _MODE_FILES.get(mode, {})
    reads_fname = info.get("reads_scratch", "")
    sample      = info.get("sample_id", mode)
    ref_ok      = _REF_SCRATCH.exists()

    options = []

    def _lbl(avail: bool, text: str) -> str:
        return ("✓ " if avail else "") + text

    # 1% subset on scratch (per-mode subdirectory)
    reads_1pct  = _SCRATCH_1PCT / mode / reads_fname
    avail_1pct  = ref_ok and reads_1pct.exists()
    options.append({
        "label":       _lbl(avail_1pct, f"1% subset — {sample}"),
        "value":       "preset_data_1pct",
        "available":   avail_1pct,
        "size_hint":   "~200 MB",
        "source":      "On-cluster",
        "description": f"1% of the full HPRC {sample} dataset. Runs in minutes.",
    })

    # Full dataset on scratch
    reads_full  = _SCRATCH_FULL / mode / reads_fname
    avail_full  = ref_ok and reads_full.exists()
    options.append({
        "label":       _lbl(avail_full, f"Full dataset — {sample}"),
        "value":       "preset_data",
        "available":   avail_full,
        "size_hint":   "10–30 GB",
        "source":      "On-cluster",
        "description": f"Complete HPRC {sample} dataset. Benchmark-grade numbers.",
    })

    # Intermediate public datasets (downloaded via scripts/download_intermediate_datasets.sh)
    if mode == "map-hifi":
        hifi_ok = _INTER_REF_CHR20.exists() and _INTER_HIFI.exists()
        options.append({
            "label":       _lbl(hifi_ok, "HG002 chr20 — PacBio HiFi"),
            "value":       "intermediate_hifi",
            "available":   hifi_ok,
            "size_hint":   "~1 GB",
            "source":      "GIAB / PacBio (public)",
            "description": ("~130k chr20 HiFi reads. Runs in ~5 min. Good GPU speedup." if hifi_ok
                           else "Run scripts/download_intermediate_datasets.sh to fetch."),
        })
        ecoli_hifi_ok = _ECOLI_REF.exists() and _ECOLI_HIFI.exists()
        options.append({
            "label":       _lbl(ecoli_hifi_ok, "E. coli K-12 — PacBio HiFi (ENA)"),
            "value":       "ecoli_hifi",
            "available":   ecoli_hifi_ok,
            "size_hint":   "~165 MB",
            "source":      "EBI ENA DRR490210 (open access)",
            "description": ("E. coli K-12 HiFi reads. Runs in ~2 min. Great for demos." if ecoli_hifi_ok
                           else "Click Download to fetch from EBI ENA (open access, ~165 MB)."),
        })
    elif mode == "map-pb":
        ecoli_pb_ok = _ECOLI_REF.exists() and _ECOLI_CLR.exists()
        options.append({
            "label":       _lbl(ecoli_pb_ok, "E. coli K-12 — PacBio CLR (ENA)"),
            "value":       "ecoli_pb",
            "available":   ecoli_pb_ok,
            "size_hint":   "~95 MB",
            "source":      "EBI ENA SRR10207504 (open access)",
            "description": ("E. coli K-12 CLR reads. Runs in ~2 min." if ecoli_pb_ok
                           else "Click Download to fetch from EBI ENA (open access, ~95 MB)."),
        })
    elif mode == "map-ont":
        ont_ok = _INTER_REF_CHR22.exists() and _INTER_ONT.exists()
        options.append({
            "label":       _lbl(ont_ok, "HG002 chr22 — Nanopore R10"),
            "value":       "intermediate_ont",
            "available":   ont_ok,
            "size_hint":   "~1 GB",
            "source":      "GIAB / ONT Open Data (public)",
            "description": ("~50k chr22 ONT reads. Runs in ~5 min. Good GPU speedup." if ont_ok
                           else "Run scripts/download_intermediate_datasets.sh to fetch."),
        })
        yeast_ont_ok = _YEAST_REF.exists() and _YEAST_ONT.exists()
        options.append({
            "label":       _lbl(yeast_ont_ok, "Yeast S288C — Nanopore (ENA)"),
            "value":       "yeast_ont",
            "available":   yeast_ont_ok,
            "size_hint":   "~87 MB",
            "source":      "EBI ENA DRR443508 (open access)",
            "description": ("Yeast S288C ONT reads. Runs in ~3 min." if yeast_ont_ok
                           else "Click Download to fetch from EBI ENA (open access, ~87 MB)."),
        })

    # Synthetic built-in (always available)
    options.append({
        "label":       _lbl(True, "Synthetic (built-in, instant)"),
        "value":       "synthetic",
        "available":   True,
        "size_hint":   "< 1 MB",
        "source":      "Generated locally",
        "description": "Tiny generated sequence. Pipeline runs instantly. "
                       "Numbers are illustrative only.",
    })

    return options


def get_default_dataset(mode: str) -> str:
    """Return the best available dataset value for the given mode."""
    for ds in list_available_datasets(mode):
        if ds["available"] and ds["value"] != "synthetic":
            return ds["value"]
    return "synthetic"


# ── Dataset metadata (passport card) ──────────────────────────────────────────

_DATASET_METADATA: dict[tuple[str, str], dict] = {
    # (mode, dataset_key) → metadata dict
    ("map-ont", "preset_data_1pct"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "NA18565",
        "cohort": "1000 Genomes Project",
        "technology": "Oxford Nanopore PromethION",
        "tech_short": "Nanopore",
        "read_count_est": "~2,500 reads",
        "coverage_est": "~0.04×",
        "mean_read_len_est": "~12 kb",
        "size_hint": "~200 MB",
        "source": "1000 Genomes / HPRC",
    },
    ("map-ont", "preset_data"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "NA18565",
        "cohort": "1000 Genomes Project",
        "technology": "Oxford Nanopore PromethION",
        "tech_short": "Nanopore",
        "read_count_est": "~250,000 reads",
        "coverage_est": "~4×",
        "mean_read_len_est": "~12 kb",
        "size_hint": "~30 GB",
        "source": "1000 Genomes / HPRC",
    },
    ("map-hifi", "preset_data_1pct"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "HG02486",
        "cohort": "HPRC (Human Pangenome)",
        "technology": "PacBio Revio (HiFi)",
        "tech_short": "PacBio HiFi",
        "read_count_est": "~800 reads",
        "coverage_est": "~0.02×",
        "mean_read_len_est": "~15 kb",
        "size_hint": "~200 MB",
        "source": "HPRC",
    },
    ("map-hifi", "preset_data"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "HG02486",
        "cohort": "HPRC (Human Pangenome)",
        "technology": "PacBio Revio (HiFi)",
        "tech_short": "PacBio HiFi",
        "read_count_est": "~80,000 reads",
        "coverage_est": "~2×",
        "mean_read_len_est": "~15 kb",
        "size_hint": "~10 GB",
        "source": "HPRC",
    },
    ("map-pb", "preset_data_1pct"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "m141224",
        "cohort": "SRA (NCBI)",
        "technology": "PacBio CLR",
        "tech_short": "PacBio CLR",
        "read_count_est": "~3,000 reads",
        "coverage_est": "~0.03×",
        "mean_read_len_est": "~8 kb",
        "size_hint": "~200 MB",
        "source": "SRA",
    },
    ("map-pb", "preset_data"): {
        "organism": "Human",
        "genome": "GRCh38",
        "sample": "m141224",
        "cohort": "SRA (NCBI)",
        "technology": "PacBio CLR",
        "tech_short": "PacBio CLR",
        "read_count_est": "~300,000 reads",
        "coverage_est": "~3×",
        "mean_read_len_est": "~8 kb",
        "size_hint": "~20 GB",
        "source": "SRA",
    },
}

_SYNTHETIC_METADATA = {
    "organism": "Synthetic",
    "genome": "chr1-sim",
    "sample": "—",
    "cohort": "—",
    "technology": "Synthetic generator",
    "tech_short": "Synthetic",
    "read_count_est": "20 reads",
    "coverage_est": "—",
    "mean_read_len_est": "500 bp",
    "size_hint": "< 1 MB",
    "source": "Generated locally",
}

_INTERMEDIATE_METADATA: dict[str, dict] = {
    "intermediate_hifi": {
        "organism": "Human",
        "genome": "GRCh38 chr20",
        "sample": "HG002",
        "cohort": "GIAB (Genome in a Bottle)",
        "technology": "PacBio Revio (HiFi)",
        "tech_short": "PacBio HiFi",
        "read_count_est": "~130k reads",
        "coverage_est": "~30×",
        "mean_read_len_est": "~15 kb",
        "size_hint": "~1 GB",
        "source": "GIAB / PacBio",
    },
    "intermediate_ont": {
        "organism": "Human",
        "genome": "GRCh38 chr22",
        "sample": "HG002",
        "cohort": "GIAB (Genome in a Bottle)",
        "technology": "Oxford Nanopore R10.4.1",
        "tech_short": "Nanopore",
        "read_count_est": "~50k reads",
        "coverage_est": "~30×",
        "mean_read_len_est": "~10 kb",
        "size_hint": "~1 GB",
        "source": "GIAB / ONT Open Data",
    },
    "ecoli_hifi": {
        "organism": "E. coli K-12 MG1655",
        "genome": "E. coli K-12",
        "sample": "DRR490210",
        "cohort": "EBI ENA (open access)",
        "technology": "PacBio Sequel II (HiFi/CCS)",
        "tech_short": "PacBio HiFi",
        "read_count_est": "varies",
        "coverage_est": "varies",
        "mean_read_len_est": "~10 kb",
        "size_hint": "~165 MB",
        "source": "EBI ENA DRR490210 (open access)",
    },
    "ecoli_pb": {
        "organism": "E. coli K-12 MG1655",
        "genome": "E. coli K-12",
        "sample": "SRR10207504",
        "cohort": "EBI ENA (open access)",
        "technology": "PacBio RS II (CLR)",
        "tech_short": "PacBio CLR",
        "read_count_est": "varies",
        "coverage_est": "varies",
        "mean_read_len_est": "~8 kb",
        "size_hint": "~95 MB",
        "source": "EBI ENA SRR10207504 (open access)",
    },
    "yeast_ont": {
        "organism": "S. cerevisiae (yeast)",
        "genome": "S288C",
        "sample": "DRR443508",
        "cohort": "EBI ENA (open access)",
        "technology": "Oxford Nanopore (MinION)",
        "tech_short": "Nanopore",
        "read_count_est": "varies",
        "coverage_est": "varies",
        "mean_read_len_est": "~8 kb",
        "size_hint": "~87 MB",
        "source": "EBI ENA DRR443508 (open access)",
    },
}


def get_dataset_metadata(mode: str, dataset_key: str) -> dict:
    """Return hardcoded passport-card metadata for (mode, dataset_key)."""
    if dataset_key == "synthetic":
        return _SYNTHETIC_METADATA
    if dataset_key in _INTERMEDIATE_METADATA:
        return _INTERMEDIATE_METADATA[dataset_key]
    return _DATASET_METADATA.get((mode, dataset_key), {
        "organism": "Unknown",
        "genome": "—",
        "sample": "—",
        "cohort": "—",
        "technology": "Unknown",
        "tech_short": "—",
        "read_count_est": "—",
        "coverage_est": "—",
        "mean_read_len_est": "—",
        "source": "—",
    })


_ref_seq_cache: str | None = None


def sample_reference_for_display(dataset_key: str, n_bases: int = 300) -> tuple[str, int]:
    """
    Return (preview_seq, actual_chr1_length_hint) where preview_seq is the first
    n_bases of the reference genome and actual_chr1_length_hint is the approximate
    chr1 length (248,956,422 for GRCh38) for display purposes.
    Returns ("", 0) if not available.
    """
    _GRCh38_CHR1_LEN = 248_956_422  # GRCh38 chr1 length in bp

    global _ref_seq_cache
    if _ref_seq_cache is not None:
        return _ref_seq_cache[:n_bases], _GRCh38_CHR1_LEN

    if dataset_key == "synthetic":
        seq = "ACGTGCATGCTAGCTAGCGCTAGCTAGCATGCGCATGCTAGCTAGCATGCGCATGCATG" * 6
        _ref_seq_cache = seq
        preview = seq[:n_bases]
        return preview, len(seq)

    # Prefer scratch ref; fall back to demo ref
    candidates = [_REF_SCRATCH, _REF_DEMO]
    for ref_path in candidates:
        if not ref_path.exists():
            continue
        try:
            # Read ahead up to 50 kb to skip past the N-run at the chr1 telomere
            raw_seq = ""
            with ref_path.open("r", errors="replace") as fh:
                budget = 50_000
                in_seq = False
                for line in fh:
                    if line.startswith(">"):
                        if in_seq:
                            break
                        in_seq = True
                        continue
                    if in_seq:
                        raw_seq += line.rstrip()
                        budget -= len(line)
                        if budget <= 0:
                            break

            # Skip past leading N-runs; find first real ACGT region
            first_real = next(
                (i for i, c in enumerate(raw_seq) if c.upper() in "ACGT"),
                0,
            )
            seq = raw_seq[first_real : first_real + n_bases]
            if seq and any(c in "ACGTacgt" for c in seq):
                _ref_seq_cache = seq
                return seq[:n_bases], _GRCh38_CHR1_LEN
        except Exception:
            continue

    return "", 0


# ── Read length sampling (for histogram) ──────────────────────────────────────

_read_length_cache: dict[tuple[str, str], list[int]] = {}


def sample_read_lengths(mode: str, dataset_key: str, max_reads: int = 2000) -> list[int]:
    """
    Sample read lengths from the dataset FASTQ/FASTA file.

    Parses every 4th line (FASTQ) or sequence lines after '>' (FASTA).
    Results are cached per (mode, dataset_key) to avoid re-parsing.
    Returns an empty list if the file is unavailable or unreadable.
    """
    cache_key = (mode, dataset_key)
    if cache_key in _read_length_cache:
        return _read_length_cache[cache_key]

    if dataset_key == "synthetic":
        import random as _random
        rng = _random.Random({"map-ont": 11, "map-hifi": 22, "map-pb": 33}.get(mode, 0))
        if mode == "map-hifi":
            lengths = [int(rng.gauss(15000, 2500)) for _ in range(500)]
        elif mode == "map-ont":
            lengths = (
                [int(rng.gauss(3500, 800)) for _ in range(250)]
                + [int(rng.gauss(18000, 5000)) for _ in range(250)]
            )
        else:  # map-pb CLR
            lengths = [int(abs(rng.gauss(12000, 8000)) + 500) for _ in range(500)]
        lengths = [max(200, l) for l in lengths]
        _read_length_cache[cache_key] = lengths
        return lengths

    ref, reads = _resolve_inputs_for_key(mode, dataset_key)
    if reads is None or not reads.exists():
        return []

    suffix = reads.suffix.lower()
    lengths: list[int] = []

    try:
        with reads.open("r", errors="replace") as fh:
            if suffix in (".fastq", ".fq"):
                # FASTQ: line 1=header, line 2=seq, line 3=+, line 4=qual
                line_num = 0
                for line in fh:
                    line_num += 1
                    if line_num % 4 == 2:          # sequence lines only
                        lengths.append(len(line.rstrip()))
                    if len(lengths) >= max_reads:
                        break
            else:
                # FASTA: collect lengths of sequence lines following '>' headers
                collecting = False
                current_len = 0
                for line in fh:
                    line = line.rstrip()
                    if line.startswith(">"):
                        if collecting:
                            lengths.append(current_len)
                            if len(lengths) >= max_reads:
                                break
                        collecting = True
                        current_len = 0
                    elif collecting:
                        current_len += len(line)
                if collecting and current_len > 0 and len(lengths) < max_reads:
                    lengths.append(current_len)
    except Exception:
        pass

    _read_length_cache[cache_key] = lengths
    return lengths


def sample_reads_for_display(
    mode: str,
    dataset_key: str,
    n_reads: int = 8,
    max_bases: int = 300,
) -> list[tuple[str, int]]:
    """
    Read the first n_reads sequences from the dataset file.
    Returns list of (preview_seq, actual_length) tuples.
    preview_seq is the first max_bases bases (uppercase); actual_length is the real read length.
    """
    if dataset_key == "synthetic":
        ref_seq = "ACGTGCATGCTAGCTAGCGCTAGCTAGCATGCGCATGCTAGCTAGCATGCGCATGCATG" * 9
        preview = ref_seq[:max_bases]
        return [(preview, len(preview)) for _ in range(min(n_reads, 5))]

    ref, reads = _resolve_inputs_for_key(mode, dataset_key)
    if reads is None or not reads.exists():
        return []

    suffix = reads.suffix.lower()
    result: list[tuple[str, int]] = []

    try:
        with reads.open("r", errors="replace") as fh:
            if suffix in (".fastq", ".fq"):
                line_num = 0
                for line in fh:
                    line_num += 1
                    if line_num % 4 == 2:
                        raw = line.rstrip().upper()
                        result.append((raw[:max_bases], len(raw)))
                    if len(result) >= n_reads:
                        break
            else:
                collecting = False
                current: list[str] = []
                for line in fh:
                    line = line.rstrip()
                    if line.startswith(">"):
                        if collecting and current:
                            full = "".join(current).upper()
                            result.append((full[:max_bases], len(full)))
                            if len(result) >= n_reads:
                                break
                        collecting = True
                        current = []
                    elif collecting:
                        current.append(line)
                if collecting and current and len(result) < n_reads:
                    full = "".join(current).upper()
                    result.append((full[:max_bases], len(full)))
    except Exception:
        pass

    return result


# ── Input resolution ──────────────────────────────────────────────────────────

def _resolve_inputs_for_key(mode: str, dataset_key: str) -> tuple[Path | None, Path | None]:
    """Resolve (ref, reads) paths for a specific dataset key."""
    info       = _MODE_FILES.get(mode, {})
    reads_fname = info.get("reads_scratch", "")

    if dataset_key == "preset_data_1pct":
        ref   = _REF_SCRATCH
        reads = _SCRATCH_1PCT / mode / reads_fname
        if ref.exists() and reads.exists():
            return ref, reads

    elif dataset_key == "preset_data":
        ref   = _REF_SCRATCH
        reads = _SCRATCH_FULL / mode / reads_fname
        if ref.exists() and reads.exists():
            return ref, reads

    elif dataset_key == "intermediate_hifi":
        if _INTER_REF_CHR20.exists() and _INTER_HIFI.exists():
            return _INTER_REF_CHR20, _INTER_HIFI

    elif dataset_key == "intermediate_ont":
        if _INTER_REF_CHR22.exists() and _INTER_ONT.exists():
            return _INTER_REF_CHR22, _INTER_ONT

    elif dataset_key == "ecoli_hifi":
        if _ECOLI_REF.exists() and _ECOLI_HIFI.exists():
            return _ECOLI_REF, _ECOLI_HIFI

    elif dataset_key == "ecoli_pb":
        if _ECOLI_REF.exists() and _ECOLI_CLR.exists():
            return _ECOLI_REF, _ECOLI_CLR

    elif dataset_key == "yeast_ont":
        if _YEAST_REF.exists() and _YEAST_ONT.exists():
            return _YEAST_REF, _YEAST_ONT

    return None, None


def _resolve_inputs(mode: str, dataset_key: str = "auto") -> tuple[Path | None, Path | None]:
    """Return (ref_path, reads_path) using fallback chain, or (None, None) for synthetic."""
    if dataset_key == "synthetic":
        return None, None

    if dataset_key != "auto":
        return _resolve_inputs_for_key(mode, dataset_key)

    # Auto fallback: 1pct scratch → full scratch
    for key in ("preset_data_1pct", "preset_data"):
        result = _resolve_inputs_for_key(mode, key)
        if result[0]:
            return result

    return None, None


def _synthetic_inputs(n_reads: int = 20) -> tuple[Path, Path]:
    """
    Write a synthetic FASTA pair to /tmp for pre-warming or synthetic-mode runs.
    Enough reads to produce a meaningful dot-plot while running instantly.
    """
    ref_seq  = "ACGTGCATGCTAGCTAGCGCTAGCTAGCATGCGCATGCTAGCTAGCATGCGCATGCATG" * 33 + "ACGT"
    read_seq = ref_seq[:500]
    tmp = Path(tempfile.mkdtemp(prefix="mm2_warm_"))
    (tmp / "ref.fa").write_text(f">ref\n{ref_seq}\n")
    reads_lines = "\n".join(f">read{i}\n{read_seq}" for i in range(n_reads))
    (tmp / "reads.fa").write_text(reads_lines + "\n")
    return tmp / "ref.fa", tmp / "reads.fa"


# ── GPU pre-warm ──────────────────────────────────────────────────────────────

def pre_warm_gpu(progress_cb: Callable[[str], None] | None = None) -> dict:
    """
    Run a tiny GPU-chain alignment to force HIP initialisation.
    Returns {"elapsed_s": float, "success": bool, "message": str}.
    """
    if not minimap2_available():
        return {"elapsed_s": 0.0, "success": False,
                "message": "minimap2 not found — install the package to run benchmarks."}

    ref, reads = _synthetic_inputs(n_reads=1)
    if progress_cb:
        progress_cb("Initializing AMD GPU context (one-time ~100 s overhead)…")

    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            ["minimap2", "--gpu-chain", "-ax", "map-ont",
             str(ref), str(reads), "-o", "/dev/null"],
            capture_output=True, text=True, timeout=180,
        )
        elapsed = time.perf_counter() - t0
        if r.returncode == 0:
            return {"elapsed_s": elapsed, "success": True,
                    "message": f"GPU context ready ({elapsed:.0f} s init)"}
        else:
            return {"elapsed_s": elapsed, "success": False,
                    "message": f"GPU pre-warm failed (rc={r.returncode}) — falling back to CPU"}
    except subprocess.TimeoutExpired:
        return {"elapsed_s": 180.0, "success": False,
                "message": "GPU pre-warm timed out after 180 s"}
    except Exception as exc:
        return {"elapsed_s": 0.0, "success": False, "message": str(exc)}
    finally:
        try:
            import shutil as _sh
            if ref.parent.name.startswith("mm2_warm_"):
                _sh.rmtree(ref.parent, ignore_errors=True)
        except Exception:
            pass


# ── PAF parsing ───────────────────────────────────────────────────────────────

def _parse_paf(paf_text: str) -> dict:
    """Extract identity distribution and alignment count from PAF stdout.

    Returns:
      n_aligned        — PAF row count (one read may produce many rows)
      n_mapped_reads   — distinct query IDs that produced at least one row
      alignment_qnames — full list of query IDs per row (used by viz to
                          recompute distinct-read counts after stage merge)
    """
    identities = []
    alignments = []
    qnames = []
    qname_set: set = set()
    for line in paf_text.splitlines():
        if line.startswith("@"):
            continue
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        try:
            matches  = int(parts[9])
            aln_len  = int(parts[10])
            identity = 100.0 * matches / aln_len if aln_len > 0 else 0.0
            identities.append(identity)
            alignments.append((int(parts[7]), int(parts[8]), parts[4]))
            qname = parts[0]
            qnames.append(qname)
            qname_set.add(qname)
        except (ValueError, IndexError):
            continue
    return {
        "n_aligned":         len(identities),
        "n_mapped_reads":    len(qname_set),
        "alignment_qnames":  qnames[:2000],
        "identities":        identities[:5000],
        "alignments":        alignments[:2000],
        "paf_sample": "\n".join(paf_text.splitlines()[:10]),
    }


# ── Index cache (.mmi) ────────────────────────────────────────────────────────
# minimap2 spends real time building the in-memory index from the FASTA on every
# run. `minimap2 -d cache.mmi -x <preset> ref.fa` precomputes it; subsequent
# invocations that pass `cache.mmi` in place of the FASTA skip the indexing step
# entirely. The index is preset-specific (different k/w defaults per preset), so
# the cache key MUST include both preset and ref.
_INDEX_CACHE_DIR = Path.home() / ".cache" / "rocm-ls-demo" / "minimap2-index"


def _index_cache_path(preset: str, ref: Path) -> Path:
    """Return the .mmi path for (preset, ref). Path is deterministic per input."""
    # Filename encodes ref name + preset; subdir per preset to keep listings tidy.
    safe = ref.name.replace("/", "_")
    return _INDEX_CACHE_DIR / preset / f"{safe}.mmi"


def index_cache_status(preset: str, ref: Path) -> dict:
    """Return {available, path, size_mb, mtime} for the cached index."""
    p = _index_cache_path(preset, ref)
    if p.exists() and p.stat().st_size > 0:
        st = p.stat()
        return {"available": True, "path": str(p),
                "size_mb": st.st_size / (1024 * 1024), "mtime": st.st_mtime}
    return {"available": False, "path": str(p), "size_mb": 0.0, "mtime": 0.0}


def build_index_cache(preset: str, ref: Path,
                      progress_cb: Callable[[str], None] | None = None,
                      timeout: int = 1800) -> dict:
    """Build a .mmi index for (preset, ref). Returns {ok, path, wall_s, error}.

    Writes atomically (.mmi.part → rename) so a killed build never leaves a
    half-written file that index_cache_status() would report as available.
    """
    if not minimap2_available():
        return {"ok": False, "error": "minimap2 not installed"}
    if not ref.exists():
        return {"ok": False, "error": f"reference not found: {ref}"}
    out = _index_cache_path(preset, ref)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    if progress_cb:
        progress_cb(f"Building {preset} index for {ref.name}…")
    cmd = ["minimap2", "-x", preset, "-d", str(tmp), str(ref)]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        elapsed = time.perf_counter() - t0
        if r.returncode != 0:
            try: tmp.unlink(missing_ok=True)
            except Exception: pass
            return {"ok": False, "error": (r.stderr or "")[:500], "wall_s": elapsed}
        tmp.rename(out)
        return {"ok": True, "path": str(out), "wall_s": elapsed}
    except subprocess.TimeoutExpired:
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        return {"ok": False, "error": f"timed out after {timeout}s", "wall_s": timeout}
    except Exception as exc:
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        return {"ok": False, "error": str(exc), "wall_s": time.perf_counter() - t0}


# ── Core runner ───────────────────────────────────────────────────────────────

def _parse_stderr_stats(stderr: str) -> dict:
    """Parse minimap2 stderr for mapped read count."""
    import re
    m = re.search(r"\[M::main[^\]]*\] mapped (\d+) sequences", stderr)
    return {"n_input_reads": int(m.group(1))} if m else {}


def _classify_minimap2_stderr_line(line: str) -> str | None:
    """Map a minimap2 stderr log line to a short human-readable phase label.

    minimap2 emits lines like:
      [M::mm_idx_gen::8.291*1.97] collected minimizers
      [M::mm_idx_gen::10.123*1.84] sorted minimizers
      [M::main::15.4*1.5] loaded/built the index for 25 target sequence(s)
      [M::worker_pipeline::20.5*2.1] mapped 4096 sequences
    """
    if "mm_idx_gen" in line and "collected minimizers" in line:
        return "Indexing reference (collecting minimizers)…"
    if "mm_idx_gen" in line and "sorted minimizers" in line:
        return "Indexing reference (sorting minimizers)…"
    if "loaded/built the index" in line:
        return "Index ready — mapping reads…"
    if "worker_pipeline" in line and "mapped" in line:
        # "[M::worker_pipeline::20.5*2.1] mapped 4096 sequences"
        import re
        m = re.search(r"mapped (\d+) sequences", line)
        if m:
            return f"Mapping reads — {int(m.group(1)):,} processed…"
        return "Mapping reads…"
    if "Version:" in line:
        return "Starting minimap2…"
    return None


def _run_minimap2(
    preset: str,
    ref: Path,
    reads: Path,
    extra_args: list[str],
    timeout: int = 1800,
    is_stale: Callable[[], bool] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    import threading
    cmd = ["minimap2", "-x", preset, *extra_args, str(ref), str(reads)]
    t0  = time.perf_counter()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # Drain stderr in a background thread so we can both publish live phase
        # updates AND keep the full text for post-mortem stats parsing.
        stderr_chunks: list[str] = []
        def _drain_stderr() -> None:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                stderr_chunks.append(raw_line)
                if progress_cb is None:
                    continue
                phase = _classify_minimap2_stderr_line(raw_line)
                if phase:
                    try:
                        progress_cb(phase)
                    except Exception:
                        pass
        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        # Poll loop so we can react to supersession (Run All re-clicked) — without
        # this, a stale minimap2 keeps running and fighting newer subprocesses
        # for CPU/file I/O even though its result will be discarded.
        deadline = t0 + timeout
        while True:
            if proc.poll() is not None:
                break
            if is_stale is not None and is_stale():
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                stderr_thread.join(timeout=1)
                return {"error": "aborted (superseded by new Run All)",
                        "wall_s": time.perf_counter() - t0, "aborted": True}
            if time.perf_counter() > deadline:
                proc.kill()
                proc.wait(timeout=2)
                stderr_thread.join(timeout=1)
                return {"error": f"Timed out after {timeout} s", "wall_s": timeout}
            time.sleep(0.1)
        # Process exited — read all stdout, wait for stderr drain
        stdout = proc.stdout.read() if proc.stdout else ""
        stderr_thread.join(timeout=2)
        stderr = "".join(stderr_chunks)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            return {"error": (stderr or "")[:500], "wall_s": elapsed}
        paf_info = _parse_paf(stdout)
        stderr_stats = _parse_stderr_stats(stderr)
        return {"wall_s": elapsed, **stderr_stats, **paf_info}
    except Exception as exc:
        return {"error": str(exc), "wall_s": 0.0}


def run_benchmark(
    mode: str,
    threads: int = 3,
    run_cpu: bool = True,
    run_gpu_chain: bool = True,
    run_gpu_align: bool = False,
    dataset_key: str = "auto",
    progress_cb: Callable[[str], None] | None = None,
    is_stale: Callable[[], bool] | None = None,
) -> dict:
    """
    Run CPU and/or GPU minimap2 modes and return combined results dict.

    Returns:
        {
          "mode": str,
          "threads": int,
          "dataset_key": str,
          "cpu":       {"wall_s": float, "n_aligned": int, ...} | None,
          "gpu_chain": {"wall_s": float, ...} | None,
          "gpu_align": {"wall_s": float, ...} | None,
          "error": str | None,
        }
    """
    if not minimap2_available():
        return {"mode": mode, "threads": threads, "dataset_key": dataset_key,
                "error": "minimap2 not installed",
                "cpu": None, "gpu_chain": None, "gpu_align": None}

    ref, reads = _resolve_inputs(mode, dataset_key)
    using_synthetic = ref is None
    if using_synthetic:
        # Surface WHY we fell back so the user can see the cause in the log
        # instead of guessing why the result panel says "Synthetic".
        if dataset_key == "synthetic":
            _reason = "dataset_key == 'synthetic' (selected by user / default)"
        else:
            _r, _q = _resolve_inputs_for_key(mode, dataset_key) if dataset_key != "auto" else (None, None)
            if dataset_key == "auto":
                _reason = "dataset_key == 'auto' but neither preset_data_1pct nor preset_data resolved (real files not present on this node)"
            elif _r is None:
                _reason = f"_resolve_inputs_for_key({mode!r}, {dataset_key!r}) returned (None, None) — files missing on this node"
            else:
                _reason = "unknown — files exist but _resolve_inputs disagreed (race condition?)"
        log.warning("run_benchmark: falling back to synthetic for mode=%s dataset_key=%s — %s",
                    mode, dataset_key, _reason)
        ref, reads = _synthetic_inputs(n_reads=20)
    else:
        log.info("run_benchmark: real data mode=%s dataset_key=%s ref=%s reads=%s",
                 mode, dataset_key, ref, reads)

    info   = _MODE_FILES[mode]
    preset = info["preset"]

    # Prefer pre-built .mmi index over raw FASTA — skips minimap2's index-build
    # step on every run (which can dominate wall time for smaller datasets).
    # The cache is keyed on (preset, original ref filename), so it stays correct
    # across preset changes.
    if not using_synthetic:
        _idx = _index_cache_path(preset, ref)
        if _idx.exists() and _idx.stat().st_size > 0:
            log.info("run_benchmark: using cached index %s", _idx)
            ref = _idx

    out    = {"mode": mode, "threads": threads, "dataset_key": dataset_key,
              "using_synthetic": using_synthetic,
              "synthetic_reason": (_reason if using_synthetic else None),
              "cpu": None, "gpu_chain": None, "gpu_align": None,
              "error": None}

    if run_cpu:
        if progress_cb:
            progress_cb(f"Running CPU baseline (-t{threads})…")
        out["cpu"] = _run_minimap2(preset, ref, reads,
                                   extra_args=[f"-t{threads}"], is_stale=is_stale,
                                   progress_cb=progress_cb)

    if run_gpu_chain:
        if progress_cb:
            progress_cb(f"Running GPU chain (--gpu-chain -t{threads})…")
        out["gpu_chain"] = _run_minimap2(preset, ref, reads,
                                         extra_args=["--gpu-chain", f"-t{threads}"],
                                         is_stale=is_stale, progress_cb=progress_cb)

    if run_gpu_align:
        if progress_cb:
            progress_cb(f"Running GPU align (--gpu-align -t{threads})…")
        out["gpu_align"] = _run_minimap2(preset, ref, reads,
                                         extra_args=["--gpu-align", f"-t{threads}"],
                                         is_stale=is_stale, progress_cb=progress_cb)

    # Clean up synthetic temp files
    if using_synthetic:
        try:
            import shutil as _sh
            _sh.rmtree(ref.parent, ignore_errors=True)
        except Exception:
            pass

    return out


def results_to_viz_data(results: dict) -> dict:
    """
    Convert run_benchmark() output into the format expected by viz.py builders.
    """
    cpu       = results.get("cpu") or {}
    gpu_chain = results.get("gpu_chain") or {}
    gpu_align = results.get("gpu_align") or {}


    cpu_s       = cpu.get("wall_s")
    gpu_chain_s = gpu_chain.get("wall_s")
    gpu_align_s = gpu_align.get("wall_s")

    # Use whichever run has identity data (prefer GPU PAF output)
    for candidate in (gpu_chain, gpu_align, cpu):
        if candidate.get("identities"):
            identity_source = candidate
            break
    else:
        identity_source = cpu

    # Scale reference stage proportions by actual total time
    stage_cpu = stage_gpu_chain = stage_gpu_align = None
    from products.minimap2.viz import get_reference
    ref       = get_reference(results.get("mode", "map-ont"))
    ref_cpu_s = ref.get("stage_cpu_s", {})
    ref_gc_s  = ref.get("stage_gpu_s", {})
    ref_ga_s  = ref.get("stage_gpu_align_s", {})

    if cpu_s and ref_cpu_s:
        ref_total = sum(ref_cpu_s.values()) or 1
        scale = cpu_s / ref_total
        stage_cpu = {k: v * scale for k, v in ref_cpu_s.items()}
    if gpu_chain_s and ref_gc_s:
        ref_total = sum(ref_gc_s.values()) or 1
        scale = gpu_chain_s / ref_total
        stage_gpu_chain = {k: v * scale for k, v in ref_gc_s.items()}
    if gpu_align_s and ref_ga_s:
        ref_total = sum(ref_ga_s.values()) or 1
        scale = gpu_align_s / ref_total
        stage_gpu_align = {k: v * scale for k, v in ref_ga_s.items()}

    gpu_s     = gpu_chain_s or gpu_align_s
    stage_gpu = stage_gpu_chain or stage_gpu_align

    return {
        "cpu_s":             cpu_s,
        "gpu_s":             gpu_s,
        "gpu_chain_s":       gpu_chain_s,
        "gpu_align_s":       gpu_align_s,
        "identities":        identity_source.get("identities", []),
        "alignments":        identity_source.get("alignments", []),
        "paf_sample":        identity_source.get("paf_sample", ""),
        "stage_cpu_s":       stage_cpu,
        "stage_gpu_s":       stage_gpu,
        "stage_gpu_chain_s": stage_gpu_chain,
        "stage_gpu_align_s": stage_gpu_align,
        "n_aligned":         identity_source.get("n_aligned"),
        "n_mapped_reads":    identity_source.get("n_mapped_reads"),
        "alignment_qnames":  identity_source.get("alignment_qnames", []),
        "n_input_reads":     cpu.get("n_input_reads")
                               or (results.get("gpu_chain") or {}).get("n_input_reads")
                               or (results.get("gpu_align") or {}).get("n_input_reads"),
        "threads":           results.get("threads", 1),
        "using_synthetic":   results.get("using_synthetic", False),
        "synthetic_reason":  results.get("synthetic_reason"),
        "dataset_key":       results.get("dataset_key", "auto"),
    }


def merge_stage_viz(stage1: dict | None,
                    stage2: dict | None,
                    stage3: dict | None) -> dict | None:
    """
    Merge partial viz_data dicts from individual stage runs into one combined
    dict suitable for _build_perf_panel and the chart builders.
    """
    if not any([stage1, stage2, stage3]):
        return None

    merged = {}
    if stage1:
        merged.update(stage1)
    if stage2:
        merged["gpu_chain_s"]       = stage2.get("gpu_chain_s") or stage2.get("gpu_s")
        merged["stage_gpu_s"]       = stage2.get("stage_gpu_s")
        merged["stage_gpu_chain_s"] = stage2.get("stage_gpu_chain_s")
        if not merged.get("n_aligned"):
            merged["n_aligned"] = stage2.get("n_aligned")
        if not merged.get("n_mapped_reads"):
            merged["n_mapped_reads"] = stage2.get("n_mapped_reads")
        if not merged.get("alignment_qnames"):
            merged["alignment_qnames"] = stage2.get("alignment_qnames", [])
        if not merged.get("n_input_reads"):
            merged["n_input_reads"] = stage2.get("n_input_reads")
        if not merged.get("identities"):
            merged["identities"] = stage2.get("identities", [])
        if not merged.get("alignments"):
            merged["alignments"] = stage2.get("alignments", [])
        if not merged.get("paf_sample"):
            merged["paf_sample"] = stage2.get("paf_sample", "")
    if stage3:
        merged["gpu_align_s"]       = stage3.get("gpu_align_s")
        merged["stage_gpu_align_s"] = stage3.get("stage_gpu_align_s")
        if not merged.get("identities"):
            merged["identities"] = stage3.get("identities", [])
        if not merged.get("n_aligned"):
            merged["n_aligned"] = stage3.get("n_aligned")
        if not merged.get("n_mapped_reads"):
            merged["n_mapped_reads"] = stage3.get("n_mapped_reads")
        if not merged.get("alignment_qnames"):
            merged["alignment_qnames"] = stage3.get("alignment_qnames", [])
        if not merged.get("n_input_reads"):
            merged["n_input_reads"] = stage3.get("n_input_reads")

    return merged
