# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
LIVE stage implementations for Solution 1 (Open Genomics Secondary Analysis). No UI imports.

The chain is FASTQ -> BAM -> VCF, and unlike the imaging pillar the components are separate
EXECUTABLES that hand off through the standard bioinformatics file contract rather than a
shared API. So these stages shell out, and the honest unit of "it ran" is the file that
appeared on disk.

WHAT IS ACTUALLY WIRED ON THE NODE (verified 2026-10-16 on an AMD Instinct MI350X):
  * minimap2  AMD GPU build 2.24.0-alpha.3+g9b68688, sealed from amd-integration-2.31.
               Targets gfx942;gfx950. Its wrapper hard-codes /opt/rocm/lib, which does
               NOT exist in this container — ROCm is the pip SDK — so we invoke
               minimap2.real ourselves with LD_LIBRARY_PATH pointed at _rocm_sdk_core.
  * samtools  1.19.2 from apt. CPU, deliberately: not every stage needs a GPU.
  * Clair3    AMD-Ecosystem/Clair3 `clair3:rocm`, built from its Dockerfile.gpu, run as a
               SIBLING container with ROCm device passthrough. It is its own ROCm 7.1 /
               Python 3.11 conda world and cannot live inside this container.

TWO MEASURED FACTS THAT THE UI MUST NOT PAPER OVER:

  1. `--gpu-align` produces a CORRUPT SAM on this build/GPU: samtools rejects it with
     "CIGAR and query sequence are of different length". The GPU initialises first, so it
     is not a setup failure. We use `--gpu-chain` ONLY, and say so on the card.
  2. On this dataset GPU chaining is SLOWER than CPU (measured 18 s vs 6 s). E. coli is
     4.6 Mb with ~26k reads, so setup dominates; the published 2.3x is map-ont at scale.
     The card therefore reports its measured time and makes NO speedup claim. Reporting a
     sub-1.0x result as a win is exactly what the house rules forbid.

Accuracy is likewise not claimed: the reads (ENA DRR490210) and the K-12 MG1655 reference
are different E. coli strains, so the variant count reflects strain divergence. There is
no truth set here and the UI says "called", never "validated".
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

LogFn = Callable[[str], None]

# ── Where things live, inside the demo container ─────────────────────────────
_MM2_DIR = Path("/app/vendor/minimap2-amd-gpu")
_MM2 = _MM2_DIR / "minimap2.real"
_ROCM_LIB = Path("/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib")

_DATA = Path("demo/data/minimap2/intermediate")
_REF = _DATA / "ecoli-k12.fa"
_READS = _DATA / "ecoli-hifi.fastq.gz"

_WORK = Path("demo/data/genomics")          # shared with the Clair3 sibling container
_BAM = _WORK / "ecoli.bam"
_WORK_REF = _WORK / "ref.fa"
_OUT = _WORK / "out"

#: Catalog key that fetches the open dataset (reference + reads) if it is absent.
DATASET_DL_KEY = "ecoli_hifi"

_CLAIR3_IMAGE = "clair3:rocm"
#: Host-side path of _WORK. A sibling container is started by the HOST docker daemon, so
#: its -v must be a HOST path, not this container's view of it.
# The HOST-side path of the work directory, needed because the variant callers run as
# SIBLING containers: a bind mount has to be expressed in the host's namespace, not this
# container's. Set ROCMLS_HOST_WORK to wherever the source tree is mounted from. The
# default assumes the documented layout rather than any particular user's home.
_HOST_WORK = os.environ.get("ROCMLS_HOST_WORK", "/opt/rocmls-src/demo/data/genomics")


def _env() -> dict:
    """Environment that lets the sealed minimap2 build find HIP in this container."""
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = f"{_MM2_DIR}:{_ROCM_LIB}" + (
        f":{e['LD_LIBRARY_PATH']}" if e.get("LD_LIBRARY_PATH") else "")
    return e


def _run(cmd: list[str], emit: LogFn, timeout: int = 1800,
         env: dict | None = None) -> tuple[int, str, str]:
    emit(f"$ {' '.join(str(c) for c in cmd[:6])}{' …' if len(cmd) > 6 else ''}")
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


def dataset_status() -> dict:
    """Is the open reference+reads pair present, and if not can we fetch it?"""
    from products.monai import data_manager  # same download machinery, different catalog
    from products.minimap2 import downloader

    present = _REF.is_file() and _READS.is_file()
    try:
        st = downloader.get_state() or {}
    except Exception:                                             # noqa: BLE001
        st = {}
    running = str(st.get("status")) == "running"
    del data_manager
    return {
        "present": present,
        "n": 1 if present else 0,
        "noun": "datasets", "noun_one": "dataset",
        "dl_key": DATASET_DL_KEY,
        "label": "E. coli K-12 HiFi — reference + reads (ENA DRR490210)",
        "size": "~160 MB",
        "license": "Open access (EBI ENA)",
        "citation": "E. coli K-12 MG1655 ref (NCBI) · PacBio HiFi reads DRR490210",
        "status": "running" if running else st.get("status", "idle"),
        "progress": st.get("progress_pct", 0),
        "detail": st.get("detail", ""),
        "error": st.get("error", ""),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — minimap2, GPU chaining
# ─────────────────────────────────────────────────────────────────────────────

def stage_align(ctx: dict, emit: LogFn) -> dict:
    if not _MM2.is_file():
        raise RuntimeError(
            f"AMD GPU minimap2 not on this node ({_MM2}). Stage the sealed "
            "minimap2-amd-gpu-* build into vendor/.")
    if not (_REF.is_file() and _READS.is_file()):
        raise RuntimeError("reference or reads missing — use the download button on the "
                           "input card to fetch the open E. coli K-12 HiFi set")

    rc, out, _ = _run([_MM2, "--version"], emit, timeout=60, env=_env())
    version = (out or "").strip() or "unknown"
    emit(f"minimap2 {version} (AMD GPU build, gfx942;gfx950)")
    emit(f"Reference {_REF.name} · reads {_READS.name} "
         f"({_READS.stat().st_size / 1e6:.0f} MB)")

    _WORK.mkdir(parents=True, exist_ok=True)
    sam = _WORK / "aligned.sam"

    # --gpu-chain ONLY. --gpu-align emits a SAM samtools rejects on this build/GPU.
    cmd = [_MM2, "-a", "-x", "map-hifi", "--gpu-chain", "-t", "8",
           str(_REF), str(_READS)]
    emit("GPU chaining enabled (--gpu-chain); GPU alignment offload deliberately OFF")
    t0 = time.perf_counter()
    with sam.open("wb") as fh:
        p = subprocess.run([str(c) for c in cmd], stdout=fh,
                           stderr=subprocess.PIPE, text=False, timeout=3600, env=_env())
    t_ms = (time.perf_counter() - t0) * 1000
    err = (p.stderr or b"").decode(errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"minimap2 failed (rc={p.returncode}): {err.strip()[-300:]}")

    for line in [l for l in err.splitlines() if "[gpu]" in l.lower()][:3]:
        emit(f"  · {line.strip()[:150]}")
    emit(f"SAM written: {sam.stat().st_size / 1e6:.0f} MB in {t_ms / 1000:.1f} s")

    # Name the actual part so save_replay can stamp the recording with it. Labelled
    # "Device" (not "GPU") because save_replay matches on that and "chaining" is a mode,
    # not a device — it produced "RECORDED (chaining)" on the badge.
    try:
        import torch
        dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:                                             # noqa: BLE001
        dev_name = "unknown"

    ctx["sam"] = sam
    ctx["mm2_version"] = version
    return {
        "headline": f"aligned in {t_ms / 1000:.1f} s on GPU",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Mode", "value": "map-hifi"},
            {"label": "GPU path", "value": "chaining"},
            {"label": "Device", "value": dev_name},
            {"label": "Elapsed", "value": f"{t_ms / 1000:.1f} s"},
        ],
        "note": ("GPU chaining only — this build's --gpu-align emits a SAM samtools "
                 "rejects on gfx950. No speedup is claimed here: on a 4.6 Mb genome "
                 "setup dominates and CPU chaining is faster; the GPU advantage is a "
                 "large-genome effect."),
        "input_info": {
            "name": _READS.name,
            "detail": f"{_READS.stat().st_size / 1e6:.0f} MB HiFi reads · "
                      f"{_REF.stat().st_size / 1e6:.1f} MB reference",
            "sub": "E. coli K-12 · ENA DRR490210 · open access",
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — samtools, the file contract
# ─────────────────────────────────────────────────────────────────────────────

def stage_sort(ctx: dict, emit: LogFn) -> dict:
    sam = ctx.get("sam")
    if not sam or not Path(sam).is_file():
        raise RuntimeError("no SAM from the align stage")
    if not shutil.which("samtools"):
        raise RuntimeError("samtools not installed in this container (apt install samtools)")

    t0 = time.perf_counter()
    rc, _, err = _run(["samtools", "sort", "-@", "8", "-o", str(_BAM), str(sam)], emit)
    if rc != 0:
        raise RuntimeError(f"samtools sort failed: {err.strip()[-300:]}")
    rc, _, err = _run(["samtools", "index", str(_BAM)], emit)
    if rc != 0:
        raise RuntimeError(f"samtools index failed: {err.strip()[-300:]}")
    t_ms = (time.perf_counter() - t0) * 1000

    rc, stats, _ = _run(["samtools", "flagstat", str(_BAM)], emit)
    mapped, pct = "—", ""
    for line in stats.splitlines():
        if " mapped (" in line and "primary" not in line:
            mapped = line.split()[0]
            pct = line.split("(")[-1].split(":")[0].strip()
            break
    emit(f"Sorted + indexed: {mapped} reads mapped ({pct})")
    emit("samtools is the handoff — a sorted, indexed BAM is the contract the caller reads")

    # The reference the caller needs must sit beside the BAM for the sibling container.
    if not _WORK_REF.is_file():
        shutil.copy2(_REF, _WORK_REF)
    _run(["samtools", "faidx", str(_WORK_REF)], emit)

    ctx["bam"] = _BAM
    if mapped.isdigit():
        ctx["mapped_reads"] = int(mapped)

    # Coverage profile — the honest visual for this stage: sorting+indexing is exactly
    # what makes depth-by-position computable. Binned so we plot ~900 points, not 4.6M.
    image = spark = None
    try:
        emit("Computing read depth across the genome…")
        bin_bp = 5000
        acc: dict[int, list] = {}
        dp = subprocess.run(["samtools", "depth", "-a", str(_BAM)],
                            capture_output=True, text=True, timeout=600)
        for line in dp.stdout.splitlines():
            f = line.split("\t")
            if len(f) < 3:
                continue
            b = int(f[1]) // bin_bp
            e = acc.setdefault(b, [0, 0])
            e[0] += int(f[2])
            e[1] += 1
        if acc:
            keys = sorted(acc)
            xs = [k * bin_bp for k in keys]
            ys = [acc[k][0] / max(acc[k][1], 1) for k in keys]
            mean_d = sum(a[0] for a in acc.values()) / max(sum(a[1] for a in acc.values()), 1)
            from solutions import genomics_viz as gviz
            image = gviz.coverage_profile(xs, ys, mean_depth=mean_d)
            spark = gviz.sparkline(ys)
            emit(f"Mean depth {mean_d:.0f}× across {len(keys)} bins of {bin_bp // 1000} kb")
            ctx["mean_depth"] = mean_d
    except Exception as exc:                                      # noqa: BLE001
        emit(f"(coverage plot skipped: {type(exc).__name__}: {exc})")

    return {
        "image": image,
        "spark": spark,
        "image_caption": ("Mean read depth per 5 kb bin, straight from `samtools depth` "
                          "on the BAM this stage just wrote. Even coverage is what makes "
                          "the variant calls downstream trustworthy; the dips and the "
                          "high-depth band are real features of this assembly."),
        "headline": f"{mapped} reads mapped ({pct})",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Mapped", "value": str(mapped)},
            {"label": "Rate", "value": pct or "—"},
            {"label": "BAM", "value": f"{_BAM.stat().st_size / 1e6:.0f} MB"},
            {"label": "Elapsed", "value": f"{t_ms / 1000:.1f} s"},
        ],
        "note": "CPU by design — sorting and indexing are I/O-bound bookkeeping, not "
                "arithmetic. Not every stage benefits from a GPU.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Clair3, GPU variant calling
# ─────────────────────────────────────────────────────────────────────────────

def stage_call(ctx: dict, emit: LogFn) -> dict:
    if not ctx.get("bam"):
        raise RuntimeError("no BAM from the sort stage")
    if not shutil.which("docker"):
        return {
            "status": "skipped",
            "headline": "No docker socket in this container",
            "metrics": [{"label": "Image", "value": _CLAIR3_IMAGE}],
            "note": ("Clair3 runs as a sibling container (its own ROCm 7.1 / Python 3.11 "
                     "world). Mount /var/run/docker.sock into this container to let the "
                     "demo drive it; the BAM above is complete without this stage."),
        }

    rc, out, _ = _run(["docker", "images", "-q", _CLAIR3_IMAGE], emit, timeout=60)
    if rc != 0 or not out.strip():
        return {
            "status": "skipped",
            "headline": f"{_CLAIR3_IMAGE} not built on this node",
            "metrics": [{"label": "Image", "value": _CLAIR3_IMAGE}],
            "note": ("Build it from the AMD fork: git clone -b rocm-enablement "
                     "https://github.com/AMD-Ecosystem/Clair3 && docker build "
                     "-f Dockerfile.gpu -t clair3:rocm . — then re-run."),
        }

    if _OUT.exists():
        shutil.rmtree(_OUT, ignore_errors=True)
    _OUT.mkdir(parents=True, exist_ok=True)
    os.chmod(_OUT, 0o777)

    emit(f"Starting {_CLAIR3_IMAGE} with ROCm device passthrough (--device=/dev/kfd)")
    emit("Model: /opt/models/hifi (bundled in the image)")
    cmd = [
        "docker", "run", "--rm",
        "--device=/dev/kfd", "--device=/dev/dri", "--group-add=video",
        "--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined", "--ipc=host",
        "-v", f"{_HOST_WORK}:/data", _CLAIR3_IMAGE,
        "/opt/bin/run_clair3.sh",
        "--bam_fn=/data/ecoli.bam", "--ref_fn=/data/ref.fa",
        "--threads=8", "--platform=hifi", "--model_path=/opt/models/hifi",
        "--output=/data/out", "--include_all_ctgs", "--use_gpu",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    t_ms = (time.perf_counter() - t0) * 1000
    log = (p.stdout or "") + (p.stderr or "")

    for line in log.splitlines():
        if any(k in line for k in ("USE GPU", "free memory", "variants processed",
                                   "Total time elapsed", "output file")):
            emit(f"  · {line.strip()[:150]}")
    if p.returncode != 0:
        raise RuntimeError(f"Clair3 failed (rc={p.returncode}): {log.strip()[-300:]}")

    vcf = _OUT / "merge_output.vcf.gz"
    if not vcf.is_file():
        raise RuntimeError("Clair3 produced no merge_output.vcf.gz")

    used_gpu = "USE GPU: True" in log
    n_pass, image, spark = _summarise_vcf(vcf, ctx, emit, "Clair3 hifi")
    emit(f"VCF written: {vcf.name} ({vcf.stat().st_size / 1024:.0f} KB), "
         f"{n_pass:,} PASS variants")

    return {
        "image": image,
        "spark": spark,
        "image_caption": _DENSITY_CAPTION,
        "headline": f"{n_pass:,} variants called in {t_ms / 1000:.1f} s",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Variants", "value": f"{n_pass:,}"},
            {"label": "GPU", "value": "yes" if used_gpu else "no"},
            {"label": "Model", "value": "hifi"},
            {"label": "Elapsed", "value": f"{t_ms / 1000:.1f} s"},
        ],
        "note": _NO_TRUTH_NOTE,
    }


# ── Shared by both variant callers ───────────────────────────────────────────
_DV_IMAGE = os.environ.get("ROCMLS_DEEPVARIANT_IMAGE", "deepvariant_gpu:rocm10")


def _summarise_vcf(vcf: Path, ctx: dict, emit: LogFn, caller: str) -> tuple[int, Any, Any]:
    """Count PASS records and build this stage's charts from a VCF.

    Shared so the two callers are summarised identically -- if the density chart were
    binned differently for each, comparing them on screen would be meaningless.
    Returns (n_pass, density_png, density_sparkline).
    """
    import gzip as _gz
    bin_bp = 20000
    dens: dict[int, int] = {}
    types = {"SNV": 0, "Insertion": 0, "Deletion": 0}
    n_pass = 0
    image = spark = None
    try:
        with _gz.open(vcf, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.split("\t")
                if len(f) < 8 or "PASS" not in f[6]:
                    continue
                n_pass += 1
                pos, ref, alt = int(f[1]), f[3], f[4].split(",")[0]
                dens[pos // bin_bp] = dens.get(pos // bin_bp, 0) + 1
                if len(ref) == len(alt) == 1:
                    types["SNV"] += 1
                elif len(alt) > len(ref):
                    types["Insertion"] += 1
                else:
                    types["Deletion"] += 1
        from solutions import genomics_viz as gviz
        if dens:
            keys = sorted(dens)
            image = gviz.variant_density([k * bin_bp for k in keys],
                                         [dens[k] for k in keys], bin_bp // 1000)
            spark = gviz.sparkline([dens[k] for k in keys], kind="step")
            ctx["variant_spark"] = spark
            ctx["variant_types_png"] = gviz.variant_types(types)
            ctx["variant_types_spark"] = gviz.types_spark(types)
            emit(f"SNV {types['SNV']:,} · insertions {types['Insertion']:,} · "
                 f"deletions {types['Deletion']:,}")
    except Exception as exc:                                      # noqa: BLE001
        emit(f"(variant plots skipped: {type(exc).__name__}: {exc})")

    ctx["outcome"] = {
        "image": ctx.get("variant_types_png") or image,
        "spark": ctx.get("variant_types_spark"),
        "image_is_chart": True,
        "vcf": str(vcf),
        "variants": n_pass,
        "caller": caller,
    }
    if ctx.get("mapped_reads"):
        ctx["outcome"]["mapped"] = ctx["mapped_reads"]
    if ctx.get("mean_depth"):
        ctx["outcome"]["mean_depth"] = ctx["mean_depth"]
    return n_pass, image, spark


_DENSITY_CAPTION = ("Called variants per 20 kb bin, counted from the PASS records in the "
                    "VCF this run produced. Position only — the height is where the "
                    "sample differs from the reference, not a quality or accuracy score.")
_NO_TRUTH_NOTE = ("Counts are what the caller emitted, not an accuracy claim: these reads "
                  "and the K-12 reference are different E. coli strains, so the density "
                  "reflects strain divergence. No truth set is involved.")


def stage_call_deepvariant(ctx: dict, emit: LogFn) -> dict:
    """DeepVariant: the same slot as Clair3, a different route to the answer.

    Runs the `run_deepvariant` wrapper rather than the three binaries separately. The
    wrapper is what wires up the sharded example/call-variant specs; invoking the
    binaries by hand makes call_variants emit 16 shards (several empty) that
    postprocess_variants then rejects with "did not pass sanity check".

    The host-backed /tmp mount is LOAD-BEARING: without it postprocess_variants segfaults
    in _concat_vcf at the very last step, after every bit of real work has succeeded.
    """
    if not ctx.get("bam"):
        raise RuntimeError("no BAM from the sort stage")
    if not shutil.which("docker"):
        return {
            "status": "skipped",
            "headline": "No docker socket in this container",
            "metrics": [{"label": "Image", "value": _DV_IMAGE}],
            "note": ("DeepVariant runs as a sibling container (its own TensorFlow-ROCm "
                     "world). Mount /var/run/docker.sock into this container to let the "
                     "demo drive it; the BAM above is complete without this stage."),
        }

    rc, out, _ = _run(["docker", "images", "-q", _DV_IMAGE], emit, timeout=60)
    if rc != 0 or not out.strip():
        return {
            "status": "skipped",
            "headline": f"{_DV_IMAGE} not built on this node",
            "metrics": [{"label": "Image", "value": _DV_IMAGE}],
            "note": ("Build it from a DeepVariant checkout with its ROCm Dockerfile "
                     "(DV_GPU_BACKEND=rocm, DV_GFX_ARCH='gfx942;gfx950'). "
                     "Clair3 covers this slot in the meantime."),
        }

    dv_out = _WORK / "dv_out"
    dv_tmp = _WORK / "dv_tmp"
    for d in (dv_out, dv_tmp):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o777)

    emit(f"Starting {_DV_IMAGE} with ROCm device passthrough (--device=/dev/kfd)")
    emit("Model: PACBIO (HiFi reads); built multi-arch for gfx942 and gfx950")
    cmd = [
        "docker", "run", "--rm",
        "--device=/dev/kfd", "--device=/dev/dri", "--group-add=video",
        "-v", f"{_HOST_WORK}:/data",
        "-v", f"{_HOST_WORK}/dv_out:/out",
        # Host-backed /tmp -- see the docstring. Not optional.
        "-v", f"{_HOST_WORK}/dv_tmp:/tmp",
        _DV_IMAGE, "/opt/deepvariant/bin/run_deepvariant",
        "--model_type=PACBIO", "--ref=/data/ref.fa", "--reads=/data/ecoli.bam",
        "--output_vcf=/out/deepvariant.vcf.gz", "--num_shards=1",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    t_ms = (time.perf_counter() - t0) * 1000
    log = (p.stdout or "") + (p.stderr or "")

    for line in log.splitlines():
        if any(k in line for k in ("Total variants written", "make_examples",
                                   "call_variants", "postprocess", "physical_device:GPU")):
            emit(f"  · {line.strip()[:150]}")
    if p.returncode != 0:
        raise RuntimeError(f"DeepVariant failed (rc={p.returncode}): {log.strip()[-300:]}")

    vcf = dv_out / "deepvariant.vcf.gz"
    if not vcf.is_file():
        raise RuntimeError("DeepVariant produced no deepvariant.vcf.gz")

    n_pass, image, spark = _summarise_vcf(vcf, ctx, emit, "DeepVariant PACBIO")
    used_gpu = "physical_device:GPU" in log or "GPU:0" in log
    emit(f"VCF written: {vcf.name} ({vcf.stat().st_size / 1024:.0f} KB), "
         f"{n_pass:,} PASS variants")

    return {
        "image": image,
        "spark": spark,
        "image_caption": _DENSITY_CAPTION,
        "headline": f"{n_pass:,} variants called in {t_ms / 1000:.1f} s",
        "t_ms": round(t_ms, 1),
        "metrics": [
            {"label": "Variants", "value": f"{n_pass:,}"},
            {"label": "GPU", "value": "yes" if used_gpu else "no"},
            {"label": "Model", "value": "PACBIO"},
            {"label": "Elapsed", "value": f"{t_ms / 1000:.1f} s"},
        ],
        "note": _NO_TRUTH_NOTE,
    }


#: (stage_key, callable) in pipeline order — keys MUST match registry.GENOMICS.stages.
LIVE_STAGES: list[tuple[str, Any]] = [
    ("minimap2", stage_align),
    ("samtools", stage_sort),
    ("clair3",   stage_call),
    # Slot alternative: same position in the chain, selected by the card's dropdown.
    ("deepvariant", stage_call_deepvariant),
]
