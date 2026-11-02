# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Background downloader for intermediate-sized public demo datasets.

  intermediate_hifi → HG002 chr20, PacBio HiFi  (HTTP only, needs samtools)
  intermediate_ont  → HG002 chr22, ONT R10.4.1   (S3 anonymous, needs aws or samtools htslib S3)
  ecoli_hifi        → E. coli K-12 HiFi 100×    (Zenodo 5781418, direct HTTP, CC-BY 4.0)
  ecoli_pb          → E. coli CLR simulated 112× (Zenodo 6326923, direct HTTP, CC-BY 4.0)
  yeast_ont         → Yeast ONT simulated 100×   (Zenodo 6326964, direct HTTP, CC-BY 4.0)

Call start_download(dataset_key) to kick off a daemon thread.
Call get_state() from a Dash polling callback to read progress.
"""

import gzip
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from .benchmark import (
    _INTER_BASE,
    _INTER_HIFI,
    _INTER_ONT,
    _INTER_REF_CHR20,
    _INTER_REF_CHR22,
    _ECOLI_REF,
    _ECOLI_HIFI,
    _ECOLI_CLR,
    _YEAST_REF,
    _YEAST_ONT,
)

# Public data URLs — HPRC/GIAB intermediate datasets
_UCSC_CHR20  = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr20.fa.gz"
_UCSC_CHR22  = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr22.fa.gz"

# Reference genomes (NCBI FTP, public domain)
_ECOLI_REF_GZ = ("https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/"
                 "GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_genomic.fna.gz")
_YEAST_REF_GZ = ("https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/146/045/"
                 "GCF_000146045.2_R64/GCF_000146045.2_R64_genomic.fna.gz")

# EBI ENA public read datasets (open access)
# DRR490210: E. coli K-12 PacBio Sequel II HiFi/CCS (PRJDB14178, ~164 MB) — for map-hifi
_ENA_ECOLI_HIFI = ("https://ftp.sra.ebi.ac.uk/vol1/fastq/DRR490/DRR490210/"
                   "DRR490210_subreads.fastq.gz")
# SRR10207504: E. coli K-12 PacBio RS II CLR (PRJNA576462, ~93 MB) — for map-pb
_ENA_ECOLI_CLR  = ("https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR102/004/SRR10207504/"
                   "SRR10207504_subreads.fastq.gz")
# DRR443508: S. cerevisiae S288C MinION ONT (PRJDB14179, ~87 MB) — for map-ont
_ENA_YEAST_ONT  = ("https://ftp.sra.ebi.ac.uk/vol1/fastq/DRR443/DRR443508/"
                   "DRR443508_1.fastq.gz")
_PACBIO_BAM  = ("https://downloads.pacbcloud.com/public/dataset/HG002/"
                "deepvariant-case-study/HG002.GRCh38.chr20.pFDA_truthv2.bam")
# Aligned CRAM (GRCh38, indexed) — stream chr22 region only, no full download
# Verified path: s3://ont-open-data/giab_2025.01/ → analysis/wf-human-variation/sup/HG002/PAW70337/output/
_GIAB_CRAM_S3    = ("s3://ont-open-data/giab_2025.01/analysis/wf-human-variation/"
                    "sup/HG002/PAW70337/output/SAMPLE.haplotagged.cram")
_GIAB_CRAM_HTTPS = ("https://ont-open-data.s3.amazonaws.com/giab_2025.01/analysis/"
                    "wf-human-variation/sup/HG002/PAW70337/output/SAMPLE.haplotagged.cram")
_GIAB_CRAI_S3    = _GIAB_CRAM_S3 + ".crai"

# Retry tuning for CRAM streaming (~99 GB sequential scan, prone to network blips)
_CRAM_MAX_RETRIES   = 3
_CRAM_RETRY_DELAY_S = 30

_lock  = threading.Lock()
_state: dict = {"status": "idle", "step": "", "detail": "", "dataset_key": ""}


def get_state() -> dict:
    with _lock:
        return dict(_state)


def is_running() -> bool:
    with _lock:
        return _state["status"] == "running"


_ZENODO_KEYS = {"ecoli_hifi", "ecoli_pb", "yeast_ont"}


def missing_tools(dataset_key: str) -> list[str]:
    """Return list of missing tool names for the given dataset."""
    if dataset_key in _ZENODO_KEYS:
        return []  # Zenodo datasets are pure HTTP — no external tools needed
    missing = []
    if not shutil.which("samtools"):
        missing.append("samtools")
    return missing


def start_download(dataset_key: str) -> bool:
    """
    Start a background download thread for dataset_key.
    Returns False if already running, True if started.
    """
    with _lock:
        if _state["status"] == "running":
            return False
        _state.update(status="running", step="Starting…", detail="", dataset_key=dataset_key)

    _dispatch = {
        "intermediate_hifi": _run_hifi,
        "intermediate_ont":  _run_ont,
        "ecoli_hifi":        _run_ecoli_hifi,
        "ecoli_pb":          _run_ecoli_pb,
        "yeast_ont":         _run_yeast_ont,
    }
    fn = _dispatch.get(dataset_key)
    if fn is None:
        with _lock:
            _state.update(status="error", step="Failed", detail=f"Unknown dataset: {dataset_key}")
        return False
    threading.Thread(target=fn, daemon=True).start()
    return True


# ── Internal helpers ──────────────────────────────────────────────────────────

def _set(**kw):
    with _lock:
        _state.update(kw)


def _download(url: str, dest: Path, label: str):
    """Stream url → dest, updating progress in state. Atomic (tmp file)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    _set(step=label, detail="connecting…")
    try:
        req = urllib.request.urlopen(url, timeout=30)
        total = int(req.headers.get("Content-Length", 0) or 0)
        downloaded = 0
        chunk = 4 * 1024 * 1024  # 4 MB
        with open(tmp, "wb") as f:
            while True:
                block = req.read(chunk)
                if not block:
                    break
                f.write(block)
                downloaded += len(block)
                if total:
                    pct = downloaded * 100 // total
                    _set(detail=f"{downloaded / 1e6:.0f} / {total / 1e6:.0f} MB  ({pct}%)")
                else:
                    _set(detail=f"{downloaded / 1e6:.0f} MB downloaded")
        tmp.rename(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _fetch_ref(chrom: str, dest: Path, url: str):
    if dest.exists():
        return
    gz = dest.with_suffix(".fa.gz")
    _download(url, gz, f"Downloading {chrom} reference (~60 MB)")
    _set(step=f"Decompressing {chrom} reference…", detail="")
    with gzip.open(gz, "rb") as fin, dest.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
    gz.unlink()


def _samtools_fastq_stream(args: list[str], out: Path):
    """Run samtools <args>, pipe stdout through gzip into out. Streaming, no RAM buffering."""
    tmp = out.with_suffix(".part.gz")
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with gzip.open(tmp, "wb", compresslevel=1) as gz:
            shutil.copyfileobj(proc.stdout, gz, length=8 * 1024 * 1024)
        proc.wait()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, args,
                                                stderr=proc.stderr.read())
        tmp.rename(out)
    except Exception:
        tmp.unlink(missing_ok=True)
        proc.kill()
        raise


# ── HiFi download ─────────────────────────────────────────────────────────────

def _run_hifi():
    try:
        _fetch_ref("chr20", _INTER_REF_CHR20, _UCSC_CHR20)

        if not _INTER_HIFI.exists():
            bam = _INTER_BASE / "hg002-chr20.bam.part"
            _download(_PACBIO_BAM, bam, "Downloading HG002 chr20 HiFi reads (~1.5 GB BAM)")
            _set(step="Converting BAM → FASTQ…", detail="(samtools fastq, streaming)")
            _samtools_fastq_stream(
                ["samtools", "fastq", "-@", "4", "-0", "/dev/null", str(bam)],
                _INTER_HIFI,
            )
            bam.unlink(missing_ok=True)

        _set(status="done", step="Ready", detail="HG002 chr20 HiFi dataset downloaded.")
    except Exception as exc:
        _set(status="error", step="Failed", detail=str(exc))


# ── ONT download ──────────────────────────────────────────────────────────────

def _run_ont():
    try:
        _fetch_ref("chr22", _INTER_REF_CHR22, _UCSC_CHR22)

        if not _INTER_ONT.exists():
            _set(step="Streaming chr22 ONT reads…", detail="connecting…")
            streamed = _try_samtools_s3_stream()
            if not streamed:
                _aws_download_and_subsample()

        _set(status="done", step="Ready", detail="HG002 chr22 ONT dataset downloaded.")
    except Exception as exc:
        _set(status="error", step="Failed", detail=str(exc))


def _try_samtools_s3_stream() -> bool:
    """
    Stream chr22 reads from the GIAB GRCh38-aligned CRAM via htslib.

    Strategy:
      1. Probe both S3 and HTTPS URLs to pick one samtools can reach.
      2. Try indexed region query (fast, ~1–2 GB; needs .crai + byte-range HTTP).
      3. Fall back to full sequential scan with client-side chr22 filter.
      4. Retry transient network failures up to _CRAM_MAX_RETRIES times.

    Returns True on success. Raises RuntimeError with the captured samtools
    stderr if every attempt fails, so the UI shows the real cause.
    """
    if not shutil.which("samtools"):
        return False

    # Pick a reachable URL. Prefer S3 (matches the .crai pairing); fall back to
    # HTTPS for nodes where the S3 protocol is blocked.
    url = None
    last_probe_err = ""
    for candidate in (_GIAB_CRAM_S3, _GIAB_CRAM_HTTPS):
        try:
            probe = subprocess.run(
                ["samtools", "view", "-H", candidate],
                capture_output=True, timeout=60,
            )
            if probe.returncode == 0:
                url = candidate
                break
            last_probe_err = probe.stderr.decode("utf-8", errors="replace").strip()[:300]
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as e:
            last_probe_err = f"{type(e).__name__}: {e}"
    if url is None:
        # No reachable URL — caller will fall back to the manual-download error.
        if last_probe_err:
            _set(detail=f"samtools cannot reach public CRAM: {last_probe_err}")
        return False

    proto = "S3" if url.startswith("s3://") else "HTTPS"
    last_err = ""

    # 1) Indexed region query (one attempt — it either works on this node or not).
    _set(step="Streaming chr22 ONT reads…", detail=f"connecting to public CRAM via {proto}…")
    ok, err = _stream_chr22_region(url)
    if ok:
        return True
    if err:
        last_err = err

    # 2) Full sequential scan with retries on transient failures.
    for attempt in range(1, _CRAM_MAX_RETRIES + 1):
        suffix = "" if attempt == 1 else f" (retry {attempt}/{_CRAM_MAX_RETRIES})"
        _set(step="Streaming chr22 ONT reads…",
             detail=f"full CRAM scan via {proto} — may take 30–60 min{suffix}…")
        ok, err = _stream_chr22_fullscan(url)
        if ok:
            return True
        if err:
            last_err = err
        if attempt < _CRAM_MAX_RETRIES:
            _set(detail=f"transient failure: {err or 'unknown'} — retrying in "
                        f"{_CRAM_RETRY_DELAY_S}s…")
            time.sleep(_CRAM_RETRY_DELAY_S)

    raise RuntimeError(
        f"Streaming chr22 reads via {proto} failed after {_CRAM_MAX_RETRIES} attempts. "
        f"Last samtools error: {last_err or 'unknown'}. "
        "To download the ONT dataset manually, run:\n"
        "    bash scripts/download_intermediate_datasets.sh"
    )


def _stream_chr22_region(url: str) -> tuple[bool, str]:
    """
    Indexed region query: fetch only chr22 slice via .crai. Fast but needs
    byte-range HTTP and the .crai index sidecar.

    Returns (ok, error_str). error_str is empty on success.
    """
    tmp = _INTER_ONT.with_suffix(".part.gz")
    bytes_read: list[int] = [0]
    copy_exc: list[BaseException] = []
    view = None
    fq = None
    try:
        view = subprocess.Popen(
            ["samtools", "view", "-b",
             "-T", str(_INTER_REF_CHR22),
             url, "chr22"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        fq = subprocess.Popen(
            ["samtools", "fastq", "-@", "4", "-0", "/dev/null", "-"],
            stdin=view.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        view.stdout.close()

        def _copy():
            try:
                with gzip.open(tmp, "wb", compresslevel=1) as gz:
                    buf_size = 4 * 1024 * 1024
                    while True:
                        chunk = fq.stdout.read(buf_size)
                        if not chunk:
                            break
                        gz.write(chunk)
                        bytes_read[0] += len(chunk)
            except BaseException as e:
                copy_exc.append(e)

        t = threading.Thread(target=_copy, daemon=True)
        t.start()
        while t.is_alive():
            time.sleep(5)
            mb = bytes_read[0] / 1e6
            _set(detail=f"streaming chr22 region — {mb:.0f} MB FASTQ read so far…")
        t.join()
        if copy_exc:
            raise copy_exc[0]

        view.wait()
        fq.wait()
        view_err = view.stderr.read().decode("utf-8", errors="replace").strip() if view.stderr else ""
        fq_err = fq.stderr.read().decode("utf-8", errors="replace").strip() if fq.stderr else ""

        if view.returncode != 0 or fq.returncode != 0:
            tmp.unlink(missing_ok=True)
            err = view_err or fq_err or f"view rc={view.returncode}, fq rc={fq.returncode}"
            return False, err[:300]
        if tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            return False, "region query produced no chr22 reads (index unavailable?)"
        tmp.rename(_INTER_ONT)
        return True, ""
    except Exception as e:
        tmp.unlink(missing_ok=True)
        for p in (view, fq):
            try:
                if p is not None:
                    p.kill()
            except Exception:
                pass
        return False, f"{type(e).__name__}: {e}"[:300]


def _stream_chr22_fullscan(url: str) -> tuple[bool, str]:
    """
    Full-stream fallback: read entire CRAM sequentially, filter to chr22 client-side.
    Does NOT require byte-range HTTP or the .crai index. Slower but works when
    S3 range requests are blocked by network infrastructure.

    Pipeline (no temp files):
      samtools view -h (SAM+header, stdout)
        → Python filter thread (keeps @ header lines + chr22 records → fq.stdin)
        → samtools fastq (reads SAM from stdin) → gzip

    Progress tracks bytes read from samtools view stdout, which advances from the
    very start of reading the CRAM. chr22 is near the end of the ~99 GB file so
    tracking fq.stdout (FASTQ output) stays at 0 for many minutes — useless.

    Returns (ok, error_str). error_str is empty on success. The partial .part.gz
    is removed on failure so the next retry starts fresh (CRAM scan is
    non-resumable without a seek index).
    """
    tmp_out = _INTER_ONT.with_suffix(".part.gz")
    view = None
    fq = None
    try:
        # -h includes SAM header lines; -T provides chr22 ref for CRAM base decoding.
        # Capture stderr so we can surface samtools' real error on failure.
        view = subprocess.Popen(
            ["samtools", "view", "-@", "2", "-h", "-T", str(_INTER_REF_CHR22), url],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        fq = subprocess.Popen(
            ["samtools", "fastq", "-@", "4", "-0", "/dev/null", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        # Filter thread: reads SAM from view.stdout, passes header + chr22 to fq.stdin.
        # Tracks sam_bytes so progress advances immediately (chr22 is near end of CRAM).
        sam_bytes: list[int] = [0]
        chr22_lines: list[int] = [0]
        filter_exc: list[BaseException] = []

        def _filter():
            try:
                for raw in view.stdout:
                    sam_bytes[0] += len(raw)
                    line = raw.decode("utf-8", errors="replace")
                    fields = line.split("\t")
                    if line.startswith("@") or (len(fields) > 2 and fields[2] == "chr22"):
                        chr22_lines[0] += 1
                        try:
                            fq.stdin.write(raw)
                        except BrokenPipeError:
                            break
                try:
                    fq.stdin.close()
                except Exception:
                    pass
            except BaseException as e:
                filter_exc.append(e)
                try:
                    fq.stdin.close()
                except Exception:
                    pass

        # Copy thread: reads FASTQ from fq.stdout, gzip-compresses to tmp_out.
        copy_exc: list[BaseException] = []

        def _copy():
            try:
                with gzip.open(tmp_out, "wb", compresslevel=1) as gz:
                    buf_size = 4 * 1024 * 1024
                    while True:
                        chunk = fq.stdout.read(buf_size)
                        if not chunk:
                            break
                        gz.write(chunk)
            except BaseException as e:
                copy_exc.append(e)

        t_filter = threading.Thread(target=_filter, daemon=True)
        t_copy = threading.Thread(target=_copy, daemon=True)
        t_filter.start()
        t_copy.start()

        start_ts = time.monotonic()
        while t_filter.is_alive() or t_copy.is_alive():
            time.sleep(5)
            mb_sam = sam_bytes[0] / 1e6
            reads = chr22_lines[0]
            elapsed = int(time.monotonic() - start_ts)
            _set(detail=(
                f"scanning CRAM for chr22 — {mb_sam:,.0f} MB SAM read, "
                f"{reads:,} chr22 reads found, {elapsed}s elapsed…"
            ))

        t_filter.join()
        t_copy.join()

        view.wait()
        fq.wait()

        view_err = view.stderr.read().decode("utf-8", errors="replace").strip() if view.stderr else ""
        fq_err = fq.stderr.read().decode("utf-8", errors="replace").strip() if fq.stderr else ""

        if filter_exc:
            tmp_out.unlink(missing_ok=True)
            return False, f"filter thread: {filter_exc[0]}"[:300]
        if copy_exc:
            tmp_out.unlink(missing_ok=True)
            return False, f"copy thread: {copy_exc[0]}"[:300]
        if view.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            return False, (view_err or f"samtools view rc={view.returncode}")[:300]
        if fq.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            return False, (fq_err or f"samtools fastq rc={fq.returncode}")[:300]
        if not tmp_out.exists() or tmp_out.stat().st_size < 1024:
            tmp_out.unlink(missing_ok=True)
            return False, "scan completed but produced no chr22 reads"
        tmp_out.rename(_INTER_ONT)
        return True, ""
    except Exception as e:
        tmp_out.unlink(missing_ok=True)
        for p in (view, fq):
            try:
                if p is not None:
                    p.kill()
            except Exception:
                pass
        return False, f"{type(e).__name__}: {e}"[:300]


def _aws_download_and_subsample():
    """
    Fallback when samtools htslib S3 support is unavailable.

    The GIAB ONT data is a GRCh38-aligned CRAM (~99 GB). Without htslib S3
    support, samtools cannot stream just the chr22 region — there is no
    practical way to extract chr22 reads via aws CLI alone without downloading
    the full file. Use the provided shell script for manual download instead.
    """
    raise RuntimeError(
        "samtools cannot stream from S3 (htslib S3 support required, available in "
        "samtools ≥ 1.13 built with libcurl). "
        "To download the ONT dataset manually, run:\n"
        "    bash scripts/download_intermediate_datasets.sh"
    )


# ── Zenodo BLEND datasets (direct HTTP, no samtools needed) ───────────────────

def _fetch_ref_gz(label: str, url: str, dest: Path):
    """Download a .fna.gz reference and decompress to dest (skip if already exists)."""
    if dest.exists():
        return
    gz = dest.with_suffix(".fna.gz")
    _download(url, gz, f"Downloading {label} reference (~5–15 MB compressed)")
    _set(step=f"Decompressing {label} reference…", detail="")
    with gzip.open(gz, "rb") as fin, dest.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
    gz.unlink()


def _fetch_reads_gz(label: str, url: str, dest: Path):
    """Download a .fastq.gz reads file (skip if already exists). File is kept compressed."""
    if dest.exists():
        return
    _download(url, dest, f"Downloading {label} reads")


def _run_ecoli_hifi():
    """Download E. coli K-12 PacBio HiFi dataset from EBI ENA (DRR490210, open access)."""
    try:
        _INTER_BASE.mkdir(parents=True, exist_ok=True)
        _fetch_ref_gz("E. coli K-12", _ECOLI_REF_GZ, _ECOLI_REF)
        _fetch_reads_gz("E. coli HiFi", _ENA_ECOLI_HIFI, _ECOLI_HIFI)
        _set(status="done", step="Ready",
             detail="E. coli K-12 HiFi dataset downloaded (EBI ENA DRR490210, open access).")
    except Exception as exc:
        _set(status="error", step="Failed", detail=str(exc))


def _run_ecoli_pb():
    """Download E. coli K-12 PacBio CLR dataset from EBI ENA (SRR10207504, open access)."""
    try:
        _INTER_BASE.mkdir(parents=True, exist_ok=True)
        _fetch_ref_gz("E. coli K-12", _ECOLI_REF_GZ, _ECOLI_REF)
        _fetch_reads_gz("E. coli CLR", _ENA_ECOLI_CLR, _ECOLI_CLR)
        _set(status="done", step="Ready",
             detail="E. coli K-12 CLR dataset downloaded (EBI ENA SRR10207504, open access).")
    except Exception as exc:
        _set(status="error", step="Failed", detail=str(exc))


def _run_yeast_ont():
    """Download S. cerevisiae MinION ONT dataset from EBI ENA (DRR443508, open access)."""
    try:
        _INTER_BASE.mkdir(parents=True, exist_ok=True)
        _fetch_ref_gz("S. cerevisiae S288C", _YEAST_REF_GZ, _YEAST_REF)
        _fetch_reads_gz("Yeast ONT", _ENA_YEAST_ONT, _YEAST_ONT)
        _set(status="done", step="Ready",
             detail="Yeast ONT dataset downloaded (EBI ENA DRR443508, open access).")
    except Exception as exc:
        _set(status="error", step="Failed", detail=str(exc))
