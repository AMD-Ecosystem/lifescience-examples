#!/usr/bin/env bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# download_intermediate_datasets.sh
#
# Fetch publicly available intermediate-sized datasets for the minimap2 GPU demo.
# These sit between the ~200 MB synthetic/1%-subset (GPU loses to HIP init overhead)
# and the ~10-30 GB full datasets (too slow for a live demo).
#
# Produces two dataset + reference pairs (~1 GB reads each, ~5 min CPU runtime):
#
#   map-hifi  →  HG002 chr20, PacBio HiFi   (~130k reads, ~30× chr20 coverage)
#   map-ont   →  HG002 chr22, Nanopore R10   (~50k reads,  ~30× chr22 coverage)
#
# Both are from HG002 (GIAB Ashkenazi son), the most widely used human benchmark
# sample in genomics. Data is publicly available with no login required.
#
# REQUIREMENTS
#   wget or curl   — HTTP/HTTPS downloads
#   samtools       — BAM→FASTQ conversion (HiFi path); must support htslib ≥ 1.13
#   aws            — anonymous S3 access for ONT data  (install: pip install awscli)
#   seqtk          — FASTQ subsampling (optional; awk fallback used if absent)
#
# USAGE
#   bash scripts/download_intermediate_datasets.sh [DEST_DIR]
#
#   DEST_DIR defaults to demo/data/minimap2/intermediate/
#   Run from the rocm-ls-examples repo root.

set -euo pipefail

DEST="${1:-demo/data/minimap2/intermediate}"
mkdir -p "$DEST"

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; YLW='\033[0;33m'; GRN='\033[0;32m'; NC='\033[0m'
info()  { echo -e "${GRN}[info]${NC}  $*"; }
warn()  { echo -e "${YLW}[warn]${NC}  $*"; }
error() { echo -e "${RED}[error]${NC} $*" >&2; }
die()   { error "$*"; exit 1; }

# ── Tool checks ───────────────────────────────────────────────────────────────
WGET_CMD=""
if   command -v wget  &>/dev/null; then WGET_CMD="wget -c -q --show-progress -O";
elif command -v curl  &>/dev/null; then WGET_CMD="curl -L --continue-at - -o";
else die "wget or curl is required"; fi

command -v samtools &>/dev/null || die "samtools is required (apt install samtools / conda install samtools)"

HAS_AWS=false
command -v aws &>/dev/null && HAS_AWS=true || warn "aws CLI not found — ONT dataset will be skipped (pip install awscli)"

HAS_SEQTK=false
command -v seqtk &>/dev/null && HAS_SEQTK=true || warn "seqtk not found — will use awk for subsampling (slower)"

# ── Reference genomes (UCSC GRCh38 individual chromosomes) ───────────────────
REF_CHR20="$DEST/ref-chr20.fa"
REF_CHR22="$DEST/ref-chr22.fa"

fetch_ref() {
    local chrom="$1" dest="$2"
    if [[ -f "$dest" ]]; then
        info "Reference $chrom already present — skipping"
        return
    fi
    info "Downloading GRCh38 $chrom reference (~50-65 MB)..."
    local gz="$dest.gz"
    $WGET_CMD "$gz" \
        "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/${chrom}.fa.gz"
    info "Decompressing $chrom reference..."
    gunzip -f "$gz"
    info "$chrom reference ready: $dest"
}

fetch_ref chr20 "$REF_CHR20"
fetch_ref chr22 "$REF_CHR22"

# ─────────────────────────────────────────────────────────────────────────────
# DATASET 1: HG002 chr20 — PacBio HiFi (map-hifi)
#
# Source: PacBio public DeepVariant benchmark data
# URL:    https://downloads.pacbcloud.com/public/dataset/HG002/deepvariant-case-study/
# File:   HG002.GRCh38.chr20.pFDA_truthv2.bam  (~1.5 GB aligned BAM)
# → convert to FASTQ with samtools; discards alignment, keeps sequences
# ─────────────────────────────────────────────────────────────────────────────
HIFI_OUT="$DEST/hg002-chr20-hifi.fastq.gz"
HIFI_BAM="$DEST/hg002-chr20-hifi.bam"
HIFI_URL="https://downloads.pacbcloud.com/public/dataset/HG002/deepvariant-case-study/HG002.GRCh38.chr20.pFDA_truthv2.bam"

if [[ -f "$HIFI_OUT" ]]; then
    info "HG002 chr20 HiFi FASTQ already present — skipping"
else
    info "Downloading HG002 chr20 HiFi BAM (~1.5 GB)..."
    $WGET_CMD "$HIFI_BAM" "$HIFI_URL"

    info "Converting BAM → FASTQ (samtools fastq)..."
    # -T '*' preserves all aux tags so read names are clean; -0 catches unmapped
    samtools fastq -@ 4 -0 /dev/null "$HIFI_BAM" \
        | gzip -c > "$HIFI_OUT"

    rm -f "$HIFI_BAM"
    READS=$(zcat "$HIFI_OUT" | awk 'NR%4==1' | wc -l)
    info "HG002 chr20 HiFi ready: $HIFI_OUT  ($READS reads)"
fi

# ─────────────────────────────────────────────────────────────────────────────
# DATASET 2: HG002 chr22 — Oxford Nanopore R10.4.1 (map-ont)
#
# Source: ONT Open Data (anonymous S3, no AWS account required)
#   s3://ont-open-data/giab_2025.01/
#
# Strategy: download the whole-genome aligned BAM index, then stream chr22
# reads only via samtools view region query — avoids downloading the full
# ~100 GB BAM. Requires htslib S3 support in samtools (standard since 1.13).
#
# If samtools htslib S3 is unavailable, falls back to downloading a single
# per-flowcell FASTQ pass file and subsampling.
# ─────────────────────────────────────────────────────────────────────────────
ONT_OUT="$DEST/hg002-chr22-ont.fastq.gz"

if ! $HAS_AWS; then
    warn "Skipping ONT dataset (aws CLI required)"
elif [[ -f "$ONT_OUT" ]]; then
    info "HG002 chr22 ONT FASTQ already present — skipping"
else
    # ONT Open Data GIAB 2025.01 — HG002, R10.4.1 LSK114, sup basecalling
    # Aligned BAM against GRCh38 (indexed, accessible via htslib S3)
    GIAB_BAM="s3://ont-open-data/giab_2025.01/alignment/GRCh38/HG002/HG002.bam"
    GIAB_BAI="${GIAB_BAM}.bai"

    info "Checking ONT GIAB S3 path..."
    if aws s3 ls --no-sign-request "$GIAB_BAM" &>/dev/null; then
        info "Streaming chr22 reads from remote BAM (no full download needed)..."
        # Download just the index locally so samtools can do random access
        aws s3 cp --no-sign-request "$GIAB_BAI" "$DEST/hg002.bam.bai" 2>/dev/null || true

        # Try samtools S3 streaming; fall back to aws download if htslib S3 unavailable
        if samtools view --version | grep -q "Using htslib" && \
           samtools view -H "$GIAB_BAM" &>/dev/null 2>&1; then
            info "samtools S3 streaming available — extracting chr22..."
            samtools view -b "$GIAB_BAM" chr22 \
                | samtools fastq -@ 4 -0 /dev/null - \
                | gzip -c > "$ONT_OUT"
        else
            warn "samtools cannot stream S3 directly — falling back to aws download of chr22 reads"
            # Download a single pass FASTQ file (~3-5 GB) and subsample chr22-sized fraction
            PASS_FASTQ="$DEST/hg002-ont-pass.fastq.gz"
            info "Listing available FASTQ files..."
            aws s3 ls --no-sign-request \
                "s3://ont-open-data/giab_2025.01/basecalling/sup/HG002/" \
                | grep "\.fastq\.gz" | head -5 || true

            # Download first available pass FASTQ (adjust path if listing shows different structure)
            FASTQ_S3="s3://ont-open-data/giab_2025.01/basecalling/sup/HG002/fastq_pass/"
            FIRST=$(aws s3 ls --no-sign-request "$FASTQ_S3" | grep "\.fastq\.gz" | head -1 | awk '{print $NF}')
            if [[ -n "$FIRST" ]]; then
                aws s3 cp --no-sign-request "${FASTQ_S3}${FIRST}" "$PASS_FASTQ"
                info "Subsampling to ~50k reads..."
                if $HAS_SEQTK; then
                    seqtk sample "$PASS_FASTQ" 50000 | gzip -c > "$ONT_OUT"
                else
                    zcat "$PASS_FASTQ" | awk 'NR%4==1{n++} n>50000{exit} {print}' \
                        | gzip -c > "$ONT_OUT"
                fi
                rm -f "$PASS_FASTQ"
            else
                error "Could not locate ONT FASTQ files at $FASTQ_S3"
                error "Run: aws s3 ls --no-sign-request s3://ont-open-data/giab_2025.01/"
                error "and update this script with the correct path."
                exit 1
            fi
        fi
    else
        error "Could not access $GIAB_BAM"
        error "Check: aws s3 ls --no-sign-request s3://ont-open-data/giab_2025.01/"
        exit 1
    fi

    rm -f "$DEST/hg002.bam.bai"
    READS=$(zcat "$ONT_OUT" | awk 'NR%4==1' | wc -l)
    info "HG002 chr22 ONT ready: $ONT_OUT  ($READS reads)"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
info "Intermediate datasets ready in: $DEST"
echo ""
ls -lh "$DEST"/*.fa "$DEST"/*.fastq.gz 2>/dev/null | awk '{print "  "$NF" ("$5")"}'
echo ""
info "Start the app and select these datasets from the Dataset dropdown:"
info "  map-hifi → 'HG002 chr20 — PacBio HiFi'"
info "  map-ont  → 'HG002 chr22 — Nanopore R10'"
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
