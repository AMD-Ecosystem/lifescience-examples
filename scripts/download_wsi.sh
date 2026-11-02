#!/usr/bin/env bash
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Download a small Aperio SVS test slide (CC0 / public domain) for the hipCIM demo.
# Source: OpenSlide project test data, hosted at openslide.cs.cmu.edu.
#
# Usage: bash scripts/download_wsi.sh [dest_dir]
#   dest_dir defaults to demo/data/hipcim/ relative to the repo root.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-"${REPO_ROOT}/demo/data/hipcim"}"
mkdir -p "$DEST"

# Second arg selects the slide: "--quick" → small region; a specific *.svs filename
# (e.g. CMU-2.svs, CMU-1.svs, CMU-3.svs) → that slide; empty → CMU-2.svs default.
# All are CC0 H&E whole-slides from the OpenSlide Aperio test-data set.
SEL="${2:-}"
if [[ "$SEL" == "--quick" ]]; then
    FILENAME="CMU-1-Small-Region.svs"
    SIZE="1.9 MB"
elif [[ "$SEL" == *.svs ]]; then
    FILENAME="$SEL"
    SIZE="varies"
else
    FILENAME="CMU-2.svs"
    SIZE="372 MB"
fi
URL="https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/${FILENAME}"
TARGET="${DEST}/${FILENAME}"

# A bare -f test is not enough: an interrupted download leaves a SHORT file that then
# satisfies "already present" forever, and hipCIM later fails to open it with an error
# that says nothing about the real cause. Check the size against the server's
# Content-Length and re-fetch anything that does not match.
# tolower(), NOT awk's IGNORECASE -- that is a GNU extension and this container ships
# mawk, where it is silently ignored and the pattern never matches "Content-Length:".
# The check then quietly did nothing, which is the exact failure it exists to prevent.
REMOTE_SIZE="$(curl -sIL --max-time 30 "$URL" \
    | awk 'tolower($0) ~ /^content-length:/ {v=$2} END{gsub(/\r/,"",v); print v}')"

if [[ -f "$TARGET" ]]; then
    LOCAL_SIZE="$(stat -c%s "$TARGET" 2>/dev/null || echo 0)"
    if [[ -n "$REMOTE_SIZE" && "$LOCAL_SIZE" != "$REMOTE_SIZE" ]]; then
        echo "[WARN] ${TARGET} is ${LOCAL_SIZE} bytes but the server reports ${REMOTE_SIZE}."
        echo "[WARN] Treating it as an interrupted download and fetching it again."
        rm -f "$TARGET"
    else
        echo "[INFO] Already present: $TARGET (${LOCAL_SIZE} bytes)"
        exit 0
    fi
fi

echo "[INFO] Downloading ${FILENAME} (${SIZE})..."
if command -v curl &>/dev/null; then
    curl -fL --progress-bar -o "$TARGET" "$URL"
elif command -v wget &>/dev/null; then
    wget -q --show-progress -O "$TARGET" "$URL"
else
    echo "[ERROR] Neither curl nor wget found. Install one and retry." >&2
    exit 1
fi

echo "[OK] Saved to: $TARGET"
echo "[INFO] Size: $(du -sh "$TARGET" | cut -f1)"
