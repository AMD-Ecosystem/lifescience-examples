#!/bin/bash

# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e  # Exit on any error

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Paths
SOURCE_DIR="${ROCMLS_DEMO_SOURCE:-${ROCMLS_SCRATCH_ROOT:-/nonexistent}/demo}"
DEST_DIR="$(pwd)/demo"

print_status "Source: $SOURCE_DIR"
print_status "Destination: $DEST_DIR"

mkdir -p "$DEST_DIR"

if [ -d "$SOURCE_DIR" ]; then
    print_status "Copying demo data from ${SOURCE_DIR}..."
    cp -rn "$SOURCE_DIR/." "$DEST_DIR/"   # -n: no-overwrite, no sudo needed
    print_success "Demo data copied from ${SOURCE_DIR}"
else
    print_status "No shared demo source configured — will download minimal demo WSI instead"
fi

# Always ensure the hipCIM WSI directory has at least one slide
HIPCIM_DIR="$(pwd)/demo/data/hipcim"
if [ ! -d "$HIPCIM_DIR" ] || [ -z "$(ls "$HIPCIM_DIR"/*.svs "$HIPCIM_DIR"/*.tif 2>/dev/null)" ]; then
    print_status "Downloading demo WSI slide for hipCIM..."
    bash "$(dirname "$0")/scripts/download_wsi.sh" "$HIPCIM_DIR"
fi

# Show summary
file_count=$(find "$DEST_DIR" -type f 2>/dev/null | wc -l)
total_size=$(du -sh "$DEST_DIR" 2>/dev/null | cut -f1 || echo "unknown")
print_success "Setup complete — $file_count files, $total_size"
