# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Solution pillars — the solution-centric demo surface.

AMD Life Science ships as three complete solutions, not a list of libraries.
The per-product tabs answer "what can hipCIM do?"; these pillars answer
the question a customer actually asks — "how do I get from a CT scan to a segmentation,
and what runs on the GPU?"

Layering, mirroring the per-product three-file rule:

    registry.py      declarative spec of each pillar and its stages — data, no behaviour
    orchestrator.py  runs a pillar's stages, publishes live per-stage state (no UI imports)
    *_layout.py      Dash layout + callbacks

The orchestrator calls the SAME runner functions the product tabs call. A lit card means
that runner returned; it is a window onto live silicon, never an animation.
"""
