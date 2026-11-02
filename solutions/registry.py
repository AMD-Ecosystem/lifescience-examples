# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Declarative spec for the solution pillars — DATA ONLY, no behaviour, no UI imports.

Every claim here is sourced from the solution specification and the component release
notes. If a number changes there, change it here; do not invent one. Numbers that are
measured live by the orchestrator are NOT duplicated in this file — the card shows what
the run returned.

Every ``repo`` is a real public repository under https://github.com/AMD-Ecosystem (verified
2026-10-14). A card that links nowhere is worse than no link, so ``repo`` is required.
"""

from __future__ import annotations

from dataclasses import dataclass, field

AMD_ECOSYSTEM = "https://github.com/AMD-Ecosystem"


@dataclass(frozen=True)
class Stage:
    """One component block in a pillar's pipeline."""

    key: str                    # stable id, used by the orchestrator and the DOM
    name: str                   # display name, e.g. "hipCIM"
    version: str                # the version this demo targets
    role: str                   # one-line role, shown on the card face
    repo: str                   # AMD-Ecosystem repo URL (required)
    docs: str = ""              # documentation URL, optional
    #: True when ``docs`` points at the UPSTREAM project rather than AMD's own docs.
    #: The card labels it "Upstream docs" in that case — a reader must never be left
    #: thinking they are on an AMD-maintained page when they are not.
    docs_upstream: bool = False
    consumes: str = ""          # what goes IN  — shown on the inbound edge
    produces: str = ""          # what comes OUT — shown on the outbound edge
    narrative: str = ""         # 2-3 sentences: what happens here, for the guide panel
    integration: str = ""       # HOW it hands off to the next stage — the differentiator
    accent: str = "teal"        # teal = AMD GPU work; gray = CPU/orchestration only
    gpu: bool = True            # does this stage do GPU compute?

    #: Alternative implementations of the SAME SLOT in the chain — a second variant
    #: caller, a second FL framework. When this is non-empty the card grows an inline
    #: dropdown and THIS stage is the default option. The alternatives are full Stages,
    #: so each brings its own repo, narrative and runner; only one occupies the slot at
    #: a time. A tuple, not a list, so Stage stays hashable.
    #: Use for genuine substitutes only. Two stages that both run are two stages.
    alternatives: tuple = ()
    #: Label above the dropdown, e.g. "Variant caller" or "FL framework".
    choice_label: str = ""


def slot_options(stage: Stage) -> list[Stage]:
    """Every stage that can occupy this slot, default first."""
    return [stage, *stage.alternatives]


def resolve_stages(pillar: "Pillar", choices: dict | None = None) -> list[Stage]:
    """The pillar's chain with the user's variant selections applied.

    ``choices`` maps a SLOT key (the default stage's key, which names the slot) to the
    key of the option chosen for it. An unknown or absent choice falls back to the
    default, so a stale selection in a browser Store can never render an empty slot.
    """
    choices = choices or {}
    out: list[Stage] = []
    for stage in pillar.stages:
        picked = choices.get(stage.key)
        if picked and picked != stage.key:
            match = next((a for a in stage.alternatives if a.key == picked), None)
            if match is not None:
                out.append(match)
                continue
        out.append(stage)
    return out


def find_stage(pillar: "Pillar", stage_key: str) -> Stage | None:
    """A stage by key, searching slot alternatives too.

    The drill-down and the orchestrator both receive keys that may name an alternative
    (``deepvariant``) rather than a default (``clair3``), so a plain scan of
    ``pillar.stages`` misses them and the panel renders "Select a component."
    """
    for stage in pillar.stages:
        if stage.key == stage_key:
            return stage
        for alt in stage.alternatives:
            if alt.key == stage_key:
                return alt
    return None


def slot_for(pillar: "Pillar", stage_key: str) -> str | None:
    """The slot a stage key belongs to — i.e. the default stage's key.

    The canvas and the orchestrator speak in stage keys; the choice Store speaks in slot
    keys. This is the translation between them.
    """
    for stage in pillar.stages:
        if stage_key == stage.key or any(a.key == stage_key for a in stage.alternatives):
            return stage.key
    return None


@dataclass(frozen=True)
class Pillar:
    """One complete solution: marketing frame + pipeline + outcome."""

    key: str
    number: int
    title: str
    subtitle: str
    claim: str                  # the one-line competitive claim
    domain: str                 # the problem domain, for the hero
    problem: str                # what the customer is actually stuck on
    why_amd: str                # why this matters on Instinct, specifically
    hero_image: str
    input_label: str            # what the user feeds in
    #: Hover explanation for the INPUT chip — what the data actually is, its format and
    #: where it comes from. A viewer who does not know the domain starts here.
    input_help: str = ""
    #: One short line under the input card's title, before any run has described the
    #: data. Defaults to a generic phrase that suits imaging but reads oddly elsewhere.
    input_tagline: str = ""
    outcome_title: str = ""
    outcome_detail: str = ""
    outcome_use: str = ""       # how the outcome is USED downstream — closes the story
    #: Hover explanation for the OUTCOME card — what the artefact IS, concretely.
    outcome_help: str = ""
    stages: list[Stage] = field(default_factory=list)
    headline: str = ""          # the measured headline claim, with its comparison basis
    available: bool = True      # False = card shown, run disabled (pillar not built yet)


# ─────────────────────────────────────────────────────────────────────────────
# Solution 2 — Open Medical-Imaging AI Stack (radiology leg)
# ─────────────────────────────────────────────────────────────────────────────
# The radiology leg (3D CT volume -> organ segmentation) is first because every component
# in it runs for real on the demo node today. The pathology leg (WSI -> tumour overlay)
# shares the same four stages with a different input and model; it is a variant, not a new
# pillar.

IMAGING = Pillar(
    key="imaging",
    number=2,
    title="Open Medical-Imaging AI Stack",
    subtitle="From a raw CT volume to a clinical-grade segmentation — entirely on AMD Instinct",
    claim="A complete, fully open imaging stack — on AMD Instinct.",
    domain="Radiology · 3D CT organ segmentation",
    problem=(
        "You have a CT volume and a clinical question: where is the organ, where is the "
        "lesion. Getting from one to the other takes four things — fast image I/O, "
        "medical-imaging transforms, trusted model weights, and a clinician who can "
        "correct the result."
    ),
    why_amd=(
        "All four are open source and run on AMD Instinct. The GPU does the "
        "real work at every stage, and large HBM capacity lets a whole 3D volume stay "
        "resident instead of being tiled."
    ),
    hero_image="/assets/brand/healthcare/healthcare_option_1.jpeg",
    input_label="CT volume (NIfTI .nii.gz)",
    input_help=(
        "A 3D abdominal CT scan — a stack of axial slices stored as NIfTI (.nii.gz), the "
        "standard format in medical-imaging research. Each voxel holds a Hounsfield value, "
        "so the data is already quantitative rather than a picture. This demo uses the "
        "open MSD Task09_Spleen study set (41 labelled volumes, CC BY-SA 4.0)."),
    outcome_title="Labelled segmentation mask",
    outcome_detail=(
        "A per-voxel organ/lesion mask registered to the source volume, plus the "
        "clinician-corrected labels that MONAILabel captured along the way."
    ),
    outcome_use=(
        "This is what feeds the next step of a real workflow: volumetry and treatment "
        "planning, radiotherapy contouring, longitudinal change tracking across scans — and "
        "the corrected labels become training data for the next model revision."
    ),
    outcome_help=(
        "A label map the same shape as the input volume: every voxel carries an integer "
        "saying which organ it belongs to (0 = background). It is not a picture — it is "
        "measurable, so you can compute an organ's volume, track it across scans, or "
        "contour it for treatment planning."),
    # NO COMPETITIVE NUMBERS ANYWHERE ON THIS SURFACE. The app is public-facing and any
    # vendor comparison needs legal clearance, so none is shown — not from a document,
    # not from a cached benchmark file. The only numbers a viewer sees are the ones the
    # run in front of them just produced, which the cards fill in live. Where a
    # comparison genuinely helps, it is GPU vs CPU on the same machine.
    headline="Every number on this page is measured live on the machine you are looking at.",
    stages=[
        Stage(
            key="hipcim",
            name="hipCIM",
            version="26.06.00",
            role="GPU medical image I/O",
            repo=f"{AMD_ECOSYSTEM}/hipCIM",
            docs="https://rocm.docs.amd.com/projects/hipCIM/en/docs-26.08/",
            consumes="CT volume on disk (.nii.gz)",
            produces="Decoded voxel array in GPU memory",
            narrative=(
                "hipCIM is the drop-in AMD implementation of RAPIDS cuCIM: the same Python "
                "API, the decode path rebuilt on ROCm. It reads the volume and lands the "
                "voxels in GPU memory, so the data never makes a detour through host RAM "
                "before the transforms touch it."
            ),
            integration=(
                "hipCIM supplies MONAI's WSIReader backend — MONAI calls it by name, with "
                "no shim. That drop-in compatibility is what lets MONAI run on AMD "
                "without a change of its own."
            ),
        ),
        Stage(
            key="monai",
            name="MONAI",
            version="1.6.0",
            role="GPU transforms — put the volume in canonical form",
            repo=f"{AMD_ECOSYSTEM}/MONAI",
            docs="https://rocm.docs.amd.com/projects/monai/en/docs-26.08/",
            consumes="Decoded voxel array",
            produces="Normalised tensor at model geometry",
            narrative=(
                "Medical volumes arrive in whatever orientation and voxel spacing the "
                "scanner used. MONAI reorients to RAS and resamples to the geometry the "
                "model was trained at, then scales intensities from Hounsfield units into "
                "the model's range. Get this wrong and inference silently returns "
                "nonsense — it is the single most common failure in medical imaging AI."
            ),
            integration=(
                "Runs as ROCm-optimised PyTorch: channels-last layout, fused SDPA, "
                "torch.compile. HIP presents as `cuda`, so upstream MONAI code runs "
                "unchanged — zero AMD-specific branches in the transform pipeline."
            ),
        ),
        Stage(
            key="model_zoo",
            name="MONAI Model Zoo",
            version="26.08",
            role="Validated bundle inference, ROCm overlay",
            repo=f"{AMD_ECOSYSTEM}/monai-model-zoo",
            docs="https://rocm.docs.amd.com/projects/monai-model-zoo/en/docs-26.08/",
            consumes="Normalised tensor",
            produces="Per-voxel segmentation logits",
            narrative=(
                "A Model Zoo bundle is published weights plus the config that produced "
                "them. Five bundles are inference-validated on ROCm — Vista3D, "
                "SwinUNETR, wholeBody_ct, spleen_deepedit, pancreas_dints — and run here "
                "on the real downloaded weights, not a stand-in."
            ),
            integration=(
                "The ROCm tuning rides as an OVERLAY: MONAI's bundle override system "
                "layers inference_rocm.json on top of the upstream inference.json at load "
                "time, applying the NHWC wedge, the SDPA attention patch, MIOpen FIND and "
                "bf16. The published weights are never touched — which is why these stay "
                "the same bundles the rest of the world runs."
            ),
        ),
        Stage(
            key="monailabel",
            name="MONAILabel",
            version="0.8.5",
            role="Clinician in the loop — active learning",
            repo=f"{AMD_ECOSYSTEM}/MONAILabel",
            docs="https://rocm.docs.amd.com/projects/monailabel/en/docs-26.08/",
            consumes="Segmentation logits",
            produces="Clinician-corrected labels",
            narrative=(
                "A model's first pass is a draft. MONAILabel serves it into 3D Slicer, "
                "OHIF or QuPath so a radiologist auto-segments, corrects what is wrong, "
                "and submits — and the correction becomes training data. That loop is how "
                "a research model becomes a clinical one."
            ),
            integration=(
                "The server exposes a /gpu endpoint added in 0.8.5 that reports live ROCm "
                "telemetry, so the annotation session can show which Instinct GPU served "
                "each inference."
            ),
        ),
    ],
)


# ─────────────────────────────────────────────────────────────────────────────
# Solution 1 — Open Genomics Secondary Analysis   (spec present, runner pending)
# Solution 3 — Federated Learning for Regulated HCLS (spec present, runner pending)
# ─────────────────────────────────────────────────────────────────────────────
# Declared so the pillar picker shows the complete story from day one. `available=False`
# renders the card with a "Coming next" ribbon and disables Run — an honest placeholder
# beats a tab that pretends to work.

GENOMICS = Pillar(
    key="genomics",
    number=1,
    title="Open Genomics Secondary Analysis",
    subtitle="Raw sequencer reads to a person's genetic variants — FASTQ to VCF, GPU end to end",
    claim="An open, GPU-accelerated path from reads to variants.",
    domain="Genomics · secondary analysis",
    problem=(
        "A sequencing lab's raw output is meaningless until it is aligned to a reference "
        "and the differences are called. That is a CPU-bound pipeline measured in hours "
        "per genome — which is why the alignment and calling stages are worth moving to "
        "the GPU."
    ),
    why_amd=(
        # Describes what this chain ACTUALLY does. The previous wording credited Nextflow
        # with placing each stage on the node; there is no Nextflow anywhere in this
        # demo -- the stages are separate executables handing off through files -- so it
        # described something the audience was not watching.
        "Both heavy stages — alignment and variant calling — run on the GPU. Each stage "
        "is a separate open-source tool that hands off through the standard file "
        "formats, so the GPU work slots into a pipeline a lab already runs rather than "
        "replacing it."
    ),
    hero_image="/assets/brand/ai-imagery/neural_network_option_1.jpg",
    input_label="Sequencer reads + reference genome",
    input_help=(
        "FASTQ is the sequencer's raw output: millions of short DNA fragments, each with "
        "a per-base quality score. On its own it says nothing — the fragments have to be "
        "placed against a reference genome before differences can be read. This demo uses "
        "an open E. coli K-12 PacBio HiFi set (ENA DRR490210) with the NCBI K-12 MG1655 "
        "reference: a 4.6 Mb genome, so the whole chain runs in front of you."),
    outcome_title="VCF of the sample's variants",
    outcome_detail="The called variants for this sample — where it differs from the reference.",
    outcome_use="Clinical interpretation, pharmacogenomics, population and cohort studies.",
    outcome_help=(
        "A VCF lists every position where this sample differs from the reference, with the "
        "caller's confidence. It is the first artefact in the whole chain a human can "
        "actually act on. Note this demo CALLS variants, it does not validate them: the "
        "reads and reference are different E. coli strains and there is no truth set."),
    headline="Both heavy stages run on the GPU. Timings appear here as the pipeline runs.",
    available=True,
    stages=[
        Stage(key="minimap2", name="minimap2", version="2.24.0a3",
              role="Long-read aligner, GPU chaining",
              repo=f"{AMD_ECOSYSTEM}/minimap2",
              docs="https://lh3.github.io/minimap2/minimap2.html", docs_upstream=True,
              consumes="FASTQ reads + reference", produces="Alignments (SAM)",
              narrative=("Places every read against the reference. The expensive part is "
                         "chaining — stitching seed matches into a consistent alignment — "
                         "and that is what runs on the GPU here. The AMD build is sealed "
                         "from amd-integration-2.31 and targets gfx942 and gfx950."),
              integration=("Nothing shared-memory about it: this is a separate executable "
                           "whose only contract with the next stage is the file it writes. "
                           "GPU alignment offload is deliberately off — on this build it "
                           "emits a SAM samtools rejects.")),
        Stage(key="samtools", name="samtools", version="1.19.2",
              role="Sort and index — the handoff",
              repo="https://github.com/samtools/samtools",
              docs="https://www.htslib.org/doc/samtools.html", docs_upstream=True,
              consumes="Alignments (SAM)", produces="Sorted, indexed BAM",
              narrative=("Puts the alignments in genome order and builds an index so the "
                         "caller can seek to any position. Unglamorous and essential — "
                         "without it the next stage cannot read the data at all."),
              integration=("Not an AMD component and not on the GPU, deliberately: this is "
                           "I/O-bound bookkeeping, not arithmetic."),
              accent="gray", gpu=False),
        Stage(key="clair3", name="Clair3", version="v2 (ROCm)",
              role="Deep-learning variant caller, on GPU",
              repo=f"{AMD_ECOSYSTEM}/Clair3",
              docs="https://github.com/AMD-Ecosystem/Clair3/blob/rocm-enablement/docs/gpu_quick_start.md",
              docs_upstream=True,
              consumes="Sorted BAM + reference", produces="variants.vcf.gz",
              narrative=("Decides, position by position, whether a difference from the "
                         "reference is a real variant or a sequencing artefact. Two "
                         "networks do it: a fast pileup model over read counts, then a "
                         "full-alignment model on the hard cases. Both run on the GPU."),
              integration=("Runs as its own ROCm container with device passthrough — it "
                           "brings its own PyTorch-ROCm and models. Its only input is the "
                           "BAM the previous stage wrote."),
              choice_label="Variant caller",
              # Same slot, different caller. Clinical pipelines often run more than one
              # and compare, which is exactly what the dropdown lets the audience do.
              alternatives=(
                  Stage(key="deepvariant", name="DeepVariant", version="1.10 (ROCm)",
                        role="Deep-learning variant caller, on GPU",
                        repo=f"{AMD_ECOSYSTEM}/google-deepvariant",
                        docs="https://github.com/google/deepvariant/blob/r1.10/docs/deepvariant-quick-start.md",
                        docs_upstream=True,
                        consumes="Sorted BAM + reference", produces="variants.vcf.gz",
                        narrative=("Turns the stack of reads over each position into an "
                                   "image and classifies it with a convolutional network — "
                                   "variant calling framed as image recognition. Three "
                                   "steps: build the pileup images, classify them on the "
                                   "GPU, then write the VCF."),
                        integration=("Its own ROCm container with device passthrough, "
                                     "built multi-arch for gfx942 and gfx950. Reads the "
                                     "same BAM Clair3 does, so the two are directly "
                                     "comparable on one sample.")),
              )),
    ],
)

FEDERATED = Pillar(
    key="federated",
    number=3,
    title="Federated Learning for Regulated HCLS",
    subtitle="Train across hospitals and partners without the data ever leaving each site",
    claim="Train on regulated data you are not allowed to centralise.",
    domain="Privacy-preserving distributed training",
    problem=(
        "The data that would make a model good is split across institutions that cannot "
        "legally pool it. The usual answer is a smaller model trained on one site's data."
    ),
    why_amd=(
        "The FL framework ships zero GPU kernels — it moves weights, not data. All the "
        "real training is a standard MONAI/PyTorch-ROCm loop on each site's Instinct GPU, "
        "which is why these frameworks run on AMD unmodified."
    ),
    hero_image="/assets/brand/ai-imagery/neural_network_option_2.jpg",
    input_label="Private data at N sites",
    input_tagline="Three hospitals, each holding data it cannot share.",
    input_help=(
        "Each participating hospital holds its own patient data inside its own "
        "infrastructure. Nothing here is uploaded, pooled or copied between sites — the "
        "whole arrangement exists because that is not permitted. In this demo the sites "
        "are simulated on one machine so the mechanism can be watched end to end."),
    outcome_title="One shared global model",
    outcome_detail=(
        "Trained on the union of every site's knowledge, with no raw patient record "
        "having left the site that owns it."
    ),
    outcome_use=(
        "The Solution-2 imaging models, improved on data that could never be collected in "
        "one place — then handed back to every participating site."
    ),
    outcome_help=(
        "A set of model weights, not a dataset. It encodes what was learned across every "
        "site without containing any site's records, which is what makes it shareable "
        "when the training data is not."),
    headline="Weights cross the wire, data does not. Round timings appear here as it runs.",
    available=True,
    # The chain is the ROUND, repeated: train locally -> combine -> score the result.
    # The previous flower -> monai -> nvflare ordering was not a sequence at all: Flower
    # and NVFlare are ALTERNATIVES, which is why the framework is now a slot choice.
    stages=[
        Stage(key="local_train", name="Local training", version="MONAI 1.6.0",
              role="Each site trains on its own data, on its own GPU",
              repo=f"{AMD_ECOSYSTEM}/MONAI",
              # AMD's own ROCm MONAI docs, not docs.monai.io. The upstream site is
              # unreachable from the demo network (connection reset over every path
              # tried), and a card whose link fails to open mid-demo is worse than one
              # pointing at the vendor page for the build we actually run. The imaging
              # pillar already links here.
              docs="https://rocm.docs.amd.com/projects/monai/en/docs-26.08/",
              consumes="Global weights + each site's private data",
              produces="Weight updates (never data)",
              narrative=("Every site runs the same PyTorch-ROCm training loop on its own "
                         "private shard, starting from the current global weights. This is "
                         "where all the real compute happens, and it is an ordinary "
                         "training run on an AMD Instinct GPU."),
              integration=("Nothing federated about this step: it is the Solution-2 "
                           "training stack unchanged. That is the point — the FL framework "
                           "wraps it rather than replacing it.")),
        Stage(key="aggregate", name="NVFlare", version="nightly g45fdf3c (ROCm)",
              role="Combines what every site learned",
              repo=f"{AMD_ECOSYSTEM}/NVFlare",
              docs="https://nvflare.readthedocs.io/en/main/",
              docs_upstream=True,
              consumes="Weight updates from every site",
              produces="Improved global weights",
              narrative=("Collects each site's weight updates and averages them into one "
                         "improved global model, weighting each site by how much data it "
                         "trained on. Only learned values are combined — no records are "
                         "transmitted at any point."),
              integration=("Framework-transparent on AMD: the port adds GPU-enumeration "
                           "shims for rocm-smi/amd-smi and nothing else. Zero GPU kernels "
                           "of its own, because moving weights is not GPU work."),
              accent="gray", gpu=False,
              choice_label="FL framework",
              alternatives=(
                  Stage(key="flower", name="Flower", version="1.39.0 (ROCm)",
                        role="Combines what every site learned",
                        repo=f"{AMD_ECOSYSTEM}/flower",
                        docs="https://flower.ai/docs/framework/",
                        docs_upstream=True,
                        consumes="Weight updates from every site",
                        produces="Improved global weights",
                        narrative=("The same federated averaging, through a different "
                                   "framework: a lightweight gRPC server with pluggable "
                                   "strategies. Swapping it changes the plumbing, not the "
                                   "mathematics or where the data lives."),
                        integration=("Also framework-transparent — it runs on AMD "
                                     "unmodified, delegating every tensor operation to "
                                     "PyTorch-ROCm."),
                        accent="gray", gpu=False),
              )),
        Stage(key="evaluate", name="Global evaluation", version="MONAI 1.6.0",
              role="Scores the combined model on held-out data",
              repo=f"{AMD_ECOSYSTEM}/MONAI",
              # AMD's own ROCm MONAI docs, not docs.monai.io. The upstream site is
              # unreachable from the demo network (connection reset over every path
              # tried), and a card whose link fails to open mid-demo is worse than one
              # pointing at the vendor page for the build we actually run. The imaging
              # pillar already links here.
              docs="https://rocm.docs.amd.com/projects/monai/en/docs-26.08/",
              consumes="Improved global weights",
              produces="Accuracy per round",
              narrative=("Scores the newly combined model on data it has not trained on, "
                         "once per round. This is what shows whether federating actually "
                         "helped — and the curve it produces is the honest evidence that "
                         "it did."),
              integration=("Runs on the GPU like any other inference pass. Its output is "
                           "the number that decides whether another round is worth it.")),
    ],
)



PILLARS: dict[str, Pillar] = {p.key: p for p in (GENOMICS, IMAGING, FEDERATED)}

#: Display order for the pillar picker — imaging leads because it is the one that runs.
PILLAR_ORDER: list[str] = ["imaging", "genomics", "federated"]


def get_pillar(key: str) -> Pillar | None:
    return PILLARS.get(key)


def ordered_pillars() -> list[Pillar]:
    return [PILLARS[k] for k in PILLAR_ORDER if k in PILLARS]
