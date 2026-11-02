# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Plain-language explanation layer: a glossary, and the blocks that teach a chart.

WHY THIS EXISTS
The demo is shown to clinicians, executives and partners, not only to bioinformaticians.
A genomics page that says "27,449 reads mapped, 59,623 PASS variants" is precise and
completely opaque to most of the room. Every domain term therefore appears as a chip you
can hover for a one-sentence definition written for someone who has never seen it, and
every chart carries a short "how to read this" beside it.

RULES FOR WRITING THESE
* Define, do not gesture. "SNV means single-nucleotide variant" teaches nothing; "one
  letter of the genome differs from the reference" teaches it.
* One analogy at most, and only where it genuinely helps. No whimsy.
* Never oversell. The "why it matters" line says why the step is useful, never that AMD
  is faster at it — this surface carries no competitive claims.
* Accuracy is not negotiable. A simplified definition must still be true.

The tooltip is a DOM node, never the `title` attribute: native tooltips are drawn by the
OS and never appear in a screenshot or a screen recording.
"""

from __future__ import annotations

from dash import html

# ── The glossary ─────────────────────────────────────────────────────────────
# key -> (heading, plain-language definition)
TERMS: dict[str, tuple[str, str]] = {
    # --- genomics: the material -------------------------------------------
    "genome": (
        "Genome",
        "The complete set of DNA instructions for one organism. The bacterium in this "
        "demo has about 4.6 million letters; a human has about 3 billion.",
    ),
    "reference": (
        "Reference genome",
        "A standard, agreed genome used as the yardstick. You find what is distinctive "
        "about a sample by comparing it against the reference rather than reading it "
        "from scratch.",
    ),
    "read": (
        "Read",
        "One fragment of DNA that the sequencing machine actually measured. A genome is "
        "reconstructed from millions of overlapping reads, like rebuilding a shredded "
        "document.",
    ),
    "hifi": (
        "HiFi reads",
        "Long and highly accurate sequencing reads. Length matters: a longer read is "
        "easier to place correctly in repetitive stretches where short reads get lost.",
    ),
    "fastq": (
        "FASTQ",
        "The file a sequencing machine produces — the DNA letters of every read, plus "
        "how confident the machine was about each letter.",
    ),
    # --- genomics: the steps ----------------------------------------------
    "alignment": (
        "Alignment",
        "Working out where each read came from in the genome by matching it against the "
        "reference — finding where each torn fragment belongs in the book.",
    ),
    "bam": (
        "BAM",
        "The standard file of aligned reads, sorted by position and indexed so any "
        "region can be looked up instantly. It is the handoff between alignment and "
        "variant calling.",
    ),
    "coverage": (
        "Coverage (depth)",
        "How many separate reads cover a given position. At 40× depth, 40 independent "
        "reads agree on what that letter is — more depth means more confidence, and even "
        "depth across the genome means no region was missed.",
    ),
    "variant_calling": (
        "Variant calling",
        "Deciding, from the piled-up reads, which differences are real biology and which "
        "are sequencing noise. This is the judgement call in the pipeline, and the step "
        "that runs on the GPU.",
    ),
    "vcf": (
        "VCF",
        "Variant Call Format — the end product. A list of every position where this "
        "sample differs from the reference, each with a confidence score.",
    ),
    # --- genomics: the findings -------------------------------------------
    "variant": (
        "Variant",
        "A place where the sample's DNA differs from the reference genome.",
    ),
    "snv": (
        "SNV — single-nucleotide variant",
        "One DNA letter differs from the reference: the single-character typo of "
        "genomics, and by far the most common kind of difference.",
    ),
    "indel": (
        "Indel — insertion or deletion",
        "Extra DNA letters present, or letters missing, compared with the reference. "
        "Harder to detect than a single-letter change because everything downstream "
        "shifts position.",
    ),
    # --- imaging -----------------------------------------------------------
    "ct": (
        "CT scan",
        "A 3D X-ray image, built from a stack of cross-sectional slices. Each point "
        "holds a measured tissue density, so a CT is numerical data rather than a "
        "photograph — which is what lets software measure organs rather than just "
        "display them.",
    ),
    "nifti": (
        "NIfTI (.nii.gz)",
        "The standard file for a 3D medical volume in research: the voxel values plus "
        "the geometry needed to place them correctly in the patient's anatomy.",
    ),
    "voxel": (
        "Voxel",
        "A pixel with depth — one small box in a 3D scan. A segmentation decides, for "
        "every voxel, which organ it belongs to.",
    ),
    "segmentation": (
        "Segmentation",
        "Outlining a structure — an organ, a tumour — in every slice of a scan. Doing "
        "it by hand takes a radiologist a long time per case, which is why automating "
        "it matters.",
    ),
    "orientation": (
        "Orientation and spacing",
        "Scanners store volumes in different orientations and at different physical "
        "sizes per voxel. A model trained at one geometry must be shown data at the "
        "same geometry, or it is effectively looking at the anatomy at the wrong scale.",
    ),
    "bundle": (
        "Model bundle",
        "A trained model packaged with the exact configuration that produced it — "
        "weights, preprocessing and metadata together — so the same result can be "
        "reproduced rather than approximated.",
    ),
    "inference": (
        "Inference",
        "Running a already-trained model on new data to get a prediction. Distinct from "
        "training, which is the far more expensive step of creating the model.",
    ),
    "active_learning": (
        "Active learning",
        "The model drafts a result, a clinician corrects it, and the corrections become "
        "training data for the next version. The model improves on exactly the cases it "
        "was getting wrong.",
    ),
    # --- federated ---------------------------------------------------------
    "federated": (
        "Federated learning",
        "Training one shared model across several organisations without any of them "
        "sending data anywhere. The model travels between sites; the data never leaves "
        "the site that owns it.",
    ),
    "round": (
        "Round",
        "One cycle of federated training: every site trains on its own data, sends what "
        "it learned, and receives an improved shared model back.",
    ),
    "aggregation": (
        "Aggregation",
        "Combining what each site learned into one improved model. Only learned values "
        "are combined — no raw records are involved at any point.",
    ),
    "fedavg": (
        "FedAvg — federated averaging",
        "The standard way to combine sites: average their learned values, weighting each "
        "site by how much data it trained on.",
    ),
    "weights": (
        "Weights",
        "The numbers inside a trained model. They encode what it learned, not the "
        "examples it learned from — which is why they can be shared when the data cannot.",
    ),
    "global_model": (
        "Global model",
        "The shared model every site contributes to and every site receives back, better "
        "than any single site could train alone.",
    ),
    # --- platform ----------------------------------------------------------
    "rocm": (
        "ROCm",
        "AMD's open software platform for GPU computing — the layer that lets AI and "
        "scientific code run on AMD Instinct accelerators.",
    ),
    "instinct": (
        "AMD Instinct",
        "AMD's data-center GPU line, built for AI training, inference and "
        "high-performance computing.",
    ),
}


def term(key: str, label: str | None = None) -> html.Span:
    """An inline term chip: dotted underline, hover for a plain-language definition."""
    entry = TERMS.get(key)
    if entry is None:                      # unknown key renders as plain text, never a crash
        return html.Span(label or key)
    heading, body = entry
    return html.Span(
        [
            html.Span(label or heading.split(" — ")[0], className="gl-term-text"),
            html.Span([
                html.Span(heading, className="gl-tip-head"),
                html.Span(body, className="gl-tip-body"),
            ], className="gl-tip"),
        ],
        className="gl-term",
    )


def glossary_strip(keys: list[str], title: str = "Terms on this page") -> html.Div:
    """A compact run of term chips, for the foot of a panel.

    Someone who does not want to hover every term in the prose gets them all in one
    place; someone who knows the field ignores a single muted line.
    """
    keys = [k for k in keys if k in TERMS]
    if not keys:
        return html.Div()
    return html.Div([
        html.Div(title, className="gl-strip-title"),
        html.Div([term(k) for k in keys], className="gl-strip-items"),
    ], className="gl-strip")


def how_to_read(bullets: list[str], title: str = "How to read this") -> html.Div:
    """The block that sits beside a chart and teaches it.

    Bullets should answer, in order: what the axes are, what a good result looks like,
    and what the chart does NOT claim. The third is the one that keeps the demo honest.
    """
    bullets = [b for b in bullets if b]
    if not bullets:
        return html.Div()
    return html.Div([
        html.Div(title, className="gl-howto-title"),
        html.Ul([html.Li(b, className="gl-howto-li") for b in bullets],
                className="gl-howto-list"),
    ], className="gl-howto")


def why_it_matters(text: str, title: str = "Why this matters") -> html.Div:
    """One plain sentence on why a clinician or an executive should care about a step."""
    if not text:
        return html.Div()
    return html.Div([
        html.Div(title, className="gl-why-title"),
        html.Div(text, className="gl-why-body"),
    ], className="gl-why")


def in_plain_words(text: str) -> html.Div:
    """The jargon-free restatement of what a stage does, shown above the technical one."""
    if not text:
        return html.Div()
    return html.Div([
        html.Span("In plain words", className="gl-plain-badge"),
        html.Span(text, className="gl-plain-body"),
    ], className="gl-plain")


__all__ = ["TERMS", "term", "glossary_strip", "how_to_read", "why_it_matters",
           "in_plain_words"]
