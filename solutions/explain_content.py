# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
The audience-facing copy for every stage and pillar, in ONE reviewable place.

Kept out of `registry.py` on purpose. The registry is a technical spec — versions, repos,
file contracts — and this is prose that a non-engineer should be able to review and
rewrite without reading Python structure. Keeping them apart means the wording can be
edited by the person best placed to judge it.

Each entry may carry:
  plain  -- what this step does, for someone with no domain background
  why    -- why a clinician or an executive should care
  read   -- how to read this stage's chart: axes, what good looks like, what is NOT claimed
  terms  -- glossary keys relevant here (components/explain.py TERMS)

NO COMPETITIVE CLAIMS. This repo becomes public; every vendor comparison needs legal
review we have not done. Where a comparison genuinely helps, compare against CPU and only
with a number the run just measured.
"""

from __future__ import annotations

# ── Pillar-level framing ─────────────────────────────────────────────────────
PILLARS: dict[str, dict] = {
    "imaging": {
        "plain": (
            "Take a CT scan and produce an outline of the organ or lesion a clinician "
            "needs to measure — automatically, then reviewed and corrected by a human "
            "before anyone acts on it."
        ),
        "why": (
            "Outlining structures by hand is one of the most time-consuming tasks in "
            "radiology, and it has to happen before volumes can be measured, treatment "
            "planned, or change tracked between scans."
        ),
        "read": [
            "The outline is drawn over the scan it came from, so you can see where the "
            "model agreed with the anatomy and where it did not.",
            "A good result follows the organ boundary closely and does not leak into "
            "neighbouring tissue.",
            "This is a draft for a clinician to correct, not a diagnosis.",
        ],
        "terms": ["ct", "nifti", "voxel", "segmentation", "bundle", "active_learning"],
    },
    "genomics": {
        "plain": (
            "Read a sample's DNA, work out where every fragment belongs, and list every "
            "place it differs from the standard human reference. Those differences are "
            "what a clinician or a researcher actually acts on."
        ),
        "why": (
            "This is the pipeline behind a genetic diagnosis, a cancer panel and a "
            "population study. It runs on every sample, so the time and the cost of one "
            "run set what a lab can afford to offer."
        ),
        # The outcome band shows the TYPE BREAKDOWN, not the density chart the final
        # stage shows. Borrowing the last stage's copy described the wrong picture.
        "read": [
            "Each bar is one kind of difference, and the number at the end is how many "
            "of them were found.",
            "Single-letter changes dominating is the expected shape for a healthy "
            "sample — insertions and deletions are rarer and harder to detect.",
            "This is a census of what was found, not a statement about whether any "
            "particular finding is clinically significant.",
        ],
        "terms": ["genome", "reference", "read", "alignment", "variant_calling", "vcf"],
    },
    "federated": {
        "plain": (
            "Several hospitals train one shared AI model together. Each trains on its "
            "own patients, behind its own firewall, and only the lessons learned are "
            "combined — never the records themselves."
        ),
        "why": (
            "The data that would make a medical model genuinely good is split across "
            "institutions that are not permitted to pool it. This is how you get the "
            "benefit of all of it without moving any of it."
        ),
        "read": [
            "Left to right is rounds of federated training; height is how well the "
            "shared model scores on data that no single site trained on.",
            "Rising then flattening is the expected shape: fast early gains as the sites' "
            "knowledge combines, then convergence.",
            "This measures model quality on held-out data in this run. It is not a "
            "clinical claim, and not a comparison with any other system.",
        ],
        "terms": ["federated", "round", "aggregation", "weights", "global_model"],
    },
}

# ── Stage-level copy, keyed by the registry's stage key ──────────────────────
STAGES: dict[str, dict] = {
    # ----------------------------------------------------------------- imaging
    "hipcim": {
        "plain": (
            "Opens the scan and gets it into the GPU's memory. Sounds trivial; on a "
            "full-resolution medical image it is often the slowest part of the job."
        ),
        "why": (
            "A radiology department's bottleneck is frequently moving pixels around, "
            "not the AI itself. Decoding straight into GPU memory removes a copy that "
            "everything downstream would otherwise wait on."
        ),
        "terms": ["ct", "nifti", "voxel", "rocm"],
    },
    "monai": {
        "plain": (
            "Puts the scan into the exact form the model expects — same way up, same "
            "physical size per voxel, same intensity range."
        ),
        "why": (
            "Scanners differ, and a model shown anatomy at the wrong scale produces "
            "confident nonsense. This step is why a model trained at one hospital can "
            "be used on another's scans at all."
        ),
        "terms": ["orientation", "voxel", "ct"],
    },
    "model_zoo": {
        "plain": (
            "Runs a published, validated model over the prepared scan and labels every "
            "point with the organ it belongs to."
        ),
        "why": (
            "Using a published bundle rather than a model someone trained privately "
            "means the result is reproducible and the provenance is checkable — which "
            "is the difference between a demo and something a clinic could adopt."
        ),
        "read": [
            "The colour overlay is the model's answer, drawn on the scan it was given. "
            "Each colour is a different organ.",
            "A good result hugs the organ boundary and stops there; leaking into "
            "neighbouring tissue, or missing a chunk, is what a clinician looks for.",
            "This is one slice through a 3D result — the model labelled the whole "
            "volume, not just this view.",
        ],
        "terms": ["bundle", "inference", "segmentation", "voxel"],
    },
    "monailabel": {
        "plain": (
            "Puts the draft result in front of a clinician in the viewer they already "
            "use, so they can correct it — and those corrections train the next version."
        ),
        "why": (
            "No clinical workflow accepts an unreviewed AI output. Making the review "
            "step the point where the model improves is what turns a one-off model into "
            "one that gets better on the cases it is actually used for."
        ),
        "read": [
            "Same kind of picture as the previous step, but this is what the clinician "
            "signed off on rather than what the model first proposed.",
            "The differences between the two are the valuable part: they are exactly "
            "the cases the next version of the model should learn from.",
        ],
        "terms": ["active_learning", "segmentation"],
    },
    # ---------------------------------------------------------------- genomics
    "minimap2": {
        "plain": (
            "Takes millions of short DNA fragments and works out where each one came "
            "from in the reference genome — the jigsaw step."
        ),
        "why": (
            "Nothing downstream is possible until every fragment is placed. On a human "
            "genome this is one of the heaviest steps in the whole pipeline."
        ),
        "terms": ["read", "hifi", "fastq", "alignment", "reference"],
    },
    "samtools": {
        # NOT a paraphrase of the technical line below it — that reads as noise. This
        # answers a different question: what does this step buy the person downstream.
        "plain": (
            "Files the placed fragments into order, the way you would sort a pile of "
            "pages back into a book and add an index. After this, any position in the "
            "genome can be looked up in an instant instead of by searching the whole "
            "pile."
        ),
        "why": (
            "Unglamorous and load-bearing: it is the common file contract every other "
            "genomics tool in the world reads. It is also what makes the coverage chart "
            "computable at all."
        ),
        "read": [
            "Left to right is position along the genome; height is how many reads cover "
            "that position.",
            "A good result is an even band with no long gaps — every region was read "
            "enough times to draw a conclusion about it.",
            "The dashed line is the average depth. Spikes are usually repetitive regions "
            "where many fragments match equally well.",
            "This chart shows how WELL the genome was read, not whether any particular "
            "variant is correct.",
        ],
        "terms": ["bam", "coverage", "alignment"],
    },
    "clair3": {
        "plain": (
            "Looks at the stack of fragments over every position and decides which "
            "differences from the reference are real biology rather than machine noise."
        ),
        "why": (
            "This is the judgement call the whole pipeline exists to make, and the step "
            "that uses deep learning — so it is the step a GPU changes most."
        ),
        "read": [
            "Left to right is position along the genome; height is how many differences "
            "were called in each 20,000-letter window.",
            "Position only. The height says where this sample differs from the "
            "reference, not how confident or how important any difference is.",
            "Clusters are normal and usually biological — some regions genuinely vary "
            "more than others.",
        ],
        "terms": ["variant_calling", "variant", "snv", "indel", "vcf"],
    },
    "deepvariant": {
        "plain": (
            "Does the same job as Clair3 by a different route: it turns the stacked "
            "fragments into an image and uses image recognition to spot real differences."
        ),
        "why": (
            "Two independent callers that agree give far more confidence than either "
            "alone, which is why clinical pipelines often run more than one."
        ),
        "read": [
            "Read exactly like the Clair3 chart — position along the genome, with height "
            "as the number of differences called per window.",
            "Comparing the two callers on the same sample is the point; neither is "
            "presented here as more correct than the other.",
        ],
        "terms": ["variant_calling", "variant", "snv", "indel", "vcf"],
    },
    # --------------------------------------------------------------- federated
    "local_train": {
        "plain": (
            "Every hospital trains the shared model on its own patients, on its own GPU, "
            "behind its own firewall. Same model, different data, all at the same time."
        ),
        "why": (
            "This is where all the real compute happens, and it is an ordinary training "
            "run on an AMD Instinct GPU — which is why these frameworks need no "
            "AMD-specific changes to work."
        ),
        "read": [
            "One bar per hospital; the length is how many records that site holds and "
            "trains on.",
            "They are deliberately unequal, because real cohorts are — a large teaching "
            "hospital contributes far more than a district one.",
            "That inequality is the reason the combining step is a WEIGHTED average: a "
            "site with more data has proportionally more say.",
        ],
        "terms": ["federated", "weights", "instinct", "rocm"],
    },
    "aggregate": {
        "plain": (
            "The server collects what each site learned — numbers, never records — and "
            "averages them into one improved model that goes back out to everybody."
        ),
        "why": (
            "Every site ends up with a model informed by all the others' patients without "
            "having seen a single one of them. That is the entire value of the exercise."
        ),
        "terms": ["aggregation", "fedavg", "weights", "round"],
    },
    "evaluate": {
        "plain": (
            "Scores the newly combined model on data it has not trained on, once per "
            "round, so you can see whether pooling the lessons actually helped."
        ),
        "why": (
            "Without this the whole arrangement is an act of faith. The curve is the "
            "evidence that federating beat training alone."
        ),
        "read": [
            "Left to right is rounds completed; height is how well the shared model "
            "scores on data no site trained on.",
            "Rising then flattening is the expected shape — fast early gains, then "
            "convergence.",
            "This measures model quality on held-out data. It is not a claim about any "
            "clinical outcome.",
        ],
        "terms": ["round", "global_model", "aggregation"],
    },
}


def stage(key: str) -> dict:
    """Copy for a stage; empty dict when a stage has none yet."""
    return STAGES.get(key, {})


def pillar(key: str) -> dict:
    """Copy for a pillar; empty dict when a pillar has none yet."""
    return PILLARS.get(key, {})


__all__ = ["PILLARS", "STAGES", "stage", "pillar"]
