# Security Policy

## Reporting a vulnerability

Please report security issues **privately**. Do not open a public GitHub issue, and do
not include exploit details in a pull request.

Email **ROCm-LSsupport@amd.com** with:

- a description of the issue and what it allows,
- the steps or minimal input needed to reproduce it,
- the version or commit you observed it on,
- the platform (GPU, ROCm version, OS, Python version).

You will get an acknowledgement, and we will keep you informed as the report is
assessed. Please give us a reasonable opportunity to address the issue before disclosing
it publicly.

For vulnerabilities in AMD products more broadly, see AMD's
[Product Security](https://www.amd.com/en/resources/product-security.html) page.

## Scope

This repository is a **demonstration application**. It exists to show open-source life
sciences software running on AMD Instinct™ GPUs, and it is not a supported product.

That matters for what counts as a vulnerability here:

- It is intended to run on a **trusted internal network**, not exposed to the internet.
  It has no authentication layer, and adding one is out of scope.
- It **executes local tooling** (aligners, variant callers, container runtimes) and reads
  data from paths you configure. That is the point of the demo, not a flaw.
- It may launch **sibling containers** with GPU device passthrough when you enable those
  stages.

Reports that depend on exposing the app publicly, or on an operator deliberately
configuring it to run untrusted input, are outside this scope.

Issues in the upstream projects this demo drives — MONAI, MONAILabel, hipCIM, minimap2,
Clair3, DeepVariant, Flower, NVFlare — should go to those projects. If an AMD port is
specifically at fault, tell us and we will route it.
