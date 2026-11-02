# MONAILabel server — auto-start on the demo container

The MONAILabel tab is a **client** that probes a MONAILabel server (default
`http://localhost:8000`, override with `ROCMLS_MONAILABEL_HOST`). The demo container
brings that server up automatically so the tab connects live and shows real ROCm GPU
telemetry.

## How it starts

`app.py` fires `scripts/start_monailabel.sh` once at startup (best-effort, backgrounded).
The launcher is **idempotent, isolated, and non-fatal** — the Dash demo runs with or
without it.

It brings up the **AMD-ported MONAILabel** (a fork that adds the `/logs/gpu` rocm-smi
telemetry endpoint), serving the bundled `sample-apps/radiology` app against the
MSD Spleen studies.

## Vendored source (node-side artifact, not in git)

The fork source is expected at **`/app/vendor/MONAILabel`** (mounted from
`/tmp/rocmls-src/vendor/MONAILabel` on the node — like `demo/`, it is a large node-side
artifact, not committed). Stage it once per node:

```bash
# from a host that already has the checkout:
mkdir -p /tmp/rocmls-src/vendor
rsync -a --exclude .git <checkout>/MONAILabel /tmp/rocmls-src/vendor/
```

If `/app/vendor/MONAILabel` is absent, the launcher no-ops and the tab stays client-only
(shows a "server starting up" note) — nothing breaks.

## Why an isolated venv is REQUIRED (not just the official pip install)

The ROCm-LS 26.08 release documentation installs the **official `amd-monailabel`**
package from AMD PyPI:

```bash
pip install --no-cache-dir --no-deps amd-monailabel --extra-index-url=https://pypi.amd.com/rocm-10.0.0/simple/
pip install --no-cache-dir --no-build-isolation "sam2>=0.4.1"
pip install --no-cache-dir --upgrade-strategy only-if-needed amd-monailabel --extra-index-url=https://pypi.amd.com/rocm-10.0.0/simple/
```

That is the right package — but the docs assume MONAILabel runs in a **standalone**
environment. In THIS demo it cannot share the demo's python, because of a hard version
conflict:

- `amd-monailabel` → `numpymaxflow` (a C-extension) hard-requires **numpy < 2**;
- the demo's `amd-cupy` (used by hipCIM) requires **numpy ≥ 2.0**.

numpy can't be both. Installing amd-monailabel into the demo's `/opt/venv` — even the
official way with `--upgrade-strategy only-if-needed` — downgrades numpy to 1.26.4 and
breaks cupy/hipCIM (dash keeps working, but a restart surfaces the break). **Verified:** a
`--dry-run` looks clean, but the real install pulls numpymaxflow and downgrades numpy.

> **Flag for the ROCm-LS team:** the release-docs install path does not cover the case
> where MONAILabel coexists with amd-cupy/hipCIM in one interpreter. This demo needs both,
> so the server is isolated.

So the launcher installs MONAILabel into a dedicated venv at `/app/vendor/ml-venv`
(numpy 1.x lives there, the demo's numpy 2.x + cupy are untouched) and:

1. builds it `--system-site-packages`, then adds a `.pth` pointing at the demo python's
   site-packages (a venv-of-a-venv does **not** otherwise inherit the parent venv's
   packages) → the venv can import the demo's torch + monai;
2. keeps `numpy<2` inside the venv (for `numpymaxflow`);
3. **uninstalls the venv's CUDA torch** so it falls back to the demo's ROCm torch
   (`torch.cuda.is_available()` → True);
4. installs monailabel **non-editable** (an `-e` install's import does not survive
   MONAILabel's `PYTHONPATH` reset when `start_server` re-execs itself).

The first launch builds the venv (a couple of minutes); subsequent starts detect the ready
venv and just launch the server. Logs: `/app/logs/monailabel.log`.

## Telemetry

`products/monailabel/runner.py` probes `/info/` (connection + models) and the GPU endpoint
(`/logs/gpu` on this fork — a live rocm-smi dump — falling back to a JSON `/gpu` on older
builds). `products/monailabel/viz.py` renders the rocm-smi text verbatim in the GPU card.
