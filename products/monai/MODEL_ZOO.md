# MONAI Model Zoo — how the tab works & how to add a bundle

The Model Zoo subtab (MONAI tab → **Model Zoo**) runs a set of validated MONAI bundles
through their **AMD ROCm overlays** and shows, per bundle:

- a **live, real latency** measured on-GPU at click time, plus voxels/sec and class count;
- a **colored segmentation overlay** beside the input CT — the bundle's *own* real output,
  **precomputed offline** (see below) so the picture is impactful and distinct per bundle
  without paying the cost/fragility of a full live segmentation.

Everything shown is real. Nothing is rescaled, and one model's output is never shown under
another model's name. If a bundle has no precomputed overlay, the tab honestly falls back to
the grayscale input-CT slice + the live latency.

## File map (three-file pattern + two extras)

| File | Role |
|------|------|
| `model_zoo_runner.py`   | Compute only. `BUNDLES` registry, weight tiering/resolve, live inference + latency, `load_precomputed_overlay()`. No UI imports. |
| `model_zoo_viz.py`      | Pure Dash/Plotly builders: metric row, badges, `build_overlay_images()` (the CT vs. overlay tiles). No I/O. |
| `model_zoo_layout.py`   | Dash layout + `register_model_zoo_callbacks()`. Dropdown, download button, run/poll, `_render_result`, `_running_panel`. |
| `model_zoo_precompute.py` | **Offline** script that generates the colored overlays (real bundle inference). Not imported by the app at runtime. |
| `reference_benchmarks.json` | Optional external reference numbers keyed by `ref_key` (kept separate from live numbers). |

## Data flow at runtime

1. User picks a bundle and clicks **Run Inference**.
2. `_running_panel()` shows a bundle-specific "what's happening" explainer while the daemon
   thread runs `run_bundle()`.
3. `run_bundle()` builds the real bundle network (or the representative proxy for promptable
   bundles), runs a warmup + best-of-N timed inference, and measures **real** latency.
4. It then calls `load_precomputed_overlay(key)` to attach the cached colored overlay (if any).
5. `_render_result()` shows the metric row + (overlay tiles **or** grayscale CT fallback).

## The precompute step (offline, run once per bundle set)

Overlays live in `demo/model_zoo_overlays/<bundle_key>.json` (base64 PNGs + metadata). The
`demo/` dir is **not** rsynced to the demo node, so the cache persists across code deploys —
generate it directly on the node.

```bash
# On a GPU node, from the repo root, with the venv active and bundles downloaded:
#   1) make sure a CT volume is available (MSD Spleen works for abdominal bundles):
#        demo/data/msd_spleen/imagesTr/spleen_*.nii.gz
#   2) make sure each bundle's weights are downloaded (Model Zoo tab → "Download model
#      weights", or monai.bundle.download into demo/model_zoo_models/<bundle>/)
python -m products.monai.model_zoo_precompute                 # all bundles
python -m products.monai.model_zoo_precompute swin_unetr_btcv # just one/some
python -m products.monai.model_zoo_precompute --ct /path/to/volume.nii.gz
```

Each bundle is run with **its own** `configs/inference.json` (preprocessing + network +
inferer) so spacing/orientation/intensity windowing are correct. The script picks the axial
slice with the most distinct labels, colorizes with a fixed palette, blends over the CT, and
writes the PNGs. Promptable bundles (e.g. VISTA-3D) and bundles without weights are **skipped**
(`ok: false`) → grayscale fallback in the tab.

## Adding a bundle — checklist

1. **Register it** in `BUNDLES` (`model_zoo_runner.py`). Required keys:
   `bundle` (monai bundle name), `title` (`"<Model> — <Task>"`), `task`, `arch`
   (`swin_unetr`/`segresnet`/`dynunet`/`unet`), `out_channels`, `roi`, `ref_key`, `overlay`
   (the ROCm overlay chips). Optional: `in_channels` (>1 for click channels),
   `promptable: True` (prompt-driven nets — timed via proxy, no auto-seg overlay).
2. **Make weights downloadable.** Confirm `monai.bundle.download(<bundle>)` resolves and lands
   in `demo/model_zoo_models/<bundle>/` (the tab's "Download model weights" uses this).
3. **Teach the network builder** if it's a new architecture: extend `_build_network()` /
   `_build_bundle_network()` in `model_zoo_runner.py`.
4. **Precompute the overlay:** `python -m products.monai.model_zoo_precompute <new_key>` on a
   GPU node. Verify `demo/model_zoo_overlays/<new_key>.json` has `"ok": true` and the slice
   looks anatomically sensible. If the bundle's config uses unusual keys, extend
   `_load_network()` / `_preprocess()` fallbacks in the precompute script.
5. **No layout change needed** — the dropdown is built from `BUNDLES`. The overlay tiles and
   the running explainer are derived from the config automatically.
6. If it's promptable or you can't get a clean overlay, that's fine: leave it skipped; the tab
   shows the real input CT + real latency and never a low-quality or mislabeled segmentation.

## Honesty rules (do not regress)

- Live latency is always measured on-GPU at click time — never hardcoded.
- Overlays are real forward passes of the real bundle weights; captioned "Representative
  output … validated bundle weights (precomputed)".
- Never show one model's segmentation under another model's name.
- No comparison numbers against any other vendor's hardware, anywhere in this repo. Every
  figure on this tab is AMD-measured, and a reference figure is never shown against a part
  it was not measured on (the MI300X CI numbers are not MI355X numbers).
