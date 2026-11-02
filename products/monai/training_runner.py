# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MONAI training runner — pure computation, no UI imports.

Public API:
    start_training(model_key, params)  → None (launches background thread)
    stop_training()                    → None
    get_training_state()               → dict (safe to call from Dash callbacks)
    training_is_running()              → bool

Training state dict schema:
    phase         : "idle" | "running" | "done" | "error"
    model_key     : str | None
    epoch         : int
    total_epochs  : int
    progress      : float (0-1)
    msg           : str
    train_losses  : list[float]
    val_losses    : list[float]
    train_dices   : list[float]
    val_dices     : list[float]
    lrs           : list[float]
    best_metric   : float | None
    device        : str | None
    elapsed_s     : float
    error         : str | None
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from copy import deepcopy
from typing import Any

import config

log = logging.getLogger(__name__)

# ── Shared state ──────────────────────────────────────────────────────────────

_LOCK        = threading.Lock()
_STOP_EVENT  = threading.Event()
_THREAD: threading.Thread | None = None

_IDLE_STATE: dict[str, Any] = {
    "phase":        "idle",
    "model_key":    None,
    "epoch":        0,
    "total_epochs": 0,
    "progress":     0.0,
    "msg":          "Ready. Select a model and click Start Training.",
    # How the network was initialised — surfaced verbatim in the UI, because a Dice of
    # 0.97 means something different fine-tuned than trained from scratch.
    "init_note":    "",
    "train_losses": [],
    "val_losses":   [],
    "train_dices":  [],
    "val_dices":    [],
    "lrs":          [],
    "best_metric":  None,
    "device":       None,
    "elapsed_s":    0.0,
    "error":        None,
    "data_fidelity": "synthetic",  # "scratch" | "local" | "synthetic"
    # Enhanced visualizations
    "accuracy":     [],    # per-epoch accuracy (binary classification / seg)
    "precision":    [],    # per-epoch precision
    "recall":       [],    # per-epoch recall
    "batch_times":  [],    # per-batch wall time in seconds
    "sample_images": None, # list of {"input": b64_png, "label": b64_png, "pred": b64_png} (updated each val epoch)
    "dataset_preview": None, # list of {"input","label"} — 5 random samples; refreshes each epoch during training, freezes at done
    "pred_overlay": None,  # base64 PNG overlay 192×192 (updated each val epoch)
    "pred_history": [],    # list of {"epoch": int, "dice": float, "b64": str} — one per completed epoch
    "val_batch_pool": None, # flat list[dict{"input","label"}] — full-volume thumbnails loaded once after epoch 1
    "dataset_key":    None, # dataset_key for the current run
    "prep_start_ms":  None, # epoch ms anchor for the live elapsed timer; set at training thread start
}

_STATE: dict[str, Any] = deepcopy(_IDLE_STATE)


def _set(**kwargs: Any) -> None:
    with _LOCK:
        _STATE.update(kwargs)


def get_training_state() -> dict[str, Any]:
    with _LOCK:
        return deepcopy(_STATE)


def training_is_running() -> bool:
    with _LOCK:
        return _STATE["phase"] in ("running", "starting")


# ── Training thread ───────────────────────────────────────────────────────────

def _training_thread(model_key: str, params: dict) -> None:
    import os, torch

    # MIOpen writes a per-device kernel cache (SQLite DB).  On shared cluster nodes
    # the default path (~/.config/miopen/) is often read-only, causing
    # miopenStatusInternalError on the first GPU kernel call.  Redirect to /tmp
    # before any GPU operation so MIOpen can build and cache kernels.
    _miopen_cache = os.path.join(
        os.environ.get("TMPDIR", "/tmp"),
        f"miopen-{os.environ.get('USER', 'rocm')}",
    )
    os.makedirs(_miopen_cache, exist_ok=True)
    os.environ.setdefault("MIOPEN_USER_DB_PATH",    _miopen_cache)
    os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", _miopen_cache)

    t_start = time.perf_counter()
    requested = params.get("device", "auto")
    if requested == "cpu":
        device = torch.device("cpu")
    elif requested == "gpu":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:  # auto
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "GPU (ROCm)" if device.type == "cuda" else "CPU"

    max_epochs   = int(params.get("epochs", 10))
    lr           = float(params.get("learning_rate", 1e-4))
    batch_size   = int(params.get("batch_size", 2))
    dataset_key  = params.get("dataset_key", "synthetic")

    # Don't assume synthetic until _resolve_loaders confirms it.
    # "pending" suppresses the warning banner during startup for real datasets.
    _init_fidelity = "synthetic" if dataset_key == "synthetic" else "pending"
    _set(phase="running", model_key=model_key, device=device_str,
         total_epochs=max_epochs, epoch=0, progress=0.0,
         msg="Importing model definition…",
         train_losses=[], val_losses=[], train_dices=[], val_dices=[],
         lrs=[], best_metric=None, error=None,
         data_fidelity=_init_fidelity,
         dataset_key=dataset_key,
         accuracy=[], precision=[], recall=[], batch_times=[],
         sample_images=None, dataset_preview=None,
         pred_overlay=None, pred_history=[],
         val_batch_pool=None,
         # Anchor for the live elapsed timer in build_training_progress_bar.
         # Read by the global clientside tick (live-elapsed-tick) which updates
         # any <span class="live-elapsed-timer" data-start-ms="…"> in the DOM.
         prep_start_ms=int(time.time() * 1000))

    try:
        # ── Build the model directly (inline, no external model-module imports) ──
        import torch
        import torch.nn as nn
        from torch.optim import Adam
        from torch.optim.lr_scheduler import StepLR

        _set(msg=f"Preparing training data ({dataset_key})…", progress=0.03)
        if _STOP_EVENT.is_set():
            _set(phase="idle", msg="Stopped."); return

        train_loader, val_loader, data_fidelity = _resolve_loaders(
            model_key, dataset_key, batch_size, device
        )
        _set(data_fidelity=data_fidelity)

        # sample_images grows by one row per epoch: {"epoch", "input", "label", "pred"}
        # Each row is one random val sample snapshotted at that epoch.
        sample_images: list[dict] = []

        # For CT seg models, capture one full-volume sample now (no random crop) for
        # per-epoch visualisation. This is the same source as Dataset Preview, so the
        # Results strip will show the same high-quality axial slices, not 96³ crops.
        _viz_img: object = None   # full-volume input tensor [1, C, D, H, W] on CPU
        _viz_lbl: object = None   # corresponding label tensor, same shape
        _viz_input_b64: str = ""  # pre-rendered INPUT thumbnail (constant across epochs)
        _viz_gt_b64:    str = ""  # pre-rendered GT thumbnail   (constant across epochs)
        _is_ct_seg = model_key in _CT_SEG_KEYS
        if _is_ct_seg and dataset_key != "synthetic":
            try:
                from products.monai.data_manager import (
                    _SPLEEN_TRAIN_DIR, _PANCREAS_TRAIN_DIR, _COLON_TRAIN_DIR,
                )
                _dir_map_viz = {
                    "spleen_data":   _SPLEEN_TRAIN_DIR,
                    "pancreas_data": _PANCREAS_TRAIN_DIR,
                    "colon_data":    _COLON_TRAIN_DIR,
                }
                _vbase = _dir_map_viz.get(dataset_key)
                if _vbase and (_vbase / "imagesTr").is_dir():
                    _vloader = _make_ct_preview_loader(
                        str(_vbase / "imagesTr"), str(_vbase / "labelsTr"), n_files=3
                    )
                    if _vloader is not None:
                        for _vbatch in _vloader:
                            _vi = _vbatch["image"].cpu()
                            _vl = _vbatch["label"].cpu()
                            if _vi.shape[0] >= 1:
                                _viz_img = _vi[0:1]   # [1, C, D, H, W]
                                _viz_lbl = _vl[0:1]
                                _viz_input_b64 = _arr_to_b64(_viz_img[0], mask_ref=_viz_lbl[0])
                                _viz_gt_b64    = _mask_overlay_b64(_viz_img[0], _viz_lbl[0], (0, 200, 83), size=160)
                                break
            except Exception as _ve:
                log.warning("viz sample capture failed: %s", _ve)

        # Populate Dataset Preview chips immediately from the val loader so the
        # UI shows real samples without waiting for the first epoch to complete.
        # These are refreshed once per epoch below (fresh random batch); when
        # training ends the last set persists.
        try:
            _early = _capture_samples(val_loader, device, n_samples=5)
            if _early:
                _set(dataset_preview=list(_early))
        except Exception as _pe:
            log.warning("early dataset preview capture failed: %s", _pe)

        _set(msg="Initialising network…", progress=0.06)

        # Pre-import SlidingWindowInferer here in the training thread so the class
        # is already in sys.modules before any background SWI daemon thread starts.
        # Importing inside a daemon thread while the training thread also imports MONAI
        # can cause a partially-initialized pandas error (MONAI pulls in pandas via
        # scikit-learn; concurrent imports of the same package in multiple threads can
        # race before Python's per-module import lock fully guards all sub-packages).
        try:
            from monai.inferers import SlidingWindowInferer as _SlidingWindowInferer
        except Exception:
            _SlidingWindowInferer = None  # no MONAI — SWI path will be skipped

        network, criterion, metric_fn, init_note = _build_model(
            model_key, device, pretrained=bool(params.get("pretrained")))
        _set(init_note=init_note)
        # Fine-tuning needs a much smaller step than training from scratch. At the UI
        # default of 1e-3 the first epoch destroyed the warm-started weights — Dice fell
        # from the bundle's 0.977 to 0.05 and only clawed back to 0.35 by epoch 2. Cap
        # the rate when warm-starting so the pre-trained features survive.
        if params.get("pretrained") and lr > _FINETUNE_MAX_LR:
            log.info("fine-tuning: capping lr %.1e -> %.1e", lr, _FINETUNE_MAX_LR)
            lr = _FINETUNE_MAX_LR
        optimizer = Adam(network.parameters(), lr=lr)
        scheduler = StepLR(optimizer, step_size=max(1, max_epochs // 3), gamma=0.5)

        best_metric = -1.0
        train_losses: list[float] = []
        val_losses:   list[float] = []
        train_dices:  list[float] = []
        val_dices:    list[float] = []
        lrs:          list[float] = []
        accuracies:   list[float] = []
        precisions:   list[float] = []
        recalls:      list[float] = []
        batch_times:  list[float] = []
        _preview_pool_loaded = False  # load full-volume preview pool once after epoch 1
        pred_history: list[dict]  = []

        # Track any in-flight SlidingWindowInferer background thread so we can
        # join it before the epoch loop exits (avoids GPU use-after-free).
        _swi_thread: threading.Thread | None = None

        # ── Epoch loop ────────────────────────────────────────────────────────
        for epoch in range(1, max_epochs + 1):
            if _STOP_EVENT.is_set():
                _set(phase="idle", msg="Training stopped by user."); return

            progress_base = (epoch - 1) / max_epochs

            # Update epoch counter immediately so the status-bar chip is correct
            # even while training batches and validation are still running.
            _set(epoch=epoch,
                 msg=f"Epoch {epoch}/{max_epochs} — starting…",
                 elapsed_s=time.perf_counter() - t_start)

            # Train
            network.train()
            epoch_loss = 0.0
            n_batches  = 0
            for batch_idx, batch in enumerate(train_loader):
                if _STOP_EVENT.is_set():
                    _set(phase="idle", msg="Training stopped by user."); return
                t_batch = time.perf_counter()
                imgs, labels = _unpack_batch(batch, device)
                optimizer.zero_grad()
                preds = network(imgs)
                loss  = criterion(preds, labels)
                loss.backward()
                optimizer.step()
                batch_times.append(time.perf_counter() - t_batch)
                loss_val   = loss.item()
                epoch_loss += loss_val
                n_batches  += 1
                batch_prog  = progress_base + (0.7 / max_epochs) * (batch_idx + 1) / max(len(train_loader), 1)
                _set(
                    progress=min(batch_prog, 1.0),
                    msg=f"Epoch {epoch}/{max_epochs} — training batch {batch_idx+1}/{len(train_loader)} — loss {loss_val:.4f}",
                    elapsed_s=time.perf_counter() - t_start,
                    batch_times=list(batch_times),
                )

            avg_train_loss = epoch_loss / max(n_batches, 1)
            train_losses.append(avg_train_loss)
            cur_lr = optimizer.param_groups[0]["lr"]
            lrs.append(cur_lr)

            # Validate
            network.eval()
            val_loss  = 0.0
            val_n     = 0
            dice_vals: list[float] = []
            tp_total = fp_total = fn_total = tn_total = 0

            first_val_imgs = first_val_labels = first_val_preds = None

            with torch.no_grad():
                for val_idx, batch in enumerate(val_loader):
                    if _STOP_EVENT.is_set():
                        _set(phase="idle", msg="Training stopped by user."); return
                    imgs, labels = _unpack_batch(batch, device)
                    preds  = network(imgs)
                    v_loss = criterion(preds, labels).item()
                    v_dice = _compute_dice(preds, labels)
                    val_loss += v_loss
                    val_n    += 1
                    if v_dice is not None:
                        dice_vals.append(float(v_dice))
                    # Accumulate confusion matrix counts
                    tp, fp, fn, tn = _confusion_counts(preds, labels)
                    tp_total += tp; fp_total += fp
                    fn_total += fn; tn_total += tn
                    # Save first validation batch for overlay / history
                    if val_idx == 0:
                        first_val_imgs   = imgs.cpu()
                        first_val_labels = labels.cpu()
                        first_val_preds  = preds.cpu()

            avg_val_loss = val_loss / max(val_n, 1)
            avg_dice     = float(sum(dice_vals) / len(dice_vals)) if dice_vals else 0.0
            val_losses.append(avg_val_loss)
            train_dices.append(avg_dice)
            val_dices.append(avg_dice)

            # Compute epoch-level accuracy/precision/recall
            total = tp_total + fp_total + fn_total + tn_total
            acc   = (tp_total + tn_total) / max(total, 1)
            prec  = tp_total / max(tp_total + fp_total, 1)
            rec   = tp_total / max(tp_total + fn_total, 1)
            accuracies.append(float(acc))
            precisions.append(float(prec))
            recalls.append(float(rec))

            # Build prediction overlay and per-epoch history triplet
            import torch as _torch
            _is_cls = model_key not in _CT_SEG_KEYS  # classification vs segmentation

            hist_input = hist_gt = hist_pred = ""
            pred_overlay = ""
            _use_viz = _is_ct_seg and _viz_img is not None

            if not _use_viz:
                # Classification models or no reference volume — fast, synchronous
                pred_overlay = _build_pred_overlay(
                    first_val_imgs, first_val_labels, first_val_preds, model_key
                )
                if first_val_preds is not None:
                    p = first_val_preds[0].cpu()
                    if _is_cls:
                        prob = float(_torch.sigmoid(p.squeeze()).item())
                        gt_val = float(first_val_labels[0].squeeze().item()) if first_val_labels is not None else 0.0
                        # Pathology patches are [C,H,W] — use _patch_to_b64; _arr_to_b64
                        # treats them as CT volumes and produces vertical-stripe artifacts.
                        hist_input = _patch_to_b64(first_val_imgs[0].cpu()) if first_val_imgs is not None else ""
                        hist_gt    = _class_label_to_b64(gt_val)
                        hist_pred  = _class_label_to_b64(prob > 0.5, prob)
                        # Compact single-image card (preferred renderer)
                        hist_card  = _build_pred_history_card(
                            first_val_imgs[0].cpu() if first_val_imgs is not None else None,
                            gt_val > 0.5, prob, epoch, avg_dice,
                        )
                    else:
                        if p.shape[0] == 2:
                            p_bin = (p.argmax(0, keepdim=True) > 0).float()
                        else:
                            p_bin = (_torch.sigmoid(p) > 0.5).float()
                        lbl0 = first_val_labels[0].cpu() if first_val_labels is not None else None
                        img0 = first_val_imgs[0].cpu() if first_val_imgs is not None else None
                        hist_input = _arr_to_b64(img0, mask_ref=lbl0) if img0 is not None else ""
                        hist_gt    = _mask_overlay_b64(img0, lbl0,  (0, 200, 83),  size=160) if img0 is not None and lbl0 is not None else ""
                        hist_pred  = _mask_overlay_b64(img0, p_bin, (237, 28, 36), size=160) if img0 is not None else ""
                        hist_card  = ""

                pred_history.append({
                    "epoch":   epoch,
                    "dice":    avg_dice,
                    "input":   hist_input,
                    "gt":      hist_gt,
                    "pred":    hist_pred,
                    "card":    hist_card,
                    "overlay": pred_overlay,
                })
                _set(pred_history=list(pred_history), pred_overlay=pred_overlay)

            else:
                # CT seg + reference volume: push Results strip immediately with INPUT/GT
                # thumbnails and empty pred placeholder, then run SlidingWindowInferer in a
                # daemon thread so the training loop is never blocked.  When inference
                # completes, the last pred_history entry is backfilled with the full-volume
                # prediction and poll_training_cb picks it up within 500ms.
                hist_input = _viz_input_b64
                hist_gt    = _viz_gt_b64
                pred_history.append({
                    "epoch":   epoch,
                    "dice":    avg_dice,
                    "input":   hist_input,
                    "gt":      hist_gt,
                    "pred":    "",      # filled in by background thread
                    "overlay": "",
                })
                _set(pred_history=list(pred_history))

                # Capture loop variables for the closure — network weights are shared
                # but that's intentional: we infer on the weights as they are right now.
                _e  = epoch
                _ph = pred_history          # list reference — we mutate the last entry
                _vi = _viz_img              # CPU tensor — safe to read from any thread
                _vl = _viz_lbl
                _vi_b64  = _viz_input_b64
                _vg_b64  = _viz_gt_b64
                _net     = network
                _dev     = device
                _SWI     = _SlidingWindowInferer  # already imported in training thread

                def _swi_worker(e=_e, ph=_ph, vi=_vi, vl=_vl,
                                vi_b64=_vi_b64, vg_b64=_vg_b64,
                                net=_net, dev=_dev, SWI=_SWI):
                    try:
                        import torch as _t
                        if SWI is None:
                            return  # MONAI not available
                        swi = SWI(roi_size=(96, 96, 96), sw_batch_size=2, overlap=0.25)
                        net.eval()
                        with _t.no_grad():
                            vp_dev = swi(vi.to(dev), net)
                        vp_cpu = vp_dev.cpu()[0]   # [C, D, H, W]
                        if vp_cpu.shape[0] == 2:
                            vp_bin = (vp_cpu.argmax(0, keepdim=True) > 0).float()
                        else:
                            vp_bin = (_t.sigmoid(vp_cpu[0:1]) > 0.5).float()
                        _k = _gt_slice_index(vl[0])
                        hp = _mask_overlay_b64(vi[0], vp_bin, (237, 28, 36), size=160,
                                               slice_idx=_k)
                        ov = _build_pred_overlay_from_arrays(vi[0], vl[0], vp_bin)
                        ph[-1]["pred"]    = hp
                        ph[-1]["overlay"] = ov
                        _set(pred_history=list(ph), pred_overlay=ov)
                    except Exception as _ex:
                        log.warning("SWI background thread failed epoch %d: %s", e, _ex)

                # Wait for any previous SWI thread before launching a new one — avoids
                # two concurrent GPU inference passes on the same model weights.
                if _swi_thread is not None and _swi_thread.is_alive():
                    _swi_thread.join()
                _swi_thread = threading.Thread(target=_swi_worker, daemon=True)
                _swi_thread.start()

            # Append one row per epoch: a random val sample with its GT and prediction
            if first_val_imgs is not None and first_val_preds is not None:
                idx = epoch % first_val_imgs.shape[0]
                p = first_val_preds[idx].cpu()
                if _is_cls:
                    prob = float(_torch.sigmoid(p.squeeze()).item())
                    gt_val = float(first_val_labels[idx].squeeze().item()) if first_val_labels is not None else 0.0
                    sample_images.append({
                        "epoch": epoch,
                        "input": _patch_to_b64(first_val_imgs[idx].cpu()),
                        "label": _gt_pill_b64(gt_val),          # pill toggle for GT
                        "pred":  _pred_donut_b64(prob),          # confidence donut for PRED
                    })
                else:
                    if p.shape[0] == 2:
                        p_bin = (p.argmax(0, keepdim=True) > 0).float()
                    else:
                        p_bin = (_torch.sigmoid(p) > 0.5).float()
                    lbl_ref = first_val_labels[idx].cpu()
                    img_ref = first_val_imgs[idx].cpu()
                    sample_images.append({
                        "epoch": epoch,
                        "input": _arr_to_b64(img_ref, mask_ref=lbl_ref),
                        "label": _mask_overlay_b64(img_ref, lbl_ref, (0, 200, 83), size=160),
                        "pred":  _mask_overlay_b64(img_ref, p_bin,  (237, 28, 36), size=160),
                    })

            if scheduler is not None:
                scheduler.step()

            if avg_dice > best_metric:
                best_metric = avg_dice

            # Refresh Dataset Preview with up to 5 samples from this epoch's
            # val batch — different epoch → different random patches → live
            # update during training, frozen after the last epoch completes.
            _new_preview: list[dict] = []
            try:
                if first_val_imgs is not None and first_val_labels is not None:
                    _n_prev = min(5, int(first_val_imgs.shape[0]))
                    for _pi in range(_n_prev):
                        _lbl = first_val_labels[_pi].cpu()
                        _lsq = _lbl.squeeze()
                        _is_cls_sample = (_lsq.ndim == 0 or _lsq.numel() == 1)
                        if _is_cls_sample:
                            _new_preview.append({
                                "input": _patch_to_b64(first_val_imgs[_pi].cpu()),
                                "label": _gt_pill_b64(float(_lsq.item())),
                            })
                        else:
                            _img = first_val_imgs[_pi].cpu()
                            _new_preview.append({
                                "input": _arr_to_b64(_img, mask_ref=_lbl),
                                "label": _arr_to_b64(_lbl, is_binary_mask=True),
                            })
            except Exception as _pe:
                log.warning("per-epoch dataset preview refresh failed: %s", _pe)

            epoch_prog = epoch / max_epochs
            _set(
                epoch=epoch,
                progress=epoch_prog,
                msg=f"Epoch {epoch}/{max_epochs} complete — val loss {avg_val_loss:.4f}, dice {avg_dice:.4f}",
                train_losses=list(train_losses),
                val_losses=list(val_losses),
                train_dices=list(train_dices),
                val_dices=list(val_dices),
                lrs=list(lrs),
                best_metric=best_metric,
                elapsed_s=time.perf_counter() - t_start,
                accuracy=list(accuracies),
                precision=list(precisions),
                recall=list(recalls),
                pred_history=list(pred_history),
                sample_images=sample_images,
                **({"dataset_preview": _new_preview} if _new_preview else {}),
            )

            # Load full-volume preview thumbnails once after epoch 1 completes.
            # Uses the same full-volume loader as the static pre-training preview,
            # so image quality matches.  Runs inline (num_workers=0) — acceptable
            # one-time cost; doesn't repeat each epoch.
            if not _preview_pool_loaded:
                _preview_pool_loaded = True
                try:
                    import random as _rand
                    _prev = load_dataset_preview(model_key, dataset_key, n=10)
                    _flat = _prev.get("train", []) + _prev.get("val", [])
                    if _flat:
                        _rand.shuffle(_flat)
                        _set(val_batch_pool=_flat)
                except Exception as _prev_exc:
                    log.warning("Preview pool refresh failed: %s", _prev_exc)

        # Mark training done immediately so the Start button re-enables in the UI.
        # The last SWI background thread may still be running; it will backfill
        # pred_history via _set() when it completes — which is fine since the LLM
        # auto-trigger watches monai-training-store data and fires after this _set().
        _set(
            phase="done",
            progress=1.0,
            msg=f"Training complete — best metric {best_metric:.4f} ({device_str})",
            elapsed_s=time.perf_counter() - t_start,
        )
        if _swi_thread is not None and _swi_thread.is_alive():
            _swi_thread.join(timeout=300)   # 5-min hard cap; wait for final overlay

    except Exception as exc:
        log.exception("Training thread error")
        _set(phase="error", error=str(exc), msg=f"Error: {exc}",
             elapsed_s=time.perf_counter() - t_start)


# ── Model / loss / metric builders ───────────────────────────────────────────

_CT_SEG_KEYS = {"spleen_ct_seg", "pancreas_ct_seg", "colon_ct_seg"}


# MONAI's spleen_ct_segmentation bundle. Its network is EXACTLY the UNet built below —
# verified by loading it: 148/148 tensors matched, 0 missing, 0 unexpected — and it scores
# mean Dice 0.977 against the MSD Spleen ground truth on this node. That makes it a real
# warm start, not a decorative one.
# Ceiling on the learning rate when warm-starting. The MONAI spleen bundle itself
# fine-tunes around 1e-4; anything larger overwrites the pre-trained features faster than
# a short demo run can recover them.
_FINETUNE_MAX_LR = 1e-4

_SPLEEN_BUNDLE_CKPTS = (
    "/app/demo/model_zoo_models/spleen_ct_segmentation/models/model.pt",
    "demo/model_zoo_models/spleen_ct_segmentation/models/model.pt",
    str(config.SCRATCH_ROOT / "demo/model_zoo_models/spleen_ct_segmentation/models/model.pt"),
)


def _spleen_pretrained_path() -> str | None:
    import os
    for p in _SPLEEN_BUNDLE_CKPTS:
        try:
            if os.path.isfile(p):
                return p
        except OSError:                                          # NFS stale handle
            continue
    return None


def pretrained_available(model_key: str) -> bool:
    """Can this model key be warm-started on this node?"""
    if model_key in _CT_SEG_KEYS:
        return _spleen_pretrained_path() is not None
    return True          # torchvision ships ImageNet weights with the wheel


def _load_pretrained(network, model_key: str) -> str:
    """Warm-start `network` in place. Returns a human note for the UI, never raises.

    The note is shown verbatim next to the metrics, because "Dice 0.97" means something
    very different fine-tuned from a pre-trained model than trained from scratch, and the
    demo must not let a viewer confuse the two.
    """
    import torch

    if model_key not in _CT_SEG_KEYS:
        return "ImageNet-pre-trained ResNet-18 backbone"

    ckpt = _spleen_pretrained_path()
    if not ckpt:
        return ""
    try:
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = network.load_state_dict(sd, strict=False)
        if missing or unexpected:
            log.warning("pre-trained spleen weights only partially matched "
                        "(%d missing, %d unexpected) — continuing",
                        len(missing), len(unexpected))
            return (f"Partial warm start from MONAI spleen_ct_segmentation "
                    f"({len(sd) - len(unexpected)}/{len(sd)} tensors)")
        log.info("warm-started from %s (%d tensors)", ckpt, len(sd))
        return "Warm-started from the MONAI spleen_ct_segmentation bundle"
    except Exception as exc:                                     # noqa: BLE001
        log.warning("could not load pre-trained spleen weights: %s", exc)
        return ""


def _build_model(model_key: str, device, pretrained: bool = False):
    """Return (network, criterion, metric_fn, init_note) for the given model key.

    ``pretrained`` warm-starts from real published weights. Training 5 epochs of a 3D UNet
    from random init reaches Dice ~0.05, which is honest but reads as broken on screen;
    fine-tuning from the bundle starts near 0.97 and shows anatomy a clinician recognises.
    Both are offered, and the UI always states which one ran.
    """
    import torch
    import torch.nn as nn

    init_note = ""
    if model_key in _CT_SEG_KEYS:
        from monai.networks.nets import UNet
        from monai.losses import DiceLoss
        network = UNet(
            spatial_dims=3, in_channels=1, out_channels=2,
            channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
            num_res_units=2, norm="batch",
        )
        if pretrained:
            init_note = _load_pretrained(network, model_key)
        network = network.to(device)
        criterion = DiceLoss(to_onehot_y=True, softmax=True)
        metric_fn = "dice_3d"
    else:
        import torchvision.models as tv_models
        weights = "IMAGENET1K_V1" if pretrained else None
        try:
            model = tv_models.resnet18(weights=weights)
            if pretrained:
                init_note = _load_pretrained(model, model_key)
        except Exception as exc:                                 # noqa: BLE001
            # No network access for the torchvision download — fall back rather than fail.
            log.warning("ImageNet weights unavailable (%s) — random init", exc)
            model = tv_models.resnet18(weights=None)
            init_note = ""
        model.fc = nn.Linear(model.fc.in_features, 1)
        network  = model.to(device)
        criterion = nn.BCEWithLogitsLoss()
        metric_fn = "bce_acc"

    if pretrained and not init_note:
        init_note = "Pre-trained weights unavailable — trained from scratch"
    elif not pretrained:
        init_note = "Trained from scratch (random initialisation)"
    return network, criterion, metric_fn, init_note


def _unpack_batch(batch, device):
    """Unpack a DataLoader batch (TensorDataset tuples or dict) and move to device."""
    import torch
    if isinstance(batch, (list, tuple)):
        imgs, labels = batch[0].to(device), batch[1].to(device)
    else:
        imgs   = batch["image"].to(device)
        labels = batch["label"].to(device)
    return imgs, labels


def _compute_dice(preds, labels) -> float | None:
    """Simple voxel-wise Dice for binary predictions."""
    try:
        import torch
        if preds.shape[1] == 2:  # softmax output
            pred_bin = (preds.argmax(dim=1, keepdim=True) > 0).float()
            lbl_bin  = (labels > 0).float()
        else:
            pred_bin = (torch.sigmoid(preds) > 0.5).float()
            lbl_bin  = (labels > 0.5).float()
        intersection = (pred_bin * lbl_bin).sum().item()
        denom = pred_bin.sum().item() + lbl_bin.sum().item()
        return 2 * intersection / max(denom, 1e-6)
    except Exception:
        return None


# ── Enhanced visualization helpers ───────────────────────────────────────────

def _class_label_to_b64(label_val: float, prob: float | None = None) -> str:
    """Render a classification label (0/1) as a 128×128 colored badge PNG.
    Used by the Results strip (pred_history) — kept as-is per design.

    label_val : 0 = non-tumor/negative, 1 = tumor/positive
    prob      : optional sigmoid confidence (0–1) to show as a bar
    """
    try:
        from PIL import Image, ImageDraw, ImageFont

        W, H = 128, 128
        is_positive = label_val > 0.5
        bg_color   = (30, 30, 30)
        bar_color  = (237, 28, 36) if is_positive else (60, 60, 60)
        text_color = (237, 28, 36) if is_positive else (160, 160, 160)
        label_text = "TUMOR" if is_positive else "NEG"

        img = Image.new("RGB", (W, H), bg_color)
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.load_default(size=16)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), label_text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((W - tw) // 2, (H - th) // 2 - 10), label_text, fill=text_color, font=font)

        if prob is not None:
            bar_w = int((W - 20) * float(prob))
            draw.rectangle([10, H - 18, 10 + bar_w, H - 10], fill=bar_color)
            draw.rectangle([10, H - 18, W - 10, H - 10], outline=(80, 80, 80))
            try:
                sfont = ImageFont.load_default(size=10)
            except Exception:
                sfont = ImageFont.load_default()
            pct_text = f"{prob:.0%}"
            pb = draw.textbbox((0, 0), pct_text, font=sfont)
            px = (W - (pb[2] - pb[0])) // 2
            draw.text((px, H - 28), pct_text, fill=(180, 180, 180), font=sfont)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _gt_pill_b64(label_val: float) -> str:
    """Render a GT class badge for the Dataset Preview Ground Truth row.

    128×128 px to match the input patch thumbnails. TUMOR uses AMD_RED
    (#ED1C24) with a strong border; NEG uses charcoal — very clear contrast.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont

        W, H     = 128, 128
        is_tumor = label_val > 0.5
        BG       = (20, 20, 20)
        AMD_RED  = (237, 28, 36)

        FILL     = AMD_RED      if is_tumor else (48, 48, 48)
        BORDER   = AMD_RED      if is_tumor else (90, 90, 90)
        TEXT_COL = (255, 255, 255) if is_tumor else (160, 160, 160)
        LABEL    = "TUMOR"      if is_tumor else "NEG"

        img  = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)

        # Outer image border — thin, class-colored
        draw.rounded_rectangle([2, 2, W - 2, H - 2], radius=8,
                                outline=BORDER, width=2)

        # Central pill badge
        PW, PH = 96, 42
        px0 = (W - PW) // 2
        py0 = (H - PH) // 2
        draw.rounded_rectangle([px0, py0, px0 + PW, py0 + PH],
                                radius=PH // 2, fill=FILL)

        # Class label centered in pill
        try:
            font = ImageFont.load_default(size=16)
        except Exception:
            font = ImageFont.load_default()

        bb = draw.textbbox((0, 0), LABEL, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        cx, cy = px0 + PW // 2, py0 + PH // 2
        draw.text((cx - tw // 2, cy - th // 2), LABEL, fill=TEXT_COL, font=font)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _pred_donut_b64(prob: float) -> str:
    """Render a confidence donut chart for the Dataset Preview PRED row.

    128×128 px to match input patches. AMD_RED arc = TUMOR probability;
    charcoal remainder = NEG probability. Predicted class + % in center.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont

        W, H   = 128, 128
        cx, cy = W // 2, H // 2
        R_OUT  = 50   # outer radius
        R_IN   = 32   # inner radius (donut hole)
        BG       = (20, 20, 20)
        AMD_RED  = (237, 28, 36)
        RING_BG  = (45, 45, 45)   # charcoal ring track

        is_tumor    = prob > 0.5
        ARC_COLOR   = AMD_RED      if is_tumor else RING_BG
        LABEL_COLOR = AMD_RED      if is_tumor else (130, 130, 130)
        label_text  = "TUMOR" if is_tumor else "NEG"
        # Show the confident side's percentage
        pct_text    = f"{prob:.0%}" if is_tumor else f"{1 - prob:.0%}"

        img  = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)

        # Outer image border
        BORDER = AMD_RED if is_tumor else (70, 70, 70)
        draw.rounded_rectangle([2, 2, W - 2, H - 2], radius=8,
                                outline=BORDER, width=2)

        bbox = [cx - R_OUT, cy - R_OUT, cx + R_OUT, cy + R_OUT]

        # Full background ring (charcoal track)
        draw.ellipse(bbox, fill=RING_BG)

        # Active arc — AMD_RED for TUMOR prediction; stays charcoal for NEG
        if is_tumor:
            sweep = max(2, int(prob * 360))
            draw.pieslice(bbox, start=-90, end=-90 + sweep, fill=AMD_RED)
        else:
            # For NEG: show confidence as dark arc, AMD_RED as small remainder
            neg_conf = 1 - prob
            sweep = max(2, int(neg_conf * 360))
            draw.pieslice(bbox, start=-90, end=-90 + sweep, fill=RING_BG)
            # Small AMD_RED slice = remaining TUMOR probability
            if prob > 0.02:
                draw.pieslice(bbox, start=-90 + sweep, end=270, fill=AMD_RED)

        # Donut hole
        draw.ellipse([cx - R_IN, cy - R_IN, cx + R_IN, cy + R_IN], fill=BG)

        try:
            font_pct   = ImageFont.load_default(size=13)
            font_label = ImageFont.load_default(size=10)
        except Exception:
            font_pct = font_label = ImageFont.load_default()

        # Center text: % then class label
        pb = draw.textbbox((0, 0), pct_text, font=font_pct)
        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
        lb = draw.textbbox((0, 0), label_text, font=font_label)
        lw, lh = lb[2] - lb[0], lb[3] - lb[1]

        gap     = 2
        total_h = ph + gap + lh
        draw.text((cx - pw // 2, cy - total_h // 2),
                  pct_text, fill=(230, 230, 230), font=font_pct)
        draw.text((cx - lw // 2, cy - total_h // 2 + ph + gap),
                  label_text, fill=LABEL_COLOR, font=font_label)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _to_axial(arr3d):
    """Reorder a 3-D numpy array so the axial/depth axis is first.

    MONAI loads NIfTI with EnsureChannelFirstd(channel_dim='no_channel'), giving
    spatial layout (H, W, D) where D is the axial (slice) dimension.  After
    squeeze() the array is still (H, W, D).  Moving D to front → (D, H, W)
    means _best_slice correctly picks an axial cross-section and [idx] returns
    a square (H, W) image instead of a sagittal (H, D) strip.

    For cubic crops (all dims equal, e.g. 96³) the reorder is a no-op visually.
    """
    import numpy as np
    # Identify the "depth" axis as the one with the smallest size; for NIfTI
    # that is always axis 2 (512×512×N, N ≪ 512).  For cubic arrays every axis
    # is the same size, so moveaxis(-1, 0) is equivalent to any permutation.
    return np.moveaxis(arr3d, -1, 0)


def _best_slice(vol3d):
    """Return the index along axis-0 with the most non-zero pixels.

    Expects the array to already be in (D, H, W) order — call _to_axial first.
    Falls back to D//2 if the volume is all-zero (background-only crop).
    """
    import numpy as np
    sums = (vol3d != 0).reshape(vol3d.shape[0], -1).sum(axis=1)
    best = int(sums.argmax())
    return best if sums[best] > 0 else vol3d.shape[0] // 2


def _apply_cmap(img_f: "np.ndarray") -> "np.ndarray":
    """Apply a viridis-like colormap to a [0,1] float 2-D image → uint8 RGB.

    Uses matplotlib if available; falls back to a hand-coded viridis LUT so the
    function works even if matplotlib is not installed.
    """
    import numpy as np
    try:
        import matplotlib.cm as _cm
        rgba = _cm.get_cmap("viridis")(img_f.astype(np.float32))
        return (rgba[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
    except Exception:
        # Minimal viridis approximation: dark-purple → teal → yellow
        _lut = np.array([
            [68,  1,  84], [72,  40, 120], [62,  83, 160],
            [49, 104, 142], [38, 130, 142], [31, 158, 137],
            [53, 183, 121], [110, 206,  88], [181, 222,  43],
            [253, 231,  37],
        ], dtype=np.float32)
        idx_f  = img_f.astype(np.float32) * (len(_lut) - 1)
        idx_lo = np.clip(idx_f.astype(int), 0, len(_lut) - 2)
        frac   = (idx_f - idx_lo)[..., None]
        return (_lut[idx_lo] * (1 - frac) + _lut[idx_lo + 1] * frac).clip(0, 255).astype(np.uint8)


def _contour_mask(mask: "np.ndarray", thickness: int = 3) -> "np.ndarray":
    """Return a boolean array marking the border pixels of a binary mask.

    Uses PIL morphological min/max filters — no scipy required.
    When the mask is entirely True or entirely False (no real contour), returns
    an empty array so callers get a no-op rather than a broken contour.
    """
    import numpy as np
    from PIL import Image, ImageFilter
    bin_mask = (mask > 0.5)
    frac = bin_mask.mean()
    if frac < 1e-4 or frac > (1 - 1e-4):
        return np.zeros_like(bin_mask, dtype=bool)
    pil = Image.fromarray(bin_mask.astype(np.uint8) * 255, mode="L")
    k   = thickness * 2 + 1
    dilated = np.array(pil.filter(ImageFilter.MaxFilter(k))) > 128
    eroded  = np.array(pil.filter(ImageFilter.MinFilter(k))) > 128
    return dilated & ~eroded


def _patch_to_b64(arr) -> str:
    """Render a [C, H, W] patch tensor as a base64 PNG thumbnail.

    Handles grayscale (C=1) and RGB (C=3) patches from pathology datasets.
    Normalizes each channel independently to [0, 255] — matches v1.25.1
    behaviour which the user validated as the best-looking pathology render.
    """
    try:
        import numpy as np
        from PIL import Image
        a = arr.numpy() if hasattr(arr, "numpy") else np.array(arr)
        a = a.squeeze()  # [C,H,W] or [H,W] after single-channel squeeze
        if a.ndim == 2:
            # Single-channel grayscale
            lo, hi = a.min(), a.max()
            a = ((a - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8) if hi > lo else np.zeros_like(a, dtype=np.uint8)
            img = Image.fromarray(a, mode="L").convert("RGB")
        elif a.ndim == 3 and a.shape[0] in (1, 3):
            # [C, H, W] → transpose to [H, W, C]
            a = a.transpose(1, 2, 0)
            if a.shape[2] == 1:
                a = a[:, :, 0]
                lo, hi = a.min(), a.max()
                a = ((a - lo) / (hi - lo) * 255).clip(0, 255).astype(np.uint8) if hi > lo else np.zeros_like(a, dtype=np.uint8)
                img = Image.fromarray(a, mode="L").convert("RGB")
            else:
                # Per-channel min/max stretch — matches v1.25.1.
                a = a.astype(np.float32)
                out = np.zeros_like(a, dtype=np.float32)
                for c in range(3):
                    lo, hi = a[:, :, c].min(), a[:, :, c].max()
                    out[:, :, c] = (a[:, :, c] - lo) / (hi - lo) if hi > lo else 0.0
                a = (out * 255).clip(0, 255).astype(np.uint8)
                img = Image.fromarray(a, mode="RGB")
        else:
            return ""
        img = img.resize((160, 160), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _arr_to_b64(arr, is_binary_mask: bool = False, mask_ref=None) -> str:
    """Normalize a numpy/tensor array to uint8 and encode as base64 PNG.

    is_binary_mask: if True, scale fixed to [0,1] so sparse masks (spleen absent
    from chosen slice) don't map to all-black.

    mask_ref: optional mask tensor/array (same shape as arr) used to pick the
    best slice (the one with the most foreground voxels).  When provided the
    same slice index is used for both the image and its mask, keeping them
    spatially aligned.

    For scalar / 1-element tensors (classification labels), delegates to
    _gt_pill_b64 which renders a colored badge instead of a blank image.
    """
    try:
        import numpy as np
        from PIL import Image
        a = arr.squeeze()
        # Scalar or 1-element: classification label — render as pill toggle
        if a.ndim == 0 or (a.ndim == 1 and a.shape[0] == 1) or (hasattr(a, "numel") and a.numel() == 1):
            val = float(a.item() if hasattr(a, "item") else a)
            return _gt_pill_b64(val)
        if len(a.shape) == 3:
            a_np = a.numpy() if hasattr(a, "numpy") else np.array(a)
            # Move axial axis first: NIfTI in MONAI is (H,W,D); _to_axial → (D,H,W)
            a_ax = _to_axial(a_np)
            if mask_ref is not None:
                m    = mask_ref.squeeze()
                m_np = m.numpy() if hasattr(m, "numpy") else np.array(m)
                m_ax = _to_axial(m_np) if m_np.ndim == 3 else m_np
                slice_idx = _best_slice(m_ax.astype(float))
                a = a_ax[slice_idx]
            elif is_binary_mask:
                slice_idx = _best_slice(a_ax.astype(float))
                a = a_ax[slice_idx]
            else:
                # For input images: pick axial slice with most variance (most structure)
                variances = a_ax.reshape(a_ax.shape[0], -1).var(axis=1)
                slice_idx = int(variances.argmax()) if variances.max() > 0 else a_ax.shape[0] // 2
                a = a_ax[slice_idx]
        else:
            a = a.numpy() if hasattr(a, "numpy") else np.array(a)
        a = np.array(a, dtype=float)
        if is_binary_mask:
            # Fixed [0, 1] range: 0→black (background), 1→white (foreground).
            a = a.clip(0.0, 1.0)
        else:
            lo, hi = a.min(), a.max()
            if hi > lo:
                a = (a - lo) / (hi - lo)
        a = (a * 255).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(a, mode="L").resize((160, 160), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _capture_samples(loader, device, n_samples: int = 5) -> list[dict]:
    """Grab samples from the first few batches and return thumbnail pairs.

    For CT segmentation: uses mask_ref so the input slice and label slice are
    spatially aligned (both use the slice with the most foreground in the mask).
    For classification (scalar labels): renders the patch image directly and
    renders the label as a colored pill badge.
    """
    try:
        import torch as _torch
        out = []
        for batch in loader:
            if len(out) >= n_samples:
                break
            imgs, labels = _unpack_batch(batch, device)
            imgs   = imgs.cpu()
            labels = labels.cpu()
            for i in range(imgs.shape[0]):
                if len(out) >= n_samples:
                    break
                lbl = labels[i]
                lbl_sq = lbl.squeeze()
                is_cls = lbl_sq.ndim == 0 or lbl_sq.numel() == 1
                if is_cls:
                    # Classification: render patch as 2D image, label as pill badge
                    out.append({
                        "input": _patch_to_b64(imgs[i]),
                        "label": _gt_pill_b64(float(lbl_sq.item())),
                    })
                else:
                    # CT segmentation: align input and mask slices via mask_ref
                    out.append({
                        "input": _arr_to_b64(imgs[i], mask_ref=lbl),
                        "label": _arr_to_b64(lbl, is_binary_mask=True),
                    })
        return out
    except Exception:
        return []


def _make_ct_preview_loader(image_dir, label_dir, n_files: int = 15):
    """Loader for dataset preview only: full volumes with CT windowing, NO random crop.

    Loading the full volume and picking the best slice avoids the problem where
    random 96³ crops almost never contain the spleen, producing all-black masks.
    """
    try:
        from pathlib import Path
        from monai.data import DataLoader as MONAIDataLoader, Dataset
        from monai.transforms import (
            Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged,
            Orientationd, Spacingd,
        )
        from monai.data import set_track_meta
        # Meta tracking ON for the same reason as the training loaders: Orientationd and
        # Spacingd read the affine off the MetaTensor, and without it they silently
        # become no-ops.
        set_track_meta(True)

        img_files = sorted(f for f in Path(image_dir).glob("*.nii.gz")
                           if not f.name.startswith("._"))[:n_files]
        lbl_files = sorted(f for f in Path(label_dir).glob("*.nii.gz")
                           if not f.name.startswith("._"))[:n_files]
        if not img_files:
            return None

        data = [{"image": str(i), "label": str(l)}
                for i, l in zip(img_files, lbl_files)]

        # MUST match the training pipeline's geometry. This volume is what the
        # SlidingWindowInferer runs on to build the Results-strip overlay, so if it is
        # left at native spacing while the network was trained at RAS / 1.5x1.5x2.0 mm,
        # the overlay comes out as scattered false positives even at Dice 0.79 — the
        # number and the picture then contradict each other, which is worse in a demo
        # than either being bad on its own.
        tfm = Compose([
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0),
                     mode=("bilinear", "nearest")),
            ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164,
                                 b_min=0.0, b_max=1.0, clip=True),
        ])
        ds = Dataset(data=data, transform=tfm)
        return MONAIDataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    except Exception as exc:
        log.warning("_make_ct_preview_loader failed: %s", exc)
        return None


def _capture_preview_samples(loader, n_samples: int = 15) -> list[dict]:
    """Extract best-slice thumbnails from full-volume data (no cropping).

    Iterates the loader and picks the axial slice with the most foreground
    in the label for each volume — guaranteed to show anatomy.
    """
    try:
        out = []
        for batch in loader:
            if len(out) >= n_samples:
                break
            # Full volumes: shape is (1, C, D, H, W) from DataLoader
            imgs   = batch["image"].cpu() if isinstance(batch, dict) else batch[0].cpu()
            labels = batch["label"].cpu() if isinstance(batch, dict) else batch[1].cpu()
            for i in range(imgs.shape[0]):
                if len(out) >= n_samples:
                    break
                lbl = labels[i]
                out.append({
                    "input": _arr_to_b64(imgs[i], mask_ref=lbl),
                    "label": _arr_to_b64(lbl, is_binary_mask=True),
                })
        return out
    except Exception as exc:
        log.warning("_capture_preview_samples failed: %s", exc)
        return []


def load_dataset_preview(model_key: str, dataset_key: str, n: int = 15) -> dict:
    """Load samples for the dataset preview panel without starting training.

    For CT segmentation models, uses a full-volume loader (no random crop) so
    the label masks reliably show the target organ.  Falls back to the training
    loader (and then synthetic data) if the real data is unavailable.

    Returns {"train": [...], "val": [...]} with up to n entries each, where
    each entry has "input" and "label" base64 PNG keys.
    """
    try:
        import torch
        device = torch.device("cpu")

        if dataset_key and dataset_key != "synthetic" and model_key in _CT_SEG_KEYS:
            from products.monai.data_manager import (
                _SPLEEN_TRAIN_DIR, _PANCREAS_TRAIN_DIR, _COLON_TRAIN_DIR,
            )
            _dir_map = {
                "spleen_data":   _SPLEEN_TRAIN_DIR,
                "pancreas_data": _PANCREAS_TRAIN_DIR,
                "colon_data":    _COLON_TRAIN_DIR,
            }
            base = _dir_map.get(dataset_key)
            if base is not None:
                img_dir = base / "imagesTr"
                lbl_dir = base / "labelsTr"
                if img_dir.is_dir() and lbl_dir.is_dir():
                    loader = _make_ct_preview_loader(img_dir, lbl_dir, n_files=n)
                    if loader is not None:
                        samples = _capture_preview_samples(loader, n_samples=n)
                        if samples:
                            import random
                            random.shuffle(samples)
                            mid = max(1, len(samples) // 2)
                            return {"train": samples[:mid], "val": samples[mid:]}

        # Non-CT or synthetic fallback: use the training loaders with random crops
        train_loader, val_loader, _ = _resolve_loaders(
            model_key, dataset_key, batch_size=1, device=device
        )
        train_samples = _capture_samples(train_loader, device, n_samples=5)
        val_samples   = _capture_samples(val_loader,   device, n_samples=5)
        return {"train": train_samples, "val": val_samples}

    except Exception as exc:
        log.warning("load_dataset_preview failed: %s", exc)
        return {"train": [], "val": []}


def _update_sample_preds(sample_images: list[dict] | None, val_preds) -> list[dict] | None:
    """Update the 'pred' field in each sample_images entry using the latest val predictions."""
    try:
        if sample_images is None or val_preds is None:
            return None
        import torch
        updated = []
        for i, entry in enumerate(sample_images):
            if i < val_preds.shape[0]:
                p = val_preds[i].cpu()
                # Convert logits → binary mask before thumbnailing
                if p.shape[0] == 2:
                    p_bin = (p.argmax(0, keepdim=True) > 0).float()
                else:
                    p_bin = (torch.sigmoid(p) > 0.5).float()
                pred_b64 = _arr_to_b64(p_bin, is_binary_mask=True)
            else:
                pred_b64 = entry.get("pred", "")
            updated.append({**entry, "pred": pred_b64})
        return updated
    except Exception:
        return None


def _confusion_counts(preds, labels) -> tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN) from thresholded predictions."""
    try:
        import torch
        if preds.shape[1] == 2:
            pred_bin = (preds.argmax(dim=1, keepdim=True) > 0).float()
        else:
            pred_bin = (torch.sigmoid(preds) > 0.5).float()
        lbl_bin = (labels > 0.5).float()
        tp = int((pred_bin * lbl_bin).sum().item())
        fp = int((pred_bin * (1 - lbl_bin)).sum().item())
        fn = int(((1 - pred_bin) * lbl_bin).sum().item())
        tn = int(((1 - pred_bin) * (1 - lbl_bin)).sum().item())
        return tp, fp, fn, tn
    except Exception:
        return 0, 0, 0, 0


def _gt_slice_index(mask_arr) -> int | None:
    """The axial slice the GT thumbnail will choose — so PRED can match it."""
    try:
        import numpy as np
        m = mask_arr.squeeze().numpy() if hasattr(mask_arr, "numpy") else np.array(mask_arr).squeeze()
        if m.ndim != 3:
            return None
        return int(_best_slice(_to_axial(m).astype(float)))
    except Exception:                                            # noqa: BLE001
        return None


def _slice_volumes(img_np, *masks_np):
    """Pick the best axial slice index from the first mask and apply to all arrays.

    All inputs must be squeezed 3-D numpy arrays.  Returns (img_2d, mask1_2d, …).
    Uses _to_axial so NIfTI (H,W,D) data gives a proper (H,W) axial image.
    """
    img_ax = _to_axial(img_np)
    ref    = _to_axial(masks_np[0]) if masks_np else img_ax
    idx    = _best_slice(ref.astype(float))
    out    = [img_ax[idx]]
    for m in masks_np:
        m_ax = _to_axial(m) if m.ndim == 3 else m
        out.append(m_ax[idx] if m_ax.ndim == 3 else m_ax)
    return tuple(out)


def _build_pred_overlay_from_arrays(img_arr, lbl_arr, pred_arr, size: int = 256) -> str:
    """Colormap CT + GT contour (green) + prediction contour (AMD Red).

    Viridis colormap on the CT image, with semi-transparent filled regions and
    bright contour outlines for both masks.
    """
    try:
        import numpy as np
        from PIL import Image

        img_np  = img_arr.squeeze().numpy()  if hasattr(img_arr,  "numpy") else np.array(img_arr.squeeze())
        lbl_np  = lbl_arr.squeeze().numpy()  if hasattr(lbl_arr,  "numpy") else np.array(lbl_arr.squeeze())
        pred_np = pred_arr.squeeze().numpy() if hasattr(pred_arr, "numpy") else np.array(pred_arr.squeeze())

        if img_np.ndim == 3:
            img_2d, lbl_2d, pred_2d = _slice_volumes(img_np, lbl_np, pred_np)
        else:
            img_2d, lbl_2d, pred_2d = img_np, lbl_np, pred_np

        lo, hi = float(img_2d.min()), float(img_2d.max())
        img_f  = (img_2d - lo) / (hi - lo) if hi > lo else np.zeros_like(img_2d, dtype=float)

        # Viridis colormap background
        canvas = _apply_cmap(img_f).astype(float)

        GT_COL   = np.array([0,   220,  80], dtype=float)   # green
        PRED_COL = np.array([237,  28,  36], dtype=float)   # AMD Red
        OVL_COL  = np.array([255, 255, 255], dtype=float)   # white = overlap

        gt_m   = lbl_2d  > 0.5
        pred_m = pred_2d > 0.5

        # Fill only when coverage is reasonable; skip for near-all-True predictions.
        # Untrained models predict large blobs (> 50%) — show only contours.
        pred_cov = float(pred_m.mean())
        FILL = 0.20
        for mask, col in [(gt_m, GT_COL), (pred_m, PRED_COL), (gt_m & pred_m, OVL_COL)]:
            if mask is pred_m and pred_cov >= 0.50:
                continue  # skip fill when model predicts more than half the image
            canvas[mask] = canvas[mask] * (1 - FILL) + col * FILL

        # Bold contour outlines on top (full color, 4px)
        for mask, col in [(gt_m, GT_COL), (pred_m, PRED_COL)]:
            contour = _contour_mask(mask, thickness=4)
            canvas[contour] = col

        img_rgb = Image.fromarray(canvas.clip(0, 255).astype(np.uint8), mode="RGB").resize(
            (size, size), Image.LANCZOS
        )
        buf = io.BytesIO()
        img_rgb.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as exc:
        log.warning("_build_pred_overlay_from_arrays failed: %s", exc)
        return ""


def _mask_overlay_b64(img_arr, mask_arr, color_rgb: tuple, size: int = 160,
                      slice_idx: int | None = None) -> str:
    """Colormap CT + single-mask overlay (filled region + contour outline).

    Used for the individual GT and PRED thumbnails in the Results strip.
    Axes are corrected via _to_axial so NIfTI gives proper axial slices.

    ``slice_idx`` pins the axial slice. Without it each thumbnail picks its own best
    slice from its own mask, so the GT and PREDICTION cells of a column showed DIFFERENT
    slices — two unrelated-looking blobs sitting side by side under a Dice of 0.95. Pass
    the GT's slice to both so the column is a like-for-like comparison.
    """
    try:
        import numpy as np
        from PIL import Image

        img_np  = img_arr.squeeze().numpy()  if hasattr(img_arr,  "numpy") else np.array(img_arr.squeeze())
        mask_np = mask_arr.squeeze().numpy() if hasattr(mask_arr, "numpy") else np.array(mask_arr.squeeze())

        if img_np.ndim == 3:
            if slice_idx is not None:
                img_ax  = _to_axial(img_np)
                mask_ax = _to_axial(mask_np) if mask_np.ndim == 3 else mask_np
                k = max(0, min(int(slice_idx), img_ax.shape[0] - 1))
                img_2d  = img_ax[k]
                mask_2d = mask_ax[k] if mask_ax.ndim == 3 else mask_ax
            else:
                img_2d, mask_2d = _slice_volumes(img_np, mask_np)
        else:
            img_2d, mask_2d = img_np, mask_np

        lo, hi = float(img_2d.min()), float(img_2d.max())
        img_f  = (img_2d - lo) / (hi - lo) if hi > lo else np.zeros_like(img_2d, dtype=float)

        canvas = _apply_cmap(img_f).astype(float)
        col    = np.array(color_rgb, dtype=float)
        m      = mask_2d > 0.5

        # Contour outline — always draw when contour exists, full color, 4px thick
        contour = _contour_mask(m, thickness=4)
        coverage = float(m.mean())
        # Fill only when the prediction is focused (< 50% of image).
        # Untrained models often predict 70–100% foreground — suppress fill so the
        # Results strip shows only the contour outline rather than an all-red wash.
        # The contour itself still conveys prediction shape to the viewer.
        if coverage < 0.50:
            FILL = 0.25
            canvas[m] = canvas[m] * (1 - FILL) + col * FILL
        canvas[contour] = col

        img_rgb = Image.fromarray(canvas.clip(0, 255).astype(np.uint8), mode="RGB").resize(
            (size, size), Image.LANCZOS
        )
        buf = io.BytesIO()
        img_rgb.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _build_pred_history_card(img_t, gt_pos: bool, prob: float,
                             epoch: int, dice: float) -> str:
    """Compact per-epoch card for the Results strip (classification).

    Single image per epoch — H&E thumbnail, GT chip, PRED chip with full-width
    probability bar (green if correct, AMD red if wrong), ✓/✗ mark, epoch/dice
    header. Uses the same 2× DejaVu rendering as _build_pred_overlay so text
    stays crisp.
    """
    try:
        import numpy as _np
        from PIL import Image, ImageDraw, ImageFont

        SCALE   = 2
        W       = 130 * SCALE      # narrow column — many fit horizontally
        HDR_H   = 30 * SCALE
        THUMB   = 96 * SCALE
        ROW_H   = 22 * SCALE       # GT + PRED rows
        BAR_H   = 8  * SCALE
        FTR_H   = 20 * SCALE       # P(TUMOR) + ✓/✗ on same line
        PAD     = 6  * SCALE
        H       = HDR_H + THUMB + 2 * ROW_H + BAR_H + FTR_H + 3 * PAD

        BG       = (24, 24, 24)
        CARD_BG  = (38, 38, 42)
        CARD_OK  = (0, 200, 83)
        CARD_BAD = (237, 28, 36)
        TXT      = (235, 235, 235)
        TXT_DIM  = (170, 170, 170)
        TUMOR_C  = (237, 28, 36)
        NEG_C    = (160, 160, 160)
        TRACK    = (60, 60, 64)
        THRESH_C = (255, 255, 255)

        pred_pos    = prob > 0.5
        is_correct  = (pred_pos == gt_pos)
        border      = CARD_OK if is_correct else CARD_BAD

        img_out = Image.new("RGB", (W, H), BG)
        draw    = ImageDraw.Draw(img_out)

        _TTF_REG  = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        _TTF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        _TTF_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        try:
            font_s = ImageFont.truetype(_TTF_REG,  9  * SCALE)
            font_m = ImageFont.truetype(_TTF_BOLD, 11 * SCALE)
            font_h = ImageFont.truetype(_TTF_BOLD, 12 * SCALE)
            font_d = ImageFont.truetype(_TTF_MONO, 9  * SCALE)
        except Exception:
            font_s = font_m = font_h = font_d = ImageFont.load_default()

        # Card outline (border = correctness color)
        draw.rectangle([PAD // 2, PAD // 2, W - PAD // 2, H - PAD // 2],
                       fill=CARD_BG, outline=border, width=2 * SCALE)

        # Epoch + dice header
        ep_txt = f"E{epoch}"
        draw.text((PAD, PAD), ep_txt, fill=TXT, font=font_h)
        dice_txt = f"dice {dice:.3f}" if dice else "dice —"
        db = draw.textbbox((0, 0), dice_txt, font=font_d)
        draw.text((W - PAD - (db[2] - db[0]), PAD + 1 * SCALE),
                  dice_txt, fill=TXT_DIM, font=font_d)

        # H&E thumbnail (centered horizontally) — per-channel min/max stretch,
        # same as _patch_to_b64. Do NOT add ImageNet denormalization here:
        # _denormalize_if_needed was removed in v1.25.15 (see
        # [[feedback-monai-training-bugs]] entry #10).
        thumb_y = HDR_H + PAD
        try:
            a = img_t.detach().cpu().numpy() if hasattr(img_t, "detach") else _np.asarray(img_t)
            a = _np.squeeze(a)
            if a.ndim == 3 and a.shape[0] in (1, 3):
                a = a.transpose(1, 2, 0)
            if a.ndim == 2:
                a = _np.stack([a, a, a], axis=-1)
            if a.ndim == 3 and a.shape[2] == 3:
                a = a.astype(_np.float32)
                out = _np.zeros_like(a, dtype=_np.float32)
                for c in range(3):
                    lo, hi = a[:, :, c].min(), a[:, :, c].max()
                    out[:, :, c] = (a[:, :, c] - lo) / (hi - lo) if hi > lo else 0.0
                a = (out * 255).clip(0, 255).astype(_np.uint8)
                thumb = Image.fromarray(a, mode="RGB").resize((THUMB, THUMB), Image.BILINEAR)
                tx = (W - THUMB) // 2
                img_out.paste(thumb, (tx, thumb_y))
        except Exception as _te:
            log.warning("_build_pred_history_card thumb render failed: %s", _te)

        # GT row
        gt_txt   = "TUMOR" if gt_pos    else "NORMAL"
        gt_col   = TUMOR_C if gt_pos    else NEG_C
        pred_txt = "TUMOR" if pred_pos  else "NORMAL"
        pred_col = TUMOR_C if pred_pos  else NEG_C
        row_y    = thumb_y + THUMB + PAD
        draw.text((PAD, row_y), "GT", fill=TXT_DIM, font=font_s)
        draw.text((PAD + 24 * SCALE, row_y - 1 * SCALE), gt_txt, fill=gt_col, font=font_m)
        # PRED row
        row2_y = row_y + ROW_H
        draw.text((PAD, row2_y), "PRED", fill=TXT_DIM, font=font_s)
        draw.text((PAD + 32 * SCALE, row2_y - 1 * SCALE), pred_txt, fill=pred_col, font=font_m)

        # Probability bar (full card width) + threshold tick
        bar_y0 = row2_y + ROW_H
        bar_y1 = bar_y0 + BAR_H
        bx0 = PAD
        bx1 = W - PAD
        draw.rectangle([bx0, bar_y0, bx1, bar_y1], fill=TRACK)
        bar_col = CARD_OK if is_correct else CARD_BAD
        bw = max(0, int((bx1 - bx0) * prob))
        if bw > 0:
            draw.rectangle([bx0, bar_y0, bx0 + bw, bar_y1], fill=bar_col)
        tx_line = bx0 + (bx1 - bx0) // 2
        draw.line([tx_line, bar_y0 - 3 * SCALE, tx_line, bar_y1 + 3 * SCALE],
                  fill=THRESH_C, width=1 * SCALE)

        # Footer: P(TUMOR) on the left, ✓/✗ on the right
        ftr_y = bar_y1 + PAD
        prob_txt = f"P={prob:.2f}"
        draw.text((PAD, ftr_y), prob_txt, fill=TXT, font=font_d)
        mark = "✓" if is_correct else "✗"
        mb = draw.textbbox((0, 0), mark, font=font_h)
        draw.text((W - PAD - (mb[2] - mb[0]), ftr_y - 2 * SCALE),
                  mark, fill=border, font=font_h)

        buf = io.BytesIO()
        img_out.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _build_pred_overlay(imgs, labels, preds, model_key: str) -> str:
    """Create a prediction-vs-ground-truth overlay PNG (base64).

    For segmentation (CT): grayscale input slice with green GT + AMD Red pred contour.
    For classification (pathology): horizontal confidence bar chart per sample.
    """
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        import torch

        if imgs is None or preds is None:
            return ""

        # ── Classification branch ─────────────────────────────────────────────
        if model_key not in _CT_SEG_KEYS:
            # Per-sample card: H&E patch thumbnail + GT/PRED chips + probability
            # bar with threshold marker + ✓/✗ correctness mark. Audience can
            # instantly count correct vs incorrect at each epoch.
            n = min(preds.shape[0], 5)
            if n == 0:
                return ""

            import numpy as _np

            # Render at 2× scale ("retina") so the browser's downscale produces
            # crisp text at the displayed 280 px width.
            SCALE = 2

            W = 280 * SCALE
            CARD_H   = 78 * SCALE
            CARD_GAP = 8  * SCALE
            HDR_H    = 36 * SCALE
            FTR_H    = 22 * SCALE
            PAD      = 10 * SCALE
            H        = HDR_H + n * (CARD_H + CARD_GAP) + FTR_H + PAD

            BG       = (24, 24, 24)
            CARD_BG  = (38, 38, 42)
            CARD_OK  = (0, 200, 83)
            CARD_BAD = (237, 28, 36)
            TXT      = (235, 235, 235)
            TXT_DIM  = (170, 170, 170)
            TUMOR_C  = (237, 28, 36)
            NEG_C    = (160, 160, 160)
            TRACK    = (60, 60, 64)
            THRESH_C = (255, 255, 255)

            img_out = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img_out)

            # Real TrueType fonts — the default PIL bitmap font ignores `size` and
            # produces 8 px text that's unreadable at any scale.
            _TTF_REG  = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
            _TTF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            try:
                font_s = ImageFont.truetype(_TTF_REG,  10 * SCALE)   # secondary text
                font_m = ImageFont.truetype(_TTF_BOLD, 12 * SCALE)   # GT/PRED labels
                font_h = ImageFont.truetype(_TTF_BOLD, 14 * SCALE)   # header score / ✓✗
                font_p = ImageFont.truetype(_TTF_REG,  11 * SCALE)   # P(TUMOR) readout
            except Exception:
                font_s = font_m = font_h = font_p = ImageFont.load_default()

            THUMB = CARD_H - 12 * SCALE
            # Patch thumbnail helper — pathology patches are [C,H,W]. Per-channel
            # min/max stretch (same as _patch_to_b64); see [[feedback-monai-training-bugs]]
            # entry #10 on why we don't ImageNet-denormalize here.
            def _thumb(t):
                try:
                    a = t.detach().cpu().numpy() if hasattr(t, "detach") else _np.asarray(t)
                    a = _np.squeeze(a)
                    if a.ndim == 3 and a.shape[0] in (1, 3):
                        a = a.transpose(1, 2, 0)
                    if a.ndim == 2:
                        a = _np.stack([a, a, a], axis=-1)
                    if a.ndim != 3 or a.shape[2] != 3:
                        return None
                    a = a.astype(_np.float32)
                    out = _np.zeros_like(a, dtype=_np.float32)
                    for c in range(3):
                        lo, hi = a[:, :, c].min(), a[:, :, c].max()
                        out[:, :, c] = (a[:, :, c] - lo) / (hi - lo) if hi > lo else 0.0
                    a = (out * 255).clip(0, 255).astype(_np.uint8)
                    return Image.fromarray(a, mode="RGB").resize((THUMB, THUMB), Image.BILINEAR)
                except Exception as _te:
                    log.warning("pred-overlay thumb render failed: %s", _te)
                    return None

            # Count correct for the header
            correct = 0
            samples = []
            for i in range(n):
                p = preds[i]
                prob = float(torch.sigmoid(p.squeeze()).item())
                gt   = float(labels[i].squeeze().item()) if labels is not None else 0.0
                pred_pos = prob > 0.5
                gt_pos   = gt > 0.5
                is_correct = (pred_pos == gt_pos)
                if is_correct:
                    correct += 1
                samples.append((prob, gt_pos, pred_pos, is_correct))

            # Header — accuracy on this batch
            acc_pct = int(round(100 * correct / n))
            hdr_col = CARD_OK if correct == n else (TXT if correct >= n // 2 else CARD_BAD)
            draw.text((PAD, 6 * SCALE), "Validation batch", fill=TXT_DIM, font=font_s)
            score = f"{correct}/{n} correct  ({acc_pct}%)"
            sb = draw.textbbox((0, 0), score, font=font_h)
            draw.text((W - PAD - (sb[2] - sb[0]), 4 * SCALE), score, fill=hdr_col, font=font_h)

            # Per-sample cards
            for i, (prob, gt_pos, pred_pos, is_correct) in enumerate(samples):
                y0 = HDR_H + i * (CARD_H + CARD_GAP)
                y1 = y0 + CARD_H
                border = CARD_OK if is_correct else CARD_BAD
                draw.rectangle([PAD, y0, W - PAD, y1], fill=CARD_BG,
                               outline=border, width=2 * SCALE)

                # Thumbnail on the left
                th = _thumb(imgs[i]) if imgs is not None and i < imgs.shape[0] else None
                tx = PAD + 5 * SCALE
                ty = y0 + 5 * SCALE
                if th is not None:
                    img_out.paste(th, (tx, ty))
                    txt_x = tx + THUMB + 12 * SCALE
                else:
                    txt_x = tx + 6 * SCALE

                # GT label + Pred label row (two stacked rows, ample line height)
                gt_txt   = "TUMOR" if gt_pos else "NORMAL"
                pred_txt = "TUMOR" if pred_pos else "NORMAL"
                gt_col   = TUMOR_C if gt_pos else NEG_C
                pred_col = TUMOR_C if pred_pos else NEG_C
                label_lh = 16 * SCALE
                # GT row
                draw.text((txt_x, ty), "GT",  fill=TXT_DIM, font=font_s)
                draw.text((txt_x + 28 * SCALE, ty - 1 * SCALE),
                          gt_txt, fill=gt_col, font=font_m)
                # PRED row
                draw.text((txt_x, ty + label_lh), "PRED", fill=TXT_DIM, font=font_s)
                draw.text((txt_x + 36 * SCALE, ty + label_lh - 1 * SCALE),
                          pred_txt, fill=pred_col, font=font_m)

                # Probability bar (full width) under the labels
                bx0 = txt_x
                bx1 = W - PAD - 30 * SCALE   # reserve space on right for ✓/✗
                by0 = ty + 2 * label_lh + 4 * SCALE
                by1 = by0 + 8 * SCALE
                draw.rectangle([bx0, by0, bx1, by1], fill=TRACK)
                bw = max(0, int((bx1 - bx0) * prob))
                # bar color = "is model's vote correct?"
                bar_col = CARD_OK if is_correct else CARD_BAD
                if bw > 0:
                    draw.rectangle([bx0, by0, bx0 + bw, by1], fill=bar_col)
                # Threshold line at 0.5
                tx_line = bx0 + (bx1 - bx0) // 2
                draw.line([tx_line, by0 - 3 * SCALE, tx_line, by1 + 3 * SCALE],
                          fill=THRESH_C, width=1 * SCALE)

                # Probability number under the bar
                prob_txt = f"P(TUMOR) = {prob:.2f}"
                draw.text((bx0, by1 + 3 * SCALE), prob_txt, fill=TXT, font=font_p)

                # ✓ / ✗ on the right edge of the card
                mark = "✓" if is_correct else "✗"
                mb = draw.textbbox((0, 0), mark, font=font_h)
                draw.text((W - PAD - 8 * SCALE - (mb[2] - mb[0]),
                           y0 + (CARD_H - (mb[3] - mb[1])) // 2 - 2 * SCALE),
                          mark, fill=border, font=font_h)

            # Footer legend
            fy = HDR_H + n * (CARD_H + CARD_GAP) + 4 * SCALE
            draw.text((PAD, fy), "│ = decision threshold (0.5)",
                      fill=TXT_DIM, font=font_s)

            buf = io.BytesIO()
            img_out.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode()

        # ── Segmentation branch ───────────────────────────────────────────────
        # Delegate to the full-quality overlay function (viridis + contours)
        img_arr  = imgs[0]
        lbl_arr  = labels[0]
        pred_arr = preds[0]
        if pred_arr.shape[0] == 2:
            pred_bin = (pred_arr.argmax(0, keepdim=True) > 0).float()
        else:
            pred_bin = (torch.sigmoid(pred_arr[0:1]) > 0.5).float()
        return _build_pred_overlay_from_arrays(img_arr, lbl_arr, pred_bin)
    except Exception:
        return ""


# ── Data loader resolution ────────────────────────────────────────────────────

_CT_DATASET_KEYS  = {"spleen_data", "pancreas_data", "colon_data"}
_CLS_DATASET_KEYS = {"pcam_data", "nct_data", "lc25k_data"}


def _resolve_loaders(model_key: str, dataset_key: str, batch_size: int, device):
    """Return (train_loader, val_loader, fidelity_tier) for the specified dataset_key."""
    if not dataset_key or dataset_key == "synthetic":
        train_loader, val_loader = _make_synthetic_loaders(model_key, batch_size, device)
        return train_loader, val_loader, "synthetic"

    # Guard against model/dataset mismatch (e.g. user switches model but dataset
    # dropdown lags behind — CT dataset sent to classification model or vice versa).
    is_ct_model  = model_key in _CT_SEG_KEYS
    is_ct_ds     = dataset_key in _CT_DATASET_KEYS
    is_cls_ds    = dataset_key in _CLS_DATASET_KEYS
    if (is_ct_ds and not is_ct_model) or (is_cls_ds and is_ct_model):
        log.warning(
            "model/dataset mismatch: model=%s dataset=%s — falling back to synthetic",
            model_key, dataset_key,
        )
        train_loader, val_loader = _make_synthetic_loaders(model_key, batch_size, device)
        return train_loader, val_loader, "synthetic"

    try:
        from products.monai.data_manager import (
            _SPLEEN_TRAIN_DIR, _PANCREAS_TRAIN_DIR, _COLON_TRAIN_DIR,
            _PCAM_TRAIN_DIR, _NCT_TRAIN_DIR, _LC25K_TRAIN_DIR,
        )

        if dataset_key in _CT_DATASET_KEYS:
            _dir_map = {
                "spleen_data":   _SPLEEN_TRAIN_DIR,
                "pancreas_data": _PANCREAS_TRAIN_DIR,
                "colon_data":    _COLON_TRAIN_DIR,
            }
            base = _dir_map[dataset_key]
            img_dir = base / "imagesTr"
            lbl_dir = base / "labelsTr"
            if img_dir.is_dir() and lbl_dir.is_dir():
                loaders = _make_real_spleen_loaders(img_dir, lbl_dir, batch_size, device)
                if loaders is not None:
                    return loaders[0], loaders[1], "local"

        elif dataset_key == "pcam_data":
            loaders = _make_pcam_loaders(_PCAM_TRAIN_DIR, batch_size)
            if loaders is not None:
                return loaders[0], loaders[1], "local"

        elif dataset_key == "nct_data":
            loaders = _make_folder_patch_loaders(_NCT_TRAIN_DIR, batch_size)
            if loaders is not None:
                return loaders[0], loaders[1], "local"

        elif dataset_key == "lc25k_data":
            loaders = _make_folder_patch_loaders(_LC25K_TRAIN_DIR, batch_size)
            if loaders is not None:
                return loaders[0], loaders[1], "local"

    except Exception as exc:
        log.warning("Real data loader [%s] failed, using synthetic: %s", dataset_key, exc)

    train_loader, val_loader = _make_synthetic_loaders(model_key, batch_size, device)
    return train_loader, val_loader, "synthetic"


def _make_real_spleen_loaders(image_dir, label_dir, batch_size: int, device):
    """
    Build MONAI DataLoaders from imagesTr/labelsTr NIfTI pairs on /scratch.
    Returns (train_loader, val_loader) or None on failure.
    """
    try:
        from pathlib import Path
        import torch
        from monai.data import DataLoader as MONAIDataLoader, Dataset, pad_list_data_collate
        from monai.transforms import (
            Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged,
            SpatialPadd, RandCropByPosNegLabeld, RandFlipd, Orientationd, Spacingd,
        )
        from monai.data import set_track_meta

        # Meta tracking must stay ON here. Orientationd and Spacingd read the NIfTI
        # affine off the MetaTensor; with tracking disabled MONAI warns
        # "assuming affine to be identity" and both transforms silently become no-ops,
        # so volumes reach the network at native spacing and published weights — trained
        # at RAS / 1.5x1.5x2.0 mm — score Dice 0. MetaTensor subclasses torch.Tensor, so
        # the rest of the loop is unaffected; pad_list_data_collate handles it.
        set_track_meta(True)

        # Exclude macOS AppleDouble resource-fork files (._filename)
        img_files = sorted(f for f in Path(image_dir).glob("*.nii.gz")
                           if not f.name.startswith("._"))
        lbl_files = sorted(f for f in Path(label_dir).glob("*.nii.gz")
                           if not f.name.startswith("._"))
        if not img_files or len(img_files) != len(lbl_files):
            return None

        data_dicts = [{"image": str(i), "label": str(l)}
                      for i, l in zip(img_files, lbl_files)]

        split = max(1, int(0.8 * len(data_dicts)))
        train_dicts = data_dicts[:split]
        val_dicts   = data_dicts[split:] or data_dicts[:1]

        # MSD spleen volumes are 512×512×N where N ranges from 31 to 168.
        # SpatialPadd ensures every volume is at least 96 in all three
        # spatial dims before RandSpatialCropd requests a 96³ patch.
        # Without this, thin volumes (N < 96) produce undersized crops that
        # cannot be stacked into a batch.
        CROP = (96, 96, 96)
        # This pipeline is MONAI's standard spleen recipe, and both departures from it
        # were causing real problems:
        #
        #  - No Orientationd/Spacingd meant volumes were fed at native voxel spacing in
        #    whatever orientation the file happened to use. Published spleen weights are
        #    trained at RAS / 1.5x1.5x2.0 mm, so warm-starting from them scored Dice 0.0:
        #    the network was seeing anatomy at the wrong physical scale.
        #  - RandSpatialCropd takes a UNIFORMLY RANDOM 96^3 crop. The spleen occupies a
        #    small fraction of an abdominal CT, so most crops contained no spleen at all,
        #    and Dice on an empty crop is 0 no matter how good the model is. That made the
        #    reported metric close to meaningless — a correct model scored WORSE than one
        #    predicting blobs everywhere, which is exactly what we observed.
        #
        # RandCropByPosNegLabeld with pos=neg=1 guarantees half the crops are centred on
        # spleen, so the Dice shown is a number that actually moves with model quality.
        common = [
            LoadImaged(keys=["image", "label"]),
            # channel_dim="no_channel": NIfTI is (H,W,D); with set_track_meta(False)
            # there is no metadata to infer the channel layout from.
            EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            Spacingd(keys=["image", "label"], pixdim=(1.5, 1.5, 2.0),
                     mode=("bilinear", "nearest")),
            ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164,
                                 b_min=0.0, b_max=1.0, clip=True),
            SpatialPadd(keys=["image", "label"], spatial_size=CROP),
        ]
        # Training sees a balanced mix so the network learns what is NOT spleen.
        train_crop = RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=CROP,
            pos=1, neg=1, num_samples=1, image_key="image", image_threshold=0,
        )
        # Validation samples FOREGROUND ONLY (neg=0). With a balanced val set, half the
        # crops contain no spleen at all and score Dice 0 however good the model is,
        # which mechanically halves the reported number: the pre-trained bundle, which
        # scores 0.977 on whole volumes, read as 0.49. Dice is only meaningful where
        # there is something to segment.
        val_crop = RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=CROP,
            pos=1, neg=0, num_samples=1, image_key="image", image_threshold=0,
        )
        train_tfm = Compose(common + [
            train_crop,
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        ])
        val_tfm = Compose(common + [val_crop])

        train_ds = Dataset(data=train_dicts, transform=train_tfm)
        val_ds   = Dataset(data=val_dicts,   transform=val_tfm)
        train_loader = MONAIDataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                       num_workers=2, pin_memory=(device.type == "cuda"),
                                       collate_fn=pad_list_data_collate)
        val_loader   = MONAIDataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                                       num_workers=1, pin_memory=(device.type == "cuda"),
                                       collate_fn=pad_list_data_collate)
        log.info("Real spleen data loaders: %d train / %d val pairs", len(train_dicts), len(val_dicts))
        return train_loader, val_loader

    except Exception as exc:
        log.warning("_make_real_spleen_loaders failed: %s", exc)
        return None


def _make_real_pathol_loaders(csv_path, tif_files: list, batch_size: int, device):
    """
    Build simple patch DataLoaders from Camelyon-style CSV + WSI tiles.
    Returns (train_loader, val_loader) or None on failure.
    """
    try:
        import csv
        import random
        import torch
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        import torchvision.transforms as T

        # Read CSV: columns expected to contain 'filename' and 'tumor'
        rows = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if not rows:
            return None

        tif_dir = csv_path.parent
        tfm = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                         T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        class PatchDataset(TorchDataset):
            def __init__(self, rows_):
                self.rows = rows_

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, idx):
                row = self.rows[idx]
                fname = row.get("filename", row.get("tile", ""))
                label_val = int(float(row.get("tumor", row.get("label", 0))))
                img_path = tif_dir / fname
                try:
                    img = Image.open(img_path).convert("RGB")
                except Exception:
                    img = Image.new("RGB", (224, 224), color=128)
                return tfm(img), torch.tensor([float(label_val)])

        random.shuffle(rows)
        split = max(1, int(0.8 * len(rows)))
        train_ds = PatchDataset(rows[:split])
        val_ds   = PatchDataset(rows[split:] or rows[:1])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=1)
        log.info("Real pathology patch loaders: %d train / %d val", len(train_ds), len(val_ds))
        return train_loader, val_loader

    except Exception as exc:
        log.warning("_make_real_pathol_loaders failed: %s", exc)
        return None


def _make_pcam_loaders(pcam_dir, batch_size: int):
    """
    Build DataLoaders from PatchCamelyon gzipped HDF5 files.
    Files: valid_x.h5.gz (N×96×96×3 uint8) and valid_y.h5.gz (N×1×1×1 uint8).
    Returns (train_loader, val_loader) or None on failure.
    """
    try:
        import gzip, h5py, io, random, torch
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        import torchvision.transforms as T
        from PIL import Image
        import numpy as np
        from pathlib import Path

        x_path = Path(pcam_dir) / "valid_x.h5.gz"
        y_path = Path(pcam_dir) / "valid_y.h5.gz"

        tfm = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                         T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        # PCam ships gzipped HDF5; both files must be fully read into memory.
        # Surface per-step progress so the "Preparing training data…" message
        # in the UI explains why this takes 30–60 s on first run.
        x_mb = x_path.stat().st_size / 1e6 if x_path.exists() else 0
        _set(msg=f"Reading PatchCamelyon HDF5 images ({x_mb:.0f} MB compressed)…",
             progress=0.035)
        with gzip.open(x_path) as gx:
            x_data = h5py.File(io.BytesIO(gx.read()), "r")["x"][:]  # (N, 96, 96, 3)
        _set(msg="Reading PatchCamelyon HDF5 labels…", progress=0.045)
        with gzip.open(y_path) as gy:
            y_data = h5py.File(io.BytesIO(gy.read()), "r")["y"][:].squeeze()  # (N,)
        _set(msg=f"Building PCam loaders ({len(x_data):,} patches)…", progress=0.055)

        indices = list(range(len(x_data)))
        random.shuffle(indices)
        split = max(1, int(0.8 * len(indices)))
        train_idx, val_idx = indices[:split], indices[split:] or indices[:1]

        class PCamDataset(TorchDataset):
            def __init__(self, idx_list):
                self.idx = idx_list
            def __len__(self):
                return len(self.idx)
            def __getitem__(self, i):
                img = Image.fromarray(x_data[self.idx[i]])
                lbl = float(y_data[self.idx[i]])
                return tfm(img), torch.tensor([lbl])

        train_loader = DataLoader(PCamDataset(train_idx), batch_size=batch_size,
                                  shuffle=True, num_workers=2)
        val_loader   = DataLoader(PCamDataset(val_idx),   batch_size=batch_size,
                                  shuffle=False, num_workers=1)
        log.info("PCam loaders: %d train / %d val", len(train_idx), len(val_idx))
        return train_loader, val_loader
    except Exception as exc:
        log.warning("_make_pcam_loaders failed: %s", exc)
        return None


def _make_folder_patch_loaders(data_dir, batch_size: int):
    """
    Build DataLoaders from a folder with labels.csv (path, label) and class subfolders.
    Used for NCT-CRC-HE-7K and LC25000 after download + extraction.
    Returns (train_loader, val_loader) or None on failure.
    """
    try:
        import csv, random, torch
        from pathlib import Path
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        import torchvision.transforms as T

        root = Path(data_dir)
        csv_path = root / "labels.csv"
        if not csv_path.is_file():
            return None

        tfm = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                         T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        rows = []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append((row["path"], int(row["label"])))

        random.shuffle(rows)
        split = max(1, int(0.8 * len(rows)))
        train_rows, val_rows = rows[:split], rows[split:] or rows[:1]

        class FolderDataset(TorchDataset):
            def __init__(self, pairs):
                self.pairs = pairs
            def __len__(self):
                return len(self.pairs)
            def __getitem__(self, i):
                rel_path, label = self.pairs[i]
                try:
                    img = Image.open(root / rel_path).convert("RGB")
                except Exception:
                    img = Image.new("RGB", (224, 224), color=128)
                return tfm(img), torch.tensor([float(label)])

        train_loader = DataLoader(FolderDataset(train_rows), batch_size=batch_size,
                                  shuffle=True, num_workers=2)
        val_loader   = DataLoader(FolderDataset(val_rows),   batch_size=batch_size,
                                  shuffle=False, num_workers=1)
        log.info("Folder patch loaders: %d train / %d val", len(train_rows), len(val_rows))
        return train_loader, val_loader
    except Exception as exc:
        log.warning("_make_folder_patch_loaders failed: %s", exc)
        return None


# ── Synthetic data fallback ───────────────────────────────────────────────────

def _make_synthetic_loaders(model_key: str, batch_size: int, device):
    """Return (train_loader, val_loader) with tiny synthetic data."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    if model_key in _CT_SEG_KEYS:
        # 3D UNet: (B, 1, 96, 96, 96) image + (B, 1, 96, 96, 96) label
        n = max(batch_size * 2, 4)
        imgs   = torch.randn(n, 1, 32, 32, 32)
        labels = (torch.rand(n, 1, 32, 32, 32) > 0.7).float()
    else:
        # ResNet18: (B, 3, 224, 224) image + (B, 1) label
        n = max(batch_size * 2, 8)
        imgs   = torch.randn(n, 3, 224, 224)
        labels = (torch.rand(n, 1) > 0.5).float()

    ds          = TensorDataset(imgs, labels)
    train_size  = max(1, int(0.8 * n))
    val_size    = n - train_size
    train_ds, val_ds = torch.utils.data.random_split(ds, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


# ── Public API ────────────────────────────────────────────────────────────────

def start_training(model_key: str, params: dict) -> None:
    global _THREAD
    if training_is_running():
        raise RuntimeError("Training already in progress.")
    _STOP_EVENT.clear()
    with _LOCK:
        _STATE.update(deepcopy(_IDLE_STATE))
        _STATE["phase"] = "starting"
        _STATE["msg"]   = "Starting…"
    _THREAD = threading.Thread(
        target=_training_thread,
        args=(model_key, params),
        daemon=True,
        name=f"monai-train-{model_key}",
    )
    _THREAD.start()


def stop_training() -> None:
    _STOP_EVENT.set()
