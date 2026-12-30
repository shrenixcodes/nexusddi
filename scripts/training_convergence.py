"""Training convergence & loss analysis for the frozen NEXUSDDI checkpoint.

Reads results/training_history.json if present, otherwise falls back to the
``history`` list stored inside checkpoints/model.pt. Computes the frozen
checkpoint's validation total loss on the exact cold-validation split when
per-epoch validation loss was not logged, and saves:

  results/sir_review_suite/epoch_vs_loss.png
  results/sir_review_suite/loss_summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from scripts.suite_common import (
    CKPT_DIR,
    OUT_DIR,
    SEV_WEIGHT,
    SplitBundle,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    make_mode_embedding,
    pair_extra_features,
    save_json,
    set_seed,
)


def compute_frozen_val_loss(bundle, dev):
    """Measure BCE + SEV_WEIGHT * severity CE on the cold validation split."""
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    emb = make_mode_embedding(zg, zk, "hybrid_fusion")

    tan = bundle.tanimoto_cpu.to(dev)
    mw = bundle.max_warm_cpu.to(dev)
    t5 = bundle.top5_warm_cpu.to(dev)
    logits, sev_logits = [], []
    with torch.no_grad():
        for start in range(0, len(bundle.val_cold_pairs), 8192):
            pb = bundle.val_cold_pairs[start : start + 8192].to(dev)
            extra = pair_extra_features(pb, tan, mw, t5, dev)
            out = decoder(emb[pb[:, 0]], emb[pb[:, 1]], extra_feat=extra)
            logits.append(out["logit"].cpu())
            sev_logits.append(out["severity_logits"].cpu())
    logits = torch.cat(logits)
    sev_logits = torch.cat(sev_logits)
    y = bundle.val_cold_y.float()
    bce = F.binary_cross_entropy_with_logits(logits, y).item()

    # Severity loss on positive validation-cold pairs, using train class weights
    n_pos = len(bundle.pos_va_cold)
    sev_true = torch.tensor(
        [bundle.sev_of.get((min(a, b), max(a, b)), 0) for a, b in bundle.pos_va_cold],
        dtype=torch.long,
    )
    tr_sev = torch.tensor(
        [bundle.sev_of.get((min(a, b), max(a, b)), 0) for a, b in bundle.pos_tr],
        dtype=torch.long,
    )
    sev_counts = torch.bincount(tr_sev, minlength=3).float().clamp(min=1.0)
    sev_weights = sev_counts.sum() / (3.0 * sev_counts)
    if n_pos > 0:
        sev_ce = F.cross_entropy(sev_logits[:n_pos], sev_true, weight=sev_weights).item()
        sev_acc = float((sev_logits[:n_pos].argmax(-1) == sev_true).float().mean().item())
    else:
        sev_ce, sev_acc = 0.0, float("nan")
    total = bce + SEV_WEIGHT * sev_ce
    return {
        "n_val_pairs": int(len(y)),
        "val_bce": float(bce),
        "val_severity_ce_weighted_classes": float(sev_ce),
        "val_severity_accuracy": sev_acc,
        "val_total_loss": float(total),
        "sev_weight": SEV_WEIGHT,
        "train_severity_class_weights": sev_weights.tolist(),
    }


def main():
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()

    hist_path = ROOT / "results" / "training_history.json"
    ckpt = torch.load(CKPT_DIR / "model.pt", map_location="cpu", weights_only=False)
    if hist_path.exists():
        hist_raw = json.loads(hist_path.read_text(encoding="utf-8"))
        history = hist_raw["history"] if isinstance(hist_raw, dict) and "history" in hist_raw else hist_raw
        source = str(hist_path)
    else:
        history = ckpt.get("history", [])
        source = "checkpoints/model.pt::history (results/training_history.json not present)"
    if not history:
        raise RuntimeError("No training history found in results/training_history.json or checkpoints/model.pt")

    epochs = np.array([int(h["epoch"]) for h in history])
    train_loss = np.array([float(h["loss"]) for h in history])
    train_bce = np.array([float(h.get("bce", h["loss"])) for h in history])

    # 0.05 * Train Sev: prefer explicit logged field; otherwise logged residual.
    has_explicit_sev = any(k in history[0] for k in ["sev", "severity_loss", "train_sev", "sev_loss"])
    if has_explicit_sev:
        sev_key = next(k for k in ["sev", "severity_loss", "train_sev", "sev_loss"] if k in history[0])
        train_sev_term = np.array([SEV_WEIGHT * float(h[sev_key]) for h in history])
        sev_def = f"0.05 * logged '{sev_key}'"
    else:
        train_sev_term = np.maximum(train_loss - train_bce, 0.0)
        sev_def = (
            "inferred as max(logged total loss - logged BCE, 0); "
            "checkpoint history did not log a separate severity-loss field"
        )

    has_val_loss = any(k in history[0] for k in ["val_loss", "val_total_loss", "val"])
    if has_val_loss:
        val_key = next(k for k in ["val_loss", "val_total_loss", "val"] if k in history[0])
        val_loss_series = np.array([float(h[val_key]) for h in history])
        val_loss_source = f"logged per-epoch '{val_key}'"
        val_loss_measured = None
    else:
        bundle = SplitBundle(seed=0, warm_seed=42)
        val_loss_measured = compute_frozen_val_loss(bundle, dev)
        val_loss_series = None
        val_loss_source = (
            "per-epoch validation loss was not logged; measured on frozen best "
            "checkpoint over exact cold-validation split"
        )

    best_metrics = ckpt.get("metrics") or {}
    best_epoch = int(
        best_metrics.get(
            "best_epoch",
            epochs[int(np.argmax([float(h.get("val_auc", -1)) for h in history]))],
        )
    )
    best_val_auc = float(max(float(h.get("val_auc", -1)) for h in history))
    val_auc = np.array([float(h.get("val_auc", np.nan)) for h in history])
    test_auc = np.array([float(h.get("test_auc", np.nan)) for h in history])

    final_train_loss = float(train_loss[-1])
    final_train_bce = float(train_bce[-1])
    final_train_sev = float(train_sev_term[-1])
    if val_loss_measured is not None:
        final_val_loss = float(val_loss_measured["val_total_loss"])
    else:
        final_val_loss = float(val_loss_series[-1])

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "history_source": source,
        "epochs_logged": int(len(history)),
        "final_train_loss": final_train_loss,
        "final_train_bce": final_train_bce,
        "final_train_sev": final_train_sev,
        "final_val_loss": final_val_loss,
        "best_epoch": best_epoch,
        "best_val_cold_auc": best_val_auc,
        "best_test_cold_auc_at_best_epoch": float(test_auc[int(best_epoch - 1)]) if 1 <= best_epoch <= len(test_auc) else None,
        "train_sev_definition": sev_def,
        "val_loss_source": val_loss_source,
        "measured_val_loss_breakdown": val_loss_measured,
        "notes": [
            "History in checkpoints/model.pt logs epoch, loss, bce, val_auc, test_auc only.",
            "logged loss equals logged bce to 4 decimals at every epoch, hence inferred 0.05*Train Sev = 0.",
            "final_val_loss is measured directly from the frozen checkpoint on the cold-validation split.",
        ],
    }
    save_json(OUT_DIR / "loss_summary.json", summary)

    # ---- Plot ---------------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})

    ax1.plot(epochs, train_loss, marker="o", ms=3, lw=1.8, label="Train Total Loss (logged)")
    ax1.plot(epochs, train_bce, marker="s", ms=3, lw=1.4, ls="--", label="Train BCE (logged)")
    ax1.plot(epochs, train_sev_term, marker="^", ms=3, lw=1.2, ls=":", label="0.05 * Train Sev (inferred residual)")
    if val_loss_series is not None:
        ax1.plot(epochs, val_loss_series, marker="d", ms=3, lw=1.5, label="Val Total Loss")
    else:
        lvl = final_val_loss
        ax1.axhline(lvl, color="firebrick", lw=1.8, ls="-.", label=f"Val Total Loss (measured @ best ckpt = {lvl:.4f})")
    ax1.axvline(best_epoch, color="goldenrod", lw=1.5, ls="--", label=f"Best checkpoint (epoch {best_epoch})")
    ax1.scatter([best_epoch], [train_loss[int(best_epoch - 1)]], color="goldenrod", edgecolor="black", zorder=5, s=70)
    ax1.set_ylabel("Loss")
    ax1.set_title("NEXUSDDI Training Convergence — Loss Components & Best Checkpoint")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.95)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_auc, marker="o", ms=3, lw=1.8, color="#1f77b4", label="Val Cold AUROC")
    ax2.plot(epochs, test_auc, marker="s", ms=3, lw=1.6, color="#2ca02c", label="Test Cold AUROC")
    ax2.axvline(best_epoch, color="goldenrod", lw=1.5, ls="--")
    ax2.scatter([best_epoch], [best_val_auc], color="#1f77b4", edgecolor="black", zorder=5, s=70,
                label=f"Best Val AUROC = {best_val_auc:.4f} @ epoch {best_epoch}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("AUROC")
    ax2.set_title("Cold-Start AUROC Trajectory")
    ax2.set_ylim(min(np.nanmin(val_auc), np.nanmin(test_auc)) - 0.01,
                 max(np.nanmax(val_auc), np.nanmax(test_auc)) + 0.01)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = OUT_DIR / "epoch_vs_loss.png"
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    print(f"[saved] {fig_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
