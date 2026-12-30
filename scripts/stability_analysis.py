"""Jacobian stability analysis and lot-to-lot variability for NEXUSDDI.

Jacobian: PyTorch autograd on PairDecoder wrt drug embeddings z=[za,zb] for
validation-cold and test-cold pairs; reports ||dy/dz||_2 (probability output)
and ||d(logit)/dz||_2, plus finite-difference directional perturbation checks.

Lot-to-lot: evaluates the 5 independent seed checkpoints (model_seed0..4.pt) on
the fixed seed-0 cold test split and stratified 10-fold test lots for all
models, reporting mean, std, min, max and CV%.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from scripts.suite_common import (
    CKPT_DIR,
    OUT_DIR,
    SplitBundle,
    all_predictions_for_embedding,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    make_mode_embedding,
    pair_extra_features,
    predict_pairs_np,
    save_json,
    set_seed,
)

METHODS = ["logistic_regression", "gat_only", "rgcn_only", "hybrid_fusion"]


def summarize(arr):
    arr = np.asarray(arr, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def sample_stratified_indices(y, n_total, seed=0):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = min(len(pos), n_total // 2)
    n_neg = min(len(neg), n_total - n_pos)
    sel = np.concatenate([rng.choice(pos, size=n_pos, replace=False),
                          rng.choice(neg, size=n_neg, replace=False)])
    return np.sort(sel)


def jacobian_for_split(emb, decoder, pairs_tensor, y, tan, mw, t5, dev, n_sample, seed):
    sel = sample_stratified_indices(y, n_sample, seed=seed)
    prob_norms, logit_norms = [], []
    fd_abs, analytic_abs, rel_err, delta_eps = [], [], [], []
    eps = 1e-3
    rng = torch.Generator(device="cpu").manual_seed(seed + 123)
    dim = emb.shape[1]
    for idx in sel:
        a, b = int(pairs_tensor[idx, 0]), int(pairs_tensor[idx, 1])
        pair_one = pairs_tensor[idx : idx + 1].to(dev)
        extra = pair_extra_features(pair_one, tan, mw, t5, dev)
        za = emb[a].detach().clone().requires_grad_(True)
        zb = emb[b].detach().clone().requires_grad_(True)
        out = decoder(za.unsqueeze(0), zb.unsqueeze(0), extra_feat=extra)
        logit = out["logit"].squeeze()
        prob = out["prob"].squeeze()
        g_za, g_zb = torch.autograd.grad(logit, [za, zb])
        g_all = torch.cat([g_za.detach(), g_zb.detach()])
        logit_norm = float(torch.linalg.vector_norm(g_all).item())
        p = float(prob.detach().cpu().item())
        g_prob = g_all * (p * (1.0 - p))
        prob_norm = float(torch.linalg.vector_norm(g_prob).item())
        logit_norms.append(logit_norm)
        prob_norms.append(prob_norm)

        # finite-difference directional derivative along a random unit direction
        d = torch.randn(2 * dim, generator=rng)
        d = d / torch.linalg.vector_norm(d).clamp_min(1e-12)
        d = d.to(dev)
        da, db = d[:dim], d[dim:]
        with torch.no_grad():
            out_p = decoder((za.detach() + eps * da).unsqueeze(0),
                            (zb.detach() + eps * db).unsqueeze(0), extra_feat=extra)["prob"].item()
            out_m = decoder((za.detach() - eps * da).unsqueeze(0),
                            (zb.detach() - eps * db).unsqueeze(0), extra_feat=extra)["prob"].item()
        fd = (out_p - out_m) / (2.0 * eps)
        analytic = float(torch.dot(g_prob, d).cpu().item())
        fd_abs.append(abs(fd))
        analytic_abs.append(abs(analytic))
        rel_err.append(abs(fd - analytic) / max(abs(analytic), 1e-8))
        delta_eps.append(max(abs(out_p - p), abs(out_m - p)))

    return {
        "n_evaluated": int(len(sel)),
        "sample_strategy": f"stratified by label, n={len(sel)} (pos={int(np.sum(y[sel]==1))}, neg={int(np.sum(y[sel]==0))})",
        "jacobian_prob_l2_dy_dz": summarize(prob_norms),
        "jacobian_logit_l2": summarize(logit_norms),
        "finite_difference": {
            "eps": eps,
            "abs_directional_derivative": summarize(fd_abs),
            "analytic_abs_directional_derivative": summarize(analytic_abs),
            "relative_error_fd_vs_analytic": summarize(rel_err),
            "max_abs_prob_change_at_eps": summarize(delta_eps),
            "note": "Unit random direction in concatenated [za,zb] embedding space; central finite difference.",
        },
    }


def main():
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()
    bundle = SplitBundle(seed=0, warm_seed=42)
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    emb = make_mode_embedding(zg, zk, "hybrid_fusion")
    tan = bundle.tanimoto_cpu.to(dev)
    mw = bundle.max_warm_cpu.to(dev)
    t5 = bundle.top5_warm_cpu.to(dev)

    # ---------------- Jacobian stability ----------------
    jac_val = jacobian_for_split(
        emb, decoder, bundle.val_cold_pairs, bundle.val_cold_y.numpy(),
        tan, mw, t5, dev, n_sample=1000, seed=11,
    )
    jac_test = jacobian_for_split(
        emb, decoder, bundle.test_cold_pairs, bundle.test_cold_y.numpy(),
        tan, mw, t5, dev, n_sample=1000, seed=22,
    )

    # ---------------- Lot-to-lot: 5 seed checkpoints ----------------
    seed_rows = []
    seed_probs = []
    for seed in range(5):
        p_ckpt = CKPT_DIR / f"model_seed{seed}.pt"
        if not p_ckpt.exists():
            print(f"[stability] missing {p_ckpt}; skipping")
            continue
        m_enc, k_enc, dec, _ = load_models_from_checkpoint(
            p_ckpt, bundle.kg, bundle.n_drugs, bundle.chem_dim, dev, state_kind="state"
        )
        zgs, zks = compute_encoder_parts(m_enc, k_enc, bundle, dev)
        embs = make_mode_embedding(zgs, zks, "hybrid_fusion")
        prob, _ = predict_pairs_np(
            embs, dec, bundle.test_cold_pairs,
            tan, mw, t5, dev,
        )
        prob = np.asarray(prob, dtype=float)
        seed_probs.append(prob)
        y = bundle.test_cold_y.numpy()
        row = {
            "seed": seed,
            "checkpoint": f"checkpoints/model_seed{seed}.pt",
            "n_test_cold": int(len(y)),
            "auroc": float(roc_auc_score(y, prob)),
            "auprc": float(average_precision_score(y, prob)),
            "acc_0.5": float(((prob >= 0.5) == y).mean()),
            "f1_0.5": float(f1_score(y, (prob >= 0.5).astype(int), zero_division=0)),
        }
        seed_rows.append(row)
        print(f"[stability] seed {seed}: AUROC={row['auroc']:.4f} AUPRC={row['auprc']:.4f}")

    ensemble_metrics = {}
    if seed_probs:
        ens_prob = np.mean(seed_probs, axis=0)
        y = bundle.test_cold_y.numpy()
        ensemble_metrics = {
            "n_members": len(seed_probs),
            "auroc": float(roc_auc_score(y, ens_prob)),
            "auprc": float(average_precision_score(y, ens_prob)),
            "acc_0.5": float(((ens_prob >= 0.5) == y).mean()),
            "f1_0.5": float(f1_score(y, (ens_prob >= 0.5).astype(int), zero_division=0)),
        }
        report_path = CKPT_DIR / "ensemble_5seed_report.json"
        if report_path.exists():
            ensemble_metrics["saved_report_overall_test_cold"] = json.loads(
                report_path.read_text(encoding="utf-8")
            ).get("overall_test_cold")

    seed_df = pd.DataFrame(seed_rows)
    if len(seed_df):
        seed_df.to_csv(OUT_DIR / "lot_to_lot_seed_metrics.csv", index=False)

    seed_variation = {}
    if len(seed_df):
        for metric in ["auroc", "auprc", "acc_0.5", "f1_0.5"]:
            vals = seed_df[metric].values.astype(float)
            seed_variation[metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "cv_percent": float(100.0 * (np.std(vals, ddof=1) if len(vals) > 1 else 0.0) / (np.mean(vals) + 1e-12)),
            }

    # ---------------- Lot-to-lot: stratified 10-fold evaluation lots ----------------
    data = np.load(OUT_DIR / "eval_probs.npz")
    y_cold = data["hybrid_fusion__cold_test__y_true"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(len(y_cold)), y_cold))
    fold_metrics = {}
    fold_rows = []
    for method in METHODS:
        y = data[f"{method}__cold_test__y_true"]
        prob = data[f"{method}__cold_test__y_prob"]
        aucs, auprcs, accs, f1s = [], [], [], []
        for fold_i, (_, te_idx) in enumerate(folds):
            yf, pf = y[te_idx], prob[te_idx]
            auc = float(roc_auc_score(yf, pf))
            ap = float(average_precision_score(yf, pf))
            acc = float(((pf >= 0.5) == yf).mean())
            f1 = float(f1_score(yf, (pf >= 0.5).astype(int), zero_division=0))
            aucs.append(auc); auprcs.append(ap); accs.append(acc); f1s.append(f1)
            fold_rows.append(
                {"model": method, "fold": fold_i, "n": int(len(te_idx)),
                 "auroc": auc, "auprc": ap, "acc_0.5": acc, "f1_0.5": f1}
            )
        fold_metrics[method] = {
            "auroc": {
                "per_fold": [float(x) for x in aucs],
                "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)),
                "min": float(np.min(aucs)),
                "max": float(np.max(aucs)),
                "cv_percent": float(100.0 * np.std(aucs, ddof=1) / np.mean(aucs)),
            },
            "auprc": {
                "mean": float(np.mean(auprcs)),
                "std": float(np.std(auprcs, ddof=1)),
                "min": float(np.min(auprcs)),
                "max": float(np.max(auprcs)),
                "cv_percent": float(100.0 * np.std(auprcs, ddof=1) / np.mean(auprcs)),
            },
        }
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "lot_to_lot_kfold_metrics.csv", index=False)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "jacobian_stability": {
            "decoder_output": "sigmoid probability y=prob(logit); logit also reported",
            "embedding_dim": int(emb.shape[1]),
            "validation_cold": jac_val,
            "test_cold": jac_test,
        },
        "lot_to_lot_variation": {
            "seed_checkpoints": {
                "per_seed": seed_rows,
                "summary": seed_variation,
                "ensemble_metrics_on_fixed_cold_test": ensemble_metrics,
                "note": "model_seed0..4.pt were trained by run_5seed_cold.py on independent seed splits; each is evaluated here on the fixed seed-0 cold test split.",
            },
            "stratified_10fold_test_lots": fold_metrics,
            "note": "StratifiedKFold(10, shuffle=True, random_state=42) on the cold test set; each fold is an evaluation lot.",
        },
    }
    save_json(OUT_DIR / "stability_analysis.json", out)
    print(json.dumps({
        "jacobian_test_cold_prob_l2": jac_test["jacobian_prob_l2_dy_dz"],
        "fd_rel_err": jac_test["finite_difference"]["relative_error_fd_vs_analytic"],
        "seed_auroc_summary": seed_variation.get("auroc"),
        "ensemble": ensemble_metrics,
    }, indent=2))


if __name__ == "__main__":
    main()
