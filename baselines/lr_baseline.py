"""Logistic Regression baseline + GNN ablation raw-prediction collection.

Trains a classical Logistic Regression on compact pairwise RDKit / Tanimoto /
warm-similarity features (SVD-reduced chemical fingerprints) using the exact same
train / validation / cold-start test split as ``train.py`` (seed 0, VAL_COLD_FRAC=0.25)
and the same warm split as ``evaluate.py`` (seed 42).

Then collects raw predictions from the frozen hybrid model and its single-encoder
ablations (``gat_only`` = RGCN branch zeroed, ``rgcn_only`` = GAT branch zeroed,
``hybrid_fusion`` = both branches), and writes:

  results/sir_review_suite/eval_probs.npz
  results/sir_review_suite/model_ablation_comparison.csv
  results/sir_review_suite/model_ablation_comparison.json
  results/sir_review_suite/lr_baseline_artifacts.joblib
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.suite_common import (
    CKPT_DIR,
    OUT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    SplitBundle,
    all_predictions_for_embedding,
    binary_metrics,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    make_mode_embedding,
    save_json,
    set_seed,
)

METHODS = ["logistic_regression", "gat_only", "rgcn_only", "hybrid_fusion"]
SPLITS = ["cold_val", "cold_test", "warm_val", "warm_test"]
DESC_NAMES = ["MolWt", "MolLogP", "TPSA", "HDonors", "HAcceptors", "RotatableBonds"]
N_SVD = 64


def build_lr_pair_features(bundle: SplitBundle, svd_components: np.ndarray, pairs_tensor: torch.Tensor):
    """Build compact pairwise feature matrix.

    Uses a pre-fitted TruncatedSVD projection of the 2221-D base RDKit features
    (Morgan r=2 1024 + Morgan r=3 1024 + MACCS 167 + 6 descriptors) plus
    standardised descriptor and pairwise Tanimoto / warm-similarity terms.
    """
    chem = bundle.chem_feats_cpu.numpy()  # [n_drugs, 2223]
    base = chem[:, :-2]  # last 2 cols are max_warm / top5_warm priors
    z = (base @ svd_components.T).astype(np.float32)  # [n_drugs, 64]
    desc = chem[:, -8:-2].astype(np.float32)  # 6 standardised descriptors
    max_warm = bundle.max_warm_cpu.numpy().astype(np.float32)
    top5_warm = bundle.top5_warm_cpu.numpy().astype(np.float32)
    tanimoto = bundle.tanimoto_cpu.numpy().astype(np.float32)

    pairs = pairs_tensor.numpy()
    a, b = pairs[:, 0], pairs[:, 1]
    za, zb = z[a], z[b]
    feats = [
        za + zb,
        np.abs(za - zb),
        za * zb,
    ]
    feature_names = (
        [f"svd_sum_{i}" for i in range(N_SVD)]
        + [f"svd_absdiff_{i}" for i in range(N_SVD)]
        + [f"svd_prod_{i}" for i in range(N_SVD)]
    )
    for j, name in enumerate(DESC_NAMES):
        da, db = desc[a, j], desc[b, j]
        feats.append((da + db)[:, None])
        feats.append(np.abs(da - db)[:, None])
        feature_names += [f"desc_{name}_sum", f"desc_{name}_absdiff"]

    extra = np.stack(
        [
            tanimoto[a, b],
            np.minimum(max_warm[a], max_warm[b]),
            np.maximum(max_warm[a], max_warm[b]),
            np.minimum(top5_warm[a], top5_warm[b]),
            np.maximum(top5_warm[a], top5_warm[b]),
        ],
        axis=1,
    ).astype(np.float32)
    feats.append(extra)
    feature_names += ["tanimoto_ab", "max_warm_min", "max_warm_max", "top5_warm_min", "top5_warm_max"]

    X = np.concatenate(feats, axis=1).astype(np.float32)
    return X, feature_names


def main() -> None:
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()
    print(f"[lr_baseline] device={dev}")

    bundle = SplitBundle(seed=0, warm_seed=42)
    print(
        f"[lr_baseline] n_drugs={bundle.n_drugs} chem_dim={bundle.chem_dim} "
        f"train={len(bundle.train_pairs)} cold_val={len(bundle.val_cold_pairs)} "
        f"cold_test={len(bundle.test_cold_pairs)} warm_val={len(bundle.warm_val_pairs)} "
        f"warm_test={len(bundle.warm_test_pairs)}"
    )

    # ---- Fit unsupervised SVD on the 645 drugs' base RDKit features ----------
    chem = bundle.chem_feats_cpu.numpy()
    base = chem[:, :-2]
    svd = TruncatedSVD(n_components=N_SVD, random_state=0)
    svd.fit(base)
    svd_components = svd.components_.astype(np.float32)
    print(
        f"[lr_baseline] TruncatedSVD n_components={N_SVD} "
        f"explained_variance_ratio_sum={svd.explained_variance_ratio_.sum():.4f}"
    )

    # ---- Build matrices -------------------------------------------------------
    X_train, feature_names = build_lr_pair_features(bundle, svd_components, bundle.train_pairs)
    y_train = bundle.train_y.numpy().astype(np.int64)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    print(f"[lr_baseline] X_train={X_train_s.shape} pos={int(y_train.sum())} neg={int((1 - y_train).sum())}")

    # ---- Fit Logistic Regression ---------------------------------------------
    clf = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=0,
        n_jobs=None,
    )
    clf.fit(X_train_s, y_train)
    train_auc = float(clf.score(X_train_s, y_train))
    print(f"[lr_baseline] LogisticRegression fit done; train_accuracy={train_auc:.4f}")

    # Save reusable artifacts (used by scripts/xai_analysis.py)
    joblib.dump(
        {
            "model": clf,
            "scaler": scaler,
            "feature_names": feature_names,
            "svd_components": svd_components,
            "n_svd": N_SVD,
            "desc_names": DESC_NAMES,
            "base_dim": int(base.shape[1]),
            "chem_dim": int(chem.shape[1]),
            "train_rows": int(X_train.shape[0]),
            "train_accuracy": train_auc,
        },
        OUT_DIR / "lr_baseline_artifacts.joblib",
        compress=3,
    )

    # ---- Predict all splits for LR ------------------------------------------
    raw: dict[str, dict[str, np.ndarray]] = {m: {} for m in METHODS}
    y_by_split = {
        "cold_val": bundle.val_cold_y.numpy().astype(np.int64),
        "cold_test": bundle.test_cold_y.numpy().astype(np.int64),
        "warm_val": np.asarray(bundle.warm_val_y).astype(np.int64),
        "warm_test": np.asarray(bundle.warm_test_y).astype(np.int64),
    }
    pair_by_split = {
        "cold_val": bundle.val_cold_pairs,
        "cold_test": bundle.test_cold_pairs,
        "warm_val": bundle.warm_val_pairs,
        "warm_test": bundle.warm_test_pairs,
    }
    for split in SPLITS:
        X, _ = build_lr_pair_features(bundle, svd_components, pair_by_split[split])
        Xs = scaler.transform(X)
        prob = clf.predict_proba(Xs)[:, 1].astype(np.float64)
        raw["logistic_regression"][split] = prob
        print(
            f"[lr] {split:10s} n={len(prob):5d} "
            f"auroc={binary_metrics(y_by_split[split], prob)['auroc']:.4f}"
        )

    # ---- GNN ablations from frozen BioSNAP checkpoint ------------------------
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    for mode in ["gat_only", "rgcn_only", "hybrid_fusion"]:
        emb = make_mode_embedding(zg, zk, mode)
        preds = all_predictions_for_embedding(emb, decoder, bundle, dev)
        for split in SPLITS:
            prob, _ = preds[split]
            raw[mode][split] = np.asarray(prob, dtype=np.float64)
        print(
            f"[gnn:{mode}] cold_test_auroc="
            f"{binary_metrics(y_by_split['cold_test'], raw[mode]['cold_test'])['auroc']:.4f} "
            f"warm_test_auroc="
            f"{binary_metrics(y_by_split['warm_test'], raw[mode]['warm_test'])['auroc']:.4f}"
        )

    # ---- Save raw predictions NPZ -------------------------------------------
    npz_payload = {}
    for method in METHODS:
        for split in SPLITS:
            npz_payload[f"{method}__{split}__y_true"] = y_by_split[split]
            npz_payload[f"{method}__{split}__y_prob"] = raw[method][split]
    np.savez_compressed(OUT_DIR / "eval_probs.npz", **npz_payload)
    print(f"[saved] {OUT_DIR / 'eval_probs.npz'} ({len(npz_payload)} arrays)")

    # ---- Unified comparison table (cold_test & warm_test) --------------------
    rows = []
    for method in METHODS:
        for split in ["cold_test", "warm_test"]:
            val_split = "cold_val" if split == "cold_test" else "warm_val"
            y = y_by_split[split]
            prob = raw[method][split]
            val_y = y_by_split[val_split]
            val_prob = raw[method][val_split]
            met = binary_metrics(
                y, prob, val_y=val_y, val_prob=val_prob,
                threshold=DEFAULT_ALERT_THRESHOLD,
            )
            row = {"model": method, "split": split}
            row.update(met)
            rows.append(row)

    df = pd.DataFrame(rows)
    # Order columns cleanly
    front = ["model", "split", "n", "auroc", "auprc", "acc_0.5", "f1_0.5"]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest]
    csv_path = OUT_DIR / "model_ablation_comparison.csv"
    df.to_csv(csv_path, index=False)

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": {
            "description": "Exact train.py 3-way cold-start split (SEED=0, VAL_COLD_FRAC=0.25); warm split mirrors evaluate.py build_warm_val_test(seed=42).",
            "n_drugs": int(bundle.n_drugs),
            "n_cold_drugs": int(len(bundle.all_cold)),
            "cold_val_drugs": int(len(bundle.val_cold)),
            "cold_test_drugs": int(len(bundle.test_cold)),
            "n_pairs": {
                "train": int(len(bundle.train_pairs)),
                "cold_val": int(len(bundle.val_cold_pairs)),
                "cold_test": int(len(bundle.test_cold_pairs)),
                "warm_val": int(len(bundle.warm_val_pairs)),
                "warm_test": int(len(bundle.warm_test_pairs)),
            },
        },
        "alert_threshold": DEFAULT_ALERT_THRESHOLD,
        "feature_dim": int(len(feature_names)),
        "lr_feature_layout": {
            "n_svd": N_SVD,
            "svd_branches": ["sum", "absdiff", "prod"],
            "descriptors": DESC_NAMES,
            "pairwise": ["tanimoto_ab", "max_warm_min", "max_warm_max", "top5_warm_min", "top5_warm_max"],
        },
        "rows": rows,
        "npz_keys": sorted(npz_payload.keys()),
    }
    save_json(OUT_DIR / "model_ablation_comparison.json", comparison)

    show_cols = [
        "model", "split", "n", "auroc", "auprc", "acc_0.5", "f1_0.5",
        "val_tuned_acc_threshold", "acc_at_val_tuned_acc_t", "f1_at_val_tuned_acc_t",
        "acc_at_threshold", "f1_at_threshold", "false_negative_rate_at_threshold",
    ]
    print("\n=== Model / Ablation Comparison (cold_test & warm_test) ===")
    print(df[show_cols].to_string(index=False))
    print(f"\n[saved] {csv_path}")


if __name__ == "__main__":
    main()
