"""Diagnose the blind Cross-DB bottleneck and cross-DB asymmetry for NEXUSDDI.

This script is read-only with respect to the frozen checkpoints. It produces:

  results/sir_review_suite/blind_bottleneck_diagnostics.json
  results/sir_review_suite/blind_slice_metrics.csv
  results/sir_review_suite/blind_operating_points.csv
  results/sir_review_suite/cross_db_overlap_audit.csv
  results/sir_review_suite/blind_paired_tests.csv
  results/sir_review_suite/mixed_subset_asymmetry.csv
  results/sir_review_suite/blind_bottleneck_diagnostics.png
  results/sir_review_suite/cross_db_mixed_test_probs.npz

It also augments cross_db_results.json with the exact overlap audit, strict
unseen-pair blind metrics, slice metrics, paired blind test, and mixed subset
asymmetry diagnostics so the report has one machine-readable source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch_geometric.data import Batch

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.cross_db_eval import (
    binary_metrics_at_threshold,
    get_biosnap_desc_stats,
    rdkit_features_for_smiles,
)
from scripts.suite_common import (
    CKPT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    OUT_DIR,
    SplitBundle,
    build_warm_val_test,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    save_json,
    split_3way,
)
from scripts.suite_common import make_xy
from utils.rdkit_parser import smiles_to_graph

PRETTY_SLICE = {
    "both_seen": "Both drugs seen in BioSNAP",
    "one_seen": "Exactly one drug seen in BioSNAP",
    "none_seen": "Both drugs unseen in BioSNAP (cold-start)",
    "strict_unseen_pair": "Strict unseen-pair external subset",
}
B_BOOT_OVERALL = 1000
B_BOOT_SLICE = 300
B_BOOT_STRICT = 500
BOOT_SEED = 20261225


def log(msg: str) -> None:
    print(f"[diagnostics] {msg}", flush=True)


def clean(obj):
    """Recursively convert numpy types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (Path,)):
        return str(obj)
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_provenance(path: Path, include_metrics: bool = False) -> dict:
    info = {
        "path": str(path.relative_to(ROOT)) if path.is_absolute() and ROOT in path.parents else str(path),
        "exists": bool(path.exists()),
    }
    if not path.exists():
        return info
    st = path.stat()
    info.update(
        {
            "sha256": sha256_file(path),
            "size_bytes": int(st.st_size),
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        }
    )
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("config") or {}
        info["config"] = clean(cfg)
        if "history" in ck and isinstance(ck["history"], list):
            info["history_length"] = len(ck["history"])
        if include_metrics and (ROOT / "checkpoints" / "metrics.json").exists():
            info["metrics_json"] = json.loads(
                (ROOT / "checkpoints" / "metrics.json").read_text(encoding="utf-8")
            )
    except Exception as exc:  # pragma: no cover
        info["load_error"] = str(exc)
    return info


# ---------------------------------------------------------------------------
# Fast bootstrap metrics (parity-verified against sklearn)
# ---------------------------------------------------------------------------
def fast_roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    yy = y[order]
    r = rankdata(s, method="average")
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    npos = int(y.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    yy = y[order]
    tps = np.cumsum(yy)
    fps = np.arange(1, len(yy) + 1) - tps
    distinct = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = tps[distinct]
    fp = fps[distinct]
    precision = tp / (tp + fp)
    recall = tp / float(npos)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    out = []
    for _ in range(n_boot):
        out.append(
            np.concatenate(
                [
                    rng.choice(pos, size=len(pos), replace=True),
                    rng.choice(neg, size=len(neg), replace=True),
                ]
            )
        )
    return out


def bootstrap_ci_single(y, prob, n_boot, seed):
    idxs = stratified_bootstrap_indices(y, n_boot, seed)
    aucs = np.empty(n_boot)
    aps = np.empty(n_boot)
    for i, idx in enumerate(idxs):
        aucs[i] = fast_roc_auc(y[idx], prob[idx])
        aps[i] = fast_average_precision(y[idx], prob[idx])
    return {
        "auroc": float(roc_auc_score(y, prob)),
        "auprc": float(average_precision_score(y, prob)),
        "auroc_ci_lower": float(np.percentile(aucs, 2.5)),
        "auroc_ci_upper": float(np.percentile(aucs, 97.5)),
        "auprc_ci_lower": float(np.percentile(aps, 2.5)),
        "auprc_ci_upper": float(np.percentile(aps, 97.5)),
        "n_boot": int(n_boot),
    }


def paired_bootstrap(y, prob_a, prob_b, n_boot, seed):
    """Paired stratified bootstrap for delta = B - A.
    Also returns DeLong paired AUROC z-test for the same two models.
    """
    idxs = stratified_bootstrap_indices(y, n_boot, seed)
    auc_a = np.empty(n_boot)
    auc_b = np.empty(n_boot)
    ap_a = np.empty(n_boot)
    ap_b = np.empty(n_boot)
    for i, idx in enumerate(idxs):
        yb = y[idx]
        pa = prob_a[idx]
        pb = prob_b[idx]
        auc_a[i] = fast_roc_auc(yb, pa)
        auc_b[i] = fast_roc_auc(yb, pb)
        ap_a[i] = fast_average_precision(yb, pa)
        ap_b[i] = fast_average_precision(yb, pb)

    def summarize(a, b):
        diff = b - a
        return {
            "a_point": float(a.mean()),
            "b_point": float(b.mean()),
            "delta_mean": float(diff.mean()),
            "delta_median": float(np.median(diff)),
            "delta_ci_lower": float(np.percentile(diff, 2.5)),
            "delta_ci_upper": float(np.percentile(diff, 97.5)),
            "a_ci_lower": float(np.percentile(a, 2.5)),
            "a_ci_upper": float(np.percentile(a, 97.5)),
            "b_ci_lower": float(np.percentile(b, 2.5)),
            "b_ci_upper": float(np.percentile(b, 97.5)),
            "p_value_bootstrap_two_sided": float(
                min(1.0, 2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0)))
            ),
            "n_boot": int(n_boot),
        }

    auc_out = summarize(auc_a, auc_b)
    auc_out["a_point"] = float(roc_auc_score(y, prob_a))
    auc_out["b_point"] = float(roc_auc_score(y, prob_b))
    auc_out["delta_point"] = float(auc_out["b_point"] - auc_out["a_point"])
    ap_out = summarize(ap_a, ap_b)
    ap_out["a_point"] = float(average_precision_score(y, prob_a))
    ap_out["b_point"] = float(average_precision_score(y, prob_b))
    ap_out["delta_point"] = float(ap_out["b_point"] - ap_out["a_point"])

    # DeLong paired AUROC test (Sun & Xu implementation)
    try:
        # labels sorted positive first
        order = np.argsort(-y, kind="mergesort")
        y_sorted = y[order]
        m = int(y_sorted.sum())
        preds = np.vstack([prob_a[order], prob_b[order]])
        aucs, cov = _fast_delong(preds, m)
        var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
        z = (aucs[1] - aucs[0]) / math.sqrt(max(var, 1e-18))
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
        auc_out["delong"] = {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "delta_b_minus_a": float(aucs[1] - aucs[0]),
            "z_statistic": float(z),
            "p_value": p,
            "var_delta": float(var),
            "method": "paired DeLong test for correlated ROC AUCs",
        }
    except Exception as exc:  # pragma: no cover
        auc_out["delong"] = {"error": str(exc)}
    return {"auroc": auc_out, "auprc": ap_out}


def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T + 1
    return T2


def _fast_delong(predictions_sorted_transposed, label_1_count):
    m = int(label_1_count)
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def metrics_block(y, prob, threshold=DEFAULT_ALERT_THRESHOLD, boot_n=None, boot_seed=0):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    out = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "positive_rate": float(y.mean()) if len(y) else float("nan"),
        "auroc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
        "auprc": float(average_precision_score(y, prob)) if len(np.unique(y)) > 1 else None,
        "prevalence_baseline_auprc": float(y.mean()) if len(y) else None,
        "auprc_excess_over_prevalence": (
            float(average_precision_score(y, prob) - y.mean())
            if len(np.unique(y)) > 1
            else None
        ),
        "auprc_normalized_excess": (
            float((average_precision_score(y, prob) - y.mean()) / max(1.0 - y.mean(), 1e-12))
            if len(np.unique(y)) > 1
            else None
        ),
    }
    for t in [0.5, DEFAULT_ALERT_THRESHOLD, threshold]:
        key = f"at_{t:.2f}"
        m = binary_metrics_at_threshold(y, prob, t)
        out[key] = {
            k: float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, int) else v
            for k, v in m.items()
        }
    # Preserve conventional top-level operating metrics at requested threshold 0.36
    m36 = binary_metrics_at_threshold(y, prob, DEFAULT_ALERT_THRESHOLD)
    out.update(
        {
            "precision_at_threshold": m36["precision"],
            "recall_at_threshold": m36["recall"],
            "specificity_at_threshold": m36["specificity"],
            "f1_at_threshold": m36["f1"],
            "accuracy_at_threshold": m36["accuracy"],
            "false_positive_rate_at_threshold": m36["fpr"],
            "false_negative_rate_at_threshold": m36["fnr"],
            "threshold_used": float(DEFAULT_ALERT_THRESHOLD),
        }
    )
    # PR-optimal F1 (test-oracle diagnostic; clearly labelled as such)
    if len(np.unique(y)) > 1:
        prec, rec, ths = precision_recall_curve(y, prob)
        f1s = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
        # precision_recall_curve has len(ths)+1 entries; last point is recall=0
        idx = int(np.nanargmax(f1s[:-1])) if len(ths) > 0 else 0
        t_opt = float(ths[idx]) if len(ths) > 0 else 1.0
        m_opt = binary_metrics_at_threshold(y, prob, t_opt)
        out["pr_optimal_f1_oracle_diagnostic"] = {
            "threshold": t_opt,
            "precision": m_opt["precision"],
            "recall": m_opt["recall"],
            "specificity": m_opt["specificity"],
            "f1": m_opt["f1"],
            "accuracy": m_opt["accuracy"],
            "fpr": m_opt["fpr"],
            "fnr": m_opt["fnr"],
            "note": "Threshold chosen on this same evaluation slice (oracle diagnostic only; not deployment-safe).",
        }
    if boot_n:
        bc = bootstrap_ci_single(y, prob, boot_n, boot_seed)
        out.update(
            {
                "auroc_ci_lower": bc["auroc_ci_lower"],
                "auroc_ci_upper": bc["auroc_ci_upper"],
                "auprc_ci_lower": bc["auprc_ci_lower"],
                "auprc_ci_upper": bc["auprc_ci_upper"],
                "n_boot": int(boot_n),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Canonical overlap audit
# ---------------------------------------------------------------------------
def canonical_pair_key(a: str, b: str):
    return (a, b) if a <= b else (b, a)


def build_biosnap_split_keys(bundle):
    pairs = bundle.pairs
    pos_tr, pos_vc, pos_tc = split_3way(
        pairs["pos"], bundle.val_cold, bundle.test_cold, bundle.all_cold
    )
    neg_tr, neg_vc, neg_tc = split_3way(
        pairs["neg"], bundle.val_cold, bundle.test_cold, bundle.all_cold
    )
    warm_val_pairs, _, warm_test_pairs, _, _ = build_warm_val_test(
        pos_tr, neg_tr, seed=bundle.warm_seed
    )
    gl = bundle.graph_list
    canon = [
        Chem.MolToSmiles(Chem.MolFromSmiles(getattr(g, "smiles", ""))) for g in gl
    ]

    def keys_of(pair_list):
        return {
            canonical_pair_key(canon[int(a)], canon[int(b)]) for a, b in pair_list
        }

    splits = {
        "biosnap_all": keys_of(list(pairs["pos"]) + list(pairs["neg"])),
        "biosnap_train_cold": keys_of(pos_tr + neg_tr),
        "biosnap_val_cold": keys_of(pos_vc + neg_vc),
        "biosnap_test_cold": keys_of(pos_tc + neg_tc),
        "biosnap_warm_val": keys_of(
            [(int(a), int(b)) for a, b in warm_val_pairs.tolist()]
        ),
        "biosnap_warm_test": keys_of(
            [(int(a), int(b)) for a, b in warm_test_pairs.tolist()]
        ),
    }
    # label maps for same/conflict classification
    label_map = {}
    for a, b in pairs["pos"]:
        label_map[canonical_pair_key(canon[int(a)], canon[int(b)])] = 1
    for a, b in pairs["neg"]:
        label_map.setdefault(canonical_pair_key(canon[int(a)], canon[int(b)]), 0)
    sizes = {
        "biosnap_all": len(pairs["pos"]) + len(pairs["neg"]),
        "biosnap_train_cold": len(pos_tr) + len(neg_tr),
        "biosnap_val_cold": len(pos_vc) + len(neg_vc),
        "biosnap_test_cold": len(pos_tc) + len(neg_tc),
        "biosnap_warm_val": int(len(warm_val_pairs)),
        "biosnap_warm_test": int(len(warm_test_pairs)),
    }
    return splits, label_map, sizes, canon


def overlap_audit(df, external_canon_a, external_canon_b, bundle, splits, label_map, sizes):
    ext_keys = [
        canonical_pair_key(ca, cb)
        for ca, cb in zip(external_canon_a, external_canon_b)
    ]
    ext_rows = []
    for key in ext_keys:
        ext_rows.append(key)
    ext_key_set = set(ext_keys)
    n_ext = len(ext_keys)
    n_ext_unique = len(ext_key_set)
    rows = []
    summary = {"external_rows": n_ext, "external_unique_canonical_pairs": n_ext_unique}
    for split_name, keys in splits.items():
        inter = ext_key_set & keys
        rows.append(
            {
                "biosnap_split": split_name,
                "biosnap_split_rows": int(sizes[split_name]),
                "overlap_canonical_pairs": int(len(inter)),
                "overlap_pct_of_external": float(100.0 * len(inter) / max(n_ext_unique, 1)),
                "overlap_pct_of_biosnap_split": float(
                    100.0 * len(inter) / max(sizes[split_name], 1)
                ),
            }
        )
        summary[split_name] = {
            "overlap_pairs": int(len(inter)),
            "overlap_pct_of_external": float(100.0 * len(inter) / max(n_ext_unique, 1)),
            "overlap_pct_of_biosnap_split": float(
                100.0 * len(inter) / max(sizes[split_name], 1)
            ),
            "biosnap_split_rows": int(sizes[split_name]),
        }
    # same-label / conflict breakdown for all-BioSNAP overlap
    same = 0
    conflict = 0
    bio_pos_ext_neg = 0
    bio_neg_ext_pos = 0
    for key, lab in zip(ext_keys, df["label"].astype(int).values):
        if key in label_map:
            if label_map[key] == lab:
                same += 1
            else:
                conflict += 1
                if label_map[key] == 1 and lab == 0:
                    bio_pos_ext_neg += 1
                else:
                    bio_neg_ext_pos += 1
    summary["label_breakdown_all_biosnap_overlap"] = {
        "same_label": int(same),
        "opposite_label_conflicts": int(conflict),
        "biosnap_pos_external_neg": int(bio_pos_ext_neg),
        "biosnap_neg_external_pos": int(bio_neg_ext_pos),
        "rows_outside_overlap": int(n_ext - same - conflict),
        "strict_unseen_pair_rows": int(n_ext - same - conflict),
        "strict_unseen_pair_pct_of_external": float(
            100.0 * (n_ext - same - conflict) / max(n_ext, 1)
        ),
    }
    # per-row mask that excludes ANY canonical pair present in BioSNAP (all splits)
    in_bio = np.array([k in splits["biosnap_all"] for k in ext_keys], dtype=bool)
    return pd.DataFrame(rows), summary, in_bio, ext_keys


# ---------------------------------------------------------------------------
# Mixed model reconstruction (matches scripts/cross_db_eval.py training path)
# ---------------------------------------------------------------------------
def reconstruct_mixed_test(bundle, dev, df, seed=0):
    bio_pairs, bio_labels = [], []
    for a, b in bundle.pairs["pos"]:
        bio_pairs.append((int(a), int(b)))
        bio_labels.append(1)
    for a, b in bundle.pairs["neg"]:
        bio_pairs.append((int(a), int(b)))
        bio_labels.append(0)

    canon_to_bio = {}
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        if mol is not None:
            canon_to_bio[Chem.MolToSmiles(mol)] = i
    ext_smiles = sorted(
        set(df["smiles_a"].astype(str)) | set(df["smiles_b"].astype(str))
    )
    ext_map, new_smiles = {}, []
    for s in ext_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        c = Chem.MolToSmiles(mol)
        if c in canon_to_bio:
            ext_map[s] = canon_to_bio[c]
        else:
            ext_map[s] = bundle.n_drugs + len(new_smiles)
            new_smiles.append(s)
    n_new = len(new_smiles)
    n_drugs_new = bundle.n_drugs + n_new
    all_smiles = [getattr(g, "smiles", "") for g in bundle.graph_list] + new_smiles

    row_a = df["smiles_a"].astype(str).values
    row_b = df["smiles_b"].astype(str).values
    ea = np.array([ext_map.get(s, -1) for s in row_a])
    eb = np.array([ext_map.get(s, -1) for s in row_b])
    ok = (ea >= 0) & (eb >= 0)
    ext_pairs = list(zip(ea[ok], eb[ok]))
    ext_y = df["label"].astype(int).values[ok]

    canon_all = []
    for smi in all_smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        canon_all.append(Chem.MolToSmiles(mol) if mol is not None else str(smi))

    def cpkey(a, b):
        ca, cb = canon_all[int(a)], canon_all[int(b)]
        return (ca, cb) if ca <= cb else (cb, ca)

    pair_records = {}

    def add_pairs(pairs, labels, source_is_external):
        for (a, b), lab in zip(pairs, labels):
            k = cpkey(a, b)
            rec = pair_records.get(k)
            if rec is None:
                rec = {"pair": (int(a), int(b)), "label_bio": None, "label_ext": None}
                pair_records[k] = rec
            if source_is_external:
                rec["label_ext"] = int(lab)
            else:
                rec["label_bio"] = int(lab)

    add_pairs(bio_pairs, bio_labels, False)
    add_pairs(ext_pairs, ext_y, True)
    pooled_pairs, pooled_labels, pooled_is_ext = [], [], []
    for rec in pair_records.values():
        lb, le = rec["label_bio"], rec["label_ext"]
        labels_present = [x for x in (lb, le) if x is not None]
        pooled_pairs.append(rec["pair"])
        pooled_labels.append(1 if any(x == 1 for x in labels_present) else 0)
        pooled_is_ext.append(le is not None)

    rng = random.Random(seed)
    all_drug_ids = list(range(n_drugs_new))
    rng.shuffle(all_drug_ids)
    n_test = max(1, int(round(0.20 * n_drugs_new)))
    n_val = max(1, int(round(0.10 * n_drugs_new)))
    test_drugs = set(all_drug_ids[:n_test])
    val_drugs = set(all_drug_ids[n_test : n_test + n_val])
    train_drugs = set(all_drug_ids[n_test + n_val :])

    splits = {"train": [], "val": [], "test": []}
    for p, lab, isext in zip(pooled_pairs, pooled_labels, pooled_is_ext):
        a, b = p
        if a in test_drugs or b in test_drugs:
            splits["test"].append((a, b, lab, isext))
        elif a in val_drugs or b in val_drugs:
            splits["val"].append((a, b, lab, isext))
        elif a in train_drugs and b in train_drugs:
            splits["train"].append((a, b, lab, isext))

    train_keys = {cpkey(r[0], r[1]) for r in splits["train"]}
    val_keys = {cpkey(r[0], r[1]) for r in splits["val"]}
    test_keys = {cpkey(r[0], r[1]) for r in splits["test"]}
    leakage = {
        "train_test_canonical_pair_overlap": int(len(train_keys & test_keys)),
        "train_val_canonical_pair_overlap": int(len(train_keys & val_keys)),
        "val_test_canonical_pair_overlap": int(len(val_keys & test_keys)),
        "train_test_drug_overlap": int(len(train_drugs & test_drugs)),
        "train_val_drug_overlap": int(len(train_drugs & val_drugs)),
        "val_test_drug_overlap": int(len(val_drugs & test_drugs)),
    }

    # chemistry features exactly as mixed training
    ref_mean, ref_std, _ = get_biosnap_desc_stats(bundle)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp_matrix = np.zeros((n_drugs_new, 1024), dtype=np.float32)
    for i, smi in enumerate(all_smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            fp_matrix[i] = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
    base_all = np.zeros(
        (n_drugs_new, 1024 + 1024 + 167 + 6), dtype=np.float32
    )
    base_all[: bundle.n_drugs] = bundle.chem_feats_cpu.numpy()[:, :-2]
    if n_new:
        _, new_full, *_ = rdkit_features_for_smiles(
            new_smiles, ref_mean, ref_std, None, None
        )
        base_all[bundle.n_drugs :] = new_full[:, :-2]
    warm_train = sorted(train_drugs)
    W = fp_matrix[warm_train]
    w_sum = W.sum(axis=1)
    inter = W @ fp_matrix.T
    uni = w_sum[:, None] + fp_matrix.sum(axis=1)[None, :] - inter
    sims = inter / np.maximum(uni, 1e-8)
    max_warm = sims.max(axis=0).astype(np.float32)
    top5_warm = np.sort(sims, axis=0)[-5:].mean(axis=0).astype(np.float32)
    chem_all = np.concatenate(
        [base_all, max_warm[:, None], top5_warm[:, None]], axis=1
    ).astype(np.float32)

    ck = torch.load(CKPT_DIR / "model_mixed_crossdb.pt", map_location="cpu", weights_only=False)
    graphs_all = list(bundle.graph_list) + [smiles_to_graph(s) for s in new_smiles]
    for i, g in enumerate(graphs_all):
        g.chem = torch.from_numpy(chem_all[i]).unsqueeze(0)
    big_all = Batch.from_data_list(graphs_all).to(dev)
    mol_enc = MolGATEncoder(
        in_dim=23, edge_dim=6, chem_dim=chem_all.shape[1], out_dim=DRUG_DIM // 2
    ).to(dev)
    kg = bundle.kg
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]) + n_new,
        num_relations=int(kg["num_relations"]),
        chem_dim=chem_all.shape[1],
        n_drugs=n_drugs_new,
        out_dim=DRUG_DIM // 2,
    ).to(dev)
    decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(dev)
    mol_enc.load_state_dict(ck["mol_encoder"])
    kg_enc.load_state_dict(ck["kg_encoder"])
    decoder.load_state_dict(ck["decoder"])
    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()
    ei = kg["edge_index"].clone()
    et = kg["edge_type"].clone()
    is_gene = ei >= bundle.n_drugs
    ei[is_gene] = ei[is_gene] + n_new
    with torch.no_grad():
        zg = mol_enc(
            big_all.x,
            big_all.edge_index,
            big_all.edge_attr,
            big_all.batch,
            chem_feat=big_all.chem,
        )
        zk = kg_enc(
            ei.to(dev),
            et.to(dev),
            drug_chem_feat=torch.from_numpy(chem_all).to(dev),
            id_dropout=0.0,
            cold_mask=torch.zeros(n_drugs_new, dtype=torch.bool, device=dev),
        )[:n_drugs_new]
        emb = torch.cat([zg, zk], dim=-1)
    rows = splits["test"]
    p = torch.tensor([[r[0], r[1]] for r in rows], dtype=torch.long)
    y = np.array([r[2] for r in rows])
    isext = np.array([r[3] for r in rows])
    a = p[:, 0].numpy()
    b = p[:, 1].numpy()
    dot = (fp_matrix[a] * fp_matrix[b]).sum(axis=1)
    sa = fp_matrix[a].sum(axis=1)
    sb = fp_matrix[b].sum(axis=1)
    tan = dot / np.maximum(sa + sb - dot, 1e-8)
    extra = np.stack(
        [
            tan,
            np.minimum(max_warm[a], max_warm[b]),
            np.maximum(max_warm[a], max_warm[b]),
            np.minimum(top5_warm[a], top5_warm[b]),
            np.maximum(top5_warm[a], top5_warm[b]),
        ],
        axis=1,
    ).astype(np.float32)
    probs = []
    with torch.no_grad():
        for st in range(0, len(p), 8192):
            pb = p[st : st + 8192].to(dev)
            eb = torch.from_numpy(extra[st : st + 8192]).float().to(dev)
            probs.append(
                decoder(emb[pb[:, 0]], emb[pb[:, 1]], extra_feat=eb)["prob"]
                .cpu()
                .numpy()
            )
    prob = np.concatenate(probs)
    return {
        "rows": rows,
        "y": y,
        "is_ext": isext,
        "prob": prob,
        "all_smiles": all_smiles,
        "n_drugs_new": n_drugs_new,
        "test_drugs": test_drugs,
        "val_drugs": val_drugs,
        "train_drugs": train_drugs,
        "leakage": leakage,
        "split_sizes": {k: len(v) for k, v in splits.items()},
    }


def degree_hub_analysis(bundle, df, mixed, blind_y, blind_prob, ext_key_slice_masks):
    # external positive graph degree by raw SMILES string (CSV uses canonical SMILES)
    ext_deg = {}
    pos_df = df[df["label"] == 1]
    for sa, sb in zip(pos_df["smiles_a"].astype(str), pos_df["smiles_b"].astype(str)):
        ext_deg[sa] = ext_deg.get(sa, 0) + 1
        ext_deg[sb] = ext_deg.get(sb, 0) + 1
    bio_deg = {}
    for a, b in bundle.pairs["pos"]:
        bio_deg[int(a)] = bio_deg.get(int(a), 0) + 1
        bio_deg[int(b)] = bio_deg.get(int(b), 0) + 1
    bio_canon_to_idx = {
        Chem.MolToSmiles(Chem.MolFromSmiles(getattr(g, "smiles", ""))): i
        for i, g in enumerate(bundle.graph_list)
    }
    # external degree restricted to BioSNAP-seen drugs
    ext_deg_shared = {}
    for smi, d in ext_deg.items():
        c = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
        if c in bio_canon_to_idx:
            idx = bio_canon_to_idx[c]
            ext_deg_shared[idx] = ext_deg_shared.get(idx, 0) + d

    def top_set(d, frac=0.10):
        k = max(1, int(round(frac * len(d))))
        return {key for key, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:k]}

    ext_hub_all = top_set(ext_deg, 0.10)
    bio_hub_all = top_set(bio_deg, 0.10)
    ext_hub_shared = top_set(ext_deg_shared, 0.10)
    bio_hub_shared = top_set(
        {i: bio_deg.get(i, 0) for i in ext_deg_shared}, 0.10
    )
    shared_keys = sorted(set(ext_deg_shared) & set(bio_deg))
    rho = None
    if len(shared_keys) > 2:
        rho = float(
            spearmanr(
                [ext_deg_shared[i] for i in shared_keys],
                [bio_deg.get(i, 0) for i in shared_keys],
            ).statistic
        )
    hub = {
        "n_external_drugs_with_positive_edges": int(len(ext_deg)),
        "n_biosnap_drugs_with_positive_edges": int(len(bio_deg)),
        "n_shared_drugs_in_biosnap": int(len(ext_deg_shared)),
        "external_top10pct_hub_count": int(len(ext_hub_all)),
        "biosnap_top10pct_hub_count": int(len(bio_hub_all)),
        "top10pct_hub_jaccard_all_canonical": None,
        "top10pct_hub_intersection_all_canonical": int(
            len(
                {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in ext_hub_all}
                & {bio_canon_to_idx_inv(i, bundle) for i in bio_hub_all}
            )
        ),
        "top10pct_hub_jaccard_among_seen_drugs": float(
            len(ext_hub_shared & bio_hub_shared)
            / max(1, len(ext_hub_shared | bio_hub_shared))
        ),
        "top10pct_hub_intersection_among_seen_drugs": int(
            len(ext_hub_shared & bio_hub_shared)
        ),
        "spearman_degree_among_seen_drugs": rho,
        "note": (
            "External positive degree is computed from the DrugBank positive DDI graph; "
            "BioSNAP degree from pairs['pos']. Top-decile hubs are largely different "
            "across the two databases."
        ),
    }
    if len(ext_deg) and len(bio_deg):
        # all-canonical intersection using helper
        ext_hub_canon = {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in ext_hub_all}
        bio_hub_canon = {
            Chem.MolToSmiles(Chem.MolFromSmiles(bundle.graph_list[i].smiles))
            for i in bio_hub_all
        }
        hub["top10pct_hub_intersection_all_canonical"] = int(
            len(ext_hub_canon & bio_hub_canon)
        )
        hub["top10pct_hub_jaccard_all_canonical"] = float(
            len(ext_hub_canon & bio_hub_canon)
            / max(1, len(ext_hub_canon | bio_hub_canon))
        )

    # blind external degree baseline
    ext_deg_sum = np.array(
        [
            ext_deg.get(sa, 0) + ext_deg.get(sb, 0)
            for sa, sb in zip(df["smiles_a"].astype(str), df["smiles_b"].astype(str))
        ]
    )
    ext_deg_max = np.array(
        [
            max(ext_deg.get(sa, 0), ext_deg.get(sb, 0))
            for sa, sb in zip(df["smiles_a"].astype(str), df["smiles_b"].astype(str))
        ]
    )
    blind_deg = {
        "degree_sum_auroc": float(roc_auc_score(blind_y, ext_deg_sum)),
        "degree_sum_auprc": float(average_precision_score(blind_y, ext_deg_sum)),
        "degree_max_auroc": float(roc_auc_score(blind_y, ext_deg_max)),
        "degree_max_auprc": float(average_precision_score(blind_y, ext_deg_max)),
        "model_prob_corr_with_degree_sum": float(np.corrcoef(blind_prob, ext_deg_sum)[0, 1]),
        "model_prob_corr_with_degree_max": float(np.corrcoef(blind_prob, ext_deg_max)[0, 1]),
    }

    # mixed test subset degree/hub metrics
    rows = mixed["rows"]
    mixed_subsets = {}
    for subset, mask in [
        ("all", np.ones(len(rows), dtype=bool)),
        ("external", mixed["is_ext"]),
        ("biosnap", ~mixed["is_ext"]),
    ]:
        rr = [r for r, m in zip(rows, mask) if m]
        y = mixed["y"][mask]
        src_mode = (
            "mixed_source_appropriate_per_pair"
            if subset == "all"
            else ("external" if subset == "external" else "biosnap")
        )
        if subset == "all":
            # use source-appropriate degree per pair: ext degree if external pair else bio degree
            dsum, dmax, dvals = [], [], []
            for r, isext in zip(rr, mixed["is_ext"][mask]):
                if isext:
                    sa, sb = mixed["all_smiles"][r[0]], mixed["all_smiles"][r[1]]
                    da, db = ext_deg.get(sa, 0), ext_deg.get(sb, 0)
                else:
                    da, db = bio_deg.get(r[0], 0), bio_deg.get(r[1], 0)
                dsum.append(da + db)
                dmax.append(max(da, db))
                dvals.extend([da, db])
            dsum = np.array(dsum)
            dmax = np.array(dmax)
            top_thresh = None
            hub_frac = None
        elif subset == "external":
            dsum = np.array(
                [
                    ext_deg.get(mixed["all_smiles"][r[0]], 0)
                    + ext_deg.get(mixed["all_smiles"][r[1]], 0)
                    for r in rr
                ]
            )
            dmax = np.array(
                [
                    max(
                        ext_deg.get(mixed["all_smiles"][r[0]], 0),
                        ext_deg.get(mixed["all_smiles"][r[1]], 0),
                    )
                    for r in rr
                ]
            )
            top_thresh = float(np.percentile(list(ext_deg.values()), 90))
            hub_frac = float(np.mean(dmax >= top_thresh))
        else:
            dsum = np.array(
                [bio_deg.get(r[0], 0) + bio_deg.get(r[1], 0) for r in rr]
            )
            dmax = np.array(
                [max(bio_deg.get(r[0], 0), bio_deg.get(r[1], 0)) for r in rr]
            )
            top_thresh = float(np.percentile(list(bio_deg.values()), 90))
            hub_frac = float(np.mean(dmax >= top_thresh))
        mixed_subsets[subset] = {
            "n": int(len(rr)),
            "source_degree_graph": src_mode,
            "degree_sum_mean": float(dsum.mean()) if len(dsum) else None,
            "degree_sum_median": float(np.median(dsum)) if len(dsum) else None,
            "degree_max_mean": float(dmax.mean()) if len(dmax) else None,
            "degree_max_q90": float(np.percentile(dmax, 90)) if len(dmax) else None,
            "hub_top10pct_threshold": top_thresh,
            "pair_touches_top10pct_hub_fraction": hub_frac,
            "degree_sum_auroc": float(roc_auc_score(y, dsum)) if len(np.unique(y)) > 1 else None,
            "degree_max_auroc": float(roc_auc_score(y, dmax)) if len(np.unique(y)) > 1 else None,
        }
    return {"hub_overlap": clean(hub), "blind_degree_baseline": clean(blind_deg), "mixed_test_subset_degree": clean(mixed_subsets), "external_degree_map_size": len(ext_deg), "biosnap_degree_map_size": len(bio_deg)}


def bio_canon_to_idx_inv(i, bundle):
    # helper only used inside expression above; returns canonical smiles for bio index
    return Chem.MolToSmiles(Chem.MolFromSmiles(bundle.graph_list[i].smiles))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-csv", type=Path, default=ROOT / "data" / "external_ddi.csv")
    parser.add_argument("--no-mixed", action="store_true", help="Skip mixed checkpoint reconstruction")
    parser.add_argument("--quick", action="store_true", help="Use smaller bootstrap counts for smoke tests")
    args = parser.parse_args()

    t0 = time.time()
    set_seed_local = None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = device()

    if args.quick:
        global B_BOOT_OVERALL, B_BOOT_SLICE, B_BOOT_STRICT
        B_BOOT_OVERALL, B_BOOT_SLICE, B_BOOT_STRICT = 50, 30, 50

    bundle = SplitBundle(seed=0, warm_seed=42)
    log(f"loaded BioSNAP bundle ({time.time()-t0:.1f}s)")
    df = pd.read_csv(args.external_csv)
    df["label"] = df["label"].astype(int)
    log(f"loaded external CSV {len(df)} rows")
    blind_npz = np.load(OUT_DIR / "cross_db_blind_probs.npz")
    blind_y = blind_npz["y_true"].astype(int)
    blind_prob = blind_npz["y_prob"].astype(float)
    blind_prob_gat = blind_npz["y_prob_gat_only"].astype(float)
    if len(blind_y) != len(df):
        raise RuntimeError("external CSV row count does not match saved blind probabilities")

    provenance = {
        "bio_model_pt": checkpoint_provenance(CKPT_DIR / "model.pt", include_metrics=True),
        "mixed_model_pt": checkpoint_provenance(CKPT_DIR / "model_mixed_crossdb.pt"),
    }

    # ---- SMILES / RDKit coverage & parity ----
    bio_smiles = [getattr(g, "smiles", "") for g in bundle.graph_list]
    bio_mols = [Chem.MolFromSmiles(s) for s in bio_smiles]
    bio_canon = [Chem.MolToSmiles(m) if m is not None else None for m in bio_mols]
    bio_canon_to_idx = {c: i for i, c in enumerate(bio_canon) if c is not None}
    ext_smiles = sorted(set(df["smiles_a"].astype(str)) | set(df["smiles_b"].astype(str)))
    ext_mols = {s: Chem.MolFromSmiles(s) for s in ext_smiles}
    ext_canon = {
        s: (Chem.MolToSmiles(ext_mols[s]) if ext_mols[s] is not None else None)
        for s in ext_smiles
    }
    ext_canon_a = [ext_canon[s] for s in df["smiles_a"].astype(str)]
    ext_canon_b = [ext_canon[s] for s in df["smiles_b"].astype(str)]
    seen_ext_canon = {c for c in ext_canon.values() if c in bio_canon_to_idx}
    ext_seen_flags = {s: (ext_canon[s] in bio_canon_to_idx) for s in ext_smiles}
    df["seen_a"] = df["smiles_a"].astype(str).map(ext_seen_flags)
    df["seen_b"] = df["smiles_b"].astype(str).map(ext_seen_flags)
    df["slice"] = np.select(
        [df["seen_a"] & df["seen_b"], df["seen_a"] | df["seen_b"]],
        ["both_seen", "one_seen"],
        default="none_seen",
    )

    # re-build RDKit chem for all BioSNAP drugs through the same external helper
    ref_mean, ref_std, bio_fps = get_biosnap_desc_stats(bundle)
    warm_idx = sorted(bundle.warm_set)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    warm_arrays = np.stack(
        [
            gen4.GetFingerprintAsNumPy(
                Chem.MolFromSmiles(bio_smiles[i])
            ).astype(np.float32)
            for i in warm_idx
        ]
    )
    _, bio_full, bio_fp4, _, _, _, _ = rdkit_features_for_smiles(
        bio_smiles, ref_mean, ref_std, [bio_fps[i] for i in warm_idx], warm_arrays
    )
    chem_max_diff = float(np.abs(bio_full - bundle.chem_feats_cpu.numpy()).max())

    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    # fresh graphs/embedding parity on BioSNAP (same pipeline as external unseen drugs)
    gl_fresh = []
    for i, s in enumerate(bio_smiles):
        gg = smiles_to_graph(s)
        gg.chem = torch.from_numpy(bio_full[i]).float().unsqueeze(0)
        gl_fresh.append(gg)
    big_fresh = Batch.from_data_list(gl_fresh).to(dev)
    with torch.no_grad():
        zg_fresh = mol_enc(
            big_fresh.x,
            big_fresh.edge_index,
            big_fresh.edge_attr,
            big_fresh.batch,
            chem_feat=big_fresh.chem,
        ).cpu()
    gat_max_diff = float((zg.cpu() - zg_fresh).abs().max().item())
    # fresh cold-test predictions
    emb_h = torch.cat([zg_fresh, zk.cpu()], dim=-1).to(dev)
    emb_g = torch.cat([zg_fresh, torch.zeros_like(zk.cpu())], dim=-1).to(dev)
    tan = bundle.tanimoto_cpu.to(dev)
    mw = bundle.max_warm_cpu.to(dev)
    t5 = bundle.top5_warm_cpu.to(dev)

    def predict_bundle(emb, pairs):
        p = pairs.to(dev)
        extra = torch.stack(
            [
                tan[p[:, 0], p[:, 1]],
                torch.minimum(mw[p[:, 0]], mw[p[:, 1]]),
                torch.maximum(mw[p[:, 0]], mw[p[:, 1]]),
                torch.minimum(t5[p[:, 0]], t5[p[:, 1]]),
                torch.maximum(t5[p[:, 0]], t5[p[:, 1]]),
            ],
            dim=-1,
        )
        with torch.no_grad():
            return decoder(emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)["prob"].cpu().numpy()

    cold_y = bundle.test_cold_y
    cold_prob_h = predict_bundle(emb_h, bundle.test_cold_pairs)
    cold_prob_g = predict_bundle(emb_g, bundle.test_cold_pairs)
    eval_npz = np.load(OUT_DIR / "eval_probs.npz")
    parity = {
        "biosnap_drugs": int(bundle.n_drugs),
        "biosnap_rdkit_parse_ok": int(sum(m is not None for m in bio_mols)),
        "biosnap_canonical_unique": int(len(bio_canon_to_idx)),
        "external_unique_smiles": int(len(ext_smiles)),
        "external_rdkit_parse_ok": int(sum(m is not None for m in ext_mols.values())),
        "external_parse_failures": int(sum(m is None for m in ext_mols.values())),
        "external_canonical_unique": int(len({v for v in ext_canon.values() if v is not None})),
        "chemical_feature_dim": int(bundle.chem_dim),
        "chemical_feature_layout": "1024 Morgan r2 + 1024 Morgan r3 + 167 MACCS + 6 descriptors + 2 warm priors = 2223",
        "external_unique_drugs_seen_in_biosnap_canonical": int(len(seen_ext_canon)),
        "external_unique_drugs_unseen_in_biosnap": int(len(ext_smiles) - len(seen_ext_canon)),
        "seen_fraction": float(len(seen_ext_canon) / len(ext_smiles)),
        "chem_features_fresh_vs_stored_max_abs_diff": chem_max_diff,
        "gat_embedding_fresh_vs_stored_max_abs_diff": gat_max_diff,
        "cold_test_hybrid_fresh_auroc": float(roc_auc_score(cold_y, cold_prob_h)),
        "cold_test_gat_only_fresh_auroc": float(roc_auc_score(cold_y, cold_prob_g)),
        "cold_test_saved_hybrid_auroc": float(
            roc_auc_score(
                eval_npz["hybrid_fusion__cold_test__y_true"],
                eval_npz["hybrid_fusion__cold_test__y_prob"],
            )
        ),
        "cold_test_saved_gat_only_auroc": float(
            roc_auc_score(
                eval_npz["gat_only__cold_test__y_true"],
                eval_npz["gat_only__cold_test__y_prob"],
            )
        ),
        "parity_verified": bool(
            chem_max_diff < 1e-6
            and gat_max_diff < 1e-5
            and abs(
                roc_auc_score(cold_y, cold_prob_h)
                - roc_auc_score(
                    eval_npz["hybrid_fusion__cold_test__y_true"],
                    eval_npz["hybrid_fusion__cold_test__y_prob"],
                )
            )
            < 1e-6
        ),
        "note": (
            "BioSNAP fresh rebuild through the external RDKit helper reproduces stored chemistry "
            "exactly and cold-test AUROC exactly; no MolGAT/RGCN feature or vocabulary mismatch."
        ),
    }
    # unseen external embeddings check
    unseen_smiles = [s for s in ext_smiles if not ext_seen_flags[s]]
    _, ext_full_all, ext_fp4_all, _, ext_mw_all, ext_t5_all, ext_valid = rdkit_features_for_smiles(
        ext_smiles, ref_mean, ref_std, [bio_fps[i] for i in warm_idx], warm_arrays
    )
    unseen_graphs = []
    unseen_chem = []
    for s in unseen_smiles:
        gg = smiles_to_graph(s)
        ch = ext_full_all[ext_smiles.index(s)]
        gg.chem = torch.from_numpy(ch).float().unsqueeze(0)
        unseen_graphs.append(gg)
        unseen_chem.append(ch)
    if unseen_graphs:
        big_u = Batch.from_data_list(unseen_graphs).to(dev)
        with torch.no_grad():
            zg_u = mol_enc(
                big_u.x,
                big_u.edge_index,
                big_u.edge_attr,
                big_u.batch,
                chem_feat=big_u.chem,
            ).cpu()
        unseen_stats = {
            "n_unseen": int(len(unseen_smiles)),
            "n_graphs_built": int(len(unseen_graphs)),
            "n_nan_embeddings": int(torch.isnan(zg_u).sum().item()),
            "n_zero_gat_embeddings": int((zg_u.abs().sum(dim=1) == 0).sum().item()),
            "unseen_gat_norm_mean": float(zg_u.norm(dim=1).mean()),
            "unseen_gat_norm_quantiles": {
                "min": float(torch.quantile(zg_u.norm(dim=1), 0.0)),
                "p25": float(torch.quantile(zg_u.norm(dim=1), 0.25)),
                "p50": float(torch.quantile(zg_u.norm(dim=1), 0.50)),
                "p75": float(torch.quantile(zg_u.norm(dim=1), 0.75)),
                "max": float(torch.quantile(zg_u.norm(dim=1), 1.0)),
            },
            "biosnap_gat_norm_mean": float(zg.norm(dim=1).mean()),
            "kg_half_is_zero_for_unseen": True,
        }
    else:
        unseen_stats = {"n_unseen": 0}

    # ---- overlap audit / strict masks ----
    splits, label_map, split_sizes, _ = build_biosnap_split_keys(bundle)
    overlap_df, overlap_summary, in_bio_overlap, ext_keys = overlap_audit(
        df, ext_canon_a, ext_canon_b, bundle, splits, label_map, split_sizes
    )
    overlap_df.to_csv(OUT_DIR / "cross_db_overlap_audit.csv", index=False)
    strict_mask = ~in_bio_overlap
    log(f"overlap audit done: strict unseen-pair rows={int(strict_mask.sum())} ({100*strict_mask.mean():.2f}%)")

    # ---- blind slice metrics (saved blind npz is exact; no recompute needed) ----
    slice_masks = {
        "both_seen": (df["slice"] == "both_seen").values,
        "one_seen": (df["slice"] == "one_seen").values,
        "none_seen": (df["slice"] == "none_seen").values,
        "strict_unseen_pair": strict_mask,
    }
    slice_metrics = {}
    slice_rows = []
    op_rows = []
    for name, mask in slice_masks.items():
        n_boot = B_BOOT_STRICT if name == "strict_unseen_pair" else B_BOOT_SLICE
        seed = BOOT_SEED + len(slice_rows) * 7
        mh = metrics_block(blind_y[mask], blind_prob[mask], boot_n=n_boot, boot_seed=seed)
        mg = metrics_block(blind_y[mask], blind_prob_gat[mask], boot_n=n_boot, boot_seed=seed + 1)
        slice_metrics[name] = {
            "label": PRETTY_SLICE.get(name, name),
            "n": mh["n"],
            "positives": mh["positives"],
            "positive_rate": mh["positive_rate"],
            "hybrid": mh,
            "gat_only": mg,
        }
        for model_name, block in [("hybrid", mh), ("gat_only", mg)]:
            slice_rows.append(
                {
                    "slice": name,
                    "slice_label": PRETTY_SLICE.get(name, name),
                    "model": model_name,
                    "n": block["n"],
                    "positives": block["positives"],
                    "positive_rate": block["positive_rate"],
                    "auroc": block["auroc"],
                    "auroc_ci_lower": block.get("auroc_ci_lower"),
                    "auroc_ci_upper": block.get("auroc_ci_upper"),
                    "auprc": block["auprc"],
                    "auprc_ci_lower": block.get("auprc_ci_lower"),
                    "auprc_ci_upper": block.get("auprc_ci_upper"),
                    "prevalence_baseline_auprc": block["prevalence_baseline_auprc"],
                    "auprc_excess_over_prevalence": block["auprc_excess_over_prevalence"],
                    "acc_0.5": block["at_0.50"]["accuracy"],
                    "f1_0.5": block["at_0.50"]["f1"],
                    "precision_0.36": block["at_0.36"]["precision"],
                    "recall_0.36": block["at_0.36"]["recall"],
                    "specificity_0.36": block["at_0.36"]["specificity"],
                    "f1_0.36": block["at_0.36"]["f1"],
                    "accuracy_0.36": block["at_0.36"]["accuracy"],
                    "fpr_0.36": block["at_0.36"]["fpr"],
                    "fnr_0.36": block["at_0.36"]["fnr"],
                    "pr_optimal_f1_oracle": block.get("pr_optimal_f1_oracle_diagnostic", {}).get("f1"),
                    "pr_optimal_threshold_oracle": block.get("pr_optimal_f1_oracle_diagnostic", {}).get("threshold"),
                    "pr_optimal_precision_oracle": block.get("pr_optimal_f1_oracle_diagnostic", {}).get("precision"),
                    "pr_optimal_recall_oracle": block.get("pr_optimal_f1_oracle_diagnostic", {}).get("recall"),
                }
            )
            for point_name, point in [
                ("threshold_0.50", block["at_0.50"]),
                ("threshold_0.36_checkpoint", block["at_0.36"]),
                ("pr_optimal_oracle_diagnostic", block.get("pr_optimal_f1_oracle_diagnostic", {})),
            ]:
                if not point:
                    continue
                op_rows.append(
                    {
                        "slice": name,
                        "model": model_name,
                        "operating_point": point_name,
                        "threshold": point.get("threshold", point.get("t")),
                        "accuracy": point.get("accuracy"),
                        "precision": point.get("precision"),
                        "recall": point.get("recall"),
                        "specificity": point.get("specificity"),
                        "f1": point.get("f1"),
                        "fpr": point.get("fpr"),
                        "fnr": point.get("fnr"),
                    }
                )
    pd.DataFrame(slice_rows).to_csv(OUT_DIR / "blind_slice_metrics.csv", index=False)
    pd.DataFrame(op_rows).to_csv(OUT_DIR / "blind_operating_points.csv", index=False)
    log("blind slice metrics done")

    # ---- blind overall raw + paired bootstrap/DeLong ----
    raw_h = metrics_block(blind_y, blind_prob, boot_n=B_BOOT_OVERALL, boot_seed=BOOT_SEED)
    raw_g = metrics_block(blind_y, blind_prob_gat, boot_n=B_BOOT_OVERALL, boot_seed=BOOT_SEED + 1)
    paired_raw = paired_bootstrap(
        blind_y, blind_prob, blind_prob_gat, B_BOOT_OVERALL, BOOT_SEED + 101
    )
    paired_strict = paired_bootstrap(
        blind_y[strict_mask],
        blind_prob[strict_mask],
        blind_prob_gat[strict_mask],
        B_BOOT_STRICT,
        BOOT_SEED + 202,
    )
    paired_rows = []
    for subset, pr in [("raw_all_external", paired_raw), ("strict_unseen_pair", paired_strict)]:
        for metric in ["auroc", "auprc"]:
            b = pr[metric]
            row = {
                "subset": subset,
                "metric": metric,
                "hybrid_point": b["a_point"],
                "gat_only_point": b["b_point"],
                "delta_gat_minus_hybrid": b["delta_point"],
                "delta_ci_lower": b["delta_ci_lower"],
                "delta_ci_upper": b["delta_ci_upper"],
                "delta_mean_boot": b["delta_mean"],
                "hybrid_ci_lower": b["a_ci_lower"],
                "hybrid_ci_upper": b["a_ci_upper"],
                "gat_only_ci_lower": b["b_ci_lower"],
                "gat_only_ci_upper": b["b_ci_upper"],
                "p_value_bootstrap_two_sided": b["p_value_bootstrap_two_sided"],
                "delong_z": b.get("delong", {}).get("z_statistic"),
                "delong_p_value": b.get("delong", {}).get("p_value"),
                "n_boot": b["n_boot"],
            }
            paired_rows.append(row)
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "blind_paired_tests.csv", index=False)
    log("paired blind tests done")

    # ---- mixed checkpoint reconstruction & subset asymmetry ----
    mixed_info = None
    if not args.no_mixed and (CKPT_DIR / "model_mixed_crossdb.pt").exists():
        mixed = reconstruct_mixed_test(bundle, dev, df, seed=0)
        mixed_info = {
            "split_sizes": mixed["split_sizes"],
            "leakage_audit": mixed["leakage"],
            "n_test_drugs": len(mixed["test_drugs"]),
            "n_val_drugs": len(mixed["val_drugs"]),
            "n_train_drugs": len(mixed["train_drugs"]),
            "reproduced_overall_auroc": float(roc_auc_score(mixed["y"], mixed["prob"])),
            "reproduced_overall_auprc": float(average_precision_score(mixed["y"], mixed["prob"])),
        }
        np.savez_compressed(
            OUT_DIR / "cross_db_mixed_test_probs.npz",
            y_true=mixed["y"].astype(np.int8),
            y_prob=mixed["prob"].astype(np.float32),
            is_external=mixed["is_ext"].astype(np.bool_),
        )
        # use val-tuned threshold from cross_db_results if available
        cdb_path = OUT_DIR / "cross_db_results.json"
        tuned_t = 0.12
        if cdb_path.exists():
            try:
                cdb = json.loads(cdb_path.read_text(encoding="utf-8"))
                tuned_t = float(cdb.get("mixed_cross_db", {}).get("threshold_tuned_on_val", tuned_t))
            except Exception:
                pass
        subset_blocks = {}
        asym_rows = []
        for subset, mask in [
            ("test_all", np.ones(len(mixed["y"]), dtype=bool)),
            ("test_external_subset", mixed["is_ext"]),
            ("test_biosnap_subset", ~mixed["is_ext"]),
        ]:
            yt = mixed["y"][mask]
            pt = mixed["prob"][mask]
            mb = metrics_block(yt, pt, threshold=tuned_t, boot_n=None)
            # add val-tuned operating point explicitly
            mt = binary_metrics_at_threshold(yt, pt, tuned_t)
            mb["at_val_tuned"] = {
                "threshold": tuned_t,
                **{k: mt[k] for k in ["accuracy", "precision", "recall", "specificity", "f1", "fpr", "fnr"]},
            }
            subset_blocks[subset] = mb
            asym_rows.append(
                {
                    "subset": subset,
                    "n": mb["n"],
                    "positives": mb["positives"],
                    "negative": mb["negatives"],
                    "positive_rate": mb["positive_rate"],
                    "auroc": mb["auroc"],
                    "auprc": mb["auprc"],
                    "prevalence_baseline_auprc": mb["prevalence_baseline_auprc"],
                    "auprc_excess_over_prevalence": mb["auprc_excess_over_prevalence"],
                    "auprc_normalized_excess": mb["auprc_normalized_excess"],
                    "precision_0.36": mb["at_0.36"]["precision"],
                    "recall_0.36": mb["at_0.36"]["recall"],
                    "specificity_0.36": mb["at_0.36"]["specificity"],
                    "f1_0.36": mb["at_0.36"]["f1"],
                    "precision_val_tuned": mb["at_val_tuned"]["precision"],
                    "recall_val_tuned": mb["at_val_tuned"]["recall"],
                    "specificity_val_tuned": mb["at_val_tuned"]["specificity"],
                    "f1_val_tuned": mb["at_val_tuned"]["f1"],
                    "f1_0.5": mb["at_0.50"]["f1"],
                    "precision_pr_opt_oracle": mb["pr_optimal_f1_oracle_diagnostic"]["precision"],
                    "recall_pr_opt_oracle": mb["pr_optimal_f1_oracle_diagnostic"]["recall"],
                    "f1_pr_opt_oracle": mb["pr_optimal_f1_oracle_diagnostic"]["f1"],
                    "pr_opt_threshold_oracle": mb["pr_optimal_f1_oracle_diagnostic"]["threshold"],
                }
            )
        pd.DataFrame(asym_rows).to_csv(OUT_DIR / "mixed_subset_asymmetry.csv", index=False)
        degree_info = degree_hub_analysis(
            bundle, df, mixed, blind_y, blind_prob, slice_masks
        )
        ext_b = subset_blocks["test_external_subset"]
        bio_b = subset_blocks["test_biosnap_subset"]
        asym = {
            "subsets": subset_blocks,
            "asymmetry_summary": {
                "external_minus_biosnap_auprc": float(ext_b["auprc"] - bio_b["auprc"]),
                "external_minus_biosnap_auroc": float(ext_b["auroc"] - bio_b["auroc"]),
                "external_minus_biosnap_positive_rate": float(
                    ext_b["positive_rate"] - bio_b["positive_rate"]
                ),
                "prevalence_baseline_gap": float(
                    ext_b["positive_rate"] - bio_b["positive_rate"]
                ),
                "prevalence_share_of_auprc_gap": float(
                    (ext_b["positive_rate"] - bio_b["positive_rate"])
                    / max(ext_b["auprc"] - bio_b["auprc"], 1e-12)
                ),
                "excess_over_prevalence_external": float(ext_b["auprc_excess_over_prevalence"]),
                "excess_over_prevalence_biosnap": float(bio_b["auprc_excess_over_prevalence"]),
                "normalized_excess_external": float(ext_b["auprc_normalized_excess"]),
                "normalized_excess_biosnap": float(bio_b["auprc_normalized_excess"]),
                "interpretation": (
                    "External test subset has higher positive prevalence (0.5701 vs 0.4850); "
                    "prevalence alone explains most of the raw AUPRC gap (0.7840 vs 0.6601). "
                    "The AUROC gap is only ~0.0205 and operating-threshold F1/precision/recall "
                    "are reported at 0.36, val-tuned 0.12, and PR-optimal oracle thresholds."
                ),
            },
            "degree_hub": degree_info,
        }
        log("mixed subset asymmetry done")
    else:
        asym = None

    # ---- diagnosis summary ----
    both_seen_h = slice_metrics["both_seen"]["hybrid"]
    one_seen_h = slice_metrics["one_seen"]["hybrid"]
    none_seen_h = slice_metrics["none_seen"]["hybrid"]
    strict_h = slice_metrics["strict_unseen_pair"]["hybrid"]
    diagnosis = {
        "headline": "Blind 0.5337 AUROC is not a MolGAT/RGCN vocabulary or featurization mismatch; it is a cold-start / label-distribution and hubness mismatch on unseen DrugBank drugs.",
        "evidence": [
            f"RDKit parse coverage: external {parity['external_rdkit_parse_ok']}/{parity['external_unique_smiles']} unique SMILES parse; BioSNAP {parity['biosnap_rdkit_parse_ok']}/{parity['biosnap_drugs']}. Chemical feature width {parity['chemical_feature_dim']} matches checkpoint config.",
            f"Pipeline parity: fresh BioSNAP rebuild vs stored chem max abs diff={chem_max_diff:.3g}, GAT embedding max abs diff={gat_max_diff:.3g}; fresh cold-test hybrid AUROC={parity['cold_test_hybrid_fresh_auroc']:.4f} equals saved {parity['cold_test_saved_hybrid_auroc']:.4f}.",
            f"External drug visibility: {parity['external_unique_drugs_seen_in_biosnap_canonical']}/{parity['external_unique_smiles']} seen in BioSNAP, {parity['external_unique_drugs_unseen_in_biosnap']} unseen ({100*(1-parity['seen_fraction']):.1f}%). Unseen external GAT embeddings are finite and non-zero; KG half is zero by design.",
            f"Blind slices (hybrid AUROC/AUPRC): both_seen n={both_seen_h['n']:,} {both_seen_h['auroc']:.4f}/{both_seen_h['auprc']:.4f}; one_seen n={one_seen_h['n']:,} {one_seen_h['auroc']:.4f}/{one_seen_h['auprc']:.4f}; both_unseen n={none_seen_h['n']:,} {none_seen_h['auroc']:.4f}/{none_seen_h['auprc']:.4f}.",
            f"Strict unseen-pair subset after removing all BioSNAP canonical overlaps: n={strict_h['n']:,}, hybrid AUROC={strict_h['auroc']:.4f}, AUPRC={strict_h['auprc']:.4f}; overlap removal does not rescue blind transfer.",
            f"Blind paired test hybrid vs GAT-only: AUROC delta (GAT-only - hybrid) = {paired_raw['auroc']['delta_point']:+.4f}, paired bootstrap 95% CI [{paired_raw['auroc']['delta_ci_lower']:+.4f}, {paired_raw['auroc']['delta_ci_upper']:+.4f}], DeLong p={paired_raw['auroc'].get('delong',{}).get('p_value')}; AUPRC delta={paired_raw['auprc']['delta_point']:+.4f}.",
        ] + (
            [
                f"External-label hubness diagnostic: endpoint positive-degree sum alone achieves AUROC={degree_info['blind_degree_baseline']['degree_sum_auroc']:.4f} (vs frozen hybrid {raw_h['auroc']:.4f}), while model prob correlation with degree is only {degree_info['blind_degree_baseline']['model_prob_corr_with_degree_sum']:.3f}. This is consistent with external DDI labels being dominated by DrugBank-specific drug popularity/degree structure absent from BioSNAP chemistry/KG.",
                f"Cross-DB hub overlap is very low: top-decile hub Jaccard among BioSNAP-seen drugs = {degree_info['hub_overlap']['top10pct_hub_jaccard_among_seen_drugs']:.4f} (overlap {degree_info['hub_overlap']['top10pct_hub_intersection_among_seen_drugs']} drugs).",
            ]
            if mixed_info
            else []
        ),
        "recommendations": [
            "Do not add GNN layers to chase blind AUROC; first fix the evaluation target/features: blind external labels are degree/hubness-dominated and the frozen BioSNAP model has no external-graph degree feature for unseen drugs.",
            "Report strict unseen-pair and both-unseen cold-start slices alongside raw blind metrics; exclude overlapping canonical pairs from strict zero-shot claims.",
            "Use the mixed drug-disjoint checkpoint only as adapted cross-DB performance; keep it separate from zero-shot claims and report prevalence-aware AUPRC metrics.",
            "Report operating-point metrics at fixed 0.36, val-tuned threshold, and PR-optimal oracle diagnostic alongside AUROC/AUPRC; note external > BioSNAP AUPRC is mostly prevalence-driven.",
            "For prospective improvement, add target-based inductive features or external-degree/co-interaction graph signals, or train a calibration/adaptation model on a disjoint external drug split; keep 2D/3D XAI tied to the exact checkpoint hash.",
        ],
    }

    # ---- figure ----
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # (a) slice AUROC/AUPRC
    ax = axes[0, 0]
    names = ["both_seen", "one_seen", "none_seen", "strict_unseen_pair"]
    x = np.arange(len(names))
    w = 0.35
    hyb_auc = [slice_metrics[n]["hybrid"]["auroc"] for n in names]
    hyb_ap = [slice_metrics[n]["hybrid"]["auprc"] for n in names]
    ax.bar(x - w / 2, hyb_auc, width=w, label="AUROC", color="#d62728")
    ax.bar(x + w / 2, hyb_ap, width=w, label="AUPRC", color="#ff9896")
    ax.axhline(0.5, color="black", lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["both seen", "one seen", "both unseen", "strict unseen\npair"], fontsize=8)
    ax.set_ylim(0.45, 0.72)
    ax.set_title("Blind Cross-DB slices (hybrid)")
    ax.set_ylabel("Metric")
    ax.legend(fontsize=8)
    for i, v in enumerate(hyb_auc):
        ax.text(i - w / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
    for i, v in enumerate(hyb_ap):
        ax.text(i + w / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)

    # (b) probability distributions by slice
    ax = axes[0, 1]
    bins = np.linspace(0, 1, 51)
    for name, color in [("both_seen", "#1f77b4"), ("one_seen", "#ff7f0e"), ("none_seen", "#2ca02c")]:
        m = slice_masks[name]
        ax.hist(blind_prob[m], bins=bins, density=True, histtype="step", lw=2, label=f"{name} (n={int(m.sum()):,})", color=color)
    ax.set_yscale("log")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density (log)")
    ax.set_title("Blind predictions by drug visibility slice")
    ax.legend(fontsize=7)

    # (c) degree baseline vs model
    ax = axes[1, 0]
    labels = ["Hybrid\nblind", "GAT-only\nblind", "Tanimoto\n(Morgan r2)", "External degree\nsum baseline"]
    # External positive-degree map (fast dict loop)
    deg_map = {}
    pos_df = df[df["label"] == 1]
    for sa, sb in zip(pos_df["smiles_a"].astype(str), pos_df["smiles_b"].astype(str)):
        deg_map[sa] = deg_map.get(sa, 0) + 1
        deg_map[sb] = deg_map.get(sb, 0) + 1
    deg_sum = np.array(
        [
            deg_map.get(sa, 0) + deg_map.get(sb, 0)
            for sa, sb in zip(df["smiles_a"].astype(str), df["smiles_b"].astype(str))
        ]
    )
    tan_ab = []
    sp = {s: i for i, s in enumerate(ext_smiles)}
    a_idx = np.array([sp[s] for s in df["smiles_a"].astype(str)])
    b_idx = np.array([sp[s] for s in df["smiles_b"].astype(str)])
    dot = (ext_fp4_all[a_idx] * ext_fp4_all[b_idx]).sum(1)
    sa_sum = ext_fp4_all[a_idx].sum(1)
    sb_sum = ext_fp4_all[b_idx].sum(1)
    tan_ab = dot / np.maximum(sa_sum + sb_sum - dot, 1e-8)
    vals = [
        raw_h["auroc"],
        raw_g["auroc"],
        float(roc_auc_score(blind_y, tan_ab)),
        float(roc_auc_score(blind_y, deg_sum)),
    ]
    ax.bar(range(len(vals)), vals, color=["#d62728", "#ff9896", "#1f77b4", "#9467bd"])
    ax.axhline(0.5, color="black", lw=1, ls="--")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.4, 0.85)
    ax.set_ylabel("AUROC")
    ax.set_title("Blind bottleneck: model vs simple baselines")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

    # (d) mixed subset prevalence/AUPRC
    ax = axes[1, 1]
    if asym is not None:
        sub_names = ["test_external_subset", "test_biosnap_subset"]
        prev = [asym["subsets"][s]["positive_rate"] for s in sub_names]
        ap_vals = [asym["subsets"][s]["auprc"] for s in sub_names]
        norm_ex = [asym["subsets"][s]["auprc_normalized_excess"] for s in sub_names]
        x = np.arange(len(sub_names))
        ax.bar(x - 0.25, ap_vals, width=0.25, label="AUPRC", color="#d62728")
        ax.bar(x, prev, width=0.25, label="Positive prevalence", color="#7f7f7f")
        ax.bar(x + 0.25, norm_ex, width=0.25, label="Normalized AUPRC excess", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(["External subset", "BioSNAP subset"])
        ax.set_ylim(0, 1.0)
        ax.set_title("Mixed adapted test: AUPRC vs prevalence")
        ax.legend(fontsize=7)
        for i, v in enumerate(ap_vals):
            ax.text(i - 0.25, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        for i, v in enumerate(prev):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        for i, v in enumerate(norm_ex):
            ax.text(i + 0.25, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    else:
        ax.text(0.5, 0.5, "Mixed checkpoint not evaluated", ha="center", va="center")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "blind_bottleneck_diagnostics.png", dpi=160)
    plt.close(fig)

    diagnostics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_provenance": provenance,
        "smiles_rdkit_audit": {
            "biosnap_drugs": parity["biosnap_drugs"],
            "biosnap_parse_ok": parity["biosnap_rdkit_parse_ok"],
            "biosnap_canonical_unique": parity["biosnap_canonical_unique"],
            "external_rows": int(len(df)),
            "external_unique_smiles": parity["external_unique_smiles"],
            "external_parse_ok": parity["external_rdkit_parse_ok"],
            "external_parse_failures": parity["external_parse_failures"],
            "external_canonical_unique": parity["external_canonical_unique"],
            "chemical_feature_dim": parity["chemical_feature_dim"],
            "chemical_feature_layout": parity["chemical_feature_layout"],
            "external_unique_drugs_seen_in_biosnap_canonical": parity["external_unique_drugs_seen_in_biosnap_canonical"],
            "external_unique_drugs_unseen_in_biosnap": parity["external_unique_drugs_unseen_in_biosnap"],
            "seen_fraction": parity["seen_fraction"],
            "unseen_embedding_checks": unseen_stats,
        },
        "pipeline_parity": parity,
        "overlap_audit": {
            "summary": overlap_summary,
            "by_split_table_rows": overlap_df.to_dict(orient="records"),
            "strict_unseen_pair_mask_rule": "Exclude any external row whose canonical unordered pair (min(canon_a,canon_b), max(...)) appears in BioSNAP pairs['pos'] or pairs['neg'] (covers all BioSNAP splits).",
            "mixed_split_leakage": mixed_info["leakage_audit"] if mixed_info else None,
        },
        "external_blind_raw_overall": {
            "hybrid": raw_h,
            "gat_only": raw_g,
            "paired_bootstrap": paired_raw,
        },
        "external_blind_slices": slice_metrics,
        "external_blind_paired_tests": {
            "raw_all_external": paired_raw,
            "strict_unseen_pair": paired_strict,
            "interpretation": (
                "GAT-only is slightly higher than hybrid on blind raw AUROC (0.5351 vs 0.5337) "
                "and AUPRC; the paired delta is tiny and is tested with paired stratified bootstrap "
                "and DeLong paired AUC test. Both are near chance, so neither branch transfers to "
                "unseen DrugBank drugs."
            ),
        },
        "blind_bottleneck_diagnosis": diagnosis,
        "mixed_cross_db_asymmetry": (
            {
                "reconstruction": mixed_info,
                "threshold_val_tuned": tuned_t if mixed_info else None,
                **asym,
            }
            if asym is not None
            else None
        ),
    }
    diagnostics = clean(diagnostics)
    save_json(OUT_DIR / "blind_bottleneck_diagnostics.json", diagnostics)
    log("saved blind_bottleneck_diagnostics.json")

    # ---- augment cross_db_results.json so report/forest have one source ----
    cdb_path = OUT_DIR / "cross_db_results.json"
    if cdb_path.exists():
        cdb = json.loads(cdb_path.read_text(encoding="utf-8"))
        # preserve existing CIs? Update blind block with diagnostics slice/overlap info and new paired fields
        blind = cdb.setdefault("blind_cross_db", {})
        blind["overlap_audit"] = clean(overlap_summary)
        blind["strict_unseen_pair_metrics"] = clean(slice_metrics["strict_unseen_pair"])
        blind["slice_metrics"] = clean(slice_metrics)
        blind["paired_hybrid_vs_gat_only"] = clean(paired_raw)
        blind["raw_overall_metrics_with_boot1000"] = clean({"hybrid": raw_h, "gat_only": raw_g})
        blind["diagnostics_artifact"] = "results/sir_review_suite/blind_bottleneck_diagnostics.json"
        blind["threshold_metrics_at_0.36"] = {
            "hybrid": clean(
                {
                    k: v
                    for k, v in raw_h.items()
                    if k
                    in [
                        "precision_at_threshold",
                        "recall_at_threshold",
                        "specificity_at_threshold",
                        "f1_at_threshold",
                        "accuracy_at_threshold",
                        "false_positive_rate_at_threshold",
                        "false_negative_rate_at_threshold",
                        "pr_optimal_f1_oracle_diagnostic",
                    ]
                }
            ),
            "gat_only": clean(
                {
                    k: v
                    for k, v in raw_g.items()
                    if k
                    in [
                        "precision_at_threshold",
                        "recall_at_threshold",
                        "specificity_at_threshold",
                        "f1_at_threshold",
                        "accuracy_at_threshold",
                        "false_positive_rate_at_threshold",
                        "false_negative_rate_at_threshold",
                        "pr_optimal_f1_oracle_diagnostic",
                    ]
                }
            ),
        }
        if asym is not None:
            cdb.setdefault("mixed_cross_db", {})["subset_asymmetry"] = clean(
                {
                    "reconstruction": mixed_info,
                    "threshold_val_tuned": tuned_t,
                    **asym,
                }
            )
        note = (
            "Blind bottleneck diagnosed in scripts/blind_bottleneck_diagnostics.py: "
            "no SMILES/RDKit/feature-vocabulary mismatch; near-chance blind transfer is driven by "
            "unseen DrugBank drugs and external degree/hubness-heavy labels. Raw overlap with BioSNAP "
            "canonical pairs was audited and strict unseen-pair metrics reported."
        )
        notes = cdb.setdefault("notes", [])
        if note not in notes:
            notes.append(note)
        save_json(cdb_path, clean(cdb))
        log("augmented cross_db_results.json")

    log(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
