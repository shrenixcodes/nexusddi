"""Distribution-shift, overlap, split-protocol, and calibration audit for NEXUSDDI.

Usage:
    python scripts/audit_shift_and_splits.py \
        --multisource-dir data/processed/multisource \
        --output-dir results/shift_audit \
        --splits-dir data/splits

Outputs (all real, never fabricated):
    overlap_report.json             exact pair/drug overlap + dedup accounting
    distribution_shift.json         degree / has_smiles / targets-enzymes missingness
                                    distributions and statistical tests
    domain_classifier.json          lightweight source-domain classifiers (CV metrics)
    split_manifests.json            random / 96-drug cold-start / leave-one-source-out
    <splits_dir>/*.parquet          canonical pair manifests + hard-negative eval sets
    frozen_eval_and_calibration.json
                                    frozen model metrics (AUROC/AUPRC/F1, bootstrap 95% CIs)
                                    at 0.36 vs Platt/temperature-calibrated thresholds
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.suite_common import (
    CKPT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    SplitBundle,
    all_predictions_for_embedding,
    compute_encoder_parts,
    device,
    get_embeddings_for_mode,
    load_models_from_checkpoint,
)
from utils.calibration import (
    apply_platt,
    apply_temperature,
    binary_metrics,
    fit_platt,
    fit_temperature,
    logit_from_prob,
    raw_threshold_equivalent,
)
from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.pair_utils import canonical_pair, positive_degrees, sample_degree_matched_hard_negatives
from utils.splits import (
    cold_start_split_drugs,
    leave_one_source_out_splits,
    split_pairs_by_cold_drugs,
    split_pairs_random,
)

DEFAULTS = {
    "multisource_dir": str(ROOT / "data" / "processed" / "multisource"),
    "output_dir": str(ROOT / "results" / "shift_audit"),
    "splits_dir": str(ROOT / "data" / "splits"),
    "checkpoint": str(CKPT_DIR / "model.pt"),
    "blind_npz": str(ROOT / "results" / "sir_review_suite" / "cross_db_blind_probs.npz"),
    "external_csv": str(ROOT / "data" / "external_ddi.csv"),
    "bootstrap": 500,
    "seed": 0,
    "cold_drugs": 96,
    "hard_negative_cap": 20000,
    "frozen_loso_cap": 3000,
    "random_eval_cap": 20000,
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _dist_summary(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    q = np.percentile(v, [10, 25, 50, 75, 90, 95, 99])
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "p10": float(q[0]),
        "p25": float(q[1]),
        "median": float(q[2]),
        "p75": float(q[3]),
        "p90": float(q[4]),
        "p95": float(q[5]),
        "p99": float(q[6]),
        "max": float(v.max()),
    }


def _chi_square_missing(a_success: int, a_total: int, b_success: int, b_total: int) -> dict[str, Any]:
    a_fail = a_total - a_success
    b_fail = b_total - b_success
    table = np.array([[a_success, a_fail], [b_success, b_fail]], dtype=np.int64)
    if a_total == 0 or b_total == 0 or table.sum(axis=0).min() == 0 or table.sum(axis=1).min() == 0:
        return {
            "a_rate": float(a_success / a_total) if a_total else None,
            "b_rate": float(b_success / b_total) if b_total else None,
            "test": "chi2_contingency",
            "statistic": None,
            "p_value": None,
            "rate_difference_a_minus_b": None,
            "note": "degenerate table",
        }
    chi2, p, _dof, _exp = stats.chi2_contingency(table, correction=False)
    return {
        "a_rate": float(a_success / a_total),
        "b_rate": float(b_success / b_total),
        "rate_difference_a_minus_b": float(a_success / a_total - b_success / b_total),
        "test": "chi2_contingency(correction=False)",
        "statistic": float(chi2),
        "p_value": float(p),
        "table_[[a_success,a_fail],[b_success,b_fail]]": table.tolist(),
    }


def _build_degree_tables(edges: pd.DataFrame, drugs: pd.DataFrame) -> dict[str, dict[int, int]]:
    n = len(drugs)
    deg_all = np.zeros(n, dtype=np.int64)
    deg_bio_pos = np.zeros(n, dtype=np.int64)
    deg_men = np.zeros(n, dtype=np.int64)
    deg_db = np.zeros(n, dtype=np.int64)
    pos = edges[edges["label"] == 1]
    a = pos["id1"].to_numpy(dtype=np.int64)
    b = pos["id2"].to_numpy(dtype=np.int64)
    np.add.at(deg_all, a, 1)
    np.add.at(deg_all, b, 1)
    bm = (edges["source_biosnap"].to_numpy() == 1) & (edges["biosnap_label"].to_numpy() == 1)
    a = edges.loc[bm, "id1"].to_numpy(dtype=np.int64)
    b = edges.loc[bm, "id2"].to_numpy(dtype=np.int64)
    np.add.at(deg_bio_pos, a, 1)
    np.add.at(deg_bio_pos, b, 1)
    mm = edges["source_mendeley"].to_numpy() == 1
    a = edges.loc[mm, "id1"].to_numpy(dtype=np.int64)
    b = edges.loc[mm, "id2"].to_numpy(dtype=np.int64)
    np.add.at(deg_men, a, 1)
    np.add.at(deg_men, b, 1)
    dm = edges["source_drugbank"].to_numpy() == 1
    a = edges.loc[dm, "id1"].to_numpy(dtype=np.int64)
    b = edges.loc[dm, "id2"].to_numpy(dtype=np.int64)
    np.add.at(deg_db, a, 1)
    np.add.at(deg_db, b, 1)
    return {
        "all_positive": {i: int(v) for i, v in enumerate(deg_all)},
        "biosnap_positive": {i: int(v) for i, v in enumerate(deg_bio_pos)},
        "mendeley_positive": {i: int(v) for i, v in enumerate(deg_men)},
        "drugbank_positive": {i: int(v) for i, v in enumerate(deg_db)},
    }


# ---------------------------------------------------------------------------
# 1. Overlap report
# ---------------------------------------------------------------------------
def build_overlap_report(
    summary: dict[str, Any],
    drugs: pd.DataFrame,
    edges: pd.DataFrame,
    blind_pairs: pd.DataFrame | None = None,
) -> dict[str, Any]:
    blind_label_agreement: dict[str, Any] = {}
    if blind_pairs is not None and len(blind_pairs) and "both_mapped" in blind_pairs.columns:
        mapped = blind_pairs[blind_pairs["both_mapped"].astype(bool)].copy()
        if len(mapped):
            mapped["u"] = mapped[["id1_unified", "id2_unified"]].min(axis=1).astype("int64")
            mapped["v"] = mapped[["id1_unified", "id2_unified"]].max(axis=1).astype("int64")
            edge_pairs = edges[["id1", "id2", "label", "biosnap_label", "source_biosnap"]].copy()
            edge_pairs["u"] = edge_pairs[["id1", "id2"]].min(axis=1).astype("int64")
            edge_pairs["v"] = edge_pairs[["id1", "id2"]].max(axis=1).astype("int64")
            merged = mapped[["u", "v", "label"]].merge(
                edge_pairs.drop_duplicates(["u", "v"]),
                on=["u", "v"],
                how="inner",
                suffixes=("_blind", "_dataset"),
            )
            if len(merged):
                yb = merged["label_blind"].astype(int)
                yd = merged["label_dataset"].astype(int)
                bio = merged["source_biosnap"].astype(bool)
                bio_y = pd.to_numeric(merged["biosnap_label"], errors="coerce")
                bio_match = bio & bio_y.notna()
                yb_bio = merged.loc[bio_match, "label_blind"].astype(int)
                ybio = bio_y[bio_match].astype(int)
                blind_label_agreement = {
                    "note": (
                        "Exact pair match on unified indices (mapped blind rows only); unified label uses positive-wins "
                        "aggregation across sources, biosnap_label preserves the original BioSNAP label."
                    ),
                    "blind_all_mapped_vs_unified_edges": {
                        "n_overlap": int(len(merged)),
                        "same_label": int((yb == yd).sum()),
                        "conflicts": int((yb != yd).sum()),
                        "blinded_positive_dataset_negative": int(((yb == 1) & (yd == 0)).sum()),
                        "blinded_negative_dataset_positive": int(((yb == 0) & (yd == 1)).sum()),
                    },
                    "blind_all_mapped_vs_biosnap_all": {
                        "n_overlap": int(len(yb_bio)),
                        "same_label": int((yb_bio == ybio).sum()),
                        "conflicts": int((yb_bio != ybio).sum()),
                        "blinded_positive_biosnap_negative": int(((yb_bio == 1) & (ybio == 0)).sum()),
                        "blinded_negative_biosnap_positive": int(((yb_bio == 0) & (ybio == 1)).sum()),
                    },
                }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_files": summary.get("inputs", {}),
        "identity_bridge": summary.get("identity_bridge", {}),
        "dedup_and_filter": summary.get("dedup_and_filter_stats", {}),
        "counts": summary.get("counts", {}),
        "drug_membership_counts": summary.get("drug_membership_counts", {}),
        "exact_pair_overlap": summary.get("overlap", {}).get("pairs_canonical_smiles", {}),
        "unified_index_pair_overlap": summary.get("overlap", {}).get("pairs_unified_index", {}),
        "exact_drug_overlap": summary.get("overlap", {}).get("drugs", {}),
        "blind_mapping": summary.get("blind_stats", {}),
        "blind_label_agreement": blind_label_agreement,
        "definitions": {
            "pair_identity": "undirected (min(id1,id2), max(id1,id2)); for cross-source SMILES sets: canonical RDKit SMILES unordered pair",
            "drug_identity": "RDKit canonical SMILES when comparing across source ID namespaces; unified index otherwise",
            "blind_coverage_caveat": (
                "Blind rows map onto unified structures only where canonical SMILES overlap the resolved "
                "BioSNAP/DrugBank/Mendeley structure map; unresolved structures cannot participate in ID overlap."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 2. Distribution shift + domain classifier
# ---------------------------------------------------------------------------
def build_distribution_shift(
    drugs: pd.DataFrame,
    edges: pd.DataFrame,
    blind_pairs: pd.DataFrame,
    deg_tables: dict[str, dict[int, int]],
) -> dict[str, Any]:
    n = len(drugs)
    has_smiles = drugs["has_smiles"].astype(bool).to_numpy()
    has_targets = drugs["has_targets"].astype(bool).to_numpy()
    has_enzymes = drugs["has_enzymes"].astype(bool).to_numpy()
    has_desc = drugs["has_description"].astype(bool).to_numpy()
    in_bio = drugs["in_biosnap"].astype(bool).to_numpy()
    in_men = drugs["in_mendeley"].astype(bool).to_numpy()
    in_db = drugs["in_drugbank"].astype(bool).to_numpy()
    deg_all = np.array([deg_tables["all_positive"].get(i, 0) for i in range(n)], dtype=np.int64)
    deg_bio = np.array([deg_tables["biosnap_positive"].get(i, 0) for i in range(n)], dtype=np.int64)
    deg_men = np.array([deg_tables["mendeley_positive"].get(i, 0) for i in range(n)], dtype=np.int64)
    deg_db = np.array([deg_tables["drugbank_positive"].get(i, 0) for i in range(n)], dtype=np.int64)

    # Blind anonymous drugs by canonical SMILES.
    bp = blind_pairs
    valid_blind = bp["valid_smiles"].astype(bool)
    blind_smiles = set()
    for col in ("smiles_a_canonical", "smiles_b_canonical"):
        vals = bp.loc[valid_blind, col].astype(str)
        blind_smiles |= {v for v in vals if v}
    blind_canon_to_idx = {
        str(r.canonical_smiles): int(r.unified_index)
        for r in drugs[drugs["has_smiles"].astype(bool)].itertuples(index=False)
        if str(r.canonical_smiles)
    }
    blind_mapped_idx = sorted({blind_canon_to_idx[s] for s in blind_smiles if s in blind_canon_to_idx})
    # Blind in-source positive degrees.
    blind_pos = bp.loc[valid_blind & (bp["label"].astype(int) == 1)]
    blind_deg: dict[str, int] = {}
    for a, b in zip(blind_pos["smiles_a_canonical"].astype(str), blind_pos["smiles_b_canonical"].astype(str)):
        blind_deg[a] = blind_deg.get(a, 0) + 1
        blind_deg[b] = blind_deg.get(b, 0) + 1
    blind_deg_vals = np.array([blind_deg.get(s, 0) for s in sorted(blind_smiles)], dtype=np.int64)

    source_arrays = {
        "biosnap": {
            "drugs": drugs[in_bio],
            "degree_source_positive": deg_bio[in_bio],
            "degree_unified_positive": deg_all[in_bio],
            "mask": in_bio,
        },
        "mendeley": {
            "drugs": drugs[in_men],
            "degree_source_positive": deg_men[in_men],
            "degree_unified_positive": deg_all[in_men],
            "mask": in_men,
        },
        "drugbank": {
            "drugs": drugs[in_db],
            "degree_source_positive": deg_db[in_db],
            "degree_unified_positive": deg_all[in_db],
            "mask": in_db,
        },
    }
    per_source: dict[str, Any] = {}
    for name, obj in source_arrays.items():
        mask = obj["mask"]
        dsrc = np.asarray(obj["degree_source_positive"], dtype=np.float64)
        dun = np.asarray(obj["degree_unified_positive"], dtype=np.float64)
        sub = obj["drugs"]
        per_source[name] = {
            "n_drugs": int(mask.sum()),
            "n_drugs_with_smiles": int(has_smiles[mask].sum()),
            "smiles_coverage": float(has_smiles[mask].mean()) if mask.any() else 0.0,
            "n_with_targets": int(has_targets[mask].sum()),
            "targets_present_rate": float(has_targets[mask].mean()) if mask.any() else 0.0,
            "targets_missing_rate": float(1.0 - has_targets[mask].mean()) if mask.any() else 0.0,
            "n_with_enzymes": int(has_enzymes[mask].sum()),
            "enzymes_present_rate": float(has_enzymes[mask].mean()) if mask.any() else 0.0,
            "enzymes_missing_rate": float(1.0 - has_enzymes[mask].mean()) if mask.any() else 0.0,
            "n_with_description": int(has_desc[mask].sum()),
            "description_present_rate": float(has_desc[mask].mean()) if mask.any() else 0.0,
            "drug_type_counts": {
                str(k): int(v) for k, v in sub["drugbank_type"].fillna("").replace("", "unknown").value_counts().items()
            },
            "degree_in_source_positive": _dist_summary(dsrc),
            "degree_in_unified_positive": _dist_summary(dun),
            "all_degree": _dist_summary(deg_all[mask].astype(np.float64)),
        }
    per_source["blind"] = {
        "n_drugs_valid_smiles": int(len(blind_smiles)),
        "n_drugs_mapped_to_unified": int(len(blind_mapped_idx)),
        "smiles_coverage_by_construction": 1.0,
        "degree_in_blind_positive": _dist_summary(blind_deg_vals.astype(np.float64)),
        "degree_in_unified_positive_for_mapped": _dist_summary(deg_all[blind_mapped_idx].astype(np.float64)) if blind_mapped_idx else {"n": 0},
        "targets_present_rate_for_mapped": float(has_targets[blind_mapped_idx].mean()) if blind_mapped_idx else None,
        "targets_missing_rate_for_mapped": float(1.0 - has_targets[blind_mapped_idx].mean()) if blind_mapped_idx else None,
        "enzymes_present_rate_for_mapped": float(has_enzymes[blind_mapped_idx].mean()) if blind_mapped_idx else None,
        "enzymes_missing_rate_for_mapped": float(1.0 - has_enzymes[blind_mapped_idx].mean()) if blind_mapped_idx else None,
        "has_smiles_coverage_for_mapped": float(has_smiles[blind_mapped_idx].mean()) if blind_mapped_idx else None,
    }

    # Statistical comparisons vs BioSNAP
    bio_mask = in_bio
    tests: dict[str, Any] = {}
    for name, mask, dsrc in [
        ("mendeley_vs_biosnap", in_men, deg_men),
        ("drugbank_vs_biosnap", in_db, deg_db),
    ]:
        b_deg = deg_bio[bio_mask].astype(np.float64)
        o_deg = dsrc[mask].astype(np.float64)
        ks = stats.ks_2samp(b_deg, o_deg) if len(b_deg) and len(o_deg) else None
        mw = stats.mannwhitneyu(b_deg, o_deg, alternative="two-sided") if len(b_deg) and len(o_deg) else None
        tests[name] = {
            "degree_ks_2samp": {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)} if ks else None,
            "degree_mannwhitneyu": {"statistic": float(mw.statistic), "p_value": float(mw.pvalue)} if mw else None,
            "has_smiles_chi2": _chi_square_missing(
                int(has_smiles[mask].sum()), int(mask.sum()), int(has_smiles[bio_mask].sum()), int(bio_mask.sum())
            ),
            "has_targets_chi2": _chi_square_missing(
                int(has_targets[mask].sum()), int(mask.sum()), int(has_targets[bio_mask].sum()), int(bio_mask.sum())
            ),
            "has_enzymes_chi2": _chi_square_missing(
                int(has_enzymes[mask].sum()), int(mask.sum()), int(has_enzymes[bio_mask].sum()), int(bio_mask.sum())
            ),
        }
    b_blind_deg = deg_bio[bio_mask].astype(np.float64)
    if len(blind_mapped_idx):
        bd_un = deg_all[blind_mapped_idx].astype(np.float64)
        ks_b = stats.ks_2samp(b_blind_deg, bd_un)
        tests["blind_mapped_vs_biosnap"] = {
            "degree_ks_2samp_on_unified_degree": {"statistic": float(ks_b.statistic), "p_value": float(ks_b.pvalue)},
            "has_targets_chi2": _chi_square_missing(
                int(has_targets[blind_mapped_idx].sum()), len(blind_mapped_idx),
                int(has_targets[bio_mask].sum()), int(bio_mask.sum()),
            ),
            "has_enzymes_chi2": _chi_square_missing(
                int(has_enzymes[blind_mapped_idx].sum()), len(blind_mapped_idx),
                int(has_enzymes[bio_mask].sum()), int(bio_mask.sum()),
            ),
            "has_smiles_chi2": _chi_square_missing(
                int(has_smiles[blind_mapped_idx].sum()), len(blind_mapped_idx),
                int(has_smiles[bio_mask].sum()), int(bio_mask.sum()),
            ),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "definitions": {
            "degree_in_source_positive": "number of positive interaction pairs involving the drug within that source",
            "degree_in_unified_positive": "number of unique unified-edge positive pairs involving the drug across all sources",
            "blind_degree_in_blind_positive": "positive-pair degree computed on blind canonical SMILES",
        },
        "per_source_drug_level": per_source,
        "statistical_tests_vs_biosnap": tests,
    }


def _domain_clf(X: np.ndarray, y: np.ndarray, feature_names: list[str], seed: int) -> dict[str, Any]:
    if len(np.unique(y)) < 2 or len(y) < 20:
        return {"n": int(len(y)), "status": "single_class_or_too_small"}
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    pred = (prob >= 0.5).astype(int)
    clf.fit(X, y)
    coefs = clf.named_steps["logisticregression"].coef_[0]
    return {
        "n": int(len(y)),
        "class_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "cv_folds": 5,
        "cv_auroc": float(roc_auc_score(y, prob)),
        "cv_auprc": float(average_precision_score(y, prob)),
        "cv_accuracy": float(accuracy_score(y, pred)),
        "cv_f1": float(f1_score(y, pred, zero_division=0)),
        "cv_precision": float(precision_score(y, pred, zero_division=0)),
        "cv_recall": float(recall_score(y, pred, zero_division=0)),
        "feature_coefficients_standardized": {
            str(nm): float(c) for nm, c in sorted(zip(feature_names, coefs), key=lambda t: -abs(t[1]))
        },
        "feature_names": list(feature_names),
        "model": "StandardScaler+LogisticRegression(class_weight=balanced)",
        "caveat": "Pair-level CV splits are not drug-grouped; shared drugs make pair-level separation optimistic and quantify distribution difference rather than generalization.",
    }


def build_domain_classifier(
    drugs: pd.DataFrame,
    edges: pd.DataFrame,
    blind_pairs: pd.DataFrame,
    deg_tables: dict[str, dict[int, int]],
    seed: int,
) -> dict[str, Any]:
    n = len(drugs)
    deg_all = np.array([deg_tables["all_positive"].get(i, 0) for i in range(n)], dtype=np.float64)
    has_smiles = drugs["has_smiles"].astype(bool).to_numpy(dtype=np.float64)
    has_targets = drugs["has_targets"].astype(bool).to_numpy(dtype=np.float64)
    has_enzymes = drugs["has_enzymes"].astype(bool).to_numpy(dtype=np.float64)
    has_desc = drugs["has_description"].astype(bool).to_numpy(dtype=np.float64)
    is_small = (drugs["drugbank_type"].astype(str).str.lower() == "small molecule").to_numpy(dtype=np.float64)
    is_biotech = (drugs["drugbank_type"].astype(str).str.lower() == "biotech").to_numpy(dtype=np.float64)
    X_drug = np.column_stack(
        [np.log1p(deg_all), has_smiles, has_targets, has_enzymes, has_desc, is_small, is_biotech]
    )
    fnames = [
        "log1p_unified_positive_degree", "has_smiles", "has_targets", "has_enzymes",
        "has_description", "is_small_molecule", "is_biotech",
    ]
    in_bio = drugs["in_biosnap"].astype(bool).to_numpy()
    in_men = drugs["in_mendeley"].astype(bool).to_numpy()
    in_db = drugs["in_drugbank"].astype(bool).to_numpy()
    results: dict[str, Any] = {}
    other = in_db | in_men
    for name, src_mask in [("drugbank_vs_biosnap", in_db), ("mendeley_vs_biosnap", in_men), ("biosnap_vs_other_db", other)]:
        # Compare disjoint membership groups so drugs that bridge identities
        # across BioSNAP and DrugBank do not leak into both classes.
        m = in_bio ^ src_mask
        y = src_mask[m].astype(int)
        results[name] = _domain_clf(X_drug[m], y, fnames, seed)

    # Pair-level classifier: BioSNAP positive pairs vs DrugBank positive pairs etc.
    pos_edges = edges[edges["label"] == 1]
    bio_pos = pos_edges[(pos_edges["source_biosnap"] == 1) & (pos_edges["biosnap_label"] == 1)]
    db_pos = pos_edges[pos_edges["source_drugbank"] == 1]
    men_pos = pos_edges[pos_edges["source_mendeley"] == 1]
    rng = np.random.default_rng(seed)

    def _sample_pairs(df: pd.DataFrame, cap: int) -> pd.DataFrame:
        if len(df) <= cap:
            return df
        idx = rng.choice(len(df), size=cap, replace=False)
        return df.iloc[np.sort(idx)]

    pair_feature_names = [
        "min_log1p_degree", "max_log1p_degree", "mean_has_smiles",
        "min_has_targets", "max_has_targets", "min_has_enzymes", "max_has_enzymes",
    ]
    def _pair_X(df: pd.DataFrame) -> np.ndarray:
        a = df["id1"].to_numpy(dtype=np.int64)
        b = df["id2"].to_numpy(dtype=np.int64)
        da, db = np.log1p(deg_all[a]), np.log1p(deg_all[b])
        return np.column_stack(
            [
                np.minimum(da, db), np.maximum(da, db),
                0.5 * (has_smiles[a] + has_smiles[b]),
                np.minimum(has_targets[a], has_targets[b]), np.maximum(has_targets[a], has_targets[b]),
                np.minimum(has_enzymes[a], has_enzymes[b]), np.maximum(has_enzymes[a], has_enzymes[b]),
            ]
        )

    for name, src_df in [("pair_drugbank_vs_biosnap", db_pos), ("pair_mendeley_vs_biosnap", men_pos)]:
        cap = 30000
        p_bio = _sample_pairs(bio_pos, cap)
        p_other = _sample_pairs(src_df, cap)
        X = np.vstack([_pair_X(p_bio), _pair_X(p_other)])
        y = np.concatenate([np.zeros(len(p_bio), dtype=int), np.ones(len(p_other), dtype=int)])
        results[name] = _domain_clf(X, y, pair_feature_names, seed)

    # Blind mapped positives vs BioSNAP positives pair-level
    bp = blind_pairs
    mapped_pos = bp[bp["both_mapped"].astype(bool) & (bp["label"].astype(int) == 1)]
    if len(mapped_pos):
        df_blind = pd.DataFrame({
            "id1": mapped_pos["id1_unified"].astype(int),
            "id2": mapped_pos["id2_unified"].astype(int),
        })
        p_bio = _sample_pairs(bio_pos, 30000)
        p_bl = _sample_pairs(df_blind, 30000)
        X = np.vstack([_pair_X(p_bio), _pair_X(p_bl)])
        y = np.concatenate([np.zeros(len(p_bio), dtype=int), np.ones(len(p_bl), dtype=int)])
        results["pair_blind_mapped_positive_vs_biosnap_positive"] = _domain_clf(
            X, y, pair_feature_names, seed
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "StandardScaler+LogisticRegression(class_weight=balanced), 5-fold stratified CV",
        "drug_level_classifiers": {
            k: v for k, v in results.items() if not k.startswith("pair_")
        },
        "pair_level_classifiers": {
            k: v for k, v in results.items() if k.startswith("pair_")
        },
        "interpretation": (
            "Source classification AUC substantially above 0.5 is evidence of covariate/distribution shift "
            "between BioSNAP and external DDI sources across degree, structure availability, and "
            "target/enzyme missingness features."
        ),
    }


# ---------------------------------------------------------------------------
# 3. Split manifests
# ---------------------------------------------------------------------------
def _save_split_and_hard_negatives(
    split_df: pd.DataFrame,
    *,
    name: str,
    splits_dir: Path,
    all_nodes: np.ndarray,
    drugs: pd.DataFrame,
    edges_for_exclusion_pos: set[tuple[int, int]],
    degree_map: dict[int, int],
    cap: int,
    seed: int,
    eval_split: str = "test",
    eligible_nodes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Save canonical split manifest + sampled degree-matched hard negatives."""
    split_path = splits_dir / f"{name}.parquet"
    split_df.to_parquet(split_path, index=False)
    test_pos = split_df[(split_df["split"] == eval_split) & (split_df["label"] == 1)]
    n_test_pos_total = int(len(test_pos))
    rng = np.random.default_rng(seed + (sum(ord(c) for c in name) % 10000))
    if n_test_pos_total > cap:
        idx = rng.choice(n_test_pos_total, size=cap, replace=False)
        test_pos_sample = test_pos.iloc[np.sort(idx)]
    else:
        test_pos_sample = test_pos
    pos_pairs = [(int(a), int(b)) for a, b in zip(test_pos_sample["id1"], test_pos_sample["id2"])]
    nodes_pool = eligible_nodes if eligible_nodes is not None else all_nodes
    negs, neg_stats = sample_degree_matched_hard_negatives(
        pos_pairs,
        nodes_pool,
        degree_map=degree_map,
        exclude_pairs=edges_for_exclusion_pos,
        ratio=1.0,
        seed=seed,
    )
    neg_df = pd.DataFrame(negs, columns=["id1", "id2"])
    if len(neg_df):
        neg_df["label"] = 0
        neg_df["split"] = eval_split
        neg_df["sources"] = "hard_negative"
        neg_df["is_hard_negative"] = True
    else:
        neg_df = pd.DataFrame(columns=["id1", "id2", "label", "split", "sources", "is_hard_negative"])
    pos_out = test_pos_sample.copy()
    pos_out["is_hard_negative"] = False
    pos_out = pos_out[["id1", "id2", "label", "split", "sources", "is_hard_negative"]]
    eval_df = pd.concat([pos_out, neg_df], ignore_index=True)
    # Attach canonical SMILES for downstream frozen zero-shot audit.
    smi_map = {
        int(r.unified_index): str(r.canonical_smiles)
        for r in drugs.itertuples(index=False)
        if str(r.canonical_smiles)
    }
    eval_df["smiles_a"] = eval_df["id1"].map(smi_map).fillna("")
    eval_df["smiles_b"] = eval_df["id2"].map(smi_map).fillna("")
    eval_path = splits_dir / f"{name}_hard_negative_eval.parquet"
    eval_df.to_parquet(eval_path, index=False)
    split_counts = {
        str(k): {
            "n": int(len(g)),
            "n_positive": int((g["label"] == 1).sum()),
            "n_negative": int((g["label"] == 0).sum()),
        }
        for k, g in split_df.groupby("split")
    }
    return {
        "name": name,
        "split_file": str(split_path),
        "split_sha256": _sha256(split_path),
        "n_rows": int(len(split_df)),
        "split_counts": split_counts,
        "eval_split": eval_split,
        "hard_negative_eval_file": str(eval_path),
        "hard_negative_eval_sha256": _sha256(eval_path),
        "n_test_positive_total": n_test_pos_total,
        "n_test_positive_sampled": int(len(pos_out)),
        "hard_negative_sampling": neg_stats,
        "n_hard_negatives_generated": int(len(neg_df)),
        "n_eval_rows_total": int(len(eval_df)),
    }


def build_splits(
    edges: pd.DataFrame,
    drugs: pd.DataFrame,
    *,
    splits_dir: Path,
    seed: int,
    cold_drugs: int,
    hard_negative_cap: int,
) -> dict[str, Any]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    n_drugs = len(drugs)
    all_nodes = np.arange(n_drugs, dtype=np.int64)
    pos_edges = edges[edges["label"] == 1]
    degree_map_all = positive_degrees(
        zip(pos_edges["id1"].to_numpy(dtype=np.int64), pos_edges["id2"].to_numpy(dtype=np.int64))
    )
    pos_pairs_all = {
        (int(a), int(b)) for a, b in zip(pos_edges["id1"].to_numpy(dtype=np.int64), pos_edges["id2"].to_numpy(dtype=np.int64))
    }
    manifests: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(), "splits": {}}

    # Random pair-level split stratified by unified label.
    random_df = split_pairs_random(edges, fracs=(0.8, 0.1, 0.1), seed=seed, stratify_col="label")
    manifests["splits"]["random"] = _save_split_and_hard_negatives(
        random_df,
        name="random_split",
        splits_dir=splits_dir,
        all_nodes=all_nodes,
        drugs=drugs,
        edges_for_exclusion_pos=pos_pairs_all,
        degree_map=degree_map_all,
        cap=hard_negative_cap,
        seed=seed,
    )
    manifests["splits"]["random"]["seed"] = seed
    manifests["splits"]["random"]["stratified_by"] = "label"
    manifests["splits"]["random"]["fracs"] = {"train": 0.8, "val": 0.1, "test": 0.1}

    # 96-drug cold-start split on unified drugs.
    cold_info = cold_start_split_drugs(all_nodes.tolist(), n_cold=cold_drugs, val_frac=0.25, seed=seed)
    all_cold = cold_info["cold_drugs"]
    val_cold = cold_info["val_cold_drugs"]
    test_cold = cold_info["test_cold_drugs"]
    cold_df = split_pairs_by_cold_drugs(edges, "id1", "id2", val_cold, test_cold)
    # Keep original unified label; cold pair assignment is by cold drug membership.
    manifests["splits"]["cold_start_96"] = _save_split_and_hard_negatives(
        cold_df,
        name="cold_start_96",
        splits_dir=splits_dir,
        all_nodes=all_nodes,
        drugs=drugs,
        edges_for_exclusion_pos=pos_pairs_all,
        degree_map=degree_map_all,
        cap=hard_negative_cap,
        seed=seed,
    )
    manifests["splits"]["cold_start_96"].update(
        {
            "seed": seed,
            "n_cold_requested": int(cold_drugs),
            "n_cold_actual": int(len(all_cold)),
            "n_val_cold": int(len(val_cold)),
            "n_test_cold": int(len(test_cold)),
            "val_cold_drugs": sorted(int(x) for x in val_cold),
            "test_cold_drugs": sorted(int(x) for x in test_cold),
            "all_cold_drugs": sorted(int(x) for x in all_cold),
            "cold_drug_ids_sample": [
                str(drugs.loc[drugs["unified_index"] == i, "drug_id"].iloc[0]) for i in sorted(all_cold)[:10]
            ],
        }
    )

    # Leave-one-source-out splits.
    loso = leave_one_source_out_splits(edges, sources_col="sources")
    for src in sorted(loso.keys()):
        obj = loso[src]
        train = obj["train"].copy()
        test = obj["test"].copy()
        train["split"] = "train"
        test["split"] = "test"
        combined = pd.concat([train, test], ignore_index=True, sort=False)
        # Source-degree map for degree-matched hard negatives: positive degrees
        # computed from the held-out source's positive test pairs.
        src_edges = combined[(combined["split"] == "test") & (combined["label"] == 1)]
        src_deg = positive_degrees(
            zip(src_edges["id1"].to_numpy(dtype=np.int64), src_edges["id2"].to_numpy(dtype=np.int64))
        )
        # Eligibility for zero-shot frozen scoring: nodes with canonical smiles.
        eligible_nodes = drugs.loc[drugs["has_smiles"].astype(bool), "unified_index"].to_numpy(dtype=np.int64)
        info = _save_split_and_hard_negatives(
            combined,
            name=f"loso_{src}",
            splits_dir=splits_dir,
            all_nodes=all_nodes,
            drugs=drugs,
            edges_for_exclusion_pos=pos_pairs_all,
            degree_map=src_deg,
            cap=hard_negative_cap,
            seed=seed,
            eligible_nodes=eligible_nodes,
        )
        info.update(
            {
                "held_out_source": src,
                "seed": seed,
                "meta": obj["meta"],
            }
        )
        manifests["splits"][f"leave_one_source_out_{src}"] = info

    manifest_path = splits_dir / "split_manifests.json"
    _save_json(manifest_path, manifests)
    manifests["manifest_file"] = str(manifest_path)
    manifests["manifest_sha256"] = _sha256(manifest_path)
    return manifests


# ---------------------------------------------------------------------------
# 4. Frozen model evaluation + calibration
# ---------------------------------------------------------------------------
def _bootstrap_multi(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Stratified bootstrap CIs for AUROC/AUPRC and F1/precision/recall at thresholds."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0 or n_boot <= 0:
        return {"n_boot": max(0, int(n_boot)), "status": "single_class_or_disabled"}
    point: dict[str, Any] = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }
    preds = {}
    for name, t in thresholds.items():
        pred = (p >= float(t)).astype(np.int64)
        preds[name] = pred
        point[f"f1@{name}"] = float(f1_score(y, pred, zero_division=0))
        point[f"precision@{name}"] = float(precision_score(y, pred, zero_division=0))
        point[f"recall@{name}"] = float(recall_score(y, pred, zero_division=0))
        point[f"accuracy@{name}"] = float(accuracy_score(y, pred))
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(int(n_boot)):
        idx = np.concatenate(
            [rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)]
        )
        yb, pb = y[idx], p[idx]
        vals["auroc"].append(float(roc_auc_score(yb, pb)))
        vals["auprc"].append(float(average_precision_score(yb, pb)))
        for name, _t in thresholds.items():
            predb = (pb >= float(thresholds[name])).astype(np.int64)
            vals[f"f1@{name}"].append(float(f1_score(yb, predb, zero_division=0)))
            vals[f"precision@{name}"].append(float(precision_score(yb, predb, zero_division=0)))
            vals[f"recall@{name}"].append(float(recall_score(yb, predb, zero_division=0)))
            vals[f"accuracy@{name}"].append(float(accuracy_score(yb, predb)))
    out: dict[str, Any] = {"n_boot": int(n_boot), "point": point, "ci95": {}}
    for k, arr in vals.items():
        a = np.asarray(arr, dtype=np.float64)
        out["ci95"][k] = {
            "point": float(point[k]),
            "ci_lower": float(np.nanpercentile(a, 2.5)),
            "ci_upper": float(np.nanpercentile(a, 97.5)),
            "bootstrap_mean": float(np.nanmean(a)),
        }
    return out


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.sum() > 0:
            ece += (m.sum() / len(p)) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def _threshold_metric_block(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    raw_threshold: float,
    platt_threshold: float,
    temp_threshold: float,
    platt_params: dict[str, float],
    temp_params: dict[str, float],
    calibration_fit_source: str,
) -> dict[str, Any]:
    """Compare existing raw threshold vs calibrated thresholds on raw probabilities.

    Calibrated probabilities are monotone transforms of raw probabilities; we
    report both calibrated-space metrics and raw-score threshold equivalents so
    deployment can keep using raw sigmoid outputs with a mapped cutoff.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    logits = logit_from_prob(p)
    p_platt = apply_platt(logits, platt_params["a"], platt_params["b"])
    p_temp = apply_temperature(logits, temp_params["temperature"])
    out: dict[str, Any] = {
        "n": int(len(y)),
        "pos_rate": float(y.mean()) if len(y) else None,
        "thresholds": {
            "existing_raw_0.36": float(raw_threshold),
            "platt_raw_equivalent_for_calibrated_0.5": float(platt_threshold),
            "temperature_raw_equivalent_for_calibrated_0.5": float(temp_threshold),
        },
        "calibration_params": {
            "platt": platt_params,
            "temperature": temp_params,
            "fit_source": calibration_fit_source,
        },
        "metrics_raw_at_existing_0.36": binary_metrics(y, p, raw_threshold),
        "metrics_calibrated_platt_at_0.5": binary_metrics(y, p_platt, 0.5),
        "metrics_raw_at_platt_equivalent_threshold": binary_metrics(y, p, platt_threshold),
        "metrics_calibrated_temperature_at_0.5": binary_metrics(y, p_temp, 0.5),
        "metrics_raw_at_temperature_equivalent_threshold": binary_metrics(y, p, temp_threshold),
        "calibration_error": {
            "raw": {
                "brier": float(np.mean((p - y) ** 2)),
                "ece_10bin": _ece(y, p),
            },
            "platt": {
                "brier": float(np.mean((p_platt - y) ** 2)),
                "ece_10bin": _ece(y, p_platt),
            },
            "temperature": {
                "brier": float(np.mean((p_temp - y) ** 2)),
                "ece_10bin": _ece(y, p_temp),
            },
        },
    }
    return out


class FrozenZeroShotScorer:
    """Zero-shot scorer for frozen BioSNAP checkpoint on unified pairs.

    Known structures reuse frozen BioSNAP embeddings; unseen structures get a
    molecular-graph GAT embedding with zero KG half, matching cross_db_eval.py.
    """

    def __init__(self, bundle: SplitBundle, checkpoint_path: Path, dev: torch.device):
        self.bundle = bundle
        self.dev = dev
        self.mol_enc, self.kg_enc, self.decoder, self.ckpt = load_models_from_checkpoint(
            checkpoint_path, bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
        )
        self.emb_bio = get_embeddings_for_mode(self.mol_enc, self.kg_enc, bundle, dev, "hybrid_fusion")
        self.half = self.emb_bio.shape[1] // 2
        from rdkit import Chem
        from rdkit.Chem import Descriptors, DataStructs, MACCSkeys, rdFingerprintGenerator
        from scripts.cross_db_eval import get_biosnap_desc_stats, rdkit_features_for_smiles

        self._Chem = Chem
        self._rdkit_features = rdkit_features_for_smiles
        self._gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        self._canon_to_idx: dict[str, int] = {}
        bio_smiles = []
        for i, g in enumerate(bundle.graph_list):
            smi = getattr(g, "smiles", None) or ""
            canon = Chem.MolToSmiles(Chem.MolFromSmiles(smi)) if smi else ""
            bio_smiles.append(canon)
            if canon:
                self._canon_to_idx.setdefault(canon, i)
        self.ref_mean, self.ref_std, bio_fps = get_biosnap_desc_stats(bundle)
        warm_idx = sorted(bundle.warm_set)
        warm_arrays = []
        gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        for i in warm_idx:
            mol = Chem.MolFromSmiles(getattr(bundle.graph_list[i], "smiles", ""))
            warm_arrays.append(gen4.GetFingerprintAsNumPy(mol).astype(np.float32))
        warm_arrays = np.stack(warm_arrays, axis=0) if warm_arrays else None
        # Features for known BioSNAP drugs for pair-extra-feature consistency.
        _, known_full, known_fp4, _, known_maxw, known_top5, known_valid = rdkit_features_for_smiles(
            bio_smiles, self.ref_mean, self.ref_std, None, warm_arrays
        )
        self.feat_cache: dict[str, dict[str, Any]] = {}
        for i, smi in enumerate(bio_smiles):
            if not smi:
                continue
            self.feat_cache[smi] = {
                "emb": self.emb_bio[i].detach().cpu(),
                "fp4": known_fp4[i],
                "max_warm": float(known_maxw[i]),
                "top5_warm": float(known_top5[i]),
            }

    def _ensure_smiles(self, smiles_list: list[str]) -> None:
        todo = sorted({str(s) for s in smiles_list if s and str(s) not in self.feat_cache})
        if not todo:
            return
        from utils.rdkit_parser import smiles_to_graph
        from torch_geometric.data import Batch

        _, full, fp4, _, maxw, top5, valid = self._rdkit_features(
            todo, self.ref_mean, self.ref_std, None, None
        )
        # Recompute warm-similarity dims against the frozen model's warm
        # reference (= BioSNAP warm drugs, excluding cold drugs).
        warm_smiles = [
            smi for smi, i in self._canon_to_idx.items() if int(i) in self.bundle.warm_set
        ]
        known_fp4 = np.stack([self.feat_cache[s]["fp4"] for s in warm_smiles], axis=0) if warm_smiles else None
        if known_fp4 is not None:
            w_sum = known_fp4.sum(axis=1)
            for i in range(len(todo)):
                if not valid[i]:
                    continue
                inter = known_fp4 @ fp4[i]
                uni = w_sum + fp4[i].sum() - inter
                sims = np.divide(inter, np.maximum(uni, 1e-8))
                maxw[i] = float(sims.max())
                k = min(5, len(sims))
                top5[i] = float(np.sort(sims)[-5 if len(sims) >= 5 else -len(sims):].mean())
                full[i, -2] = maxw[i]
                full[i, -1] = top5[i]
        graphs = []
        g_pos = []
        for i, smi in enumerate(todo):
            if not valid[i]:
                continue
            try:
                g = smiles_to_graph(smi)
            except Exception:
                continue
            g.chem = torch.from_numpy(full[i]).float().unsqueeze(0)
            graphs.append(g)
            g_pos.append(i)
        if graphs:
            big = Batch.from_data_list(graphs).to(self.dev)
            with torch.no_grad():
                z = self.mol_enc(
                    big.x, big.edge_index, big.edge_attr, big.batch, chem_feat=big.chem
                ).cpu()
            for row, i in enumerate(g_pos):
                emb = torch.zeros(self.emb_bio.shape[1], dtype=torch.float32)
                emb[: self.half] = z[row]
                self.feat_cache[todo[i]] = {
                    "emb": emb,
                    "fp4": fp4[i],
                    "max_warm": float(maxw[i]),
                    "top5_warm": float(top5[i]),
                }
        # Mark invalid smiles as zero record so they are not retried
        for i, smi in enumerate(todo):
            if smi not in self.feat_cache:
                self.feat_cache[smi] = {
                    "emb": torch.zeros(self.emb_bio.shape[1], dtype=torch.float32),
                    "fp4": np.zeros(1024, dtype=np.float32),
                    "max_warm": 0.0,
                    "top5_warm": 0.0,
                    "invalid": True,
                }

    def score_pairs(self, pairs_df: pd.DataFrame, batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
        """Return (probs, valid_mask) for pairs_df with smiles_a/smiles_b + label."""
        sa = pairs_df["smiles_a"].astype(str).tolist()
        sb = pairs_df["smiles_b"].astype(str).tolist()
        self._ensure_smiles(sa + sb)
        valid = np.array(
            [
                (bool(s) and s in self.feat_cache and not self.feat_cache[s].get("invalid", False))
                and (bool(t) and t in self.feat_cache and not self.feat_cache[t].get("invalid", False))
                for s, t in zip(sa, sb)
            ],
            dtype=bool,
        )
        probs = np.zeros(len(pairs_df), dtype=np.float32)
        if valid.sum() == 0:
            return probs, valid
        idx = np.where(valid)[0]
        sa_v = [sa[i] for i in idx]
        sb_v = [sb[i] for i in idx]
        n_v = len(idx)
        emb_a = torch.stack([self.feat_cache[s]["emb"] for s in sa_v], dim=0)
        emb_b = torch.stack([self.feat_cache[s]["emb"] for s in sb_v], dim=0)
        fp_a = np.stack([self.feat_cache[s]["fp4"] for s in sa_v], axis=0)
        fp_b = np.stack([self.feat_cache[s]["fp4"] for s in sb_v], axis=0)
        mw_a = np.array([self.feat_cache[s]["max_warm"] for s in sa_v], dtype=np.float32)
        mw_b = np.array([self.feat_cache[s]["max_warm"] for s in sb_v], dtype=np.float32)
        t5_a = np.array([self.feat_cache[s]["top5_warm"] for s in sa_v], dtype=np.float32)
        t5_b = np.array([self.feat_cache[s]["top5_warm"] for s in sb_v], dtype=np.float32)
        inter = np.sum(fp_a * fp_b, axis=1)
        uni = fp_a.sum(axis=1) + fp_b.sum(axis=1) - inter
        tan = inter / np.maximum(uni, 1e-8)
        extra_all = torch.from_numpy(
            np.column_stack(
                [
                    tan,
                    np.minimum(mw_a, mw_b),
                    np.maximum(mw_a, mw_b),
                    np.minimum(t5_a, t5_b),
                    np.maximum(t5_a, t5_b),
                ]
            ).astype(np.float32)
        )
        with torch.no_grad():
            for st in range(0, n_v, batch):
                en = min(st + batch, n_v)
                out = self.decoder(
                    emb_a[st:en].to(self.dev),
                    emb_b[st:en].to(self.dev),
                    extra_feat=extra_all[st:en].to(self.dev),
                )
                probs[idx[st:en]] = out["prob"].cpu().numpy()
        return probs, valid


def evaluate_frozen_and_calibration(
    *,
    summary: dict[str, Any],
    drugs: pd.DataFrame,
    splits_meta: dict[str, Any],
    splits_dir: Path,
    checkpoint_path: Path,
    blind_npz: Path,
    external_csv: Path,
    bootstrap: int,
    seed: int,
    frozen_loso_cap: int,
    random_eval_cap: int,
    logger,
) -> dict[str, Any]:
    dev = device()
    bundle = SplitBundle()
    log_event(logger, "frozen_bundle_loaded", n_drugs=bundle.n_drugs, chem_dim=bundle.chem_dim)

    # Frozen model predictions on BioSNAP splits (exact protocol from suite_common)
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        checkpoint_path, bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    emb = get_embeddings_for_mode(mol_enc, kg_enc, bundle, dev, "hybrid_fusion")
    bio_preds = all_predictions_for_embedding(emb, decoder, bundle, dev)
    cold_val_prob, _ = bio_preds["cold_val"]
    cold_test_prob, _ = bio_preds["cold_test"]
    warm_val_prob, _ = bio_preds["warm_val"]
    warm_test_prob, _ = bio_preds["warm_test"]
    def _as_numpy(value) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.int64)

    cold_test_y = _as_numpy(bundle.test_cold_y)
    warm_test_y = _as_numpy(bundle.warm_test_y)
    warm_val_y = _as_numpy(bundle.warm_val_y)
    log_event(
        logger,
        "frozen_biosnap_preds_ready",
        n_cold_test=len(cold_test_y),
        n_warm_test=len(warm_test_y),
        n_warm_val=len(warm_val_y),
    )

    # Fit calibrators on BioSNAP warm validation split (real labels)
    val_logits = logit_from_prob(warm_val_prob)
    platt_params = fit_platt(val_logits, warm_val_y)
    temp_params = fit_temperature(val_logits, warm_val_y)
    platt_thr = raw_threshold_equivalent({"a": platt_params["a"], "b": platt_params["b"]}, 0.5)
    temp_thr = raw_threshold_equivalent({"temperature": temp_params["temperature"]}, 0.5)
    log_event(
        logger,
        "calibration_fit_done",
        fit_source="biosnap_warm_val",
        platt_a=platt_params["a"],
        platt_b=platt_params["b"],
        platt_raw_threshold=platt_thr,
        temperature=temp_params["temperature"],
        temperature_raw_threshold=temp_thr,
    )

    def eval_set(name: str, y: np.ndarray, prob: np.ndarray, *, do_bootstrap: bool = True, extra: dict | None = None) -> dict[str, Any]:
        block = _threshold_metric_block(
            y,
            prob,
            raw_threshold=DEFAULT_ALERT_THRESHOLD,
            platt_threshold=platt_thr,
            temp_threshold=temp_thr,
            platt_params=platt_params,
            temp_params=temp_params,
            calibration_fit_source="biosnap_warm_val_logits",
        )
        thresholds = {
            "raw_0.36": DEFAULT_ALERT_THRESHOLD,
            "platt_equiv": platt_thr,
            "temperature_equiv": temp_thr,
        }
        if do_bootstrap and bootstrap > 0:
            block["bootstrap"] = _bootstrap_multi(
                y, prob, thresholds, n_boot=bootstrap, seed=seed + 11
            )
        if extra:
            block.update(extra)
        log_event(
            logger,
            "frozen_eval_done",
            set=name,
            n=int(len(y)),
            auroc=float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
            auprc=float(average_precision_score(y, prob)) if len(y) else None,
        )
        return block

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_threshold": DEFAULT_ALERT_THRESHOLD,
        "calibration": {
            "fit_source": "biosnap_warm_val (frozen model.pt predictions)",
            "platt_scaling": {**platt_params, "raw_threshold_equivalent_for_0.5": platt_thr},
            "temperature_scaling": {**temp_params, "raw_threshold_equivalent_for_0.5": temp_thr},
            "what_is_compared": (
                "The existing 0.36 raw-score threshold is compared with the raw-score cutoff equivalent "
                "to a calibrated probability threshold of 0.5 after Platt scaling and temperature scaling. "
                "Calibration is monotone, so AUROC/AUPRC are unchanged; F1/precision/recall/Brier/ECE change."
            ),
        },
        "biosnap_warm_val": {
            "n": int(len(warm_val_y)),
            "pos_rate": float(warm_val_y.mean()),
            "raw_0.36": binary_metrics(warm_val_y, warm_val_prob, DEFAULT_ALERT_THRESHOLD),
            "platt": binary_metrics(warm_val_y, apply_platt(logit_from_prob(warm_val_prob), platt_params["a"], platt_params["b"]), 0.5),
            "temperature": binary_metrics(warm_val_y, apply_temperature(logit_from_prob(warm_val_prob), temp_params["temperature"]), 0.5),
        },
        "biosnap_cold_test": eval_set("biosnap_cold_test", cold_test_y, cold_test_prob),
        "biosnap_warm_test": eval_set("biosnap_warm_test", warm_test_y, warm_test_prob),
    }

    # Blind zero-shot evaluation from saved probabilities (verify row alignment!).
    log_event(logger, "blind_eval_start", blind_npz=str(blind_npz))
    npz = np.load(blind_npz)
    y_npz = npz["y_true"].astype(np.int64)
    p_blind = npz["y_prob"].astype(np.float64)
    p_blind_gat = npz["y_prob_gat_only"].astype(np.float64) if "y_prob_gat_only" in npz else None
    ext_labels = pd.read_csv(external_csv, usecols=["label"])["label"].astype(int).to_numpy()
    if len(ext_labels) != len(y_npz) or not np.array_equal(ext_labels, y_npz):
        raise RuntimeError("Saved blind probabilities are not row-aligned with external_ddi.csv labels")
    blind_block = eval_set(
        "blind_cross_db",
        y_npz,
        p_blind,
        extra={
            "blind_saved_npz": str(blind_npz),
            "alignment_verified_against_external_csv": True,
            "blind_saved_npz_sha256": _sha256(blind_npz),
            "gat_only_ablation": {
                "auroc": float(roc_auc_score(y_npz, p_blind_gat)) if p_blind_gat is not None else None,
                "auprc": float(average_precision_score(y_npz, p_blind_gat)) if p_blind_gat is not None else None,
            },
        },
    )
    results["blind_cross_db"] = blind_block

    # Zero-shot scorer for split-based frozen evaluation (sampled LOSO/random/cold)
    scorer = FrozenZeroShotScorer(bundle, checkpoint_path, dev)
    smi_by_uid = {
        int(r.unified_index): str(r.canonical_smiles)
        for r in drugs.itertuples(index=False)
        if str(r.canonical_smiles)
    }
    biosnap_known_smiles = {
        int(r.unified_index): str(r.canonical_smiles)
        for r in drugs[drugs["in_biosnap"].astype(bool)].itertuples(index=False)
        if str(r.canonical_smiles)
    }

    def score_eval_df(eval_df: pd.DataFrame, *, cap: int, name: str) -> dict[str, Any]:
        df = eval_df.copy()
        df["smiles_a"] = df["id1"].map(lambda i: smi_by_uid.get(int(i), ""))
        df["smiles_b"] = df["id2"].map(lambda i: smi_by_uid.get(int(i), ""))
        eligible = (df["smiles_a"].astype(str).str.len() > 0) & (df["smiles_b"].astype(str).str.len() > 0)
        n_total = int(len(df))
        df = df[eligible].reset_index(drop=True)
        if len(df) > cap:
            rng = np.random.default_rng(seed + 999)
            idx = np.sort(rng.choice(len(df), size=cap, replace=False))
            df = df.iloc[idx].reset_index(drop=True)
        if len(df) == 0:
            return {"status": "no_eligible_pairs", "n_total": n_total, "n_eligible": 0, "n_evaluated": 0}
        probs, valid = scorer.score_pairs(df)
        y = df.loc[valid, "label"].to_numpy(dtype=np.int64)
        p = probs[valid]
        if len(y) < 4 or len(np.unique(y)) < 2:
            return {
                "status": "insufficient_classes_after_scoring",
                "n_total": n_total,
                "n_eligible": int(len(df)),
                "n_evaluated": int(len(y)),
            }
        block = _threshold_metric_block(
            y,
            p,
            raw_threshold=DEFAULT_ALERT_THRESHOLD,
            platt_threshold=platt_thr,
            temp_threshold=temp_thr,
            platt_params=platt_params,
            temp_params=temp_params,
            calibration_fit_source="biosnap_warm_val_logits",
        )
        block["bootstrap"] = _bootstrap_multi(
            y,
            p,
            {"raw_0.36": DEFAULT_ALERT_THRESHOLD, "platt_equiv": platt_thr, "temperature_equiv": temp_thr},
            n_boot=min(int(bootstrap), 200),
            seed=seed + 17,
        )
        block.update(
            {
                "protocol": name,
                "n_total_pairs": n_total,
                "n_eligible_with_smiles": int(len(df)),
                "n_evaluated": int(len(y)),
                "bootstrap_note": "bootstrap capped at min(--bootstrap, 200) for sampled split audits",
            }
        )
        return block

    split_results: dict[str, Any] = {}

    # Random split BioSNAP test subset (original BioSNAP labels preserved via biosnap_label)
    random_split = pd.read_parquet(Path(splits_meta["splits"]["random"]["split_file"]))
    rand_bio = random_split[
        (random_split["split"] == "test")
        & (random_split["source_biosnap"] == 1)
        & (random_split["biosnap_label"].isin([0, 1]))
    ].copy()
    rand_bio["label"] = rand_bio["biosnap_label"].astype(int)
    rand_path = splits_dir / "random_split_biosnap_eval.parquet"
    rand_bio[["id1", "id2", "label", "split", "sources"]].to_parquet(rand_path, index=False)
    split_results["random_split_biosnap_test_subset"] = score_eval_df(
        rand_bio, cap=random_eval_cap, name="frozen BioSNAP model on BioSNAP pairs in unified random test split"
    )
    split_results["random_split_biosnap_test_subset"]["eval_file"] = str(rand_path)
    split_results["random_split_biosnap_test_subset"]["eval_sha256"] = _sha256(rand_path)

    # 96-drug cold-start unified split: BioSNAP-subset test pairs
    cold_split = pd.read_parquet(Path(splits_meta["splits"]["cold_start_96"]["split_file"]))
    cold_bio = cold_split[
        (cold_split["split"] == "test")
        & (cold_split["source_biosnap"] == 1)
        & (cold_split["biosnap_label"].isin([0, 1]))
    ].copy()
    cold_bio["label"] = cold_bio["biosnap_label"].astype(int)
    cold_path = splits_dir / "cold_start_96_biosnap_eval.parquet"
    cold_bio[["id1", "id2", "label", "split", "sources"]].to_parquet(cold_path, index=False)
    split_results["cold_start_96_biosnap_test_subset"] = score_eval_df(
        cold_bio, cap=random_eval_cap, name="frozen BioSNAP model on BioSNAP pairs in unified 96-drug cold-start test split"
    )
    split_results["cold_start_96_biosnap_test_subset"]["eval_file"] = str(cold_path)
    split_results["cold_start_96_biosnap_test_subset"]["eval_sha256"] = _sha256(cold_path)

    # Leave-one-source-out splits: positive + degree-matched hard negatives
    for src in ["biosnap", "mendeley", "drugbank"]:
        key = f"leave_one_source_out_{src}"
        if key not in splits_meta["splits"]:
            continue
        eval_path = Path(splits_meta["splits"][key]["hard_negative_eval_file"])
        ev = pd.read_parquet(eval_path)
        res = score_eval_df(
            ev,
            cap=max(frozen_loso_cap * 2, frozen_loso_cap),
            name=f"frozen BioSNAP model zero-shot on leave-one-source-out ({src}) sampled positives + degree-matched hard negatives",
        )
        res["hard_negative_eval_file"] = str(eval_path)
        res["split_file"] = splits_meta["splits"][key]["split_file"]
        split_results[f"loso_{src}"] = res
        log_event(logger, "loso_eval_done", source=src, **{k: v for k, v in res.items() if isinstance(v, (int, float, str))})

    results["split_protocol_evaluations"] = split_results
    results["notes"] = [
        "Frozen model.pt is evaluated without retraining; unseen structures get GAT embeddings with zero KG half.",
        "Random/cold-start unified split evaluations restrict to BioSNAP pairs with original BioSNAP labels so the frozen BioSNAP model has defined embeddings; full unified split manifests are saved for future retraining.",
        "Calibration fit uses BioSNAP warm validation only; blind probabilities come from saved row-aligned cross_db_blind_probs.npz.",
    ]
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="NEXUSDDI overlap, distribution-shift, split and calibration audit.")
    p.add_argument("--config", type=Path, default=None)
    for k in [
        "multisource_dir", "output_dir", "splits_dir", "checkpoint", "blind_npz", "external_csv",
    ]:
        p.add_argument("--" + k.replace("_", "-"), type=Path, default=None)
    for k in ["bootstrap", "seed", "cold_drugs", "hard_negative_cap", "frozen_loso_cap", "random_eval_cap"]:
        p.add_argument("--" + k.replace("_", "-"), type=int, default=None)
    p.add_argument("--skip-splits", action="store_true")
    p.add_argument("--skip-frozen", action="store_true")
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config is not None:
        loaded = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in loaded.items() if k in DEFAULTS})
    for k in list(DEFAULTS):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = str(v) if isinstance(DEFAULTS[k], str) else int(v)
    cfg["skip_splits"] = bool(args.skip_splits)
    cfg["skip_frozen"] = bool(args.skip_frozen)
    return args, cfg


def main(argv=None) -> None:
    args, cfg = parse_args(argv)
    logger = setup_logging("audit_shift_and_splits", level=args.log_level, log_file=args.log_file)
    t0 = time.time()
    ms_dir = Path(cfg["multisource_dir"])
    out_dir = Path(cfg["output_dir"])
    splits_dir = Path(cfg["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_event(logger, "start", config=cfg)

    summary = json.loads((ms_dir / "summary.json").read_text(encoding="utf-8"))
    drugs = pd.read_parquet(ms_dir / "drugs.parquet")
    edges = pd.read_parquet(ms_dir / "edges_unified.parquet")
    blind_pairs = pd.read_parquet(ms_dir / "blind_pairs.parquet")
    log_event(
        logger, "artifacts_loaded",
        n_drugs=int(len(drugs)), n_edges=int(len(edges)), n_blind=int(len(blind_pairs)),
    )

    overlap_report = build_overlap_report(summary, drugs, edges, blind_pairs)
    _save_json(out_dir / "overlap_report.json", overlap_report)
    log_event(logger, "overlap_report_written")

    deg_tables = _build_degree_tables(edges, drugs)
    shift_report = build_distribution_shift(drugs, edges, blind_pairs, deg_tables)
    _save_json(out_dir / "distribution_shift.json", shift_report)
    log_event(logger, "distribution_shift_written")

    domain_report = build_domain_classifier(drugs, edges, blind_pairs, deg_tables, int(cfg["seed"]))
    _save_json(out_dir / "domain_classifier.json", domain_report)
    log_event(
        logger,
        "domain_classifier_written",
        drugbank_vs_biosnap_auroc=domain_report["drug_level_classifiers"].get("drugbank_vs_biosnap", {}).get("cv_auroc"),
        pair_drugbank_vs_biosnap_auroc=domain_report["pair_level_classifiers"].get("pair_drugbank_vs_biosnap", {}).get("cv_auroc"),
    )

    if cfg["skip_splits"] and (splits_dir / "split_manifests.json").exists():
        splits_meta = json.loads((splits_dir / "split_manifests.json").read_text(encoding="utf-8"))
        log_event(logger, "splits_reused", manifest=str(splits_dir / "split_manifests.json"))
    elif cfg["skip_splits"]:
        raise RuntimeError("--skip-splits requested but no existing split_manifests.json found")
    else:
        splits_meta = build_splits(
            edges,
            drugs,
            splits_dir=splits_dir,
            seed=int(cfg["seed"]),
            cold_drugs=int(cfg["cold_drugs"]),
            hard_negative_cap=int(cfg["hard_negative_cap"]),
        )
        log_event(
            logger, "splits_written",
            manifest=splits_meta["manifest_file"],
            n_splits=len(splits_meta["splits"]),
        )

    if not cfg["skip_frozen"]:
        frozen_results = evaluate_frozen_and_calibration(
            summary=summary,
            drugs=drugs,
            splits_meta=splits_meta,
            splits_dir=splits_dir,
            checkpoint_path=Path(cfg["checkpoint"]),
            blind_npz=Path(cfg["blind_npz"]),
            external_csv=Path(cfg["external_csv"]),
            bootstrap=int(cfg["bootstrap"]),
            seed=int(cfg["seed"]),
            frozen_loso_cap=int(cfg["frozen_loso_cap"]),
            random_eval_cap=int(cfg["random_eval_cap"]),
            logger=logger,
        )
        _save_json(out_dir / "frozen_eval_and_calibration.json", frozen_results)
        log_event(logger, "frozen_eval_written", output=str(out_dir / "frozen_eval_and_calibration.json"))

    run_meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "config": cfg,
        "outputs": {
            "overlap_report": str(out_dir / "overlap_report.json"),
            "distribution_shift": str(out_dir / "distribution_shift.json"),
            "domain_classifier": str(out_dir / "domain_classifier.json"),
            "split_manifests": splits_meta.get("manifest_file") or str(splits_dir / "split_manifests.json"),
            "frozen_eval_and_calibration": str(out_dir / "frozen_eval_and_calibration.json"),
        },
    }
    _save_json(out_dir / "audit_summary.json", run_meta)
    log_event(logger, "completed", elapsed_seconds=run_meta["elapsed_seconds"])


if __name__ == "__main__":
    main()
