"""Statistical validation, confidence bounds, regression checks and forest plot.

Reads results/sir_review_suite/eval_probs.npz and produces:
  stats_summary.json
  bootstrap_ci_summary.csv
  wilson_ci_summary.csv
  vif_summary.csv
  corr_matrix.csv
  corr_heatmap.png
  residual_summary.csv
  residual_diagnostics.png
  specification_limits.json
  forest_plot.png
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
import pandas as pd
import scipy.stats as st
from scipy.stats import kruskal, pearsonr, probplot, skew, ttest_rel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from scripts.suite_common import (
    DEFAULT_ALERT_THRESHOLD,
    OUT_DIR,
    SplitBundle,
    binary_metrics,
    save_json,
    set_seed,
)

METHODS = ["logistic_regression", "gat_only", "rgcn_only", "hybrid_fusion"]
PRETTY = {
    "logistic_regression": "Logistic Regression",
    "gat_only": "gat_only",
    "rgcn_only": "rgcn_only",
    "hybrid_fusion": "NEXUSDDI (hybrid)",
}
SPLITS = ["cold_test", "warm_test"]
B_BOOT = 1000
BOOT_SEED = 12345


def bootstrap_stratified_indices(y, n_boot, seed):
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


def bootstrap_auroc_auprc(y, prob, idxs):
    from sklearn.metrics import average_precision_score, roc_auc_score as ras

    aucs = np.empty(len(idxs))
    aps = np.empty(len(idxs))
    for i, idx in enumerate(idxs):
        yb, pb = y[idx], prob[idx]
        aucs[i] = ras(yb, pb)
        aps[i] = average_precision_score(yb, pb)
    return aucs, aps


def paired_stats(a, b, label_a, label_b, n_boot=None):
    """Paired t-test + paired Cohen's d_z on matched vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    t_res = ttest_rel(a, b)
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    d_z = float(mean_diff / sd_diff) if sd_diff > 0 else 0.0
    ci_lo = ci_hi = None
    if len(diff) > 1 and sd_diff > 0:
        se = sd_diff / np.sqrt(len(diff))
        tcrit = st.t.ppf(0.975, df=len(diff) - 1)
        ci_lo, ci_hi = float(mean_diff - tcrit * se), float(mean_diff + tcrit * se)
    return {
        "comparison": f"{label_a} vs {label_b}",
        "n_matched": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_difference": mean_diff,
        "std_difference": sd_diff,
        "paired_t_statistic": float(t_res.statistic),
        "p_value": float(t_res.pvalue),
        "cohen_d_paired": d_z,
        "mean_diff_95ci": [ci_lo, ci_hi],
    }


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "k": k,
        "n": n,
        "proportion": float(p),
        "ci_lower": float(center - half),
        "ci_upper": float(center + half),
        "half_width": float(half),
    }


def main():
    set_seed(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(OUT_DIR / "eval_probs.npz")
    y = {s: data[f"hybrid_fusion__{s}__y_true"] for s in SPLITS}
    prob = {}
    for m in METHODS:
        for s in SPLITS:
            prob[(m, s)] = data[f"{m}__{s}__y_prob"]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "methods": METHODS,
        "n_bootstrap": B_BOOT,
        "bootstrap_seed": BOOT_SEED,
    }

    # ------------------------------------------------------------------
    # 5a-c: Paired tests, Kruskal-Wallis, Cohen's d across matched folds
    # ------------------------------------------------------------------
    fold_results = {}
    paired_tests = {}
    cohen_d = {}
    kw_results = {}
    for split in SPLITS:
        ys = y[split]
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        folds = list(skf.split(np.zeros(len(ys)), ys))
        per_model_folds = {m: {"auroc": [], "auprc": []} for m in METHODS}
        for _, te_idx in folds:
            for m in METHODS:
                p = prob[(m, split)][te_idx]
                yt = ys[te_idx]
                per_model_folds[m]["auroc"].append(float(roc_auc_score(yt, p)))
                from sklearn.metrics import average_precision_score
                per_model_folds[m]["auprc"].append(float(average_precision_score(yt, p)))
        fold_results[split] = {
            m: {k: [float(v) for v in vals] for k, vals in per_model_folds[m].items()}
            for m in METHODS
        }

        comps = [
            ("hybrid_fusion", "logistic_regression"),
            ("hybrid_fusion", "gat_only"),
            ("hybrid_fusion", "rgcn_only"),
            ("gat_only", "logistic_regression"),
            ("rgcn_only", "logistic_regression"),
        ]
        paired_tests[split] = [
            paired_stats(
                per_model_folds[a]["auroc"], per_model_folds[b]["auroc"],
                PRETTY[a], PRETTY[b],
            )
            for a, b in comps
        ]
        cohen_d[split] = {
            "vs_logistic_regression": paired_stats(
                per_model_folds["hybrid_fusion"]["auroc"],
                per_model_folds["logistic_regression"]["auroc"],
                "hybrid_fusion", "logistic_regression",
            )["cohen_d_paired"],
            "vs_gat_only": paired_stats(
                per_model_folds["hybrid_fusion"]["auroc"],
                per_model_folds["gat_only"]["auroc"],
                "hybrid_fusion", "gat_only",
            )["cohen_d_paired"],
            "vs_rgcn_only": paired_stats(
                per_model_folds["hybrid_fusion"]["auroc"],
                per_model_folds["rgcn_only"]["auroc"],
                "hybrid_fusion", "rgcn_only",
            )["cohen_d_paired"],
        }
        kw_auc = kruskal(*[per_model_folds[m]["auroc"] for m in METHODS])
        kw_ap = kruskal(*[per_model_folds[m]["auprc"] for m in METHODS])
        kw_results[split] = {
            "auroc": {"H": float(kw_auc.statistic), "p_value": float(kw_auc.pvalue), "groups": METHODS, "n_per_group": len(folds)},
            "auprc": {"H": float(kw_ap.statistic), "p_value": float(kw_ap.pvalue), "groups": METHODS, "n_per_group": len(folds)},
        }
    summary["paired_tests_across_matched_folds"] = paired_tests
    summary["cohen_d_paired_across_matched_folds"] = cohen_d
    summary["kruskal_wallis_across_models_matched_folds"] = kw_results
    summary["matched_fold_aucs"] = fold_results

    # ------------------------------------------------------------------
    # 5e: Bootstrap 95% CIs for AUROC/AUPRC + paired bootstrap tests
    # ------------------------------------------------------------------
    boot_rows = []
    boot_summary = {}
    boot_draws = {s: {m: {} for m in METHODS} for s in SPLITS}
    for si, split in enumerate(SPLITS):
        ys = y[split]
        idxs = bootstrap_stratified_indices(ys, B_BOOT, BOOT_SEED + si)
        for m in METHODS:
            p = prob[(m, split)]
            point_auc = float(roc_auc_score(ys, p))
            from sklearn.metrics import average_precision_score
            point_ap = float(average_precision_score(ys, p))
            aucs, aps = bootstrap_auroc_auprc(ys, p, idxs)
            boot_draws[split][m] = {"auroc": aucs, "auprc": aps}
            for metric_name, vals, point in [("auroc", aucs, point_auc), ("auprc", aps, point_ap)]:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                row = {
                    "model": m, "split": split, "metric": metric_name,
                    "point_estimate": point,
                    "ci_lower": float(lo), "ci_upper": float(hi),
                    "boot_mean": float(np.mean(vals)),
                    "boot_std": float(np.std(vals, ddof=1)),
                    "n_boot": int(B_BOOT),
                }
                boot_rows.append(row)
                boot_summary.setdefault(split, {}).setdefault(m, {})[metric_name] = {
                    "point": point, "ci_lower": float(lo), "ci_upper": float(hi),
                    "boot_mean": float(np.mean(vals)), "boot_std": float(np.std(vals, ddof=1)),
                }
    # Paired bootstrap resample tests for hybrid vs others
    paired_boot = {}
    for split in SPLITS:
        paired_boot[split] = {}
        for other in ["logistic_regression", "gat_only", "rgcn_only"]:
            for metric in ["auroc", "auprc"]:
                a = boot_draws[split]["hybrid_fusion"][metric]
                b = boot_draws[split][other][metric]
                diff = a - b
                t_res = ttest_rel(a, b)
                key = f"hybrid_fusion_vs_{other}_{metric}"
                paired_boot[split][key] = {
                    "mean_diff": float(np.mean(diff)),
                    "ci_lower": float(np.percentile(diff, 2.5)),
                    "ci_upper": float(np.percentile(diff, 97.5)),
                    "paired_t_statistic": float(t_res.statistic),
                    "p_value": float(t_res.pvalue),
                    "note": "Paired over matched stratified bootstrap resamples (B=1000).",
                }
    pd.DataFrame(boot_rows).to_csv(OUT_DIR / "bootstrap_ci_summary.csv", index=False)
    summary["bootstrap_ci"] = boot_summary
    summary["paired_bootstrap_tests"] = paired_boot

    # ------------------------------------------------------------------
    # 5d: Wilson score CIs on BioSNAP counts
    # ------------------------------------------------------------------
    bundle = SplitBundle(seed=0, warm_seed=42)
    pairs = bundle.pairs
    n_cold = len(set(int(d) for d in pairs["cold_drugs"]))
    n_drugs = int(bundle.n_drugs)
    n_pos = len(pairs["pos"])
    n_neg = len(pairs["neg"])
    n_total = n_pos + n_neg
    n_cold_test = len(bundle.test_cold_pairs)
    n_cold_test_pos = int(bundle.test_cold_y.sum().item())
    n_val_cold = len(bundle.val_cold_pairs)
    n_val_cold_pos = int(bundle.val_cold_y.sum().item())
    wilson = {
        "cold_start_drug_fraction_96_of_645": wilson_ci(n_cold, n_drugs),
        "warm_drug_fraction": wilson_ci(n_drugs - n_cold, n_drugs),
        "balanced_positive_pair_fraction_63473_of_126946": wilson_ci(n_pos, n_total),
        "balanced_negative_pair_fraction": wilson_ci(n_neg, n_total),
        "total_balanced_pairs_126946_halfwidth_at_p50": wilson_ci(n_total // 2, n_total),
        "cold_test_positive_fraction": wilson_ci(n_cold_test_pos, n_cold_test),
        "cold_val_positive_fraction": wilson_ci(n_val_cold_pos, n_val_cold),
    }
    wilson_rows = [
        {"name": k, **v} for k, v in wilson.items()
    ]
    pd.DataFrame(wilson_rows).to_csv(OUT_DIR / "wilson_ci_summary.csv", index=False)
    summary["wilson_score_cis"] = wilson

    # ------------------------------------------------------------------
    # 7a: Multicollinearity (pair-level compact numeric/descriptor features)
    # ------------------------------------------------------------------
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    n_d = bundle.n_drugs
    raw_desc = np.zeros((n_d, 6), dtype=np.float64)
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        raw_desc[i] = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)), float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
        ]
    p = bundle.test_cold_pairs.numpy()
    a, b = p[:, 0], p[:, 1]
    desc_names = ["MolWt", "MolLogP", "TPSA", "HDonors", "HAcceptors", "RotatableBonds"]
    cols = {}
    for j, nm in enumerate(desc_names):
        da, db = raw_desc[a, j], raw_desc[b, j]
        cols[f"{nm}_pair_mean"] = 0.5 * (da + db)
        cols[f"{nm}_pair_absdiff"] = np.abs(da - db)
    tan = bundle.tanimoto_cpu.numpy()
    mw = bundle.max_warm_cpu.numpy()
    t5 = bundle.top5_warm_cpu.numpy()
    cols["Tanimoto_ab"] = tan[a, b]
    cols["max_warm_min"] = np.minimum(mw[a], mw[b])
    cols["max_warm_max"] = np.maximum(mw[a], mw[b])
    cols["top5_warm_min"] = np.minimum(t5[a], t5[b])
    cols["top5_warm_max"] = np.maximum(t5[a], t5[b])
    Xv = pd.DataFrame(cols)
    Xstd = (Xv - Xv.mean()) / Xv.std(ddof=0).replace(0, 1.0)
    corr = Xv.corr(method="pearson")
    vif_rows = []
    for j, name in enumerate(Xv.columns):
        X_other = np.delete(Xstd.values, j, axis=1)
        yj = Xstd.values[:, j]
        reg = LinearRegression().fit(X_other, yj)
        r2 = float(reg.score(X_other, yj))
        vif = float(1.0 / max(1.0 - r2, 1e-12))
        others = [c for c in Xv.columns if c != name]
        corrs = corr.loc[name, others].abs()
        top_other = str(corrs.idxmax())
        vif_rows.append(
            {
                "feature": name,
                "vif": vif,
                "r2_against_other_features": r2,
                "max_abs_corr_with_other": float(corrs.max()),
                "most_correlated_feature": top_other,
            }
        )
    vif_df = pd.DataFrame(vif_rows).sort_values("vif", ascending=False)
    vif_df.to_csv(OUT_DIR / "vif_summary.csv", index=False)
    corr.to_csv(OUT_DIR / "corr_matrix.csv")
    summary["multicollinearity"] = {
        "n_samples": int(len(Xv)),
        "population": "cold test pairs",
        "n_features": int(Xv.shape[1]),
        "features": list(Xv.columns),
        "max_vif": float(vif_df["vif"].max()),
        "max_vif_feature": str(vif_df.iloc[0]["feature"]),
        "n_features_vif_gt_10": int((vif_df["vif"] > 10).sum()),
        "n_features_vif_gt_5": int((vif_df["vif"] > 5).sum()),
        "top_10_vif": vif_df.head(10).to_dict(orient="records"),
    }

    # Correlation heatmap
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(val) > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    ax.set_title("Feature Correlation Matrix — Cold Test Pairs (with VIF check)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "corr_heatmap.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7b: Residual diagnosis (LR vs NEXUSDDI on cold test)
    # ------------------------------------------------------------------
    residual_summary = {}
    residual_rows = []
    y_cold = y["cold_test"]
    res_by_model = {}
    for m in ["logistic_regression", "hybrid_fusion"]:
        p = prob[(m, "cold_test")]
        res = y_cold.astype(float) - p
        res_by_model[m] = res
        entry = {
            "n": int(len(res)),
            "mean_residual": float(np.mean(res)),
            "std_residual": float(np.std(res, ddof=1)),
            "skewness": float(skew(res)),
            "mae": float(np.mean(np.abs(res))),
            "rmse": float(np.sqrt(np.mean(res ** 2))),
            "brier_score": float(np.mean(res ** 2)),
            "quantiles": {
                "p05": float(np.percentile(res, 5)),
                "p25": float(np.percentile(res, 25)),
                "p50": float(np.percentile(res, 50)),
                "p75": float(np.percentile(res, 75)),
                "p95": float(np.percentile(res, 95)),
            },
        }
        residual_summary[PRETTY[m]] = entry
        residual_rows.append({"model": PRETTY[m], **{k: v for k, v in entry.items() if k != "quantiles"}})
    pd.DataFrame(residual_rows).to_csv(OUT_DIR / "residual_summary.csv", index=False)
    summary["residual_diagnostics"] = residual_summary
    # also warm summary
    warm_res = {}
    for m in ["logistic_regression", "hybrid_fusion"]:
        p = prob[(m, "warm_test")]
        res = y["warm_test"].astype(float) - p
        warm_res[PRETTY[m]] = {
            "mean_residual": float(np.mean(res)), "mae": float(np.mean(np.abs(res))),
            "brier_score": float(np.mean(res ** 2)), "skewness": float(skew(res)),
        }
    summary["residual_diagnostics_warm_test"] = warm_res

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, m, color in [
        (axes[0, 0], "logistic_regression", "#1f77b4"),
        (axes[0, 1], "hybrid_fusion", "#d62728"),
    ]:
        p = prob[(m, "cold_test")]
        res = res_by_model[m]
        ax.scatter(p, res, s=4, alpha=0.18, color=color, rasterized=True)
        ax.axhline(0.0, color="black", lw=1.0, ls="--")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Residual (y_true - y_prob)")
        ax.set_title(f"Residuals vs Predicted — {PRETTY[m]}")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    bins = np.linspace(-1, 1, 81)
    ax.hist(res_by_model["logistic_regression"], bins=bins, alpha=0.55, density=True,
            label="Logistic Regression", color="#1f77b4")
    ax.hist(res_by_model["hybrid_fusion"], bins=bins, alpha=0.55, density=True,
            label="NEXUSDDI (hybrid)", color="#d62728")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set_xlabel("Residual (y_true - y_prob)")
    ax.set_ylabel("Density")
    ax.set_title("Residual Histogram — Cold Test")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for m, color in [("logistic_regression", "#1f77b4"), ("hybrid_fusion", "#d62728")]:
        (osm, osr), (slope, intercept, r) = probplot(res_by_model[m], dist="norm", fit=True)
        ax.plot(osm, osr, ".", ms=2, alpha=0.35, color=color, label=f"{PRETTY[m]} (r={r:.3f})")
        ax.plot(osm, slope * np.array(osm) + intercept, "-", lw=1, color=color)
    ax.set_xlabel("Theoretical quantiles (Normal)")
    ax.set_ylabel("Ordered residuals")
    ax.set_title("Residual Q-Q Plot — Cold Test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "residual_diagnostics.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7c: Operational specification limits (alert cutoff 0.36)
    # ------------------------------------------------------------------
    targets = [
        {"metric": "auroc", "direction": ">=", "target": 0.80, "description": "Discrimination on cold test"},
        {"metric": "auprc", "direction": ">=", "target": 0.80, "description": "PRC on balanced cold test"},
        {"metric": "f1_at_threshold", "direction": ">=", "target": 0.70, "description": "F1 at alert cutoff"},
        {"metric": "recall_at_threshold", "direction": ">=", "target": 0.70, "description": "Sensitivity at alert cutoff"},
        {"metric": "false_negative_rate_at_threshold", "direction": "<=", "target": 0.30, "description": "Missed DDI rate at alert cutoff"},
        {"metric": "brier", "direction": "<=", "target": 0.22, "description": "Probability calibration / Brier score"},
    ]

    def evaluate_targets(y_true, y_prob):
        met = binary_metrics(y_true, y_prob, threshold=DEFAULT_ALERT_THRESHOLD)
        checks = []
        for t in targets:
            val = float(met[t["metric"]])
            passed = val >= t["target"] if t["direction"] == ">=" else val <= t["target"]
            checks.append({**t, "measured": val, "pass": bool(passed)})
        return {
            "measured_metrics": met,
            "checks": checks,
            "all_pass": bool(all(c["pass"] for c in checks)),
            "n_pass": int(sum(c["pass"] for c in checks)),
            "n_targets": len(checks),
        }

    spec = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "alert_cutoff": DEFAULT_ALERT_THRESHOLD,
        "alert_cutoff_rationale": (
            "0.36 is the validation-tuned alert threshold stored in checkpoints/model.pt config "
            "(selected on cold-validation split) and used in the ablation evaluation."
        ),
        "targets": targets,
        "evaluations": {
            "NEXUSDDI_cold_test": evaluate_targets(y["cold_test"], prob[("hybrid_fusion", "cold_test")]),
            "NEXUSDDI_warm_test": evaluate_targets(y["warm_test"], prob[("hybrid_fusion", "warm_test")]),
            "logistic_regression_cold_test": evaluate_targets(y["cold_test"], prob[("logistic_regression", "cold_test")]),
            "gat_only_cold_test": evaluate_targets(y["cold_test"], prob[("gat_only", "cold_test")]),
            "rgcn_only_cold_test": evaluate_targets(y["cold_test"], prob[("rgcn_only", "cold_test")]),
        },
        "note": "Targets are operational screening acceptance criteria defined for this review; all measured values come from eval_probs.npz.",
    }
    save_json(OUT_DIR / "specification_limits.json", spec)
    summary["specification_limits"] = {
        "alert_cutoff": DEFAULT_ALERT_THRESHOLD,
        "NEXUSDDI_cold_test": {
            "all_pass": spec["evaluations"]["NEXUSDDI_cold_test"]["all_pass"],
            "checks": spec["evaluations"]["NEXUSDDI_cold_test"]["checks"],
        },
        "NEXUSDDI_warm_test": {
            "all_pass": spec["evaluations"]["NEXUSDDI_warm_test"]["all_pass"],
            "checks": spec["evaluations"]["NEXUSDDI_warm_test"]["checks"],
        },
    }

    # ------------------------------------------------------------------
    # 5f: Forest plot (AUROC + AUPRC, point estimate + bootstrap 95% CI)
    # ------------------------------------------------------------------
    forest_rows = []
    # primary rows: all four models cold, then all four warm, then NEXUS warm (already included)
    for split in ["cold_test", "warm_test"]:
        for m in METHODS:
            au = boot_summary[split][m]["auroc"]
            ap = boot_summary[split][m]["auprc"]
            forest_rows.append(
                {
                    "label": f"{PRETTY[m]} — {'Cold' if split == 'cold_test' else 'Warm'} test",
                    "model": m,
                    "split": split,
                    "auroc": au["point"], "auroc_lo": au["ci_lower"], "auroc_hi": au["ci_upper"],
                    "auprc": ap["point"], "auprc_lo": ap["ci_lower"], "auprc_hi": ap["ci_upper"],
                    "is_crossdb": False,
                }
            )
    # Cross-DB runs if present
    cross_db_results_path = OUT_DIR / "cross_db_results.json"
    crossdb_rows = []
    if cross_db_results_path.exists():
        try:
            cdb = json.loads(cross_db_results_path.read_text(encoding="utf-8"))
            def add_cdb(label, block, split="external", model="cross_db"):
                if not block or "auroc" not in block:
                    return
                au_lo = block.get("auroc_ci_lower", block.get("auroc_ci", [np.nan, np.nan])[0] if isinstance(block.get("auroc_ci"), list) else block.get("auroc_ci_lower", block["auroc"]))
                au_hi = block.get("auroc_ci_upper", block.get("auroc_ci", [np.nan, np.nan])[1] if isinstance(block.get("auroc_ci"), list) else block.get("auroc_ci_upper", block["auroc"]))
                if au_lo is None or (isinstance(au_lo, float) and np.isnan(au_lo)):
                    au_lo = block["auroc"]
                if au_hi is None or (isinstance(au_hi, float) and np.isnan(au_hi)):
                    au_hi = block["auroc"]
                ap = block.get("auprc", block["auroc"])
                ap_lo = block.get("auprc_ci_lower", ap)
                ap_hi = block.get("auprc_ci_upper", ap)
                if ap_lo is None:
                    ap_lo = ap
                if ap_hi is None:
                    ap_hi = ap
                row = {
                    "label": label, "model": model, "split": split,
                    "auroc": block["auroc"], "auroc_lo": au_lo, "auroc_hi": au_hi,
                    "auprc": ap, "auprc_lo": ap_lo, "auprc_hi": ap_hi,
                    "is_crossdb": True,
                    "is_crossdb_blind": split in ("external", "strict_unseen_pair"),
                }
                forest_rows.append(row)
                crossdb_rows.append(row)
            if "blind_cross_db" in cdb:
                blind_cdb = cdb["blind_cross_db"]
                add_cdb("Cross-DB blind raw (frozen BioSNAP hybrid)", blind_cdb)
                gat_blind = blind_cdb.get("gat_only_ablation")
                if gat_blind:
                    add_cdb("Cross-DB blind raw — GAT-only", gat_blind, model="cross_db_gat_only")
                strict_slices = blind_cdb.get("slice_metrics") or {}
                strict_blk = (strict_slices.get("strict_unseen_pair") or {})
                if strict_blk.get("hybrid"):
                    add_cdb(
                        "Cross-DB blind strict unseen-pair (hybrid)",
                        strict_blk["hybrid"],
                        split="strict_unseen_pair",
                    )
                if strict_blk.get("gat_only"):
                    add_cdb(
                        "Cross-DB blind strict unseen-pair — GAT-only",
                        strict_blk["gat_only"],
                        split="strict_unseen_pair",
                        model="cross_db_gat_only",
                    )
            if "mixed_cross_db" in cdb and "test_overall" in cdb["mixed_cross_db"]:
                mixed_cdb = cdb["mixed_cross_db"]
                add_cdb(
                    "Cross-DB mixed adapted (drug-disjoint, overall)",
                    mixed_cdb["test_overall"],
                    split="mixed_test_overall",
                    model="cross_db_mixed",
                )
                if mixed_cdb.get("test_external_subset"):
                    add_cdb(
                        "Cross-DB mixed adapted — external subset",
                        mixed_cdb["test_external_subset"],
                        split="mixed_test_external",
                        model="cross_db_mixed",
                    )
                if mixed_cdb.get("test_biosnap_subset"):
                    add_cdb(
                        "Cross-DB mixed adapted — BioSNAP subset",
                        mixed_cdb["test_biosnap_subset"],
                        split="mixed_test_biosnap",
                        model="cross_db_mixed",
                    )
        except Exception as exc:
            print(f"[stats] could not parse cross_db_results.json: {exc}")

    pd.DataFrame(forest_rows).to_csv(OUT_DIR / "forest_plot_data.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    labels = [r["label"] for r in forest_rows]
    y_pos = np.arange(len(labels))
    colors = []
    for r in forest_rows:
        if r["is_crossdb"]:
            colors.append("#9467bd")
        elif r["model"] == "hybrid_fusion":
            colors.append("#d62728")
        elif r["model"] == "logistic_regression":
            colors.append("#1f77b4")
        else:
            colors.append("#7f7f7f")
    lr_ref = boot_summary["cold_test"]["logistic_regression"]["auroc"]["point"]
    for ax, metric in [(ax1, "auroc"), (ax2, "auprc")]:
        for i, r in enumerate(forest_rows):
            val = r[metric]
            lo, hi = r[f"{metric}_lo"], r[f"{metric}_hi"]
            ax.errorbar(val, i, xerr=[[val - lo], [hi - val]], fmt="o", color=colors[i],
                        ecolor=colors[i], capsize=4, ms=7, lw=1.8)
        ax.axvline(lr_ref if metric == "auroc" else boot_summary["cold_test"]["logistic_regression"]["auprc"]["point"],
                   color="#1f77b4", ls="--", lw=1.4, label="LR cold baseline")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if ax is ax1 else [""] * len(labels), fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(f"{metric.upper()} (point estimate with 95% bootstrap CI)")
        ax.set_title(f"Forest Plot — {metric.upper()}")
        ax.grid(True, axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    if not crossdb_rows:
        fig.text(0.5, 0.01, "Cross-DB runs pending: no external mapped CSV supplied (see cross_db_status.json).",
                 ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / "forest_plot.png", dpi=160)
    plt.close(fig)
    summary["forest_plot_rows"] = forest_rows

    # ------------------------------------------------------------------
    # 5g: Cross-DB blind diagnosis, paired tests, strict slices & mixed subsets
    # ------------------------------------------------------------------
    cdb_path = OUT_DIR / "cross_db_results.json"
    diag_path = OUT_DIR / "blind_bottleneck_diagnostics.json"
    if cdb_path.exists():
        try:
            cdb = json.loads(cdb_path.read_text(encoding="utf-8"))
            blind_cdb = cdb.get("blind_cross_db", {}) or {}
            mixed_cdb = cdb.get("mixed_cross_db", {}) or {}
            summary["cross_db_overlap_audit"] = blind_cdb.get("overlap_audit")
            summary["cross_db_blind_paired_tests"] = {
                "raw_all_external_point_metrics": {
                    "hybrid": {
                        "auroc": blind_cdb.get("auroc"),
                        "auprc": blind_cdb.get("auprc"),
                        "auroc_ci": [blind_cdb.get("auroc_ci_lower"), blind_cdb.get("auroc_ci_upper")],
                        "auprc_ci": [blind_cdb.get("auprc_ci_lower"), blind_cdb.get("auprc_ci_upper")],
                    },
                    "gat_only": {
                        "auroc": (blind_cdb.get("gat_only_ablation") or {}).get("auroc"),
                        "auprc": (blind_cdb.get("gat_only_ablation") or {}).get("auprc"),
                        "auroc_ci": [
                            (blind_cdb.get("gat_only_ablation") or {}).get("auroc_ci_lower"),
                            (blind_cdb.get("gat_only_ablation") or {}).get("auroc_ci_upper"),
                        ],
                        "auprc_ci": [
                            (blind_cdb.get("gat_only_ablation") or {}).get("auprc_ci_lower"),
                            (blind_cdb.get("gat_only_ablation") or {}).get("auprc_ci_upper"),
                        ],
                    },
                },
                "paired_hybrid_vs_gat_only": blind_cdb.get("paired_hybrid_vs_gat_only"),
            }
            summary["cross_db_blind_slice_metrics"] = blind_cdb.get("slice_metrics")
            summary["cross_db_mixed_subset_asymmetry"] = mixed_cdb.get("subset_asymmetry")
            summary["cross_db_blind_strict_unseen_pair_metrics"] = blind_cdb.get("strict_unseen_pair_metrics")
            if diag_path.exists():
                diag = json.loads(diag_path.read_text(encoding="utf-8"))
                summary["cross_db_blind_diagnostics"] = {
                    "generated_at": diag.get("generated_at"),
                    "checkpoint_provenance": diag.get("checkpoint_provenance"),
                    "smiles_rdkit_audit": diag.get("smiles_rdkit_audit"),
                    "pipeline_parity": diag.get("pipeline_parity"),
                    "external_blind_paired_tests": diag.get("external_blind_paired_tests"),
                    "blind_bottleneck_diagnosis": diag.get("blind_bottleneck_diagnosis"),
                }
        except Exception as exc:
            print(f"[stats] could not ingest cross-DB diagnostics: {exc}")

    save_json(OUT_DIR / "stats_summary.json", summary)
    print(f"[saved] {OUT_DIR / 'stats_summary.json'}")
    print("Paired t-tests (cold_test, matched folds):")
    for r in paired_tests["cold_test"]:
        print(f"  {r['comparison']}: diff={r['mean_difference']:+.4f} d={r['cohen_d_paired']:+.2f} t={r['paired_t_statistic']:+.2f} p={r['p_value']:.4g}")
    print("Kruskal-Wallis (cold_test AUROC):", kw_results["cold_test"]["auroc"])
    print("VIF top 3:", vif_df.head(3)[["feature", "vif"]].to_dict(orient="records"))
    print("NEXUSDDI cold spec all_pass:", spec["evaluations"]["NEXUSDDI_cold_test"]["all_pass"])


if __name__ == "__main__":
    main()
