"""Paired test-set statistical inference for Phase 2 variants (a/b/c).

Regenerates per-sample test predictions directly from the CPU Phase 2
checkpoints using the exact evaluation protocol from
``scripts/run_phase2_ablations_gpu.py``, validates the regenerated point
metrics against ``results/phase2/ablation_results.json``, then runs:

  * shared stratified bootstrap resampling (n_boot=200) within each split,
    shared across variants so paired differences use the same resamples;
  * paired bootstrap delta 95% CIs and two-sided bootstrap p-values;
  * paired t-tests on the paired bootstrap metric draws;
  * Welch t-tests on the bootstrap metric draws;
  * Kruskal-Wallis omnibus tests across all variants per split/metric;
  * Cohen's d for paired bootstrap deltas;
  * per-sample paired t-tests for Brier score and log-loss.

Outputs under ``results/phase2/sir_checklist/``:
  - ``statistical_tests_test_set.csv``
  - ``test_predictions_phase2.npz``
  - ``statistical_tests_parity_test_set.csv``
  - ``statistical_tests_test_set_metadata.json``
"""

from __future__ import annotations

import argparse
import json
import sys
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
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.phase2_common import (
    SIR_DIR,
    encode_all_drugs,
    load_ablation_data,
    load_cache,
    load_variant_bundle,
    predict_pairs,
)
from utils.calibration import apply_platt, apply_temperature

EPS = 1e-7
DIAG_BASIS = (
    "regenerated_raw_per_sample_predictions_from_phase2_checkpoints_"
    "cpu_exact_eval_protocol"
)
SPLITS = ("biosnap_cold_test", "biosnap_warm_test", "drugbank_heldout_test")
METRICS = (
    "auroc",
    "auprc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "brier",
    "log_loss",
)
THRESHOLD_FREE = {"auroc", "auprc", "brier", "log_loss"}
BINARY_METRICS = {"f1", "precision", "recall", "specificity"}


def _per_sample_nll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def _binary_point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(np.mean(_per_sample_nll(y, p))),
    }


def _binary_metrics_full(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    from scripts.run_phase2_ablations_gpu import _full_binary_metrics

    return _full_binary_metrics(y, p, threshold)


def _bootstrap_metric_arrays(
    y: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    resamples: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute bootstrap draws for all metrics for one variant (already point-validated)."""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    loss_brier = (p - y) ** 2
    loss_nll = _per_sample_nll(y, p)
    out: dict[str, list[float]] = {m: [] for m in METRICS}
    for idx in resamples:
        yb = y[idx]
        pb = p[idx]
        pred = (pb >= float(threshold)).astype(np.int64)
        tp = int(np.sum((pred == 1) & (yb == 1)))
        tn = int(np.sum((pred == 0) & (yb == 0)))
        fp = int(np.sum((pred == 1) & (yb == 0)))
        fn = int(np.sum((pred == 0) & (yb == 1)))
        out["auroc"].append(float(roc_auc_score(yb, pb)))
        out["auprc"].append(float(average_precision_score(yb, pb)))
        out["f1"].append(float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
        out["precision"].append(float(tp / (tp + fp)) if (tp + fp) else 0.0)
        out["recall"].append(float(tp / (tp + fn)) if (tp + fn) else 0.0)
        out["specificity"].append(float(tn / (tn + fp)) if (tn + fp) else 0.0)
        out["brier"].append(float(np.mean(loss_brier[idx])))
        out["log_loss"].append(float(np.mean(loss_nll[idx])))
    return {m: np.asarray(vals, dtype=np.float64) for m, vals in out.items()}


def _stratified_resamples(y: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Shared stratified bootstrap indices: resample positives and negatives with replacement."""
    y = np.asarray(y, dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    out: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        ip = rng.choice(pos, size=len(pos), replace=True)
        ineg = rng.choice(neg, size=len(neg), replace=True)
        out.append(np.concatenate([ip, ineg]))
    return out


def _bootstrap_p_two_sided(delta_draws: np.ndarray) -> float:
    b = len(delta_draws)
    # Add-one corrected sign-based two-sided bootstrap p-value.
    p_le = (int(np.sum(delta_draws <= 0.0)) + 1) / (b + 1)
    p_ge = (int(np.sum(delta_draws >= 0.0)) + 1) / (b + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def _compare_variants(
    split: str,
    metric: str,
    va: str,
    vb: str,
    points: dict[str, float],
    draws_by_variant: dict[str, dict[str, np.ndarray]],
    thresholds: dict[str, float],
    per_sample_losses: dict[str, dict[str, np.ndarray]],
    all_variant_draws: dict[str, np.ndarray],
    n_boot: int,
) -> dict[str, Any]:
    da = draws_by_variant[va][metric]
    db = draws_by_variant[vb][metric]
    delta = da - db
    delta_mean = float(np.mean(delta))
    delta_std = float(np.std(delta, ddof=1))
    ci_lo, ci_hi = np.percentile(delta, [2.5, 97.5])
    p_boot = _bootstrap_p_two_sided(delta)
    paired_t = stats.ttest_1samp(delta, 0.0)
    welch_t = stats.ttest_ind(da, db, equal_var=False)
    d_paired = delta_mean / delta_std if delta_std > 0 else float("nan")
    # Kruskal-Wallis omnibus across all available variants for this split/metric.
    groups = [draws_by_variant[v][metric] for v in sorted(all_variant_draws)]
    kw = stats.kruskal(*groups)
    row: dict[str, Any] = {
        "split": split,
        "metric": metric,
        "threshold_policy": (
            "threshold_free" if metric in THRESHOLD_FREE else "per_variant_val_tuned"
        ),
        "comparison": f"{va}_vs_{vb}",
        "variant_a": va,
        "variant_b": vb,
        "n_boot": int(n_boot),
        "point_a": float(points[va]),
        "point_b": float(points[vb]),
        "delta_a_minus_b": float(points[va] - points[vb]),
        "operating_threshold_a": (
            float("nan") if metric in THRESHOLD_FREE else float(thresholds[va])
        ),
        "operating_threshold_b": (
            float("nan") if metric in THRESHOLD_FREE else float(thresholds[vb])
        ),
        "bootstrap_delta_mean": delta_mean,
        "bootstrap_delta_std": delta_std,
        "bootstrap_ci_lower": float(ci_lo),
        "bootstrap_ci_upper": float(ci_hi),
        "p_bootstrap_two_sided": p_boot,
        "paired_t_bootstrap_stat": float(paired_t.statistic),
        "paired_t_bootstrap_p": float(paired_t.pvalue),
        "welch_t_bootstrap_stat": float(welch_t.statistic),
        "welch_t_bootstrap_p": float(welch_t.pvalue),
        "cohens_d_paired_bootstrap": float(d_paired),
        "kruskal_h_bootstrap_all_variants": float(kw.statistic),
        "kruskal_p_bootstrap_all_variants": float(kw.pvalue),
        "kruskal_groups": ",".join(sorted(all_variant_draws)),
        "per_sample_paired_t_stat": float("nan"),
        "per_sample_paired_t_p": float("nan"),
        "per_sample_mean_diff": float("nan"),
        "per_sample_cohens_d": float("nan"),
        "diagnostic_basis": DIAG_BASIS,
        "note": (
            "Regenerated raw per-sample test predictions from Phase 2 CPU checkpoints; "
            "shared stratified bootstrap resamples (n_boot=200) across variants within each split; "
            "operating thresholds are each variant's validation-tuned F1 threshold."
        ),
    }
    if metric in ("brier", "log_loss"):
        # Per-sample paired t-test on decomposable losses (variant_a minus variant_b).
        diff = per_sample_losses[va][metric] - per_sample_losses[vb][metric]
        t_ps = stats.ttest_1samp(diff, 0.0)
        std_diff = float(np.std(diff, ddof=1))
        row["per_sample_paired_t_stat"] = float(t_ps.statistic)
        row["per_sample_paired_t_p"] = float(t_ps.pvalue)
        row["per_sample_mean_diff"] = float(np.mean(diff))
        row["per_sample_cohens_d"] = (
            float(np.mean(diff) / std_diff) if std_diff > 0 else float("nan")
        )
        row["per_sample_n"] = int(len(diff))
    else:
        row["per_sample_n"] = None
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Test-set paired bootstrap statistics for Phase 2 variants.")
    parser.add_argument("--variants", nargs="+", default=["a", "b", "c"], choices=["a", "b", "c"])
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=Path, default=SIR_DIR)
    parser.add_argument("--results-json", type=Path, default=ROOT / "results" / "phase2" / "ablation_results.json")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    ablation = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    variants_res = ablation["variants"]
    variants = [v for v in args.variants if v in variants_res]

    graphs_full, feat = load_cache()
    data = load_ablation_data()

    splits_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("biosnap_cold_test", "biosnap_warm_test"):
        if split == "biosnap_cold_test":
            pairs = data["cold_test_pairs"].long().cpu().numpy().astype(np.int64)
            y = np.asarray(data["cold_test_y"]).astype(np.int64)
        else:
            pairs = data["warm_test_pairs"].long().cpu().numpy().astype(np.int64)
            y = np.asarray(data["warm_test_y"]).astype(np.int64)
        splits_pairs[split] = (pairs, y)
    db_pairs_list = data["db_test_pos"] + data["db_test_neg"]
    db_pairs = np.asarray(db_pairs_list, dtype=np.int64).reshape(-1, 2)
    db_y = np.array([1] * len(data["db_test_pos"]) + [0] * len(data["db_test_neg"]), dtype=np.int64)
    splits_pairs["drugbank_heldout_test"] = (db_pairs, db_y)

    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {v: {} for v in variants}
    thresholds: dict[str, dict[str, float]] = {v: {} for v in variants}
    calibration_params: dict[str, dict[str, Any]] = {v: {} for v in variants}
    parity_rows: list[dict[str, Any]] = []

    for variant in variants:
        print(f"[stats] regenerating test predictions for variant {variant} ...", flush=True)
        bundle = load_variant_bundle(variant, data, graphs_full, feat, dev)
        vres = variants_res[variant]
        cfg = vres.get("config", {})
        val_t = float(cfg.get("threshold", vres.get("best_val_threshold")))
        thresholds[variant] = {}
        calibration_params[variant] = {
            "val_tuned": val_t,
            "default_alert_threshold": float(cfg.get("default_alert_threshold", 0.36)),
            "platt": cfg.get("platt"),
            "temperature": cfg.get("temperature"),
        }
        emb_warm = encode_all_drugs(bundle, cold=False)
        for split in SPLITS:
            pairs, y = splits_pairs[split]
            if variant == "a" and split == "drugbank_heldout_test":
                continue
            if variant == "a":
                # Ensure BioSNAP pair indices fit the 645-drug variant (they do by split construction).
                if int(pairs.max()) >= bundle["n_drugs"]:
                    raise RuntimeError(f"BioSNAP pair out of range for variant a: max={pairs.max()}")
            if split == "biosnap_cold_test":
                emb = encode_all_drugs(bundle, cold=True)
            else:
                emb = emb_warm
            logits, probs, _ = predict_pairs(bundle, emb, torch.from_numpy(pairs).long())
            logits = np.asarray(logits, dtype=np.float64)
            probs = np.asarray(probs, dtype=np.float64)
            predictions[variant][split] = {
                "logits": logits,
                "probs": probs,
                "y": y.copy(),
                "pairs": pairs.copy(),
            }
            thresholds[variant][split] = val_t

            # Validate regenerated point metrics against ablation_results.json.
            reported_block = vres["metrics"].get(split, {})
            checks: list[tuple[str, str, np.ndarray, float]] = [
                ("metrics_at_0.36", "raw", probs, float(cfg.get("default_alert_threshold", 0.36))),
                ("metrics_at_val_tuned_threshold", "raw", probs, val_t),
            ]
            platt = cfg.get("platt")
            temp = cfg.get("temperature")
            if isinstance(platt, dict) and "a" in platt and "b" in platt:
                checks.append(
                    (
                        "metrics_platt_calibrated_at_0.5",
                        "platt",
                        apply_platt(logits, float(platt["a"]), float(platt["b"])),
                        0.5,
                    )
                )
            if isinstance(temp, dict) and "temperature" in temp:
                checks.append(
                    (
                        "metrics_temperature_calibrated_at_0.5",
                        "temperature",
                        apply_temperature(logits, float(temp["temperature"])),
                        0.5,
                    )
                )
            for block_key, mode, p_eval, thr in checks:
                reported = reported_block.get(block_key)
                if not isinstance(reported, dict):
                    continue
                recomputed = _binary_metrics_full(y, p_eval, thr)
                for metric_name in (
                    "auroc",
                    "auprc",
                    "f1",
                    "precision",
                    "recall",
                    "specificity",
                    "brier",
                    "nll",
                ):
                    rep_val = reported.get(metric_name)
                    rec_val = recomputed.get(metric_name)
                    if rep_val is None or rec_val is None:
                        continue
                    abs_diff = abs(float(rec_val) - float(rep_val))
                    parity_rows.append(
                        {
                            "variant": variant,
                            "split": split,
                            "block": block_key,
                            "score_mode": mode,
                            "threshold": float(thr),
                            "metric": metric_name,
                            "recomputed": float(rec_val),
                            "reported": float(rep_val),
                            "abs_diff": abs_diff,
                            "match_within_1e-4": bool(abs_diff <= 1e-4),
                        }
                    )
            print(
                f"[stats]   {split}: n={len(y)}, val_tuned threshold={val_t:.6f}",
                flush=True,
            )

    parity_df = pd.DataFrame(parity_rows)
    parity_path = out_dir / "statistical_tests_parity_test_set.csv"
    parity_df.to_csv(parity_path, index=False)
    n_mismatch = int((~parity_df["match_within_1e-4"]).sum()) if len(parity_df) else 0
    max_parity_diff = float(parity_df["abs_diff"].max()) if len(parity_df) else float("nan")
    print(
        f"[stats] parity checks: {len(parity_df)} metric comparisons, "
        f"max_abs_diff={max_parity_diff:.3e}, mismatches>1e-4={n_mismatch}",
        flush=True,
    )
    if n_mismatch:
        bad = parity_df[~parity_df["match_within_1e-4"]].sort_values("abs_diff", ascending=False).head(20)
        print(bad.to_string(index=False), flush=True)
        raise RuntimeError("Regenerated predictions do not match ablation_results.json parity tolerance")

    # Shared stratified bootstrap resamples per split, independent of variant.
    split_seeds = {
        "biosnap_cold_test": int(args.seed) + 11,
        "biosnap_warm_test": int(args.seed) + 22,
        "drugbank_heldout_test": int(args.seed) + 33,
    }
    resamples = {
        s: _stratified_resamples(splits_pairs[s][1], int(args.n_boot), seed=split_seeds[s])
        for s in SPLITS
    }

    test_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        _, y = splits_pairs[split]
        present = [v for v in variants if split in predictions[v]]
        if len(present) < 2:
            continue
        draws_by_variant: dict[str, dict[str, np.ndarray]] = {}
        per_sample_losses: dict[str, dict[str, np.ndarray]] = {}
        points_by_variant: dict[str, dict[str, float]] = {}
        for v in present:
            probs = predictions[v][split]["probs"]
            thr = thresholds[v][split]
            points_by_variant[v] = _binary_point_metrics(y, probs, thr)
            draws_by_variant[v] = _bootstrap_metric_arrays(y, probs, thr, resamples[split])
            per_sample_losses[v] = {
                "brier": (probs - y) ** 2,
                "log_loss": _per_sample_nll(y, probs),
            }
            # Sanity: bootstrap mean should be near point value.
        for metric_name in METRICS:
            points = {v: points_by_variant[v][metric_name] for v in present}
            all_variant_draws = {v: draws_by_variant[v][metric_name] for v in present}
            split_thresholds = {v: thresholds[v][split] for v in present}
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    va, vb = present[i], present[j]
                    row = _compare_variants(
                        split=split,
                        metric=metric_name,
                        va=va,
                        vb=vb,
                        points=points,
                        draws_by_variant=draws_by_variant,
                        thresholds=split_thresholds,
                        per_sample_losses=per_sample_losses,
                        all_variant_draws=all_variant_draws,
                        n_boot=int(args.n_boot),
                    )
                    test_rows.append(row)
        print(f"[stats] completed split {split} comparisons for {present}", flush=True)

    test_df = pd.DataFrame(test_rows)
    # Clean nullable per_sample_n representation: blank for non-loss rows in CSV.
    tests_path = out_dir / "statistical_tests_test_set.csv"
    test_df.to_csv(tests_path, index=False)

    # Save raw regenerated predictions as NPZ for reproducibility.
    npz_dict: dict[str, np.ndarray] = {}
    for split in SPLITS:
        pairs, y = splits_pairs[split]
        npz_dict[f"{split}__pairs"] = pairs.astype(np.int64)
        npz_dict[f"{split}__y"] = y.astype(np.int64)
        for v in variants:
            if split not in predictions[v]:
                continue
            npz_dict[f"{split}__{v}__logits"] = predictions[v][split]["logits"].astype(np.float32)
            npz_dict[f"{split}__{v}__probs"] = predictions[v][split]["probs"].astype(np.float32)
    pred_path = out_dir / "test_predictions_phase2.npz"
    np.savez_compressed(pred_path, **npz_dict)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_basis": DIAG_BASIS,
        "note": (
            "Regenerated raw per-sample predictions directly from Phase 2 checkpoints on CPU "
            "using the exact evaluation protocol; point metrics validated against ablation_results.json. "
            "Shared stratified bootstrap resamples were drawn within each split (positives and negatives "
            "resampled with replacement preserving class counts), n_boot=200."
        ),
        "n_boot": int(args.n_boot),
        "bootstrap_seed_base": int(args.seed),
        "bootstrap_split_seeds": split_seeds,
        "bootstrap_resampling": "stratified_within_split_shared_across_variants",
        "threshold_policy": {
            "threshold_free_metrics": sorted(THRESHOLD_FREE),
            "binary_metrics": sorted(BINARY_METRICS),
            "binary_threshold": "each variant's validation-tuned best-F1 threshold from checkpoints/ablation_results",
        },
        "validation_tuned_thresholds": {
            v: {s: float(thresholds[v][s]) for s in SPLITS if s in thresholds[v]} for v in variants
        },
        "splits": {s: {"n": int(len(splits_pairs[s][1])), "pos_rate": float(splits_pairs[s][1].mean())} for s in SPLITS},
        "parity": {
            "file": parity_path.name,
            "n_metric_comparisons": int(len(parity_df)),
            "max_abs_diff": max_parity_diff,
            "tolerance": 1e-4,
            "n_mismatch": n_mismatch,
        },
        "files": {
            "statistical_tests_test_set_csv": tests_path.name,
            "raw_predictions_npz": pred_path.name,
            "parity_csv": parity_path.name,
        },
        "p_value_definitions": {
            "p_bootstrap_two_sided": "Add-one corrected two-sided sign-based bootstrap p-value from paired delta draws.",
            "paired_t_bootstrap_p": "Two-sided one-sample t-test of paired bootstrap delta draws vs 0 (df=n_boot-1).",
            "welch_t_bootstrap_p": "Two-sided Welch t-test of the two variants' bootstrap metric draw distributions.",
            "kruskal_p_bootstrap_all_variants": "Kruskal-Wallis H test across all available variants' bootstrap metric draws for the split/metric.",
        },
    }
    meta_path = out_dir / "statistical_tests_test_set_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[stats] saved {tests_path}")
    print(f"[stats] saved {pred_path}")
    print(f"[stats] saved {parity_path}")
    print(f"[stats] saved {meta_path}")
    # Concise summary for console.
    cols = [
        "split",
        "metric",
        "comparison",
        "point_a",
        "point_b",
        "delta_a_minus_b",
        "bootstrap_ci_lower",
        "bootstrap_ci_upper",
        "p_bootstrap_two_sided",
    ]
    print(test_df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
