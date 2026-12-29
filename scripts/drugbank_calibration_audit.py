"""DrugBank cross-database calibration & threshold audit for Phase 2 variants b and c.

Reads only the authoritative converged metrics in
``results/phase2/ablation_results.json`` for ``drugbank_heldout_test`` and
compares four operating/calibration modes:

  1. raw score at legacy default 0.36
  2. raw score at validation-tuned best-F1 threshold (BioSNAP cold val)
  3. Platt-scaled probability at 0.50
  4. temperature-scaled probability at 0.50

It also appends the clinical-UI operating policy: recommended threshold,
abstention/manual-review band, domain-shift warning, and concise rationale.
When raw DrugBank test predictions from ``test_set_statistics.py`` are present,
observed three-way decision fractions under the abstention band are included.

Output:
  - ``results/phase2/sir_checklist/drugbank_calibration_summary.csv``
  - ``results/phase2/sir_checklist/drugbank_calibration_summary_metadata.json``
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

SIR_DIR = ROOT / "results" / "phase2" / "sir_checklist"

MODES = [
    (
        "raw_0.36",
        "raw_score_legacy_0.36",
        "metrics_at_0.36",
        False,
        "Legacy default 0.36; specificity is near chance on DrugBank, so it is not a safe cross-database default.",
    ),
    (
        "raw_val_tuned_f1",
        "raw_score_validation_tuned_best_f1",
        "metrics_at_val_tuned_threshold",
        True,
        "Recommended default for cross-DB use: preserves highest F1 among audited modes while materially improving specificity over raw 0.36; still cross-domain OOD and requires abstention/warning.",
    ),
    (
        "platt_0.5",
        "platt_calibrated_0.50",
        "metrics_platt_calibrated_at_0.5",
        False,
        "Not recommended for cross-DB: Brier/NLL do not improve and recall drops, especially for variant c; calibration was fit on BioSNAP, not DrugBank.",
    ),
    (
        "temperature_0.5",
        "temperature_calibrated_0.50",
        "metrics_temperature_calibrated_at_0.5",
        False,
        "Not recommended for cross-DB: Brier/NLL do not improve and recall drops versus raw/validation-tuned operating points; calibration was fit on BioSNAP.",
    ),
]

METRIC_COLS = [
    "auroc",
    "auprc",
    "f1",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "brier",
    "nll",
    "false_negative_rate",
    "false_positive_rate",
    "tp",
    "tn",
    "fp",
    "fn",
]


def _band_fractions(
    probs: np.ndarray, lower: float, upper: float
) -> tuple[float, float, float]:
    p = np.asarray(probs, dtype=np.float64)
    low = float(np.mean(p < lower))
    high = float(np.mean(p > upper))
    abstain = float(np.mean((p >= lower) & (p <= upper)))
    return low, abstain, high


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DrugBank calibration/threshold audit for Phase 2 b/c.")
    parser.add_argument(
        "--results-json",
        type=Path,
        default=ROOT / "results" / "phase2" / "ablation_results.json",
    )
    parser.add_argument(
        "--predictions-npz",
        type=Path,
        default=SIR_DIR / "test_predictions_phase2.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=SIR_DIR)
    parser.add_argument("--abstention-half-width", type=float, default=0.10)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation = json.loads(Path(args.results_json).read_text(encoding="utf-8"))

    raw_probs: dict[str, np.ndarray] = {}
    if Path(args.predictions_npz).exists():
        npz = np.load(args.predictions_npz)
        for v in ("b", "c"):
            key = f"drugbank_heldout_test__{v}__probs"
            if key in npz.files:
                raw_probs[v] = npz[key].astype(np.float64)

    rows: list[dict[str, Any]] = []
    for variant in ("b", "c"):
        vres = ablation["variants"].get(variant)
        if not vres:
            continue
        cfg = vres.get("config", {})
        db = vres.get("metrics", {}).get("drugbank_heldout_test", {})
        if "status" in db and "metrics_at_0.36" not in db:
            continue
        val_t = float(cfg.get("threshold", vres.get("best_val_threshold")))
        raw_default = float(cfg.get("default_alert_threshold", 0.36))
        band_lo = max(0.0, val_t - float(args.abstention_half_width))
        band_hi = min(1.0, val_t + float(args.abstention_half_width))

        # Baseline deltas vs legacy raw 0.36.
        base = db["metrics_at_0.36"]
        observed: dict[str, float] = {}
        if variant in raw_probs:
            low_f, abstain_f, high_f = _band_fractions(raw_probs[variant], band_lo, band_hi)
            observed = {
                "observed_negative_fraction_drugbank_test": low_f,
                "observed_abstain_fraction_drugbank_test": abstain_f,
                "observed_alert_fraction_drugbank_test": high_f,
            }
        else:
            observed = {
                "observed_negative_fraction_drugbank_test": float("nan"),
                "observed_abstain_fraction_drugbank_test": float("nan"),
                "observed_alert_fraction_drugbank_test": float("nan"),
            }

        for mode, mode_label, block_key, recommended, reason in MODES:
            block = db.get(block_key)
            if not isinstance(block, dict):
                continue
            row: dict[str, Any] = {
                "variant": variant,
                "variant_full": vres.get("variant_full"),
                "split": "drugbank_heldout_test",
                "n": int(block.get("n", db.get("n", 0))),
                "pos_rate": float(block.get("pos_rate", db.get("pos_rate", float("nan")))),
                "calibration_mode": mode,
                "calibration_mode_label": mode_label,
                "calibration_fit_source": "biosnap_warm_val_logits"
                if mode in ("platt_0.5", "temperature_0.5")
                else "none_raw_threshold",
                "operating_threshold": float(
                    block.get(
                        "threshold",
                        val_t if mode == "raw_val_tuned_f1" else raw_default if mode == "raw_0.36" else 0.5,
                    )
                ),
                "legacy_raw_0.36_threshold": raw_default,
                "validation_tuned_f1_threshold": val_t,
            }
            for col in METRIC_COLS:
                if col in block:
                    row[col] = float(block[col]) if col not in ("tp", "tn", "fp", "fn") else int(block[col])
                else:
                    row[col] = float("nan")
            row["delta_brier_vs_raw_0.36"] = (
                float(block["brier"] - base["brier"]) if "brier" in block and "brier" in base else float("nan")
            )
            row["delta_nll_vs_raw_0.36"] = (
                float(block["nll"] - base["nll"]) if "nll" in block and "nll" in base else float("nan")
            )
            row["delta_f1_vs_raw_0.36"] = (
                float(block["f1"] - base["f1"]) if "f1" in block and "f1" in base else float("nan")
            )
            row["delta_recall_vs_raw_0.36"] = (
                float(block["recall"] - base["recall"]) if "recall" in block and "recall" in base else float("nan")
            )
            row["delta_specificity_vs_raw_0.36"] = (
                float(block["specificity"] - base["specificity"])
                if "specificity" in block and "specificity" in base
                else float("nan")
            )
            row["recommended_for_cross_db_ui"] = bool(recommended)
            row["recommendation_reason"] = reason
            row["recommended_operating_threshold"] = val_t
            row["recommended_operating_mode"] = "raw_val_tuned_f1"
            row["recommended_operating_calibration"] = "none (raw sigmoid probability); do not apply Platt/temperature cross-DB"
            row["abstention_band_lower"] = band_lo
            row["abstention_band_upper"] = band_hi
            row["abstention_band_rule"] = (
                "p < lower => negative/low-risk; lower <= p <= upper => ABSTAIN/manual review; p > upper => alert/positive"
            )
            for k, v in observed.items():
                row[k] = float(v)
            row["domain_shift_warning_required"] = True
            row["domain_shift_warning_code"] = "CROSS_DB_OOD_DRUGBANK"
            row["domain_shift_warning_message"] = (
                "Cross-database / out-of-distribution use (DrugBank held-out): AUROC ~0.64 and specificity is low; "
                "do not use as standalone clinical decision support. Show a persistent domain-shift warning, "
                "use the validation-tuned threshold with ±0.10 abstention/manual-review band, and require local validation."
            )
            row["clinical_ui_policy"] = (
                "Default to validation-tuned F1 threshold; three-way decision (negative below t-0.10, "
                "ABSTAIN/manual review within ±0.10, alert above t+0.10); persistent DrugBank/cross-domain "
                "domain-shift banner; label probabilities research-use only; do not apply BioSNAP Platt/temperature "
                "scaling cross-DB; log overrides and route abstentions to pharmacist/clinician review."
            )
            row["raw_0.36_specificity"] = float(base.get("specificity", float("nan")))
            row["raw_0.36_recall"] = float(base.get("recall", float("nan")))
            row["raw_0.36_f1"] = float(base.get("f1", float("nan")))
            row["raw_0.36_brier"] = float(base.get("brier", float("nan")))
            row["raw_0.36_nll"] = float(base.get("nll", float("nan")))
            row["protocol"] = db.get("protocol", "")
            row["source_file"] = "results/phase2/ablation_results.json"
            row["evidence_basis"] = (
                "Converged ablation_results.json drugbank_heldout_test metrics (n=10,000; disjoint DrugBank pairs; "
                "sampled positives + degree-matched hard negatives); calibration fit on BioSNAP warm validation; "
                "operating threshold chosen on BioSNAP cold validation."
            )
            row["note"] = (
                "Audit of cross-DB calibration only; DrugBank metrics are far below BioSNAP warm-test performance and "
                "are not evidence of clinical readiness. Observed decision fractions are computed from raw regenerated "
                "DrugBank test probabilities where available."
            )
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = out_dir / "drugbank_calibration_summary.csv"
    df.to_csv(out_csv, index=False)

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": "results/phase2/ablation_results.json",
        "split": "drugbank_heldout_test",
        "variants": ["b", "c"],
        "modes": [m[0] for m in MODES],
        "recommended_mode": "raw_val_tuned_f1",
        "abstention_half_width": float(args.abstention_half_width),
        "abstention_bands": {
            v: {
                "threshold": float(
                    ablation["variants"][v].get("config", {}).get(
                        "threshold", ablation["variants"][v].get("best_val_threshold")
                    )
                ),
                "lower": max(
                    0.0,
                    float(
                        ablation["variants"][v]
                        .get("config", {})
                        .get("threshold", ablation["variants"][v].get("best_val_threshold"))
                    )
                    - float(args.abstention_half_width),
                ),
                "upper": min(
                    1.0,
                    float(
                        ablation["variants"][v]
                        .get("config", {})
                        .get("threshold", ablation["variants"][v].get("best_val_threshold"))
                    )
                    + float(args.abstention_half_width),
                ),
            }
            for v in ("b", "c")
            if v in ablation["variants"]
        },
        "policy": {
            "default_operating_point": "validation-tuned best-F1 raw probability threshold",
            "abstain_band": "±0.10 probability around the validation-tuned threshold -> abstain/manual review",
            "domain_shift_warning": "required for DrugBank/cross-domain inputs",
            "platt_temperature_cross_db": "not recommended",
        },
        "files": {"drugbank_calibration_summary_csv": out_csv.name},
    }
    meta_path = out_dir / "drugbank_calibration_summary_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[calib] saved {out_csv}")
    print(f"[calib] saved {meta_path}")
    show_cols = [
        "variant",
        "calibration_mode",
        "operating_threshold",
        "auroc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "brier",
        "nll",
        "recommended_for_cross_db_ui",
        "abstention_band_lower",
        "abstention_band_upper",
        "observed_abstain_fraction_drugbank_test",
    ]
    print(df[[c for c in show_cols if c in df.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
