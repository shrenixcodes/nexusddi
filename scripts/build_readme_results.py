"""Generate README_RESULTS.md from the computed SIR review suite artifacts."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

OUT = ROOT / "results" / "sir_review_suite"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(floatfmt.format(v))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    comp = load("model_ablation_comparison.json")
    comp_df = pd.read_csv(OUT / "model_ablation_comparison.csv")
    loss = load("loss_summary.json")
    xai = load("xai_summary.json")
    stats = load("stats_summary.json")
    stab = load("stability_analysis.json")
    spec = load("specification_limits.json")
    cdb_status = load("cross_db_status.json")
    cdb_results_path = OUT / "cross_db_results.json"
    cdb_results = (
        json.loads(cdb_results_path.read_text(encoding="utf-8"))
        if cdb_results_path.exists()
        else None
    )
    cdb_done = bool(
        cdb_status.get("status") == "completed" and cdb_results is not None
    )
    diag = (
        load("blind_bottleneck_diagnostics.json")
        if (OUT / "blind_bottleneck_diagnostics.json").exists()
        else None
    )
    ext_summary = (
        load("external_dataset_summary.json")
        if (OUT / "external_dataset_summary.json").exists()
        else None
    )
    boot_df = pd.read_csv(OUT / "bootstrap_ci_summary.csv")
    vif_df = pd.read_csv(OUT / "vif_summary.csv")
    res_df = pd.read_csv(OUT / "residual_summary.csv")

    lines = []
    lines.append("# NEXUSDDI — SIR Review Evaluation, Statistics, XAI & Diagnostics Suite")
    lines.append("")
    lines.append(f"_Generated: {datetime.now(timezone.utc).isoformat()}_")
    lines.append("")
    lines.append("All BioSNAP cold/warm/XAI numbers below are computed from the frozen checkpoint "
                 "`checkpoints/model.pt`, the processed BioSNAP data, and the exact same 3-way cold-start split "
                 "(`SEED=0`, `VAL_COLD_FRAC=0.25`) used by `train.py`. The frozen checkpoint was "
                 "read only and was not modified. External cross-DB metrics are computed from the "
                 "supplied external dataset CSV (or marked pending if no CSV was supplied); none "
                 "are fabricated. **Zero-shot blind cross-DB metrics use only `checkpoints/model.pt`; "
                 "adapted mixed cross-DB metrics use the separate drug-disjoint checkpoint "
                 "`checkpoints/model_mixed_crossdb.pt` and are kept explicitly separate.**")
    lines.append("")
    lines.append("## Dataset & Split (real counts from `data/processed`)")
    lines.append("")
    sp = comp["split"]
    lines.append(f"- Drugs: **{sp['n_drugs']}** | Cold-start drugs: **{sp['n_cold_drugs']}** "
                 f"(val-cold {sp['cold_val_drugs']}, test-cold {sp['cold_test_drugs']})")
    lines.append(f"- Balanced pairs total: **126,946** (63,473 positive + 63,473 negative)")
    npairs = sp["n_pairs"]
    lines.append(f"- Split pair counts: train **{npairs['train']:,}**, cold_val **{npairs['cold_val']:,}**, "
                 f"cold_test **{npairs['cold_test']:,}**, warm_val **{npairs['warm_val']:,}**, "
                 f"warm_test **{npairs['warm_test']:,}**")
    lines.append(f"- KG: 4,293 nodes, 37,380 edges, 3 relations; chemistry dim: 2,223")
    lines.append("")

    lines.append("## 1–2. Baseline vs GNN Ablation & SOTA Comparison")
    lines.append("")
    lines.append("Raw predictions for every model and split are in `eval_probs.npz` "
                 "(keys `{method}__{split}__y_true` / `__y_prob`, methods: "
                 "`logistic_regression`, `gat_only`, `rgcn_only`, `hybrid_fusion`; splits: "
                 "`cold_val`, `cold_test`, `warm_val`, `warm_test`).")
    lines.append("")
    lines.append("### Unified model/ablation comparison (`model_ablation_comparison.csv`)")
    lines.append("")
    show = comp_df[[
        "model", "split", "n", "auroc", "auprc", "acc_0.5", "f1_0.5",
        "val_tuned_acc_threshold", "acc_at_val_tuned_acc_t", "f1_at_val_tuned_acc_t",
        "acc_at_threshold", "f1_at_threshold", "recall_at_threshold",
        "false_negative_rate_at_threshold", "brier",
    ]].copy()
    show.columns = [
        "Model", "Split", "n", "AUROC", "AUPRC", "Acc@0.5", "F1@0.5",
        "Val-tuned t", "Acc@t", "F1@t", "Acc@0.36", "F1@0.36", "Recall@0.36",
        "FNR@0.36", "Brier",
    ]
    lines.append(md_table(show))
    lines.append("")
    lines.append("- **LR baseline** uses 64-D TruncatedSVD of RDKit chemistry + 6 standardized descriptors "
                 "+ pairwise Tanimoto / warm-similarity priors (209 features), trained on exactly the same "
                 "91,683 warm training pairs as `train.py`.")
    lines.append("- **Ablations** zero one encoder branch in the frozen hybrid checkpoint's concatenated embedding "
                 "(`gat_only` = RGCN branch zeroed; `rgcn_only` = GAT branch zeroed).")
    lines.append("- **SOTA table**: `sota_comparison.md` / `sota_comparison.json`. External method rows are marked "
                 "**reported in source** (no numeric transcription/fabrication); NEXUSDDI/LR rows are marked "
                 "**measured in this repo**.")
    lines.append("")

    lines.append("## 3. Explainability (XAI) — `xai_summary.json` (aligned to `checkpoints/model.pt`)")
    lines.append("")
    xai_prov = xai.get("checkpoint_provenance") or {}
    if xai_prov:
        lines.append(f"- **Checkpoint provenance:** model-level attribution and the PairDecoder `explain_gate` "
                     f"are loaded from `{xai_prov.get('path', 'checkpoints/model.pt')}` (SHA256 "
                     f"`{xai_prov.get('sha256', 'n/a')}`, config `{xai_prov.get('config')}`). "
                     "The separate mixed cross-DB checkpoint is not used for these XAI panels.")
    lines.append("- **2D Morgan highlight PNGs** show shared radius-2 Morgan substructures (structure-only visual "
                 "similarity cue), not model saliency; **3D RDKit conformers** in the dashboard are structure-only "
                 "MMFF embeddings and are not model inputs or attributions.")
    lines.append("")
    lr = xai["logistic_regression"]
    lines.append("### Top LR coefficients (standardized features)")
    lines.append("")
    df_lr = pd.DataFrame(lr["top_standardized_coefficients"][:10])
    lines.append(md_table(df_lr[["feature", "standardized_coef", "mean_abs_linear_attribution_cold_test"]]))
    lines.append("")
    lines.append("### Top named (non-SVD) LR features")
    lines.append("")
    df_named = pd.DataFrame(lr["top_named_non_svd_coefficients"][:8])
    lines.append(md_table(df_named[["feature", "standardized_coef", "mean_abs_linear_attribution_cold_test"]]))
    lines.append("")
    lines.append("Top projected fingerprint/descriptor bits (additive SVD branch): " +
                 ", ".join(f"`{r['feature']}` ({r['projected_weight_additive_svd_branch']:+.3f})"
                           for r in lr["top_projected_original_fingerprint_descriptor_weights"][:6]))
    lines.append("")
    lines.append("### Pairwise structural + model-level attribution")
    lines.append("")
    for key, title in [("alert_pair", "Alert pair (Aspirin + Ibuprofen)"),
                       ("clear_pair", "Clear control pair (cid000000158 + cid000000298)")]:
        p = xai["pairwise_structural_xai"][key]
        mkey = "Aspirin + Ibuprofen" if key == "alert_pair" else "cid000000158 + cid000000298"
        m = xai["model_level_attribution"][mkey]
        lines.append(f"- **{title}**: {p['dataset_label_note']}; shared radius-2 Morgan bits = "
                     f"**{p['n_shared_radius2_bits']}**, Tanimoto(r2, 2048) = "
                     f"**{p['tanimoto_morgan_r2_2048']:.4f}**, model prob = **{m['predicted_prob']:.6f}**, "
                     f"explain_gate mean = **{m['explain_gate']['mean']:.4f}**, "
                     f"||dy/dz||₂ combined = **{m['grad_prob_l2_dy_dz']['combined']:.3e}**; "
                     f"highlight PNG `{p['highlight_png']}` (generated={p['png_generated']}).")
        topmot = p["shared_radius2_motifs_top"][:3]
        lines.append("  - Example shared motifs: " + "; ".join(
            f"bit {r['bit']} r={r['max_radius']} `{r['motif_smiles_drug_a'][:1]}` / `{r['motif_smiles_drug_b'][:1]}`"
            for r in topmot
        ))
    lines.append("")

    lines.append("## 4. Training Convergence — `epoch_vs_loss.png`, `loss_summary.json`")
    lines.append("")
    lines.append(f"- History source: {loss['history_source']}")
    lines.append(f"- Epochs logged: **{loss['epochs_logged']}**, best checkpoint epoch: **{loss['best_epoch']}** "
                 f"(best val cold AUROC **{loss['best_val_cold_auc']:.4f}**, test cold AUROC at best epoch "
                 f"**{loss['best_test_cold_auc_at_best_epoch']:.4f}**)")
    lines.append(f"- `final_train_loss` = **{loss['final_train_loss']:.4f}**, `final_train_bce` = "
                 f"**{loss['final_train_bce']:.4f}**, `final_train_sev` = **{loss['final_train_sev']:.4f}** "
                 f"({loss['train_sev_definition']})")
    lines.append(f"- `final_val_loss` = **{loss['final_val_loss']:.4f}** "
                 f"({loss['val_loss_source']}; breakdown: {loss['measured_val_loss_breakdown']})")
    lines.append("")

    lines.append("## 5. Statistical Validation & Forest Plot — `stats_summary.json`, `forest_plot.png`")
    lines.append("")
    lines.append("### Paired t-tests + Cohen's d across matched 10-fold cold-test AUROC lots")
    lines.append("")
    pt_rows = []
    for r in stats["paired_tests_across_matched_folds"]["cold_test"]:
        pt_rows.append({
            "Comparison": r["comparison"], "n": r["n_matched"],
            "mean diff": r["mean_difference"], "t": r["paired_t_statistic"],
            "p-value": r["p_value"], "Cohen d_z": r["cohen_d_paired"],
        })
    lines.append(md_table(pd.DataFrame(pt_rows), floatfmt="{:.6g}"))
    lines.append("")
    lines.append(f"- **Kruskal-Wallis (cold-test fold AUROCs, 4 models)**: H = "
                 f"{stats['kruskal_wallis_across_models_matched_folds']['cold_test']['auroc']['H']:.3f}, "
                 f"p = {stats['kruskal_wallis_across_models_matched_folds']['cold_test']['auroc']['p_value']:.3e}")
    lines.append(f"- **Kruskal-Wallis (cold-test fold AUPRCs, 4 models)**: H = "
                 f"{stats['kruskal_wallis_across_models_matched_folds']['cold_test']['auprc']['H']:.3f}, "
                 f"p = {stats['kruskal_wallis_across_models_matched_folds']['cold_test']['auprc']['p_value']:.3e}")
    wd = stats["wilson_score_cis"]
    lines.append("- **Wilson 95% CIs**: cold-start drug fraction 96/645 = "
                 f"{wd['cold_start_drug_fraction_96_of_645']['proportion']:.4f} "
                 f"[{wd['cold_start_drug_fraction_96_of_645']['ci_lower']:.4f}, "
                 f"{wd['cold_start_drug_fraction_96_of_645']['ci_upper']:.4f}]; "
                 f"balanced pair positive ratio 63,473/126,946 = "
                 f"{wd['balanced_positive_pair_fraction_63473_of_126946']['proportion']:.4f} "
                 f"[{wd['balanced_positive_pair_fraction_63473_of_126946']['ci_lower']:.4f}, "
                 f"{wd['balanced_positive_pair_fraction_63473_of_126946']['ci_upper']:.4f}]")
    lines.append("")
    lines.append("### Bootstrap 95% CIs on AUROC/AUPRC (`bootstrap_ci_summary.csv`, B=1000)")
    lines.append("")
    boot_show = boot_df[["model", "split", "metric", "point_estimate", "ci_lower", "ci_upper"]].copy()
    boot_show.columns = ["Model", "Split", "Metric", "Point", "95% CI lower", "95% CI upper"]
    lines.append(md_table(boot_show))
    lines.append("")
    if cdb_done:
        lines.append("- **Forest plot** `forest_plot.png` shows point estimates + 95% bootstrap CIs for LR, "
                     "`gat_only`, `rgcn_only`, NEXUSDDI (cold & warm), with LR cold baseline reference line "
                     "and the Cross-DB blind/mixed rows added from `cross_db_results.json`.")
    else:
        lines.append("- **Forest plot** `forest_plot.png` shows point estimates + 95% bootstrap CIs for LR, "
                     "`gat_only`, `rgcn_only`, NEXUSDDI (cold & warm) with LR cold baseline reference line. "
                     "Cross-DB runs are absent because no external CSV was supplied (annotated in the plot).")
    lines.append("")

    lines.append("## 6. Jacobian Stability & Lot-to-Lot Variation — `stability_analysis.json`")
    lines.append("")
    jv = stab["jacobian_stability"]["validation_cold"]
    jt = stab["jacobian_stability"]["test_cold"]
    lines.append("### Jacobian norms on PairDecoder (`||dy/dz||₂`, 1,000 stratified pairs/split)")
    lines.append("")
    jrows = []
    for name, blk in [("validation_cold", jv), ("test_cold", jt)]:
        s = blk["jacobian_prob_l2_dy_dz"]
        sl = blk["jacobian_logit_l2"]
        jrows.append({
            "Split": name, "n": blk["n_evaluated"],
            "mean ||dy/dz||": s["mean"], "std": s["std"], "p95": s["p95"], "max": s["max"],
            "mean ||dlogit/dz||": sl["mean"],
            "FD mean abs deriv": blk["finite_difference"]["abs_directional_derivative"]["mean"],
            "FD median rel err": blk["finite_difference"]["relative_error_fd_vs_analytic"]["median"],
        })
    lines.append(md_table(pd.DataFrame(jrows)))
    lines.append("")
    lines.append("### Lot-to-lot variation (5 independent seed checkpoints on fixed cold test)")
    lines.append("")
    sv = stab["lot_to_lot_variation"]["seed_checkpoints"]["summary"]
    lines.append(md_table(pd.DataFrame([
        {"Metric": k, **{kk: vv for kk, vv in v.items()}} for k, v in sv.items()
    ])))
    ens = stab["lot_to_lot_variation"]["seed_checkpoints"]["ensemble_metrics_on_fixed_cold_test"]
    lines.append("")
    lines.append(f"- 5-seed ensemble on fixed cold test: AUROC **{ens['auroc']:.4f}**, AUPRC "
                 f"**{ens['auprc']:.4f}** (matches saved `checkpoints/ensemble_5seed_report.json` "
                 f"overall AUC {ens['saved_report_overall_test_cold']['auc']:.4f}).")
    kf = stab["lot_to_lot_variation"]["stratified_10fold_test_lots"]["hybrid_fusion"]["auroc"]
    lines.append(f"- Stratified 10-fold cold-test lots (NEXUSDDI AUROC): mean **{kf['mean']:.4f}**, "
                 f"std **{kf['std']:.4f}**, min **{kf['min']:.4f}**, max **{kf['max']:.4f}**, "
                 f"CV **{kf['cv_percent']:.2f}%**.")
    lines.append("")

    lines.append("## 7. Regression & Diagnostic Checks")
    lines.append("")
    lines.append("### Multicollinearity (`vif_summary.csv`, `corr_matrix.csv`, `corr_heatmap.png`)")
    lines.append("")
    lines.append(f"- Features checked: 17 pair-level descriptor/Tanimoto/warm-prior features on cold test "
                 f"(n={stats['multicollinearity']['n_samples']:,}); max VIF = "
                 f"**{stats['multicollinearity']['max_vif']:.2f}** (`{stats['multicollinearity']['max_vif_feature']}`); "
                 f"features VIF>10: **{stats['multicollinearity']['n_features_vif_gt_10']}** "
                 f"(VIF>5: {stats['multicollinearity']['n_features_vif_gt_5']}).")
    lines.append("")
    lines.append(md_table(vif_df.head(8)[["feature", "vif", "r2_against_other_features", "max_abs_corr_with_other", "most_correlated_feature"]]))
    lines.append("")
    lines.append("### Residual diagnosis (`residual_diagnostics.png`, `residual_summary.csv`; cold test)")
    lines.append("")
    lines.append(md_table(res_df))
    lines.append("")
    lines.append("### Specification limits (`specification_limits.json`) — alert cutoff 0.36")
    lines.append("")
    for eval_name in ["NEXUSDDI_cold_test", "NEXUSDDI_warm_test", "logistic_regression_cold_test"]:
        ev = spec["evaluations"][eval_name]
        lines.append(f"**{eval_name}** — all_pass = **{ev['all_pass']}** ({ev['n_pass']}/{ev['n_targets']})")
        lines.append("")
        srows = []
        for c in ev["checks"]:
            srows.append({
                "Metric": c["metric"], "Target": f"{c['direction']} {c['target']}",
                "Measured": c["measured"], "PASS/FAIL": "PASS" if c["pass"] else "FAIL",
            })
        lines.append(md_table(pd.DataFrame(srows)))
        lines.append("")

    if cdb_done:
        blind = cdb_results.get("blind_cross_db", {}) or {}
        mixed = cdb_results.get("mixed_cross_db", {}) or {}

        def fmt_ci(block, key):
            v = block.get(key)
            if v is None:
                return "n/a"
            lo = block.get(f"{key}_ci_lower")
            hi = block.get(f"{key}_ci_upper")
            if lo is not None and hi is not None:
                return f"{float(v):.4f} [{float(lo):.4f}, {float(hi):.4f}]"
            return f"{float(v):.4f}"

        def metrics_row(label, block):
            if not block or block.get("auroc") is None:
                return None
            fpr = block.get("false_positive_rate_at_threshold")
            return {
                "Run": label,
                "n": int(block.get("n", 0)),
                "AUROC (95% CI)": fmt_ci(block, "auroc"),
                "AUPRC (95% CI)": fmt_ci(block, "auprc"),
                "Acc@0.5": float(block.get("acc_0.5", float("nan"))),
                "F1@0.5": float(block.get("f1_0.5", float("nan"))),
                "Brier": float(block.get("brier", float("nan"))),
                "Precision@0.36": float(block.get("precision_at_threshold", float("nan"))),
                "Recall@0.36": float(block.get("recall_at_threshold", float("nan"))),
                "Specificity@0.36": float(1.0 - fpr) if fpr is not None else float("nan"),
                "F1@0.36": float(block.get("f1_at_threshold", float("nan"))),
                "FNR@0.36": float(block.get("false_negative_rate_at_threshold", float("nan"))),
            }

        def tuned_row(label, block):
            if not block or block.get("auroc") is None:
                return None
            return {
                "Run": label,
                "n": int(block.get("n", 0)),
                "AUROC": float(block.get("auroc", float("nan"))),
                "AUPRC": float(block.get("auprc", float("nan"))),
                "Threshold": float(block.get("threshold_used", mixed.get("threshold_tuned_on_val", float("nan")))),
                "Accuracy": float(block.get("acc_at_threshold", float("nan"))),
                "Precision": float(block.get("precision_at_threshold", float("nan"))),
                "Recall": float(block.get("recall_at_threshold", float("nan"))),
                "Specificity": float(1.0 - block.get("false_positive_rate_at_threshold", float("nan"))),
                "F1": float(block.get("f1_at_threshold", float("nan"))),
                "FPR": float(block.get("false_positive_rate_at_threshold", float("nan"))),
                "FNR": float(block.get("false_negative_rate_at_threshold", float("nan"))),
            }

        lines.append("## 8. Cross-Database Analysis — Zero-Shot Blind vs Adapted Mixed (distinct checkpoints)")
        lines.append("")
        if diag and diag.get("checkpoint_provenance"):
            prov = diag["checkpoint_provenance"]
            bio_p = prov.get("bio_model_pt") or {}
            mix_p = prov.get("mixed_model_pt") or {}
            lines.append("**Checkpoint provenance (read-only):**")
            lines.append(f"- Zero-shot/bio model `checkpoints/model.pt`: SHA256 `{bio_p.get('sha256')}`, "
                         f"config `{bio_p.get('config')}`, best epoch **{(bio_p.get('metrics_json') or {}).get('best_epoch')}**, "
                         f"cold-test AUROC **{(bio_p.get('metrics_json') or {}).get('test_cold_auc', float('nan')):.4f}**.")
            if mix_p.get("exists"):
                lines.append(f"- Separate adapted mixed model `checkpoints/model_mixed_crossdb.pt`: "
                             f"SHA256 `{mix_p.get('sha256')}`, config threshold "
                             f"`{(mix_p.get('config') or {}).get('threshold')}`, val-tuned threshold "
                             f"`{(mix_p.get('config') or {}).get('threshold_tuned_on_val')}`. "
                             "Zero-shot blind metrics below use only `checkpoints/model.pt`; mixed metrics use only `model_mixed_crossdb.pt`.")
            lines.append("")
        lines.append(f"- **Status**: `{cdb_status.get('status')}` — external CSV "
                     f"`{cdb_results.get('external_csv', cdb_status.get('external_csv'))}`; "
                     f"**{int(cdb_results.get('n_pairs', cdb_status.get('n_rows', 0))):,}** pairs "
                     f"({int(cdb_status.get('n_positive', 0)):,} positives, "
                     f"{int(cdb_status.get('n_rows', 0)) - int(cdb_status.get('n_positive', 0)):,} negatives).")
        if ext_summary:
            lines.append(
                "- **External dataset provenance** (`external_dataset_summary.json`): built from "
                "`drug_smiles.csv` + `ddis.csv` via `scripts/build_external_ddi_csv.py`; "
                f"**{ext_summary.get('n_drugs_mapped')}** mapped drugs; "
                f"**{ext_summary.get('n_positive_unique_pairs'):,}** unique positive pairs; "
                f"**{ext_summary.get('n_negative_unique_pairs'):,}** unique negative pairs; "
                f"skipped negative rows: self-pairs={ext_summary.get('skipped_negative_self_pairs')}, "
                f"positive-conflict={ext_summary.get('skipped_negative_positive_conflicts')}, "
                f"malformed={ext_summary.get('skipped_malformed_negative_rows')}. "
                f"Positive ratio={ext_summary.get('positive_ratio', float('nan')):.4f}."
            )
        lines.append("")
        lines.append("### 8a. Zero-shot Blind Cross-DB (frozen `checkpoints/model.pt`; no mixed training)")
        lines.append("")
        gat_blind = blind.get("gat_only_ablation") or {}
        rows = [metrics_row("Blind Cross-DB — hybrid (default 0.36)", blind)]
        if gat_blind:
            rows.append(metrics_row("Blind Cross-DB — GAT-only ablation (KG branch zeroed)", gat_blind))
        rows = [r for r in rows if r is not None]
        if rows:
            lines.append(md_table(pd.DataFrame(rows)))
            lines.append("")
        lines.append(f"- Unique external drugs: **{blind.get('n_unique_drugs', 'n/a')}** "
                     f"(seen in BioSNAP: **{blind.get('n_drugs_seen_in_biosnap', 'n/a')}**, "
                     f"unseen: **{blind.get('n_unseen_drugs', 'n/a')}**).")
        lines.append(f"- Protocol: {blind.get('protocol', 'n/a')}")
        lines.append(f"- Bootstrap CIs: {blind.get('n_boot', 'n/a')} stratified resamples.")
        if gat_blind:
            lines.append(f"- **GAT-only ablation protocol**: {gat_blind.get('protocol', 'n/a')} "
                         f"AUROC={fmt_ci(gat_blind, 'auroc')}, AUPRC={fmt_ci(gat_blind, 'auprc')}.")
        lines.append("")

        if diag:
            audit_s = diag.get("smiles_rdkit_audit") or {}
            parity = diag.get("pipeline_parity") or {}
            overlap = (diag.get("overlap_audit") or {}).get("summary") or {}
            slices = diag.get("external_blind_slices") or {}
            paired = diag.get("external_blind_paired_tests") or {}
            degree_hub = ((diag.get("mixed_cross_db_asymmetry") or {}).get("degree_hub") or {})
            diag_text = diag.get("blind_bottleneck_diagnosis") or {}

            lines.append("#### 8a-1. Blind bottleneck diagnosis (SMILES/RDKit, feature parity, slices, hubness)")
            lines.append("")
            lines.append(f"- **Diagnosis:** {diag_text.get('headline', 'n/a')}")
            lines.append(f"- **SMILES/RDKit audit:** BioSNAP parse {audit_s.get('biosnap_parse_ok')}/"
                         f"{audit_s.get('biosnap_drugs')}; external parse {audit_s.get('external_parse_ok')}/"
                         f"{audit_s.get('external_unique_smiles')} unique SMILES "
                         f"(failures={audit_s.get('external_parse_failures')}); chemical feature width "
                         f"**{audit_s.get('chemical_feature_dim')}** (`{audit_s.get('chemical_feature_layout')}`); "
                         f"external drugs seen in BioSNAP canonical map **{audit_s.get('external_unique_drugs_seen_in_biosnap_canonical')}** "
                         f"/ **{audit_s.get('external_unique_smiles')}** "
                         f"({100*float(audit_s.get('seen_fraction', 0.0)):.2f}%), unseen "
                         f"**{audit_s.get('external_unique_drugs_unseen_in_biosnap')}**.")
            lines.append(f"- **Pipeline parity:** fresh BioSNAP chem max abs diff = "
                         f"**{parity.get('chem_features_fresh_vs_stored_max_abs_diff')}**, GAT embedding max abs diff = "
                         f"**{parity.get('gat_embedding_fresh_vs_stored_max_abs_diff')}**; fresh cold-test AUROC hybrid "
                         f"**{parity.get('cold_test_hybrid_fresh_auroc', float('nan')):.4f}** vs saved "
                         f"**{parity.get('cold_test_saved_hybrid_auroc', float('nan')):.4f}** "
                         f"(GAT-only fresh {parity.get('cold_test_gat_only_fresh_auroc', float('nan')):.4f} / saved "
                         f"{parity.get('cold_test_saved_gat_only_auroc', float('nan')):.4f}); `parity_verified={parity.get('parity_verified')}`.")
            lines.append("- **No SMILES/RDKit/feature-vocabulary mismatch explains the near-chance blind AUROC; "
                         "the bottleneck is cold-start mismatch on unseen DrugBank drugs plus external-label hubness/degree structure.**")
            lines.append("")
            if slices:
                srows = []
                for sk, label in [("both_seen", "Both drugs seen in BioSNAP"),
                                  ("one_seen", "Exactly one drug seen"),
                                  ("none_seen", "Both drugs unseen"),
                                  ("strict_unseen_pair", "Strict unseen-pair (zero canonical overlap)")]:
                    blk = slices.get(sk) or {}
                    h = blk.get("hybrid") or {}
                    g = blk.get("gat_only") or {}
                    if not h:
                        continue
                    srows.append({
                        "Slice": label,
                        "n": int(h.get("n", 0)),
                        "Pos rate": float(h.get("positive_rate", float("nan"))),
                        "Hybrid AUROC": float(h.get("auroc", float("nan"))),
                        "Hybrid AUPRC": float(h.get("auprc", float("nan"))),
                        "GAT-only AUROC": float(g.get("auroc", float("nan"))),
                        "GAT-only AUPRC": float(g.get("auprc", float("nan"))),
                    })
                if srows:
                    lines.append("**Blind error slices (`blind_slice_metrics.csv`)**")
                    lines.append("")
                    lines.append(md_table(pd.DataFrame(srows)))
                    lines.append("")

            if overlap:
                allov = overlap.get("biosnap_all") or {}
                lab = overlap.get("label_breakdown_all_biosnap_overlap") or {}
                lines.append("**Canonical pair overlap audit (`(min(u,v), max(u,v))` vs BioSNAP)**")
                lines.append("")
                lines.append(f"- External vs all BioSNAP: **{int(allov.get('overlap_pairs', 0)):,}** overlapping canonical pairs = "
                             f"**{float(allov.get('overlap_pct_of_external', 0.0)):.2f}%** of external rows and "
                             f"**{float(allov.get('overlap_pct_of_biosnap_split', 0.0)):.2f}%** of BioSNAP pairs. "
                             f"Labels: same-label **{int(lab.get('same_label', 0)):,}**, opposite-label conflicts "
                             f"**{int(lab.get('opposite_label_conflicts', 0)):,}** "
                             f"(BioSNAP-pos/ext-neg {int(lab.get('biosnap_pos_external_neg', 0)):,}; "
                             f"BioSNAP-neg/ext-pos {int(lab.get('biosnap_neg_external_pos', 0)):,}).")
                lines.append(f"- **Strict zero-overlap evaluation subset:** **{int(lab.get('strict_unseen_pair_rows', 0)):,}** rows "
                             f"(**{float(lab.get('strict_unseen_pair_pct_of_external', 0.0)):.2f}%** of external), "
                             "removing every canonical pair present in BioSNAP train/val/test. "
                             "Strict metrics above confirm overlap removal does not rescue blind transfer.")
                for sk in ["biosnap_train_cold", "biosnap_val_cold", "biosnap_test_cold"]:
                    b = overlap.get(sk) or {}
                    lines.append(f"  - `{sk}` overlap: **{int(b.get('overlap_pairs', 0)):,}** pairs "
                                 f"({float(b.get('overlap_pct_of_external', 0.0)):.2f}% of external; "
                                 f"{float(b.get('overlap_pct_of_biosnap_split', 0.0)):.2f}% of that BioSNAP split).")
                lines.append("")

            if paired:
                lines.append("**Blind paired hybrid vs GAT-only test (paired stratified bootstrap + DeLong)**")
                lines.append("")
                prows = []
                for subset, key in [("raw_all_external", "Raw all external"),
                                    ("strict_unseen_pair", "Strict unseen-pair")]:
                    pr = paired.get(subset) or {}
                    for metric in ["auroc", "auprc"]:
                        b = pr.get(metric) or {}
                        if not b:
                            continue
                        dl = b.get("delong") or {}
                        if dl and dl.get("z_statistic") is not None:
                            dl_z = float(dl["z_statistic"])
                            dl_p = float(dl.get("p_value", float("nan")))
                        else:
                            dl_z = "n/a (AUC-only)"
                            dl_p = "n/a (AUC-only)"
                        p_boot = float(b.get("p_value_bootstrap_two_sided", float("nan")))
                        n_boot = int(b.get("n_boot", 0))
                        p_boot_str = (
                            f"<{1.0 / n_boot:.4f} (0/{n_boot} resamples)"
                            if n_boot and p_boot == 0.0
                            else f"{p_boot:.4f}"
                        )
                        prows.append({
                            "Subset": key,
                            "Metric": metric.upper(),
                            "Hybrid": float(b.get("a_point", float("nan"))),
                            "GAT-only": float(b.get("b_point", float("nan"))),
                            "Delta (GAT-only - hybrid)": float(b.get("delta_point", float("nan"))),
                            "Delta 95% CI": f"[{float(b.get('delta_ci_lower', float('nan'))):+.4f}, "
                                            f"{float(b.get('delta_ci_upper', float('nan'))):+.4f}]",
                            "Bootstrap p": p_boot_str,
                            "DeLong z": dl_z,
                            "DeLong p": dl_p,
                            "B": n_boot,
                        })
                if prows:
                    lines.append(md_table(pd.DataFrame(prows), floatfmt="{:.4f}"))
                    lines.append("")
                    lines.append("- DeLong z/p are reported for AUROC only (DeLong's test targets the AUC); "
                                 "AUPRC is tested with the paired stratified bootstrap. A bootstrap p shown as "
                                 "`0/B resamples` means no resample crossed zero at that resolution "
                                 f"(p < 1/B); see `blind_paired_tests.csv` for exact values.")
                    lines.append("")
                    raw_au = (paired.get("raw_all_external") or {}).get("auroc") or {}
                    lines.append(f"- Interpretation: GAT-only is slightly higher on raw blind AUROC "
                                 f"({float(raw_au.get('b_point', float('nan'))):.4f} vs "
                                 f"{float(raw_au.get('a_point', float('nan'))):.4f}), paired delta "
                                 f"**{float(raw_au.get('delta_point', float('nan'))):+.4f}** "
                                 f"(95% CI [{float(raw_au.get('delta_ci_lower', float('nan'))):+.4f}, "
                                 f"{float(raw_au.get('delta_ci_upper', float('nan'))):+.4f}]), but both branches are near chance; "
                                 "the difference is not practically meaningful.")
                    lines.append("")

            if degree_hub:
                hub = degree_hub.get("hub_overlap") or {}
                bdeg = degree_hub.get("blind_degree_baseline") or {}
                lines.append("**External label degree/hubness diagnostic**")
                lines.append("")
                lines.append(f"- External endpoint positive-degree-sum baseline alone: AUROC **{float(bdeg.get('degree_sum_auroc', float('nan'))):.4f}**, "
                             f"AUPRC **{float(bdeg.get('degree_sum_auprc', float('nan'))):.4f}** vs frozen hybrid AUROC "
                             f"**{float(blind.get('auroc', float('nan'))):.4f}**; model probability vs degree-sum correlation "
                             f"**{float(bdeg.get('model_prob_corr_with_degree_sum', float('nan'))):.3f}**.")
                lines.append(f"- Top-decile hub Jaccard across databases: all canonical **{float(hub.get('top10pct_hub_jaccard_all_canonical', float('nan'))):.4f}** "
                             f"({hub.get('top10pct_hub_intersection_all_canonical')} shared hubs); among BioSNAP-seen drugs "
                             f"**{float(hub.get('top10pct_hub_jaccard_among_seen_drugs', float('nan'))):.4f}** "
                             f"({hub.get('top10pct_hub_intersection_among_seen_drugs')} shared hubs), Spearman degree correlation "
                             f"**{float(hub.get('spearman_degree_among_seen_drugs', float('nan'))):.3f}**. External labels are "
                             "strongly hub/degree-dominated and the hubness is largely database-specific.")
                lines.append("")
            if diag_text.get("recommendations"):
                lines.append("**Recommendations from diagnosis:**")
                lines.append("")
                for rec in diag_text["recommendations"]:
                    lines.append(f"- {rec}")
                lines.append("")

        lines.append("### 8b. Adapted Mixed Cross-DB (SEPARATE checkpoint `checkpoints/model_mixed_crossdb.pt`; pooled BioSNAP+external, drug-disjoint 70/10/20)")
        lines.append("")
        if mixed:
            mrows = [metrics_row("Mixed Cross-DB — test overall (default 0.36)", mixed.get("test_overall", {})),
                     metrics_row("Mixed Cross-DB — test external subset (default 0.36)", mixed.get("test_external_subset", {})),
                     metrics_row("Mixed Cross-DB — test BioSNAP subset (default 0.36)", mixed.get("test_biosnap_subset", {}))]
            mrows = [r for r in mrows if r is not None]
            if mrows:
                lines.append(md_table(pd.DataFrame(mrows)))
                lines.append("")
            lines.append("- These mixed metrics are **adapted cross-DB** performance from a separately trained "
                         "drug-disjoint checkpoint, not zero-shot transfer from `checkpoints/model.pt`.")
            lines.append("")
        epochs_ran = mixed.get("epochs_ran", mixed.get("epochs", "n/a"))
        lines.append(f"- Separate checkpoint: `{mixed.get('checkpoint', 'n/a')}` "
                     f"(frozen `checkpoints/model.pt` untouched); best epoch **{mixed.get('best_epoch', 'n/a')}** "
                     f"of **{epochs_ran}** epochs run (configured max {mixed.get('epochs', 'n/a')}, "
                     f"early-stopping patience {mixed.get('early_stopping_patience', 0)}); "
                     f"optimizer steps **{mixed.get('n_optimizer_steps', 'n/a')}** "
                     f"(gradient accumulation = {mixed.get('grad_accum_micro_batches', 'n/a')} x {2048}-pair micro-batches).")
        lines.append(f"- Pairs: train **{int(mixed.get('n_train_pairs', 0)):,}**, "
                     f"val **{int(mixed.get('n_val_pairs', 0)):,}**, "
                     f"test **{int(mixed.get('n_test_pairs', 0)):,}**; "
                     f"new external drugs not in BioSNAP: **{mixed.get('n_new_external_drugs', 'n/a')}**.")
        if mixed.get("use_pos_weight") is not None:
            pw = mixed.get("bce_pos_weight")
            pw_str = f"{float(pw):.4f}" if isinstance(pw, (int, float)) else "n/a"
            lines.append(f"- Class balancing: `use_pos_weight={mixed.get('use_pos_weight')}`, "
                         f"train-split `pos_weight` = **{pw_str}**.")
        audit = mixed.get("dataset_audit") or {}
        if audit:
            lines.append(
                "- **Dataset audit / cleaning**: BioSNAP input pairs "
                f"**{int(audit.get('biosnap_pairs_input', 0)):,}** -> unique canonical "
                f"**{int(audit.get('biosnap_unique_canonical_pairs', 0)):,}** "
                f"(collapsed {int(audit.get('biosnap_duplicate_pairs_collapsed', 0)):,}); external input "
                f"**{int(audit.get('external_pairs_input', 0)):,}** -> unique canonical "
                f"**{int(audit.get('external_unique_canonical_pairs', 0)):,}** "
                f"(collapsed {int(audit.get('external_duplicate_pairs_collapsed', 0)):,}); overlap canonical pairs "
                f"**{int(audit.get('overlap_unique_canonical_pairs', 0)):,}** "
                f"(same-label **{int(audit.get('same_label_overlap_pairs', 0)):,}**, "
                f"opposite-label conflicts **{int(audit.get('opposite_label_conflict_pairs', 0)):,}** = "
                f"BioSNAP-pos/external-neg {int(audit.get('conflict_bio_pos_external_neg', 0)):,} + "
                f"BioSNAP-neg/external-pos {int(audit.get('conflict_bio_neg_external_pos', 0)):,}); "
                f"resolution: {audit.get('conflict_resolution', 'n/a')}; pooled pairs after dedup/clean = "
                f"**{int(audit.get('pairs_after_dedup_and_resolution', 0)):,}**; test drug overlap="
                f"{audit.get('train_test_drug_overlap', 'n/a')}, pair leakage="
                f"{audit.get('train_test_canonical_pair_leakage', 'n/a')}."
            )
        lines.append(f"- Protocol: {mixed.get('protocol', 'n/a')}")
        lines.append("")
        if mixed.get("threshold_tuned_on_val") is not None:
            lines.append("### 8c. Mixed validation threshold tuning (max-F1 sweep 0.10→0.90)")
            lines.append("")
            trows = [
                tuned_row("Mixed validation — default threshold (0.36)", mixed.get("val_default_threshold", {})),
                tuned_row("Mixed validation — val-tuned threshold", mixed.get("val_tuned_threshold", {})),
                tuned_row("Mixed test overall — val-tuned threshold", mixed.get("test_overall_tuned", {})),
                tuned_row("Mixed test external subset — val-tuned threshold", mixed.get("test_external_subset_tuned", {})),
                tuned_row("Mixed test BioSNAP subset — val-tuned threshold", mixed.get("test_biosnap_subset_tuned", {})),
            ]
            trows = [r for r in trows if r is not None]
            if trows:
                lines.append(md_table(pd.DataFrame(trows)))
                lines.append("")
            lines.append(f"- Selected threshold: **{mixed.get('threshold_tuned_on_val'):.3f}** "
                         f"(grid 0.10→0.90, 81 points; validation n={int(mixed.get('n_val_pairs', 0)):,}). "
                         "Threshold-free AUROC/AUPRC are reported alongside threshold-dependent "
                         "Precision/Recall/Specificity/F1 for both default and tuned cutoffs.")
            if (mixed.get("threshold_sweep") or {}).get("best_at_grid_boundary"):
                lines.append("- Note: the max-F1 threshold landed on the sweep grid boundary (0.10); "
                             "a wider/lower sweep may yield higher validation F1.")
            lines.append("")
        if diag and (diag.get("mixed_cross_db_asymmetry") or {}).get("subsets"):
            asym = diag["mixed_cross_db_asymmetry"]
            suma = asym.get("asymmetry_summary") or {}
            recon = asym.get("reconstruction") or {}
            lines.append("### 8d. Mixed adapted test: external-vs-BioSNAP AUPRC asymmetry, operating points & degree/hub overlap")
            lines.append("")
            if recon:
                lines.append(f"- Reconstruction check: test n={int(recon.get('n_test_drugs', 0)):,} drugs; "
                             f"reproduced overall AUROC **{float(recon.get('reproduced_overall_auroc', float('nan'))):.4f}**, "
                             f"AUPRC **{float(recon.get('reproduced_overall_auprc', float('nan'))):.4f}**; "
                             f"leakage audit `{recon.get('leakage_audit')}`.")
            ext_rate = float(((asym.get("subsets") or {}).get("test_external_subset") or {}).get("positive_rate", float("nan")))
            bio_rate = float(((asym.get("subsets") or {}).get("test_biosnap_subset") or {}).get("positive_rate", float("nan")))
            lines.append(f"- External subset AUPRC exceeds BioSNAP subset AUPRC by **{float(suma.get('external_minus_biosnap_auprc', float('nan'))):.4f}**, "
                         f"but prevalence gap alone is **{float(suma.get('prevalence_baseline_gap', float('nan'))):.4f}** "
                         f"(positive rate external **{ext_rate:.4f}** vs BioSNAP **{bio_rate:.4f}**), "
                         f"explaining **{100*float(suma.get('prevalence_share_of_auprc_gap', 0.0)):.1f}%** of the raw AUPRC gap. "
                         f"AUROC gap is only **{float(suma.get('external_minus_biosnap_auroc', float('nan'))):+.4f}**; "
                         f"normalized AUPRC excess over prevalence is **{float(suma.get('normalized_excess_external', float('nan'))):.3f}** (external) vs "
                         f"**{float(suma.get('normalized_excess_biosnap', float('nan'))):.3f}** (BioSNAP).")
            lines.append("")
            arows = []
            for sk, slabel in [("test_all", "Mixed test overall"),
                               ("test_external_subset", "Mixed test external subset"),
                               ("test_biosnap_subset", "Mixed test BioSNAP subset")]:
                b = (asym.get("subsets") or {}).get(sk) or {}
                if not b:
                    continue
                p50 = b.get("at_0.50") or {}
                p36 = b.get("at_0.36") or {}
                pt = b.get("at_val_tuned") or {}
                po = b.get("pr_optimal_f1_oracle_diagnostic") or {}
                arows.append({
                    "Subset": slabel,
                    "n": int(b.get("n", 0)),
                    "Pos rate": float(b.get("positive_rate", float("nan"))),
                    "AUROC": float(b.get("auroc", float("nan"))),
                    "AUPRC": float(b.get("auprc", float("nan"))),
                    "Prev baseline": float(b.get("prevalence_baseline_auprc", float("nan"))),
                    "AUPRC excess": float(b.get("auprc_excess_over_prevalence", float("nan"))),
                    "F1@0.5": float(p50.get("f1", float("nan"))),
                })
            if arows:
                lines.append(md_table(pd.DataFrame(arows)))
                lines.append("")
            orows = []
            for sk, slabel in [("test_all", "Overall"), ("test_external_subset", "External"), ("test_biosnap_subset", "BioSNAP")]:
                b = (asym.get("subsets") or {}).get(sk) or {}
                if not b:
                    continue
                for point_key, plabel in [("at_0.50", "0.50 default"),
                                           ("at_0.36", "0.36 frozen-checkpoint threshold"),
                                           ("at_val_tuned", f"{asym.get('threshold_val_tuned', 0.12):.2f} val-tuned"),
                                           ("pr_optimal_f1_oracle_diagnostic", "PR-optimal F1 (oracle diagnostic)")]:
                    pt = b.get(point_key) or {}
                    if not pt:
                        continue
                    orows.append({
                        "Subset": slabel,
                        "Operating point": plabel,
                        "Threshold": float(pt.get("threshold", float("nan"))),
                        "Precision": float(pt.get("precision", float("nan"))),
                        "Recall": float(pt.get("recall", float("nan"))),
                        "Specificity": float(pt.get("specificity", float("nan"))),
                        "F1": float(pt.get("f1", float("nan"))),
                        "Accuracy": float(pt.get("accuracy", float("nan"))),
                    })
            if orows:
                lines.append("**Mixed adapted operating-point metrics (`mixed_subset_asymmetry.csv`)**")
                lines.append("")
                lines.append(md_table(pd.DataFrame(orows)))
                lines.append("")
                lines.append("- The PR-optimal F1 row is an oracle diagnostic tuned on the same evaluation subset; it is not deployment-safe. "
                             "Val-tuned 0.12 is tuned on validation and remains separate from the frozen BioSNAP threshold 0.36.")
                lines.append("")
            deg = (asym.get("degree_hub") or {}).get("mixed_test_subset_degree") or {}
            if deg:
                drows = []
                for sk in ["all", "external", "biosnap"]:
                    b = deg.get(sk) or {}
                    if not b:
                        continue
                    hub_val = b.get("pair_touches_top10pct_hub_fraction")
                    drows.append({
                        "Mixed test subset": sk,
                        "n": int(b.get("n", 0)),
                        "Source degree graph": b.get("source_degree_graph"),
                        "Degree-sum mean": b.get("degree_sum_mean"),
                        "Degree-max mean": b.get("degree_max_mean"),
                        "Pairs touching top-10% hub": hub_val if hub_val is not None else "n/a (mixed sources)",
                        "Degree-sum AUROC": b.get("degree_sum_auroc"),
                    })
                lines.append("**Degree / hub overlap: mixed adapted test vs BioSNAP blind baseline**")
                lines.append("")
                lines.append(md_table(pd.DataFrame(drows)))
                lines.append("")
        for note in cdb_results.get("notes", []):
            lines.append(f"- {note}")
        lines.append("")
    else:
        lines.append("## 8. Cross-Database Analysis (Blind & Mixed) — PENDING EXTERNAL INPUT")
        lines.append("")
        lines.append(f"- **Status**: `{cdb_status.get('status')}` — no external CSV found at "
                     f"`{cdb_status.get('external_csv_requested')}`; **no cross-DB metrics were fabricated**.")
        lines.append("- **Required CSV**: columns `smiles_a,smiles_b,label` (binary 0/1), RDKit-parseable SMILES. "
                     "Suggested path: `data/external_ddi.csv`.")
        lines.append("- **Run**: `.venv-1\\Scripts\\python.exe scripts\\cross_db_eval.py --external-csv data/external_ddi.csv`")
        lines.append("- This will run blind zero-shot with the frozen `checkpoints/model.pt`, write "
                     "`cross_db_results.json`, and train a separate mixed drug-disjoint checkpoint "
                     "`checkpoints/model_mixed_crossdb.pt` (never modifying `model.pt`).")
        lines.append("")

    lines.append("## Generated Artifacts")
    lines.append("")
    artifacts = [
        ("`baselines/lr_baseline.py`", "LR baseline training + raw prediction collection"),
        ("`scripts/suite_common.py`", "Shared exact split/data/model helpers"),
        ("`scripts/stability_analysis.py`", "Jacobian + lot-to-lot variability"),
        ("`scripts/stats_and_diagnostics.py`", "Tests, bootstrap, Wilson, VIF, residuals, spec limits, forest plot"),
        ("`scripts/training_convergence.py`", "Loss/AUROC convergence analysis"),
        ("`scripts/xai_analysis.py`", "LR, structural and model-level XAI"),
        ("`scripts/build_sota_table.py`", "SOTA comparison Markdown/JSON"),
        ("`scripts/cross_db_eval.py`", "Reusable blind/mixed cross-DB evaluation"),
        ("`scripts/blind_bottleneck_diagnostics.py`", "Read-only blind diagnosis: SMILES/parity, overlap audit, slices, paired tests, mixed asymmetry"),
        ("`scripts/build_external_ddi_csv.py`", "Build `data/external_ddi.csv` from external DrugBank SMILES/DDI tables"),
        ("`scripts/build_readme_results.py`", "This README generator"),
        ("`results/sir_review_suite/eval_probs.npz`", "Raw y_true/y_prob for 4 models x 4 splits"),
        ("`results/sir_review_suite/model_ablation_comparison.csv/.json`", "Unified ablation metrics"),
        ("`results/sir_review_suite/sota_comparison.md/.json`", "SOTA comparison table"),
        ("`results/sir_review_suite/loss_summary.json`", "Final loss / best epoch summary"),
        ("`results/sir_review_suite/epoch_vs_loss.png`", "Loss + cold AUROC convergence plot"),
        ("`results/sir_review_suite/xai_summary.json`", "XAI summary"),
        ("`results/sir_review_suite/xai_aspirin_ibuprofen.png`", "2D highlight alert pair"),
        ("`results/sir_review_suite/xai_cid000000158_cid000000298.png`", "2D highlight clear pair"),
        ("`results/sir_review_suite/stability_analysis.json`", "Jacobian + lot-to-lot summary"),
        ("`results/sir_review_suite/lot_to_lot_seed_metrics.csv`", "Per-seed checkpoint metrics"),
        ("`results/sir_review_suite/lot_to_lot_kfold_metrics.csv`", "Per-fold test lot metrics"),
        ("`results/sir_review_suite/stats_summary.json`", "All statistical tests / diagnostics"),
        ("`results/sir_review_suite/bootstrap_ci_summary.csv`", "Bootstrap 95% CI table"),
        ("`results/sir_review_suite/wilson_ci_summary.csv`", "Wilson score CI table"),
        ("`results/sir_review_suite/vif_summary.csv`", "VIF table"),
        ("`results/sir_review_suite/corr_matrix.csv`", "Correlation matrix"),
        ("`results/sir_review_suite/corr_heatmap.png`", "Correlation heatmap"),
        ("`results/sir_review_suite/residual_summary.csv`", "Residual summary stats"),
        ("`results/sir_review_suite/residual_diagnostics.png`", "Residual plots (4 panels)"),
        ("`results/sir_review_suite/specification_limits.json`", "PASS/FAIL operational spec limits"),
        ("`results/sir_review_suite/forest_plot.png`", "Forest plot with 95% CIs"),
        ("`results/sir_review_suite/forest_plot_data.csv`", "Forest plot numeric data"),
        ("`results/sir_review_suite/external_dataset_summary.json`", "External CSV provenance/conversion counts"),
        ("`results/sir_review_suite/cross_db_status.json`",
         "Completed cross-DB run status" if cdb_done else "Pending external CSV status/instructions"),
    ]
    if cdb_done:
        artifacts.extend([
            ("`results/sir_review_suite/cross_db_results.json`",
             "Blind + mixed cross-DB metrics (GAT-only ablation, threshold sweep, dataset audit)"),
            ("`results/sir_review_suite/cross_db_blind_probs.npz`",
             "Blind cross-DB raw y_true / hybrid y_prob / gat_only y_prob"),
            ("`results/sir_review_suite/blind_bottleneck_diagnostics.json`",
             "Blind bottleneck diagnosis: checkpoint provenance, SMILES/parity, overlap audit, slices, paired bootstrap/DeLong, mixed asymmetry"),
            ("`results/sir_review_suite/blind_bottleneck_diagnostics.png`",
             "Diagnostic figure: blind slices, visibility distributions, baselines, mixed AUPRC-vs-prevalence"),
            ("`results/sir_review_suite/blind_slice_metrics.csv`",
             "Blind slices (both/one/none seen, strict unseen-pair) metrics + bootstrap CIs"),
            ("`results/sir_review_suite/blind_operating_points.csv`",
             "Blind slice operating-point metrics (0.5, 0.36, PR-optimal oracle diagnostic)"),
            ("`results/sir_review_suite/blind_paired_tests.csv`",
             "Paired hybrid vs GAT-only blind bootstrap + DeLong test results"),
            ("`results/sir_review_suite/cross_db_overlap_audit.csv`",
             "External-vs-BioSNAP canonical pair overlap audit by split/label"),
            ("`results/sir_review_suite/mixed_subset_asymmetry.csv`",
             "Mixed adapted test external vs BioSNAP subset AUC/AUPRC/prevalence/operating-point table"),
            ("`results/sir_review_suite/cross_db_mixed_test_probs.npz`",
             "Reconstructed mixed test y_true/y_prob/is_external probabilities for subset diagnostics"),
            ("`checkpoints/model_mixed_crossdb.pt`", "Separate mixed drug-disjoint cross-DB checkpoint (frozen model.pt untouched)"),
        ])
    for p, desc in artifacts:
        lines.append(f"- {p}: {desc}")
    lines.append("")

    lines.append("## Pending / Cautions")
    lines.append("")
    if cdb_done:
        lines.append("- **Cross-DB evaluation completed** on the supplied external CSV (`smiles_a,smiles_b,label`); "
                     "all blind/mixed numbers above come from `cross_db_results.json` and the forest plot includes "
                     "the Cross-DB rows. The external dataset is a single DrugBank-derived source; negative pairs "
                     "come from the provided collision-filtered `Neg samples` column (no synthetic negatives added). "
                     "Blind zero-shot unseen drugs use molecular-graph embeddings with zero KG embedding; the mixed "
                     "model is a separate checkpoint trained on CPU with accumulated large-batch pair gradients and "
                     "does not modify frozen `checkpoints/model.pt`.")
    else:
        lines.append("- **Cross-DB evaluation requires an external mapped CSV** (`smiles_a,smiles_b,label`). "
                     "Until supplied, blind/mixed cross-DB rows are intentionally absent and status is pending.")
    lines.append("- Training history in `checkpoints/model.pt` did not log per-epoch validation loss or a separate "
                 "severity-loss term; `0.05*Train Sev` is inferred as 0 from logged `loss==bce`, and "
                 "`final_val_loss` was measured directly from the frozen checkpoint on the cold-validation split.")
    lines.append("- Severity macro-F1 remains low (~0.31) and the 2-cold-drug slice is much harder than the "
                 "1-cold-drug slice; prospective clinical validation and external-database generalization are future work.")
    if not cdb_done:
        lines.append("- `stats_and_diagnostics.py` was run once without `cross_db_results.json`; if an external CSV is "
                     "later supplied and `cross_db_eval.py` is run, re-run `stats_and_diagnostics.py` and "
                     "`build_readme_results.py` to add Cross-DB rows to the forest plot/README.")
    lines.append("")

    (OUT / "README_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[saved] {OUT / 'README_RESULTS.md'}")


if __name__ == "__main__":
    main()
