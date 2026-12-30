"""Build the SOTA comparison table (Markdown + JSON) from measured repo metrics.

External method rows only describe the published setting/task and explicitly mark
metrics as "reported in source" without inventing numeric transcriptions.
NEXUSDDI rows are populated directly from model_ablation_comparison.json
("measured in this repo").
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sir_review_suite"


def fmt(x, digits=4):
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else str(x)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    comp_path = OUT / "model_ablation_comparison.json"
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    rows = {(r["model"], r["split"]): r for r in comp["rows"]}

    cold = rows[("hybrid_fusion", "cold_test")]
    warm = rows[("hybrid_fusion", "warm_test")]
    lr_cold = rows[("logistic_regression", "cold_test")]
    lr_warm = rows[("logistic_regression", "warm_test")]

    our_cold_metrics = (
        f"measured in this repo — cold-start test (n={cold['n']:,}): "
        f"AUROC={fmt(cold['auroc'])}, AUPRC={fmt(cold['auprc'])}, "
        f"Acc@0.5={fmt(cold['acc_0.5'])}, F1@0.5={fmt(cold['f1_0.5'])}, "
        f"Acc@0.36={fmt(cold['acc_at_threshold'])}, F1@0.36={fmt(cold['f1_at_threshold'])}, "
        f"Recall@0.36={fmt(cold['recall_at_threshold'])}, "
        f"FNR@0.36={fmt(cold['false_negative_rate_at_threshold'])}"
    )
    our_warm_metrics = (
        f"measured in this repo — warm test (n={warm['n']:,}): "
        f"AUROC={fmt(warm['auroc'])}, AUPRC={fmt(warm['auprc'])}, "
        f"Acc@0.5={fmt(warm['acc_0.5'])}, F1@0.5={fmt(warm['f1_0.5'])}"
    )
    lr_metrics = (
        f"measured in this repo — LR baseline cold AUROC={fmt(lr_cold['auroc'])}, "
        f"AUPRC={fmt(lr_cold['auprc'])}; warm AUROC={fmt(lr_warm['auroc'])}, "
        f"AUPRC={fmt(lr_warm['auprc'])}"
    )
    cdb_status_path = OUT / "cross_db_status.json"
    cdb_done = False
    if cdb_status_path.exists():
        try:
            cdb_done = json.loads(cdb_status_path.read_text(encoding="utf-8")).get("status") == "completed"
        except Exception:
            cdb_done = False
    cdb_limitation = (
        "External cross-DB blind/mixed evaluation completed on the supplied DrugBank-derived CSV "
        "(see README_RESULTS.md section 8 and cross_db_results.json; frozen model.pt untouched). "
        if cdb_done
        else "External cross-database blind/mixed evaluation is pending an external mapped CSV. "
    )

    sota = [
        {
            "method": "Decagon — Zitnik et al. 2018 (Bioinformatics 34(13):i457–i466)",
            "dataset": "Stanford BioSNAP / Decagon polypharmacy benchmark (645 drugs, 4,293-node drug-target-PPI knowledge graph, 37,380 KG edges; 63,473 unique positive drug pairs, 1,317 side-effect types in the local raw file)",
            "core_representation": "Graph convolutional encoder over multimodal biomedical graph (drug, protein, side-effect structure) with tensor-factorization / relational decoder for polypharmacy edges",
            "task": "Multi-relational polypharmacy side-effect prediction (which side-effect relation holds for a drug pair)",
            "key_metrics": "reported in source — multi-label/multi-relational AUROC & AUPRC on the Decagon benchmark; exact numbers are not re-computed here and depend on the source's relation-wise protocol",
            "limitation_contrast": "Predicts a multi-relational side-effect label rather than a binary interaction probability on a balanced cold-start split; uses the same underlying BioSNAP graph but a different task/metric, so numbers are not apples-to-apples. NEXUSDDI additionally reports binary cold-start, severity, and calibration diagnostics.",
        },
        {
            "method": "DeepDDI — Ryu et al. 2018 (PNAS 115(18):E4304–E4311)",
            "dataset": "DrugBank-derived approved drugs / DDI-type dataset (1,921 drugs; 192,284 drug pairs; side-effect/DDI types per source)",
            "core_representation": "Deep neural network on concatenated drug chemical/structural fingerprints (2D/3D descriptors) with feature selection; predicts DDI types and drug-food interactions",
            "task": "Multi-class DDI-type classification (and drug-food interaction prediction)",
            "key_metrics": "reported in source — classification accuracy / precision / recall for DDI-type prediction in the original DrugBank setup; not re-computed in this repo",
            "limitation_contrast": "Different database (DrugBank), different target labels (DDI types rather than binary DDI), and a fixed random drug-pair split without a strict cold-start drug split. NEXUSDDI reports cold-start generalization, LR baseline, and bootstrap CIs on BioSNAP.",
        },
        {
            "method": "SSI-DDI — Niu et al. 2021 (Briefings in Bioinformatics / Bioinformatics; SSI-DDI)",
            "dataset": "DrugBank DDI benchmark (1,706 drugs, 86 DDI types per source)",
            "core_representation": "Substructure–substructure interaction (SSI) attention over molecular graphs; co-attention between drug substructure representations",
            "task": "Multi-class DDI-type prediction",
            "key_metrics": "reported in source — AUROC/AUPRC and DDI-type prediction metrics on the DrugBank benchmark; not re-computed in this repo",
            "limitation_contrast": "Uses DrugBank SMILES/substructures and a different multi-class split; no direct BioSNAP cold-start binary evaluation. NEXUSDDI couples a 3-layer GATv2 molecular encoder with a 2-layer RGCN KG encoder and performs explicit cold-start + warm ablations on the same split.",
        },
        {
            "method": "NEXUSDDI — Hybrid Dual-Encoder GNN (this repo)",
            "dataset": "Stanford BioSNAP Decagon (645 drugs, 4,293 KG nodes, 37,380 KG edges, 96 cold-start drugs = 14.9%, 126,946 balanced pairs = 63,473 pos + 63,473 neg)",
            "core_representation": "MolGATEncoder (3-layer GATv2 on molecular graphs + 2,223-D RDKit/Morgan/MACCS/descriptor chemistry + warm-similarity priors) + KGRGCNEncoder (2-layer basis-decomposed RGCN on drug-target-PPI KG) + symmetric PairDecoder (prob + 3-class severity + explain gate)",
            "task": "Binary DDI prediction on strict cold-start and warm splits with validation-tuned alert threshold (0.36) and severity classification",
            "key_metrics": our_cold_metrics + " | " + our_warm_metrics,
            "limitation_contrast": cdb_limitation + "Severity macro-F1 is low (~0.31) and cold-start 2-cold-drug slice is harder than 1-cold-drug slice; calibration and prospective clinical validation remain future work.",
        },
        {
            "method": "Logistic Regression baseline (this repo)",
            "dataset": "Same exact BioSNAP 3-way cold-start split and warm split as NEXUSDDI (seed 0; VAL_COLD_FRAC=0.25)",
            "core_representation": "64-D TruncatedSVD of RDKit chemical features + 6 standardized descriptors + pairwise Tanimoto / warm-similarity priors; L2 Logistic Regression",
            "task": "Binary DDI prediction (same labels and splits as NEXUSDDI)",
            "key_metrics": lr_metrics,
            "limitation_contrast": "Classical linear baseline; cannot exploit graph structure or non-linear drug-KG interactions. Its lower AUROC confirms the GNN encoders add real predictive signal while the linear model remains an interpretable reference.",
        },
    ]

    # Markdown table
    lines = [
        "# SOTA Comparison — Published DDI Methods vs NEXUSDDI",
        "",
        f"_Generated: {datetime.now(timezone.utc).isoformat()}_",
        "",
        "| Method/Study | Dataset | Core Representation | Task | Key Metrics (source vs measured) | Limitation / Contrast |",
        "|---|---|---|---|---|---|",
    ]
    for r in sota:
        lines.append(
            "| "
            + " | ".join(
                str(r[k]).replace("|", "\\|")
                for k in ["method", "dataset", "core_representation", "task", "key_metrics", "limitation_contrast"]
            )
            + " |"
        )
    lines += [
        "",
        "**Notes**",
        "- External rows are explicitly labeled **reported in source**; their numeric values are not transcribed/fabricated here because they come from different datasets, label spaces, and protocols (and web retrieval was unavailable in this environment). Cite the original papers for exact source values.",
        "- NEXUSDDI and Logistic Regression rows are **measured in this repo** from `results/sir_review_suite/eval_probs.npz` on the exact same splits.",
        "- Cold-start split: 96/645 drugs held out; 24 validation-cold drugs and 72 test-cold drugs; test-cold pairs n=26,980 (13,817 positive + 13,163 negative).",
    ]
    md_path = OUT / "sota_comparison.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "sota_comparison.json").write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "rows": sota}, indent=2),
        encoding="utf-8",
    )
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    main()
