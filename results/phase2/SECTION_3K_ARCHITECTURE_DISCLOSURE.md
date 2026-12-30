# NEXUSDDI — Technical Disclosure / Section 3(k)-Style Architecture Summary

Date: 2026-12-29 (UTC)
Scope: Phase 2 converged system (`review1_anchor`, `phase2_a`, `phase2_b`, `phase2_c`)
Status: Research decision-support prototype (TRL 4). **Not** a validated medical device and **not** ready for autonomous clinical use.

## 1. Purpose and disclosure statement

NEXUSDDI is a computational drug–drug interaction (DDI) screening system that estimates pairwise interaction probabilities and exploratory severity labels for multi-drug regimens, including cold-start drugs represented by chemical structure. This document provides a concise architecture and validation disclosure suitable for a patent-style technical description or Section 3(k)-style software-implementation summary. It describes what was actually built and empirically measured; it does not claim clinical efficacy, regulatory clearance, or replacement of pharmacist/clinician judgment.

## 2. System architecture

### 2.1 Data and graph layer

- **Unified drug catalog**: 4,800 unique drug entities assembled from BioSNAP, Mendeley, and DrugBank sources (`data/processed/multisource_v2/drugs.parquet`). The first 645 unified nodes are BioSNAP nodes; 4,093 have usable chemical structure (RDKit SMILES), and 707 lack structure.
- **Clean multi-source interaction edges**: 1,568,064 unified edges after removing 11 self-loop pairs; 5 clean split protocols with zero train/val/test pair overlap, zero eval-positive leakage, and hash manifest in `results/phase2/data_manifest_v2.json`. DrugBank-only interaction rows that lack severity annotations are preserved with severity loss masked (`severity_label=-100` / mask 0).
- **Heterogeneous knowledge graph**: unified KG has 10,995 nodes and 5 relation types (`targets`, `targeted_by`, `ppi`, `drugbank_target`, `drugbank_enzyme`); BioSNAP-only variant `a` uses 4,293 nodes / 3 relation types. Reverse message-passing edges are added with explicit reverse relation IDs (`[1,0,2]` for `a`; `[1,0,2,3,4]` for `b`/`c`).
- **Features**: cached 2,223-dimensional RDKit/Morgan chemical feature vectors plus molecular atom-bond graphs (max 512 atoms) in `data/processed/ablations_cache/`; cold/warm pair splits are fixed and shared.

### 2.2 Neural architecture

The model is a two-tower structure + graph encoder with a pair decoder:

1. **Chemical tower (`mol_encoder` / GATEncoder)**: graph attention encoder over the molecular atom-bond graph, producing a chemical graph embedding; concatenated/fused with the 2,223-dimensional RDKit feature vector.
2. **Knowledge-graph tower (`kg_encoder` / R-GCNEncoder)**: relation-aware graph convolutional encoder over drug and protein nodes with learned node embeddings and reverse relations; for BioSNAP-only variant `a`, only BioSNAP nodes/relations exist; for unified variants `b`/`c`, all 4,800 drug rows and 5 relation types are modeled.
3. **Missing-modality gating (`phase2_c` only)**: a learned missing-structure/modality mechanism conditions both chemical and KG encoders on `has_structure`, allowing the 707 structure-missing drugs to be routed through a learned mask/token pathway rather than treated as an unmasked zero-structure drug. Variants `a` and `b` do not enable this gating.
4. **Pair decoder (`pair_decoder`)**: consumes per-drug representations for the two drugs plus five pair-extra descriptors (including structural similarity/Tanimoto context) and outputs an interaction logit/probability plus an exploratory 3-tier severity head. The decoder exposes latent gate/attribution diagnostics (`explain_gate`) for UI inspection.
5. **Serving probability**: raw sigmoid probability. Platt and temperature calibration parameters are fitted on BioSNAP warm validation for analysis but are **not** applied to serving scores; per-variant validation-tuned raw thresholds are used instead.

### 2.3 Variants

| Variant ID | Architecture / data | Drugs / relations | Missing-modality gating | Raw serving threshold |
|---|---|---:|---|---:|
| `review1_anchor` | Frozen Review 1 BioSNAP anchor (`checkpoints/model.pt`) | 645 / 3 | off | 0.3600 |
| `phase2_a` | Phase 2 BioSNAP-only ablation | 645 / 3 | off | 0.115807 |
| `phase2_b` | Phase 2 unified multi-source ablation | 4,800 / 5 | off | 0.415000 |
| `phase2_c` | Phase 2 unified + `has_structure` missing-modality gating | 4,800 / 5 | on | 0.464629 |

All Phase 2 checkpoints were trained with seed 0, batch size 4,096, up to 50 epochs with early stopping patience 10, cosine LR schedule (floor `1e-5`), and AMP on a Tesla T4 (`torch 2.14.1+cu130`). Checkpoint SHA-256 values are recorded in `results/phase2/ablation_results.json` and `README_PHASE2.md`.

### 2.4 Multi-source fusion and leakage guardrails

- BioSNAP and DrugBank interaction pairs are kept disjoint in the unified training protocol; DrugBank-held-out pairs are sampled with degree-matched hard negatives and never included in BioSNAP test evaluation.
- KG enrichment adds only drug→protein target/enzyme/transporter edges (no DDI labels); the enrichment experiment is reported separately and did not modify the base KGs used by converged variants `a`/`b`/`c`.
- Frozen Review 1 anchor `checkpoints/model.pt` was untouched throughout Phase 2 (SHA-256 `0D24CE4E74DC3D5123312435B368FF202A842796479F5D41AF4192B00DBD6D9A`).

## 3. Empirical validation summary

### 3.1 Held-out test metrics (raw sigmoid at validation-tuned threshold)

| Variant | BioSNAP cold AUROC / F1 | BioSNAP warm AUROC / F1 | DrugBank held-out AUROC / F1 |
|---|---:|---:|---:|
| `phase2_a` | 0.8112 / 0.7546 | 0.9887 / 0.8899 | n/a (BioSNAP-only) |
| `phase2_b` | 0.7979 / 0.7427 | 0.9466 / 0.8663 | 0.6397 / 0.6553 |
| `phase2_c` | 0.8068 / 0.7523 | 0.9447 / 0.8651 | 0.6405 / 0.6432 |

Paired stratified bootstrap inference on regenerated per-sample test probabilities (parity max abs diff `8.63e-8`; `n_boot=200`; full table `results/phase2/sir_checklist/statistical_tests_test_set.csv`):
- BioSNAP cold AUROC: `a` > `b` by +0.0133 (95% CI [0.0091, 0.0164]), `a` > `c` by +0.0044 ([0.0005, 0.0074]); `c` > `b` by +0.0089.
- BioSNAP cold F1: `a` vs `c` difference +0.0023 is **not significant** (CI [-0.0018, 0.0064], p=0.328); `b` vs `c` difference is significant in favor of `c`.
- DrugBank held-out: `b` vs `c` AUROC difference -0.0008 is **not significant** (p=0.776); `b` has higher F1 (+0.0121, p=0.00995) driven by recall, while `c` has higher specificity (+0.0578) and precision.

### 3.2 End-to-end stability and attribution

True autograd through `mol_encoder` + `kg_encoder` + `pair_decoder` on 50 cold-test pairs per variant (25 positive / 25 negative, seed 11; finite-difference relative error mean 0.0041–0.0061):
- Logit Jacobian spectral mean: `a` 12.98, `b` 3.54, `c` 3.62 (chem term dominates; graph term 1.97 / 0.67 / 0.41).
- Largest mean |gradient × input| attribution: `pair_extra_features` (0.0304 / 0.0097 / 0.0086) and KG drug-row embeddings (0.0185 / 0.0092 / 0.0082), followed by molecular graph input features (0.0058 / 0.0035 / 0.0016).
- Artifacts: `results/phase2/sir_checklist/{jacobian_stability_end2end.csv,xai_attribution_end2end.csv,xai_attribution_end2end.png,stability_xai_end2end_details.json}`.

### 3.3 Cross-database calibration and OOD audit

On `drugbank_heldout_test` (n=10,000), legacy raw `0.36` yields near-chance specificity (`b` 0.2322, `c` 0.2526). Validation-tuned raw thresholds (`b` 0.4150, `c` 0.4646) improve specificity to 0.3888 / 0.4466 while maintaining higher F1 than Platt/temperature scaling. Platt and temperature calibration fit on BioSNAP warm validation do not improve DrugBank Brier/NLL and reduce recall (`c` Platt recall 0.4416). Recommended cross-DB UI policy:
- operate on raw validation-tuned F1 threshold;
- abstain/manual-review in a ±0.10 band (`b` [0.3150, 0.5150], `c` [0.364629, 0.564629]);
- display a persistent domain-shift warning (`CROSS_DB_OOD_DRUGBANK`);
- label outputs research-use only and route flagged/abstained pairs to pharmacist/clinician review.

### 3.4 Negative result preserved

Enriching unseen external drugs with 41,677 ChEMBL/PubChem drug→protein edges (989/1,380 unseen drugs enriched) under the frozen Review 1 zero-shot protocol **decreased** blind external ranking (overall AUROC 0.5337 → 0.5279, Δ -0.0058; strict unseen AUROC 0.5303 → 0.5236, Δ -0.0067). This is disclosed as a negative result; fair evaluation of enrichment requires retraining the KG encoder with those edges, which is future work.

## 4. Serving safeguards and deployment interface

- **API (`api/main.py`)**: FastAPI service with `/variants`, `/health`, `/drugs`, `/modality-coverage`, and `/predict-regimen`; lazy per-variant runtime loading; automatic fallback to `review1_anchor` with explicit `fallback_applied` / `fallback_reason`; raw-sigmoid threshold default per variant; responses include model metadata, calibration band, warnings, domain-shift warnings, and per-interaction review status (`alert_high_confidence`, `abstain_manual_review`, `below_threshold`).
- **Dashboard (`app/dashboard.py`)**: Streamlit UI with variant selector, fallback/calibration/domain-shift banners, threshold and abstention-band controls, triage counts, row-level abstention tags, plain-English review messages, and a validation tab showing ablation metrics, calibration audit, bootstrap tests, Jacobian/XAI tables/plot, and Review 1 offline benchmark metrics.
- **Unseen inputs**: SMILES-only drugs supported via live RDKit graph/feature extraction; unseen-input warnings (`unseen_smiles_ood`) are surfaced to the user.

## 5. Scope limits and non-overstatement

- Evidence is retrospective on curated BioSNAP/Mendeley/DrugBank splits; DrugBank evaluation uses sampled positives and degree-matched hard negatives, not natural clinical prevalence.
- DrugBank ranking AUROC ~0.64 and specificity below 0.45 at the tuned point are insufficient for autonomous clinical decision-making.
- Severity labels are exploratory; 2D/3D structural highlights are visualization aids, not model attention or binding predictions.
- Jacobian/XAI results are local probe-set diagnostics, not patient-specific causal explanations or global robustness guarantees.
- The blind enrichment experiment was negative and is not claimed as a performance improvement.
- Any clinical deployment would require prospective external validation, local-site calibration, governance/audit logging, clinician usability review, and applicable regulatory clearance. None of those are claimed here.

## 6. Reproducibility artifact map

- Training/eval: `scripts/run_phase2_ablations_gpu.py`, `configs/phase2_ablations.json`, `results/phase2/ablation_results.json`
- End-to-end stability/XAI: `scripts/end2end_stability_xai.py`, `results/phase2/sir_checklist/*_end2end.*`
- Test-set statistics: `scripts/test_set_statistics.py`, `results/phase2/sir_checklist/statistical_tests_test_set.csv`, `test_predictions_phase2.npz`
- DrugBank calibration audit: `scripts/drugbank_calibration_audit.py`, `results/phase2/sir_checklist/drugbank_calibration_summary.csv`
- Full report and caveats: `results/phase2/README_PHASE2.md`
