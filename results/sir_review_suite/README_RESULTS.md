# NEXUSDDI — SIR Review Evaluation, Statistics, XAI & Diagnostics Suite

_Generated: 2026-12-25T13:24:31.121045+00:00_

All BioSNAP cold/warm/XAI numbers below are computed from the frozen checkpoint `checkpoints/model.pt`, the processed BioSNAP data, and the exact same 3-way cold-start split (`SEED=0`, `VAL_COLD_FRAC=0.25`) used by `train.py`. The frozen checkpoint was read only and was not modified. External cross-DB metrics are computed from the supplied external dataset CSV (or marked pending if no CSV was supplied); none are fabricated. **Zero-shot blind cross-DB metrics use only `checkpoints/model.pt`; adapted mixed cross-DB metrics use the separate drug-disjoint checkpoint `checkpoints/model_mixed_crossdb.pt` and are kept explicitly separate.**

## Dataset & Split (real counts from `data/processed`)

- Drugs: **645** | Cold-start drugs: **96** (val-cold 24, test-cold 72)
- Balanced pairs total: **126,946** (63,473 positive + 63,473 negative)
- Split pair counts: train **91,683**, cold_val **8,283**, cold_test **26,980**, warm_val **9,167**, warm_test **9,170**
- KG: 4,293 nodes, 37,380 edges, 3 relations; chemistry dim: 2,223

## 1–2. Baseline vs GNN Ablation & SOTA Comparison

Raw predictions for every model and split are in `eval_probs.npz` (keys `{method}__{split}__y_true` / `__y_prob`, methods: `logistic_regression`, `gat_only`, `rgcn_only`, `hybrid_fusion`; splits: `cold_val`, `cold_test`, `warm_val`, `warm_test`).

### Unified model/ablation comparison (`model_ablation_comparison.csv`)

| Model | Split | n | AUROC | AUPRC | Acc@0.5 | F1@0.5 | Val-tuned t | Acc@t | F1@t | Acc@0.36 | F1@0.36 | Recall@0.36 | FNR@0.36 | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | cold_test | 26980 | 0.6070 | 0.6110 | 0.5774 | 0.5878 | 0.5500 | 0.5754 | 0.5479 | 0.5637 | 0.6524 | 0.7994 | 0.2006 | 0.2533 |
| logistic_regression | warm_test | 9170 | 0.7210 | 0.7147 | 0.6589 | 0.6557 | 0.4900 | 0.6590 | 0.6616 | 0.6182 | 0.6928 | 0.8648 | 0.1352 | 0.2127 |
| gat_only | cold_test | 26980 | 0.8101 | 0.8093 | 0.7339 | 0.7329 | 0.4300 | 0.7329 | 0.7464 | 0.7290 | 0.7535 | 0.8090 | 0.1910 | 0.1909 |
| gat_only | warm_test | 9170 | 0.9387 | 0.9430 | 0.8523 | 0.8548 | 0.5400 | 0.8551 | 0.8544 | 0.8330 | 0.8473 | 0.9301 | 0.0699 | 0.1024 |
| rgcn_only | cold_test | 26980 | 0.7713 | 0.7769 | 0.6689 | 0.5913 | 0.2400 | 0.6981 | 0.7065 | 0.6900 | 0.6581 | 0.5825 | 0.4175 | 0.2298 |
| rgcn_only | warm_test | 9170 | 0.9075 | 0.9068 | 0.7995 | 0.7722 | 0.3400 | 0.8221 | 0.8205 | 0.8201 | 0.8155 | 0.7989 | 0.2011 | 0.1340 |
| hybrid_fusion | cold_test | 26980 | 0.8176 | 0.8217 | 0.7369 | 0.7217 | 0.3600 | 0.7407 | 0.7424 | 0.7407 | 0.7424 | 0.7295 | 0.2705 | 0.1968 |
| hybrid_fusion | warm_test | 9170 | 0.9550 | 0.9587 | 0.8767 | 0.8754 | 0.5300 | 0.8781 | 0.8756 | 0.8711 | 0.8756 | 0.9111 | 0.0889 | 0.0856 |

- **LR baseline** uses 64-D TruncatedSVD of RDKit chemistry + 6 standardized descriptors + pairwise Tanimoto / warm-similarity priors (209 features), trained on exactly the same 91,683 warm training pairs as `train.py`.
- **Ablations** zero one encoder branch in the frozen hybrid checkpoint's concatenated embedding (`gat_only` = RGCN branch zeroed; `rgcn_only` = GAT branch zeroed).
- **SOTA table**: `sota_comparison.md` / `sota_comparison.json`. External method rows are marked **reported in source** (no numeric transcription/fabrication); NEXUSDDI/LR rows are marked **measured in this repo**.

## 3. Explainability (XAI) — `xai_summary.json` (aligned to `checkpoints/model.pt`)

- **Checkpoint provenance:** model-level attribution and the PairDecoder `explain_gate` are loaded from `checkpoints/model.pt` (SHA256 `0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a`, config `{'drug_dim': 512, 'chem_dim': 2223, 'n_drugs': 645, 'n_relations': 3, 'threshold': 0.36}`). The separate mixed cross-DB checkpoint is not used for these XAI panels.
- **2D Morgan highlight PNGs** show shared radius-2 Morgan substructures (structure-only visual similarity cue), not model saliency; **3D RDKit conformers** in the dashboard are structure-only MMFF embeddings and are not model inputs or attributions.

### Top LR coefficients (standardized features)

| feature | standardized_coef | mean_abs_linear_attribution_cold_test |
| --- | --- | --- |
| svd_sum_1 | -0.8390 | 0.7045 |
| svd_sum_4 | -0.5001 | 0.4157 |
| svd_sum_5 | -0.4956 | 0.3982 |
| desc_MolWt_sum | 0.4468 | 0.3205 |
| desc_RotatableBonds_sum | 0.4315 | 0.3239 |
| svd_sum_3 | -0.3972 | 0.3191 |
| svd_absdiff_11 | 0.3537 | 0.2844 |
| desc_TPSA_sum | 0.3345 | 0.2558 |
| svd_sum_14 | -0.2789 | 0.2205 |
| svd_sum_17 | -0.2513 | 0.2007 |

### Top named (non-SVD) LR features

| feature | standardized_coef | mean_abs_linear_attribution_cold_test |
| --- | --- | --- |
| desc_MolWt_sum | 0.4468 | 0.3205 |
| desc_RotatableBonds_sum | 0.4315 | 0.3239 |
| desc_TPSA_sum | 0.3345 | 0.2558 |
| tanimoto_ab | 0.1395 | 0.1055 |
| desc_MolLogP_sum | 0.1354 | 0.1077 |
| desc_MolLogP_absdiff | -0.1319 | 0.1074 |
| desc_HAcceptors_sum | -0.1286 | 0.1014 |
| desc_TPSA_absdiff | -0.1037 | 0.0752 |

Top projected fingerprint/descriptor bits (additive SVD branch): `Descriptor_MolWt` (-0.269), `Descriptor_RotatableBonds` (-0.267), `Descriptor_MolLogP` (-0.221), `Descriptor_HAcceptors` (-0.127), `Descriptor_TPSA` (-0.103), `Descriptor_HDonors` (-0.080)

### Pairwise structural + model-level attribution

- **Alert pair (Aspirin + Ibuprofen)**: positive DDI (in pairs['pos']); shared radius-2 Morgan bits = **8**, Tanimoto(r2, 2048) = **0.1951**, model prob = **0.999995**, explain_gate mean = **0.4957**, ||dy/dz||₂ combined = **6.276e-06**; highlight PNG `results\sir_review_suite\xai_aspirin_ibuprofen.png` (generated=True).
  - Example shared motifs: bit 389 r=1 `['CO']` / `['CO']`; bit 1750 r=1 `['ccc']` / `['ccc']`; bit 1917 r=1 `['C=O']` / `['C=O']`
- **Clear control pair (cid000000158 + cid000000298)**: not listed in pairs['pos']/pairs['neg'] (clear/unlabelled negative control; absent from sampled pairs); shared radius-2 Morgan bits = **7**, Tanimoto(r2, 2048) = **0.0897**, model prob = **0.000669**, explain_gate mean = **0.5136**, ||dy/dz||₂ combined = **8.340e-04**; highlight PNG `results\sir_review_suite\xai_cid000000158_cid000000298.png` (generated=True).
  - Example shared motifs: bit 80 r=2 `['C']` / `['C']`; bit 227 r=1 `['CO']` / `['CO']`; bit 1917 r=1 `['C=O']` / `['C=O']`

## 4. Training Convergence — `epoch_vs_loss.png`, `loss_summary.json`

- History source: checkpoints/model.pt::history (results/training_history.json not present)
- Epochs logged: **27**, best checkpoint epoch: **7** (best val cold AUROC **0.8337**, test cold AUROC at best epoch **0.8176**)
- `final_train_loss` = **0.2302**, `final_train_bce` = **0.2302**, `final_train_sev` = **0.0000** (inferred as max(logged total loss - logged BCE, 0); checkpoint history did not log a separate severity-loss field)
- `final_val_loss` = **0.7245** (per-epoch validation loss was not logged; measured on frozen best checkpoint over exact cold-validation split; breakdown: {'n_val_pairs': 8283, 'val_bce': 0.6675772070884705, 'val_severity_ce_weighted_classes': 1.1376278400421143, 'val_severity_accuracy': 0.2928713858127594, 'val_total_loss': 0.7244585990905762, 'sev_weight': 0.05, 'train_severity_class_weights': [0.99318927526474, 1.0091978311538696, 0.9977484941482544]})

## 5. Statistical Validation & Forest Plot — `stats_summary.json`, `forest_plot.png`

### Paired t-tests + Cohen's d across matched 10-fold cold-test AUROC lots

| Comparison | n | mean diff | t | p-value | Cohen d_z |
| --- | --- | --- | --- | --- | --- |
| NEXUSDDI (hybrid) vs Logistic Regression | 10 | 0.21071 | 85.8353 | 2.00314e-14 | 27.1435 |
| NEXUSDDI (hybrid) vs gat_only | 10 | 0.00744423 | 9.76395 | 4.36383e-06 | 3.08763 |
| NEXUSDDI (hybrid) vs rgcn_only | 10 | 0.0463588 | 30.4044 | 2.20408e-10 | 9.61472 |
| gat_only vs Logistic Regression | 10 | 0.203266 | 88.4975 | 1.52213e-14 | 27.9854 |
| rgcn_only vs Logistic Regression | 10 | 0.164351 | 76.6572 | 5.53574e-14 | 24.2411 |

- **Kruskal-Wallis (cold-test fold AUROCs, 4 models)**: H = 34.074, p = 1.911e-07
- **Kruskal-Wallis (cold-test fold AUPRCs, 4 models)**: H = 33.736, p = 2.252e-07
- **Wilson 95% CIs**: cold-start drug fraction 96/645 = 0.1488 [0.1235, 0.1784]; balanced pair positive ratio 63,473/126,946 = 0.5000 [0.4972, 0.5028]

### Bootstrap 95% CIs on AUROC/AUPRC (`bootstrap_ci_summary.csv`, B=1000)

| Model | Split | Metric | Point | 95% CI lower | 95% CI upper |
| --- | --- | --- | --- | --- | --- |
| logistic_regression | cold_test | auroc | 0.6070 | 0.6010 | 0.6138 |
| logistic_regression | cold_test | auprc | 0.6110 | 0.6045 | 0.6185 |
| gat_only | cold_test | auroc | 0.8101 | 0.8049 | 0.8152 |
| gat_only | cold_test | auprc | 0.8093 | 0.8034 | 0.8150 |
| rgcn_only | cold_test | auroc | 0.7713 | 0.7658 | 0.7768 |
| rgcn_only | cold_test | auprc | 0.7769 | 0.7709 | 0.7827 |
| hybrid_fusion | cold_test | auroc | 0.8176 | 0.8124 | 0.8224 |
| hybrid_fusion | cold_test | auprc | 0.8217 | 0.8161 | 0.8272 |
| logistic_regression | warm_test | auroc | 0.7210 | 0.7098 | 0.7307 |
| logistic_regression | warm_test | auprc | 0.7147 | 0.7026 | 0.7269 |
| gat_only | warm_test | auroc | 0.9387 | 0.9340 | 0.9431 |
| gat_only | warm_test | auprc | 0.9430 | 0.9387 | 0.9472 |
| rgcn_only | warm_test | auroc | 0.9075 | 0.9015 | 0.9131 |
| rgcn_only | warm_test | auprc | 0.9068 | 0.9001 | 0.9129 |
| hybrid_fusion | warm_test | auroc | 0.9550 | 0.9510 | 0.9586 |
| hybrid_fusion | warm_test | auprc | 0.9587 | 0.9552 | 0.9619 |

- **Forest plot** `forest_plot.png` shows point estimates + 95% bootstrap CIs for LR, `gat_only`, `rgcn_only`, NEXUSDDI (cold & warm), with LR cold baseline reference line and the Cross-DB blind/mixed rows added from `cross_db_results.json`.

## 6. Jacobian Stability & Lot-to-Lot Variation — `stability_analysis.json`

### Jacobian norms on PairDecoder (`||dy/dz||₂`, 1,000 stratified pairs/split)

| Split | n | mean ||dy/dz|| | std | p95 | max | mean ||dlogit/dz|| | FD mean abs deriv | FD median rel err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation_cold | 1000 | 0.1546 | 0.1442 | 0.4066 | 0.6401 | 1.9685 | 0.0040 | 0.0042 |
| test_cold | 1000 | 0.1544 | 0.1421 | 0.4146 | 0.6242 | 1.9946 | 0.0039 | 0.0039 |

### Lot-to-lot variation (5 independent seed checkpoints on fixed cold test)

| Metric | mean | std | min | max | cv_percent |
| --- | --- | --- | --- | --- | --- |
| auroc | 0.7992 | 0.0090 | 0.7889 | 0.8108 | 1.1303 |
| auprc | 0.8047 | 0.0076 | 0.7960 | 0.8120 | 0.9392 |
| acc_0.5 | 0.7209 | 0.0077 | 0.7091 | 0.7287 | 1.0618 |
| f1_0.5 | 0.7105 | 0.0096 | 0.6943 | 0.7201 | 1.3557 |

- 5-seed ensemble on fixed cold test: AUROC **0.8054**, AUPRC **0.8129** (matches saved `checkpoints/ensemble_5seed_report.json` overall AUC 0.8054).
- Stratified 10-fold cold-test lots (NEXUSDDI AUROC): mean **0.8176**, std **0.0087**, min **0.7970**, max **0.8266**, CV **1.06%**.

## 7. Regression & Diagnostic Checks

### Multicollinearity (`vif_summary.csv`, `corr_matrix.csv`, `corr_heatmap.png`)

- Features checked: 17 pair-level descriptor/Tanimoto/warm-prior features on cold test (n=26,980); max VIF = **21.69** (`TPSA_pair_mean`); features VIF>10: **3** (VIF>5: 8).

| feature | vif | r2_against_other_features | max_abs_corr_with_other | most_correlated_feature |
| --- | --- | --- | --- | --- |
| TPSA_pair_mean | 21.6933 | 0.9539 | 0.8925 | HAcceptors_pair_mean |
| MolWt_pair_mean | 11.2620 | 0.9112 | 0.8306 | HAcceptors_pair_mean |
| TPSA_pair_absdiff | 10.5518 | 0.9052 | 0.8684 | HAcceptors_pair_absdiff |
| HAcceptors_pair_mean | 9.9541 | 0.8995 | 0.8925 | TPSA_pair_mean |
| HAcceptors_pair_absdiff | 7.0801 | 0.8588 | 0.8684 | TPSA_pair_absdiff |
| HDonors_pair_mean | 6.6162 | 0.8489 | 0.8589 | TPSA_pair_mean |
| MolLogP_pair_mean | 5.4861 | 0.8177 | 0.6352 | MolLogP_pair_absdiff |
| HDonors_pair_absdiff | 5.2418 | 0.8092 | 0.8157 | TPSA_pair_absdiff |

### Residual diagnosis (`residual_diagnostics.png`, `residual_summary.csv`; cold test)

| model | n | mean_residual | std_residual | skewness | mae | rmse | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 26980 | 0.0071 | 0.5033 | -0.0223 | 0.4626 | 0.5033 | 0.2533 |
| NEXUSDDI (hybrid) | 26980 | 0.0587 | 0.4398 | 0.1313 | 0.2884 | 0.4437 | 0.1968 |

### Specification limits (`specification_limits.json`) — alert cutoff 0.36

**NEXUSDDI_cold_test** — all_pass = **True** (6/6)

| Metric | Target | Measured | PASS/FAIL |
| --- | --- | --- | --- |
| auroc | >= 0.8 | 0.8176 | PASS |
| auprc | >= 0.8 | 0.8217 | PASS |
| f1_at_threshold | >= 0.7 | 0.7424 | PASS |
| recall_at_threshold | >= 0.7 | 0.7295 | PASS |
| false_negative_rate_at_threshold | <= 0.3 | 0.2705 | PASS |
| brier | <= 0.22 | 0.1968 | PASS |

**NEXUSDDI_warm_test** — all_pass = **True** (6/6)

| Metric | Target | Measured | PASS/FAIL |
| --- | --- | --- | --- |
| auroc | >= 0.8 | 0.9550 | PASS |
| auprc | >= 0.8 | 0.9587 | PASS |
| f1_at_threshold | >= 0.7 | 0.8756 | PASS |
| recall_at_threshold | >= 0.7 | 0.9111 | PASS |
| false_negative_rate_at_threshold | <= 0.3 | 0.0889 | PASS |
| brier | <= 0.22 | 0.0856 | PASS |

**logistic_regression_cold_test** — all_pass = **False** (2/6)

| Metric | Target | Measured | PASS/FAIL |
| --- | --- | --- | --- |
| auroc | >= 0.8 | 0.6070 | FAIL |
| auprc | >= 0.8 | 0.6110 | FAIL |
| f1_at_threshold | >= 0.7 | 0.6524 | FAIL |
| recall_at_threshold | >= 0.7 | 0.7994 | PASS |
| false_negative_rate_at_threshold | <= 0.3 | 0.2006 | PASS |
| brier | <= 0.22 | 0.2533 | FAIL |

## 8. Cross-Database Analysis — Zero-Shot Blind vs Adapted Mixed (distinct checkpoints)

**Checkpoint provenance (read-only):**
- Zero-shot/bio model `checkpoints/model.pt`: SHA256 `0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a`, config `{'drug_dim': 512, 'chem_dim': 2223, 'extra_pair_dim': 5, 'n_drugs': 645, 'n_relations': 3, 'sev_bins': [33, 80], 'threshold': 0.36}`, best epoch **7**, cold-test AUROC **0.8176**.
- Separate adapted mixed model `checkpoints/model_mixed_crossdb.pt`: SHA256 `eea91758eba2d75d4c86ee36d61503dafaddc4f4fc53dbe6942bd21de44d491d`, config threshold `0.36`, val-tuned threshold `0.12000000000000001`. Zero-shot blind metrics below use only `checkpoints/model.pt`; mixed metrics use only `model_mixed_crossdb.pt`.

- **Status**: `completed` — external CSV `data\external_ddi.csv`; **337,333** pairs (191,402 positives, 145,931 negatives).
- **External dataset provenance** (`external_dataset_summary.json`): built from `drug_smiles.csv` + `ddis.csv` via `scripts/build_external_ddi_csv.py`; **1706** mapped drugs; **191,402** unique positive pairs; **145,931** unique negative pairs; skipped negative rows: self-pairs=119, positive-conflict=32962, malformed=0. Positive ratio=0.5674.

### 8a. Zero-shot Blind Cross-DB (frozen `checkpoints/model.pt`; no mixed training)

| Run | n | AUROC (95% CI) | AUPRC (95% CI) | Acc@0.5 | F1@0.5 | Brier | Precision@0.36 | Recall@0.36 | Specificity@0.36 | F1@0.36 | FNR@0.36 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Blind Cross-DB — hybrid (default 0.36) | 337333 | 0.5337 [0.5319, 0.5358] | 0.6019 [0.6003, 0.6039] | 0.5164 | 0.5162 | 0.3731 | 0.5860 | 0.5492 | 0.4912 | 0.5670 | 0.4508 |
| Blind Cross-DB — GAT-only ablation (KG branch zeroed) | 337333 | 0.5351 [0.5332, 0.5371] | 0.6026 [0.6007, 0.6044] | 0.5171 | 0.5199 | 0.3640 | 0.5873 | 0.5764 | 0.4687 | 0.5818 | 0.4236 |

- Unique external drugs: **1706** (seen in BioSNAP: **326**, unseen: **1380**).
- Protocol: Frozen BioSNAP model.pt zero-shot; unseen external drugs use GAT molecular-graph embedding + zero KG embedding.
- Bootstrap CIs: 500 stratified resamples.
- **GAT-only ablation protocol**: Ablation: frozen model.pt GAT branch only (KG half zeroed for all drugs); unseen external drugs use GAT molecular-graph embedding. AUROC=0.5351 [0.5332, 0.5371], AUPRC=0.6026 [0.6007, 0.6044].

#### 8a-1. Blind bottleneck diagnosis (SMILES/RDKit, feature parity, slices, hubness)

- **Diagnosis:** Blind 0.5337 AUROC is not a MolGAT/RGCN vocabulary or featurization mismatch; it is a cold-start / label-distribution and hubness mismatch on unseen DrugBank drugs.
- **SMILES/RDKit audit:** BioSNAP parse 645/645; external parse 1706/1706 unique SMILES (failures=0); chemical feature width **2223** (`1024 Morgan r2 + 1024 Morgan r3 + 167 MACCS + 6 descriptors + 2 warm priors = 2223`); external drugs seen in BioSNAP canonical map **326** / **1706** (19.11%), unseen **1380**.
- **Pipeline parity:** fresh BioSNAP chem max abs diff = **0.0**, GAT embedding max abs diff = **3.5762786865234375e-07**; fresh cold-test AUROC hybrid **0.8176** vs saved **0.8176** (GAT-only fresh 0.8101 / saved 0.8101); `parity_verified=True`.
- **No SMILES/RDKit/feature-vocabulary mismatch explains the near-chance blind AUROC; the bottleneck is cold-start mismatch on unseen DrugBank drugs plus external-label hubness/degree structure.**

**Blind error slices (`blind_slice_metrics.csv`)**

| Slice | n | Pos rate | Hybrid AUROC | Hybrid AUPRC | GAT-only AUROC | GAT-only AUPRC |
| --- | --- | --- | --- | --- | --- | --- |
| Both drugs seen in BioSNAP | 21437 | 0.7256 | 0.5630 | 0.7633 | 0.5525 | 0.7601 |
| Exactly one drug seen | 127472 | 0.6091 | 0.5406 | 0.6421 | 0.5383 | 0.6415 |
| Both drugs unseen | 188424 | 0.5212 | 0.5330 | 0.5523 | 0.5330 | 0.5523 |
| Strict unseen-pair (zero canonical overlap) | 323151 | 0.5596 | 0.5303 | 0.5904 | 0.5318 | 0.5911 |

**Canonical pair overlap audit (`(min(u,v), max(u,v))` vs BioSNAP)**

- External vs all BioSNAP: **14,182** overlapping canonical pairs = **4.20%** of external rows and **11.17%** of BioSNAP pairs. Labels: same-label **8,348**, opposite-label conflicts **5,834** (BioSNAP-pos/ext-neg 1,856; BioSNAP-neg/ext-pos 3,978).
- **Strict zero-overlap evaluation subset:** **323,151** rows (**95.80%** of external), removing every canonical pair present in BioSNAP train/val/test. Strict metrics above confirm overlap removal does not rescue blind transfer.
  - `biosnap_train_cold` overlap: **9,776** pairs (2.90% of external; 10.66% of that BioSNAP split).
  - `biosnap_val_cold` overlap: **1,007** pairs (0.30% of external; 12.16% of that BioSNAP split).
  - `biosnap_test_cold` overlap: **3,399** pairs (1.01% of external; 12.60% of that BioSNAP split).

**Blind paired hybrid vs GAT-only test (paired stratified bootstrap + DeLong)**

| Subset | Metric | Hybrid | GAT-only | Delta (GAT-only - hybrid) | Delta 95% CI | Bootstrap p | DeLong z | DeLong p | B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Raw all external | AUROC | 0.5337 | 0.5351 | 0.0014 | [+0.0010, +0.0018] | <0.0010 (0/1000 resamples) | 6.2137 | 0.0000 | 1000 |
| Raw all external | AUPRC | 0.6019 | 0.6026 | 0.0007 | [+0.0003, +0.0011] | 0.0020 | n/a (AUC-only) | n/a (AUC-only) | 1000 |
| Strict unseen-pair | AUROC | 0.5303 | 0.5318 | 0.0015 | [+0.0011, +0.0019] | <0.0020 (0/500 resamples) | 6.8268 | 0.0000 | 500 |
| Strict unseen-pair | AUPRC | 0.5904 | 0.5911 | 0.0007 | [+0.0002, +0.0010] | 0.0040 | n/a (AUC-only) | n/a (AUC-only) | 500 |

- DeLong z/p are reported for AUROC only (DeLong's test targets the AUC); AUPRC is tested with the paired stratified bootstrap. A bootstrap p shown as `0/B resamples` means no resample crossed zero at that resolution (p < 1/B); see `blind_paired_tests.csv` for exact values.

- Interpretation: GAT-only is slightly higher on raw blind AUROC (0.5351 vs 0.5337), paired delta **+0.0014** (95% CI [+0.0010, +0.0018]), but both branches are near chance; the difference is not practically meaningful.

**External label degree/hubness diagnostic**

- External endpoint positive-degree-sum baseline alone: AUROC **0.7765**, AUPRC **0.8177** vs frozen hybrid AUROC **0.5337**; model probability vs degree-sum correlation **0.092**.
- Top-decile hub Jaccard across databases: all canonical **0.0398** (9 shared hubs); among BioSNAP-seen drugs **0.0476** (3 shared hubs), Spearman degree correlation **0.246**. External labels are strongly hub/degree-dominated and the hubness is largely database-specific.

**Recommendations from diagnosis:**

- Do not add GNN layers to chase blind AUROC; first fix the evaluation target/features: blind external labels are degree/hubness-dominated and the frozen BioSNAP model has no external-graph degree feature for unseen drugs.
- Report strict unseen-pair and both-unseen cold-start slices alongside raw blind metrics; exclude overlapping canonical pairs from strict zero-shot claims.
- Use the mixed drug-disjoint checkpoint only as adapted cross-DB performance; keep it separate from zero-shot claims and report prevalence-aware AUPRC metrics.
- Report operating-point metrics at fixed 0.36, val-tuned threshold, and PR-optimal oracle diagnostic alongside AUROC/AUPRC; note external > BioSNAP AUPRC is mostly prevalence-driven.
- For prospective improvement, add target-based inductive features or external-degree/co-interaction graph signals, or train a calibration/adaptation model on a disjoint external drug split; keep 2D/3D XAI tied to the exact checkpoint hash.

### 8b. Adapted Mixed Cross-DB (SEPARATE checkpoint `checkpoints/model_mixed_crossdb.pt`; pooled BioSNAP+external, drug-disjoint 70/10/20)

| Run | n | AUROC (95% CI) | AUPRC (95% CI) | Acc@0.5 | F1@0.5 | Brier | Precision@0.36 | Recall@0.36 | Specificity@0.36 | F1@0.36 | FNR@0.36 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed Cross-DB — test overall (default 0.36) | 161470 | 0.7287 [0.7261, 0.7309] | 0.7572 [0.7545, 0.7597] | 0.6581 | 0.6608 | 0.2448 | 0.6978 | 0.6908 | 0.6372 | 0.6943 | 0.3092 |
| Mixed Cross-DB — test external subset (default 0.36) | 119541 | 0.7336 [0.7306, 0.7363] | 0.7840 [0.7812, 0.7867] | 0.6585 | 0.6724 | 0.2442 | 0.7159 | 0.6939 | 0.6347 | 0.7047 | 0.3061 |
| Mixed Cross-DB — test BioSNAP subset (default 0.36) | 41929 | 0.7131 [0.7081, 0.7179] | 0.6601 [0.6540, 0.6661] | 0.6573 | 0.6228 | 0.2465 | 0.6423 | 0.6805 | 0.6431 | 0.6609 | 0.3195 |

- These mixed metrics are **adapted cross-DB** performance from a separately trained drug-disjoint checkpoint, not zero-shot transfer from `checkpoints/model.pt`.

- Separate checkpoint: `checkpoints\model_mixed_crossdb.pt` (frozen `checkpoints/model.pt` untouched); best epoch **16** of **20** epochs run (configured max 20, early-stopping patience 5); optimizer steps **140** (gradient accumulation = 16 x 2048-pair micro-batches).
- Pairs: train **224,119**, val **64,508**, test **161,470**; new external drugs not in BioSNAP: **1380**.
- Class balancing: `use_pos_weight=True`, train-split `pos_weight` = **0.7961**.
- **Dataset audit / cleaning**: BioSNAP input pairs **126,946** -> unique canonical **126,946** (collapsed 0); external input **337,333** -> unique canonical **337,333** (collapsed 0); overlap canonical pairs **14,182** (same-label **8,348**, opposite-label conflicts **5,834** = BioSNAP-pos/external-neg 1,856 + BioSNAP-neg/external-pos 3,978); resolution: positive label retained (known DDI overrides sampled negative); pair appears once; pooled pairs after dedup/clean = **450,097**; test drug overlap=0, pair leakage=0.
- Protocol: Pooled BioSNAP+external pairs after canonical-pair dedup/conflict resolution, 70/10/20 drug-disjoint split (test/val drugs never in train), separate checkpoint; frozen model.pt untouched. Pair gradients accumulated over up to 16 x 2048-pair micro-batches per optimizer step. Class balancing pos_weight=0.7961. Decision threshold tuned by max-F1 sweep 0.10->0.90 on mixed validation set; metrics reported at both default and tuned thresholds.

### 8c. Mixed validation threshold tuning (max-F1 sweep 0.10→0.90)

| Run | n | AUROC | AUPRC | Threshold | Accuracy | Precision | Recall | Specificity | F1 | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed validation — default threshold (0.36) | 64508 | 0.7563 | 0.7747 | 0.3600 | 0.6907 | 0.7084 | 0.7312 | 0.6425 | 0.7196 | 0.3575 | 0.2688 |
| Mixed validation — val-tuned threshold | 64508 | 0.7563 | 0.7747 | 0.1200 | 0.6748 | 0.6468 | 0.8832 | 0.4272 | 0.7467 | 0.5728 | 0.1168 |
| Mixed test overall — val-tuned threshold | 161470 | 0.7287 | 0.7572 | 0.1200 | 0.6560 | 0.6390 | 0.8555 | 0.4140 | 0.7316 | 0.5860 | 0.1445 |
| Mixed test external subset — val-tuned threshold | 119541 | 0.7336 | 0.7840 | 0.1200 | 0.6657 | 0.6592 | 0.8563 | 0.4129 | 0.7449 | 0.5871 | 0.1437 |
| Mixed test BioSNAP subset — val-tuned threshold | 41929 | 0.7131 | 0.6601 | 0.1200 | 0.6283 | 0.5794 | 0.8531 | 0.4166 | 0.6901 | 0.5834 | 0.1469 |

- Selected threshold: **0.120** (grid 0.10→0.90, 81 points; validation n=64,508). Threshold-free AUROC/AUPRC are reported alongside threshold-dependent Precision/Recall/Specificity/F1 for both default and tuned cutoffs.

### 8d. Mixed adapted test: external-vs-BioSNAP AUPRC asymmetry, operating points & degree/hub overlap

- Reconstruction check: test n=405 drugs; reproduced overall AUROC **0.7287**, AUPRC **0.7572**; leakage audit `{'train_test_canonical_pair_overlap': 0, 'train_val_canonical_pair_overlap': 0, 'val_test_canonical_pair_overlap': 0, 'train_test_drug_overlap': 0, 'train_val_drug_overlap': 0, 'val_test_drug_overlap': 0}`.
- External subset AUPRC exceeds BioSNAP subset AUPRC by **0.1239**, but prevalence gap alone is **0.0851** (positive rate external **0.5701** vs BioSNAP **0.4850**), explaining **68.7%** of the raw AUPRC gap. AUROC gap is only **+0.0205**; normalized AUPRC excess over prevalence is **0.497** (external) vs **0.340** (BioSNAP).

| Subset | n | Pos rate | AUROC | AUPRC | Prev baseline | AUPRC excess | F1@0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mixed test overall | 161470 | 0.5480 | 0.7287 | 0.7572 | 0.5480 | 0.2092 | 0.6608 |
| Mixed test external subset | 119541 | 0.5701 | 0.7336 | 0.7840 | 0.5701 | 0.2138 | 0.6724 |
| Mixed test BioSNAP subset | 41929 | 0.4850 | 0.7131 | 0.6601 | 0.4850 | 0.1750 | 0.6228 |

**Mixed adapted operating-point metrics (`mixed_subset_asymmetry.csv`)**

| Subset | Operating point | Threshold | Precision | Recall | Specificity | F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Overall | 0.50 default | 0.5000 | 0.7242 | 0.6076 | 0.7195 | 0.6608 | 0.6581 |
| Overall | 0.36 frozen-checkpoint threshold | 0.3600 | 0.6978 | 0.6908 | 0.6372 | 0.6943 | 0.6666 |
| Overall | 0.12 val-tuned | 0.1200 | 0.6390 | 0.8555 | 0.4140 | 0.7316 | 0.6560 |
| Overall | PR-optimal F1 (oracle diagnostic) | 0.0706 | 0.6187 | 0.9035 | 0.3249 | 0.7345 | 0.6420 |
| External | 0.50 default | 0.5000 | 0.7419 | 0.6148 | 0.7164 | 0.6724 | 0.6585 |
| External | 0.36 frozen-checkpoint threshold | 0.3600 | 0.7159 | 0.6939 | 0.6347 | 0.7047 | 0.6684 |
| External | 0.12 val-tuned | 0.1200 | 0.6592 | 0.8563 | 0.4129 | 0.7449 | 0.6657 |
| External | PR-optimal F1 (oracle diagnostic) | 0.0593 | 0.6335 | 0.9169 | 0.2963 | 0.7493 | 0.6502 |
| BioSNAP | 0.50 default | 0.5000 | 0.6679 | 0.5834 | 0.7268 | 0.6228 | 0.6573 |
| BioSNAP | 0.36 frozen-checkpoint threshold | 0.3600 | 0.6423 | 0.6805 | 0.6431 | 0.6609 | 0.6613 |
| BioSNAP | 0.12 val-tuned | 0.1200 | 0.5794 | 0.8531 | 0.4166 | 0.6901 | 0.6283 |
| BioSNAP | PR-optimal F1 (oracle diagnostic) | 0.1170 | 0.5784 | 0.8555 | 0.4127 | 0.6902 | 0.6275 |

- The PR-optimal F1 row is an oracle diagnostic tuned on the same evaluation subset; it is not deployment-safe. Val-tuned 0.12 is tuned on validation and remains separate from the frozen BioSNAP threshold 0.36.

**Degree / hub overlap: mixed adapted test vs BioSNAP blind baseline**

| Mixed test subset | n | Source degree graph | Degree-sum mean | Degree-max mean | Pairs touching top-10% hub | Degree-sum AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| all | 161470 | mixed_source_appropriate_per_pair | 464.8953 | 346.8475 | n/a (mixed sources) | 0.7029 |
| external | 119541 | external | 470.5420 | 359.0331 | 0.2277 | 0.6352 |
| biosnap | 41929 | biosnap | 448.7964 | 312.1059 | 0.2731 | 0.9388 |

- Blind cross-db uses frozen BioSNAP model.pt zero-shot; unseen external drugs get GAT chemistry embedding + zero KG embedding.
- Blind gat_only_ablation zeroes the KG half of the embedding for all drugs (pure molecular-structure branch).
- Mixed cross-db pools BioSNAP and external pairs under a drug-disjoint split, deduplicates canonical pairs, resolves opposite-label overlaps to positive, and saves a separate checkpoint checkpoints/model_mixed_crossdb.pt.
- Mixed training uses train-split pos_weight class balancing; decision threshold is max-F1 tuned on mixed validation over 0.10->0.90 (default threshold metrics also retained).
- Frozen checkpoints/model.pt is never modified.
- Blind bottleneck diagnosed in scripts/blind_bottleneck_diagnostics.py: no SMILES/RDKit/feature-vocabulary mismatch; near-chance blind transfer is driven by unseen DrugBank drugs and external degree/hubness-heavy labels. Raw overlap with BioSNAP canonical pairs was audited and strict unseen-pair metrics reported.

## Generated Artifacts

- `baselines/lr_baseline.py`: LR baseline training + raw prediction collection
- `scripts/suite_common.py`: Shared exact split/data/model helpers
- `scripts/stability_analysis.py`: Jacobian + lot-to-lot variability
- `scripts/stats_and_diagnostics.py`: Tests, bootstrap, Wilson, VIF, residuals, spec limits, forest plot
- `scripts/training_convergence.py`: Loss/AUROC convergence analysis
- `scripts/xai_analysis.py`: LR, structural and model-level XAI
- `scripts/build_sota_table.py`: SOTA comparison Markdown/JSON
- `scripts/cross_db_eval.py`: Reusable blind/mixed cross-DB evaluation
- `scripts/blind_bottleneck_diagnostics.py`: Read-only blind diagnosis: SMILES/parity, overlap audit, slices, paired tests, mixed asymmetry
- `scripts/build_external_ddi_csv.py`: Build `data/external_ddi.csv` from external DrugBank SMILES/DDI tables
- `scripts/build_readme_results.py`: This README generator
- `results/sir_review_suite/eval_probs.npz`: Raw y_true/y_prob for 4 models x 4 splits
- `results/sir_review_suite/model_ablation_comparison.csv/.json`: Unified ablation metrics
- `results/sir_review_suite/sota_comparison.md/.json`: SOTA comparison table
- `results/sir_review_suite/loss_summary.json`: Final loss / best epoch summary
- `results/sir_review_suite/epoch_vs_loss.png`: Loss + cold AUROC convergence plot
- `results/sir_review_suite/xai_summary.json`: XAI summary
- `results/sir_review_suite/xai_aspirin_ibuprofen.png`: 2D highlight alert pair
- `results/sir_review_suite/xai_cid000000158_cid000000298.png`: 2D highlight clear pair
- `results/sir_review_suite/stability_analysis.json`: Jacobian + lot-to-lot summary
- `results/sir_review_suite/lot_to_lot_seed_metrics.csv`: Per-seed checkpoint metrics
- `results/sir_review_suite/lot_to_lot_kfold_metrics.csv`: Per-fold test lot metrics
- `results/sir_review_suite/stats_summary.json`: All statistical tests / diagnostics
- `results/sir_review_suite/bootstrap_ci_summary.csv`: Bootstrap 95% CI table
- `results/sir_review_suite/wilson_ci_summary.csv`: Wilson score CI table
- `results/sir_review_suite/vif_summary.csv`: VIF table
- `results/sir_review_suite/corr_matrix.csv`: Correlation matrix
- `results/sir_review_suite/corr_heatmap.png`: Correlation heatmap
- `results/sir_review_suite/residual_summary.csv`: Residual summary stats
- `results/sir_review_suite/residual_diagnostics.png`: Residual plots (4 panels)
- `results/sir_review_suite/specification_limits.json`: PASS/FAIL operational spec limits
- `results/sir_review_suite/forest_plot.png`: Forest plot with 95% CIs
- `results/sir_review_suite/forest_plot_data.csv`: Forest plot numeric data
- `results/sir_review_suite/external_dataset_summary.json`: External CSV provenance/conversion counts
- `results/sir_review_suite/cross_db_status.json`: Completed cross-DB run status
- `results/sir_review_suite/cross_db_results.json`: Blind + mixed cross-DB metrics (GAT-only ablation, threshold sweep, dataset audit)
- `results/sir_review_suite/cross_db_blind_probs.npz`: Blind cross-DB raw y_true / hybrid y_prob / gat_only y_prob
- `results/sir_review_suite/blind_bottleneck_diagnostics.json`: Blind bottleneck diagnosis: checkpoint provenance, SMILES/parity, overlap audit, slices, paired bootstrap/DeLong, mixed asymmetry
- `results/sir_review_suite/blind_bottleneck_diagnostics.png`: Diagnostic figure: blind slices, visibility distributions, baselines, mixed AUPRC-vs-prevalence
- `results/sir_review_suite/blind_slice_metrics.csv`: Blind slices (both/one/none seen, strict unseen-pair) metrics + bootstrap CIs
- `results/sir_review_suite/blind_operating_points.csv`: Blind slice operating-point metrics (0.5, 0.36, PR-optimal oracle diagnostic)
- `results/sir_review_suite/blind_paired_tests.csv`: Paired hybrid vs GAT-only blind bootstrap + DeLong test results
- `results/sir_review_suite/cross_db_overlap_audit.csv`: External-vs-BioSNAP canonical pair overlap audit by split/label
- `results/sir_review_suite/mixed_subset_asymmetry.csv`: Mixed adapted test external vs BioSNAP subset AUC/AUPRC/prevalence/operating-point table
- `results/sir_review_suite/cross_db_mixed_test_probs.npz`: Reconstructed mixed test y_true/y_prob/is_external probabilities for subset diagnostics
- `checkpoints/model_mixed_crossdb.pt`: Separate mixed drug-disjoint cross-DB checkpoint (frozen model.pt untouched)

## Pending / Cautions

- **Cross-DB evaluation completed** on the supplied external CSV (`smiles_a,smiles_b,label`); all blind/mixed numbers above come from `cross_db_results.json` and the forest plot includes the Cross-DB rows. The external dataset is a single DrugBank-derived source; negative pairs come from the provided collision-filtered `Neg samples` column (no synthetic negatives added). Blind zero-shot unseen drugs use molecular-graph embeddings with zero KG embedding; the mixed model is a separate checkpoint trained on CPU with accumulated large-batch pair gradients and does not modify frozen `checkpoints/model.pt`.
- Training history in `checkpoints/model.pt` did not log per-epoch validation loss or a separate severity-loss term; `0.05*Train Sev` is inferred as 0 from logged `loss==bce`, and `final_val_loss` was measured directly from the frozen checkpoint on the cold-validation split.
- Severity macro-F1 remains low (~0.31) and the 2-cold-drug slice is much harder than the 1-cold-drug slice; prospective clinical validation and external-database generalization are future work.

