# NEXUSDDI — Phase 2 Report (Cleanup, Converged Ablations, End-to-End XAI, Statistics, Cross-DB Calibration, KG Enrichment, Serving)

Date: 2026-12-29 (UTC) — supersedes the 2026-12-26 pre-training status snapshot.
Workspace: `C:\Users\chand\NEXUSDDI`
Local runtime: `.venv\Scripts\python.exe`, `torch 2.14.1+cpu`, `torch.cuda.is_available() == False` (no local CUDA).

## 1. Guardrails and frozen Review 1 snapshot

- Frozen anchor `checkpoints/model.pt` was **not modified**; SHA-256 before and after all Phase 2 work:
  `0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a`
  (matches `data_manifest.json`).
- Locked Review 1 manifest `data_manifest.json` unchanged: SHA-256 `8ba3f2b0bf347dc9a9e218345fd4e99b2023407ab46311f0b53c33477b946680`.
- All 52 files listed in the locked Review 1 manifest were re-hashed after cleanup: 52 checked, 0 missing, 0 mismatches.
- Nothing under `results/sir_review_suite/` or the original `data/processed/multisource/`, `data/splits/`, `data/processed/kg.pt` was modified.
  - `data/processed/kg.pt` SHA-256: `d7e009677c20857f75ce075eb4088cc8dedacea120417797fe9e2ac62d47561b`
  - Original unified KG `data/processed/multisource_v2/kg_unified.pt` was copied into the `_v2` tree; its review snapshot remains intact.
- All new Phase 2 outputs live only under `results/phase2/`, `checkpoints/phase2/`, `data/processed/multisource_v2/`, `data/processed/kg_enrichment/`, and `data/kg_enrichment_cache/`.

## 2. Data cleanup — 11 unified self-loops removed

Script: `scripts/cleanup_phase2_selfloops.py`
Outputs: `results/phase2/removed_self_loops.csv`, `results/phase2/data_manifest_v2.json`, `data/processed/multisource_v2/` (clean edges + `splits_clean/` + `summary_clean.json`).

- Removed exactly 11 self-loop pairs `(i, i)` from the unified multi-source edge table:

  | Unified node | Source IDs | DrugBank ID | Canonical SMILES |
  |---|---|---|---|
  | 52 | DB00381, DB09237 | DB00381\|DB09237 | `CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl` |
  | 62 | DB00335, DB13443 | DB00335\|DB13443 | `CC(C)NCC(O)COc1ccc(CC(N)=O)cc1` |
  | 74 | DB00195, DB09351 | DB00195\|DB09351 | `CC(C)NCC(O)COc1ccc(CCOCC2CC2)cc1` |
  | 88 | DB00661, DB14063 | DB00661\|DB14063 | `COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC` |
  | 119 | DB01114, DB13679 | DB01114\|DB13679 | `CN(C)CCC(c1ccc(Cl)cc1)c1ccccn1` |
  | 233 | DB01050, DB09213 | DB01050\|DB09213 | `CC(C)Cc1ccc(C(C)C(=O)O)cc1` |
  | 254 | DB01221, DB11823 | DB01221\|DB11823 | `CNC1(c2ccccc2Cl)CCCCC1=O` |
  | 255 | DB01026, DB05667 | DB01026\|DB05667 | `CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1` |
  | 305 | DB00370, DB06678 | DB00370\|DB06678 | `CN1CCN2c3ncccc3Cc3ccccc3C2C1` |
  | 383 | DB00571, DB03322 | DB00571\|DB03322 | `CC(C)NCC(O)COc1cccc2ccccc12` |
  | 389 | DB01129, DB13762 | DB01129\|DB13762 | `COCCCOc1ccnc(CS(=O)c2nc3ccccc3[nH]2)c1C` |

  (`results/phase2/removed_self_loops.csv` contains the full columns: sources, source IDs, DrugBank IDs, InChIKey, structure source, long-edge rows, severity label `-100`, and removal reason.)

- Edge counts: unified clean edges **1,568,064** (before: 1,568,075; 11 removed); long-format clean edges **1,770,721** (before: 1,770,733; 12 removed).
- Clean edge SHA-256 values:
  - unified clean edges: `098aa9e5eadd0a758a86073735d8a0d918209f397b1d216405c0c90b699cdf6e`
  - long clean edges: `1427aa3581e6de85290a2da46a1ef02c439a1adcc3fbf229a0381e5d60f1fe70`
- Verification (`results/phase2/data_manifest_v2.json`):
  - self-loops in cleaned edges: **0**
  - self-loops in all 5 clean eval hard-negative files: **0**
  - train/val, train/test, val/test pair overlaps: **0 / 0 / 0** for all protocols (`random`, `cold_start_96`, `loso_biosnap`, `loso_drugbank`, `loso_mendeley`)
  - eval positive pairs present in train or val splits: **0 / 0** across all protocols
  - `warnings: []`
  - Hard-negative eval negatives that are also training negatives exist in a few protocols (46 random, 63 cold_start, 37 loso_drugbank, 125 loso_mendeley); they are same-label (`label=0`) negatives and are logged explicitly, not leakage.

## 3. GPU-ready 3-way ablations

Script: `scripts/run_phase2_ablations_gpu.py` (`py_compile` passed)
Config: `configs/phase2_ablations.json`
Variants:
- `a` — BioSNAP-only
- `b` — Multi-source masked (BioSNAP + DrugBank disjoint pairs; DrugBank-only rows preserve `severity_label=-100` / `severity_loss_mask=0`)
- `c` — Same as `b` plus `has_structure` / missing-modality gating

Training features implemented: `--device cuda`, AMP via `torch.cuda.amp.autocast`, gradient accumulation, early stopping (`--patience 10`), cosine LR scheduler (floor `1e-5`), batch size 4096, epochs 50, seed 0. Reads the cleaned snapshot `data/processed/multisource_v2/` read-only and reuses Phase 1 feature cache `data/processed/ablations_cache/`.

### Status: converged GPU runs **COMPLETED**

Run command (executed on a CUDA host; `device_meta.device == "cuda"`, Tesla T4, torch `2.14.1+cu130`, AMP autocast enabled, seed 0):

```bash
python scripts/run_phase2_ablations_gpu.py --config configs/phase2_ablations.json
```

Local `.venv` remains CPU-only (`torch 2.14.1+cpu`); all subsequent Phase 2 audit/XAI/statistics work was run locally on CPU against the converged checkpoints using the exact saved evaluation protocol.

Converged artifacts:
- `checkpoints/phase2/variant_a_best.pt` SHA-256 `1fbe55139355f3e00e418b24fe764fe89f4e2fe43c497ac5c1c8cc6330f47f44`
- `checkpoints/phase2/variant_b_best.pt` SHA-256 `7351a7e5779d3982bd972135100263c41043e181f6134115903f03382d17e5f4`
- `checkpoints/phase2/variant_c_best.pt` SHA-256 `092f8caecab968916194b0ed4f5c79379f6a8df384d3baac4bd670d401506f1e`
- `results/phase2/ablation_results.json` (generated `2026-12-29T12:49:29Z`), `results/phase2/config_{a,b,c}.json`, `results/phase2/loss_curves_abc.png`, `results/phase2/ablation_summary.json/.csv`.

Training summary:

| Variant | Full ID | Best epoch / epochs run | Wall clock (s) | Best val cold AUROC | Validation-tuned threshold | Platt `a`, `b` | Temperature | Reverse relation IDs |
|---|---|---:|---:|---:|---:|---|---|---|
| a | `a_biosnap_only` | 26 / 36 | 160.3 | 0.818889 | 0.115807 | 1.275080, -0.462006 | 0.811693 | `[1, 0, 2]` |
| b | `b_multisource_masked` | 3 / 13 | 337.3 | 0.815517 | 0.415000 | 1.055571, 0.044500 | 0.949750 | `[1, 0, 2, 3, 4]` |
| c | `c_multisource_masked_has_smiles_gating` | 3 / 13 | 342.0 | 0.810378 | 0.464629 | 1.041651, -0.414221 | 0.974054 | `[1, 0, 2, 3, 4]` |

Held-out test metrics at each variant's **validation-tuned best-F1 raw-sigmoid threshold** (thresholds selected on BioSNAP cold validation; Platt/temperature fit on BioSNAP warm validation; `n=26,980` cold / `9,170` warm / `10,000` DrugBank):

| Variant | Split | n | Threshold | AUROC | AUPRC | F1 | Precision | Recall | Specificity | Brier | NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a | BioSNAP cold test | 26,980 | 0.1158 | 0.811213 | 0.819131 | 0.754579 | 0.680531 | 0.846711 | 0.582770 | 0.208350 | 0.886135 |
| a | BioSNAP warm test | 9,170 | 0.1158 | 0.988734 | 0.989063 | 0.889910 | 0.803638 | 0.996933 | 0.758523 | 0.043290 | 0.140185 |
| b | BioSNAP cold test | 26,980 | 0.4150 | 0.797891 | 0.805950 | 0.742727 | 0.692380 | 0.800970 | 0.626453 | 0.188035 | 0.581479 |
| b | BioSNAP warm test | 9,170 | 0.4150 | 0.946553 | 0.951749 | 0.866309 | 0.849001 | 0.884337 | 0.844083 | 0.092392 | 0.293144 |
| b | DrugBank held-out test | 10,000 | 0.4150 | 0.639736 | 0.624811 | 0.655316 | 0.562303 | 0.785200 | 0.388800 | 0.240565 | 0.687953 |
| c | BioSNAP cold test | 26,980 | 0.4646 | 0.806834 | 0.812325 | 0.752325 | 0.693157 | 0.822537 | 0.617792 | 0.185262 | 0.575218 |
| c | BioSNAP warm test | 9,170 | 0.4646 | 0.944683 | 0.950305 | 0.865098 | 0.831213 | 0.901862 | 0.818458 | 0.096348 | 0.303304 |
| c | DrugBank held-out test | 10,000 | 0.4646 | 0.640521 | 0.618124 | 0.643200 | 0.570941 | 0.736400 | 0.446600 | 0.241896 | 0.693053 |

Variant a is BioSNAP-only (`drugbank_heldout_test` recorded as `status: not_applicable`). Honest observations:
- Multi-source training (b/c) **slightly reduces BioSNAP test ranking** versus BioSNAP-only a (cold AUROC -0.0133 for b, -0.0044 for c), but gives the unified graph coverage of DrugBank nodes and held-out DrugBank ranking (~0.64 AUROC) that a cannot provide.
- Missing-modality gating (c vs b) improves BioSNAP cold/warm AUROC/AUPRC and improves DrugBank specificity (0.4466 vs 0.3888) and precision (0.5709 vs 0.5623), while b has higher DrugBank F1 (0.6553 vs 0.6432) driven by recall (0.7852 vs 0.7364); see paired bootstrap tests in §8.
- Legacy raw threshold `0.36` has near-chance specificity on DrugBank (b 0.2322, c 0.2526) and is **not** the serving default for Phase 2; see calibration audit in §9.

CPU smoke outputs remain isolated in `results/phase2/smoke_cpu/` and `checkpoints/phase2/smoke_cpu/` (`device=cpu`, 1 epoch, 1 batch/epoch) and are not converged results. The frozen Review 1 anchor BioSNAP cold AUROC is `0.817611` (see §6).

## 4. Stretch — KG enrichment for unseen external drugs

Script: `scripts/enrich_unseen_kg.py` (`py_compile` passed)
Full run: 8 workers, ~1,003 s total (fetch 990 s), device `cpu`, disk cache under `data/kg_enrichment_cache/` (34,280 JSON files, 5,041 HTTP requests, 432 cache hits, 0 HTTP errors, 5 retries, 391 cached 404s).
Outputs:
- `results/phase2/kg_enrichment_coverage.json` (`warnings: []`, `errors: []`)
- `results/phase2/kg_enrichment_drugs.csv`, `results/phase2/kg_enrichment_edges.csv`
- `data/processed/kg_enrichment/enrichment_edges.parquet`
- `data/processed/kg_enrichment/kg_biosnap_extended_enriched.pt` (SHA-256 `5eeacb47844f3011dbf7bdcd57d2f9f335f6a14735ab99e2e90471aff1aa428c`)
- `data/processed/kg_enrichment/kg_unified_enriched.pt` (SHA-256 `e320ca735480e19ffced43144828a75bd8ba52fe336132b9b0528ddce3ca1f21`)

Coverage:
- External CSV: 337,333 rows, 1,706 unique canonical SMILES (1 raw = 1 canonical; 0 invalid).
- Of those, 326 are BioSNAP-seen and **1,380 are unseen** (BioSNAP KG degree 0).
- Unseen drugs processed: 1,380 / 1,380; **989 enriched (71.67%)**, 391 zero-edge, 0 fetch errors.
- Sources: ChEMBL molecule hits 1,294, ChEMBL drugs with ≥1 mechanism 636, ChEMBL edges 2,903 from 581 drugs; PubChem fallback (used when ChEMBL yielded no edges) CID hits 766, gene hits 408, PubChem edges 38,774 from 408 drugs.
- Edge rows: **41,677** (41,676 unique drug–protein pairs; one pair reclassified/deduplicated across rows), **28,693 unique proteins**.
- Edge kinds: target 28,176, enzyme 11,999, transporter 1,502.
- Mapping into KG schema:
  - BioSNAP-extended KG: 3 relations unchanged (`targets`, `targeted_by`, `ppi`); nodes 0–644 BioSNAP drugs, 645–2,024 new external drug nodes (all 1,380 unseen external drugs, 989 of them enriched), original BioSNAP genes shifted +1,380, new protein nodes appended; added edges are bidirectional drug↔protein only (83,352 edges for 41,676 unique drug–protein pairs).
  - Unified enriched KG (5-relation schema): `target` → relation 3 `drugbank_target`; `enzyme`/`transporter` → relation 4 `drugbank_enzyme`; base 4,800 drugs keep 0–4,799, 7 unmapped unseen drugs appended at 4,800–4,806, original non-drug nodes shifted +7, new protein nodes appended; 41,677 enrichment edges (41,676 unique drug–protein pairs; one pair carries both a target edge and an enzyme edge).
- Leakage audit:
  - `n_ddi_edges_added_biosnap_extended = 0`, `n_ddi_edges_added_unified = 0`, `zero_test_pair_ddi_leakage = true`
  - `bio_self_loops = 0`, `unified_self_loops = 0`
  - base `kg.pt` SHA-256 unchanged before/after; base `kg_unified.pt` SHA-256 unchanged before/after (`3a291c69d4b5974837c92035dbb50f8e79b9eefd642887f6e9d424d257a7a5cc`).
  - No DDI labels or drug–drug edges were fetched or added by construction.

## 5. Blind zero-shot evaluation on enriched KG

Script: `scripts/evaluate_blind_enriched.py` (`py_compile` passed)
Outputs: `results/phase2/blind_enriched_results.json`, `results/phase2/cross_db_blind_enriched_probs.npz` (SHA-256 `521f2ccb7b0793f0ebcb0521f7a43a68b93fe5abf6f74133b336780033143d14`), `results/phase2/blind_enriched.log`.
Run: device `cpu`, seed 0, 413.7 s, `warnings: []`, frozen anchor SHA verified (`0d24ce4e...d6d9a`).

Protocol:
- Frozen `checkpoints/model.pt` zero-shot only, no retraining and no anchor modification.
- 326 BioSNAP-seen external drugs reuse their frozen BioSNAP hybrid embeddings.
- 1,380 unseen external drugs use frozen GAT chemistry embeddings; the 989 enriched unseen drugs use the extended KG encoder output as their KG half (padded frozen `kg_encoder`: new external drug rows zero-init; new protein rows hash-seeded empirical copies of original BioSNAP gene embeddings); the 391 unenriched unseen drugs keep a zero KG half exactly matching the Review 1 baseline protocol.
- New protein embeddings: `src_local = int.from_bytes(sha256("phase2_enriched_protein_v1:" + protein_key)[:8], "big") % 3648` from the original 3,648 BioSNAP gene rows.
- Baseline parity gate: recomputed unenriched probabilities vs saved Review 1 `cross_db_blind_probs.npz`:
  - max abs prob diff **0.0**, `allclose_atol_1e-5 = true`
  - recomputed overall AUROC `0.5337159227540687`, AUPRC `0.601929291252803`
  - strict unseen-pair row count `323,151` matches; strict AUROC `0.5303167524284573` matches saved baseline
  - base BioSNAP drug KG embedding max abs diff enriched vs base: `1.49e-7` (float round-off only)

Overall and strict unseen-pair results:

| Slice | n | AUROC baseline | AUROC enriched | Δ AUROC | AUPRC baseline | AUPRC enriched | Δ AUPRC | Brier enriched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall external (337,333 rows) | 337,333 | 0.533716 | 0.527895 | **-0.005821** | 0.601929 | 0.598332 | **-0.003598** | 0.378504 |
| Strict unseen-pair | 323,151 | 0.530317 | 0.523632 | **-0.006685** | 0.590430 | 0.584170 | **-0.006260** | 0.379377 |

Threshold-calibrated metrics (Precision, Recall, Specificity, F1, FNR; frozen Review 1 calibration: Platt `a=0.8570848492577405`, `b=-0.15183835022625444`, raw-equivalent threshold `0.5441737123275384`; temperature `1.1577985658339112`, raw-equivalent threshold `0.5`):

| Slice | Calibration / threshold | Precision | Recall | Specificity | F1 | FNR |
|---|---|---:|---:|---:|---:|---:|
| Overall baseline | Raw 0.36 | 0.586037 | 0.549179 | 0.491198 | 0.567010 | 0.450821 |
| Overall enriched | Raw 0.36 | 0.585504 | 0.515433 | 0.521411 | 0.548239 | 0.484567 |
| Overall baseline | Platt calibrated @0.5 | 0.599668 | 0.426505 | 0.626550 | 0.498476 | 0.573495 |
| Overall enriched | Platt calibrated @0.5 | 0.593090 | 0.414520 | 0.626988 | 0.487982 | 0.585480 |
| Overall baseline | Temperature calibrated @0.5 | 0.596966 | 0.454718 | 0.597344 | 0.516222 | 0.545282 |
| Overall enriched | Temperature calibrated @0.5 | 0.591543 | 0.437388 | 0.603881 | 0.502918 | 0.562612 |
| Strict baseline | Raw 0.36 | 0.576568 | 0.544053 | 0.492292 | 0.559839 | 0.455947 |
| Strict enriched | Raw 0.36 | 0.575361 | 0.508336 | 0.523272 | 0.539776 | 0.491664 |
| Strict baseline | Platt calibrated @0.5 | 0.589221 | 0.418001 | 0.629706 | 0.489058 | 0.581999 |
| Strict enriched | Platt calibrated @0.5 | 0.582038 | 0.405315 | 0.630156 | 0.477861 | 0.594685 |
| Strict baseline | Temperature calibrated @0.5 | 0.586762 | 0.446922 | 0.600046 | 0.507383 | 0.553078 |
| Strict enriched | Temperature calibrated @0.5 | 0.580686 | 0.428579 | 0.606750 | 0.493171 | 0.571421 |

Slice deltas (enriched vs baseline):
- `both_seen` (n=21,437): unchanged, ΔAUROC 0.0 (enrichment does not touch BioSNAP-seen rows).
- `no_enriched_unseen` (n=57,758): unchanged, ΔAUROC 0.0.
- `any_enriched_unseen` (n=279,575): baseline 0.530884 → enriched 0.523568, ΔAUROC **-0.007316**; ΔAUPRC **-0.005274**.
- `both_enriched_unseen` (n=116,211): baseline 0.523059 → enriched 0.508616, ΔAUROC **-0.014443**; ΔAUPRC **-0.012308**.

Honest interpretation: under the frozen-anchor protocol, enriching unseen drugs' KG half **decreased** blind zero-shot ranking performance (-0.0058 overall AUROC, -0.0067 strict AUROC) and hurt F1/FNR at every evaluated calibration threshold. This is a real negative result, not masked: the frozen encoder was trained without these new external drug nodes or new protein nodes, so zero-initialized external drug embeddings plus hash-seeded protein embeddings inject an out-of-distribution KG half rather than learned signal. Testing enrichment fairly requires retraining the unified model with the enrichment edges as learned KG structure; the converged Phase 2 ablations b/c train on the cleaned base `kg_unified.pt` (not the enrichment-edge graph), so the enrichment augmentation remains a separate future experiment rather than a claimed win.

## 6. Review 1 vs Phase 2 comparison

| Dimension | Review 1 (frozen snapshot) | Phase 2 (this work) |
|---|---|---|
| Data state | Unified multi-source edges 1,568,075 incl. 11 self-loops | Clean `multisource_v2`: 1,568,064 edges, 0 self-loops, 0 train/val/test pair leakage, 5 clean split protocols with hashes in `data_manifest_v2.json` |
| Frozen model anchor | `checkpoints/model.pt` SHA `0d24ce4e...d6d9a` | Unchanged, verified before/after |
| Review 1 BioSNAP frozen metrics | Cold test AUROC `0.817611` / AUPRC `0.821738` (n=26,980); warm test AUROC `0.954996` / AUPRC `0.958652` (n=9,170); warm val AUROC `0.955377` | Same frozen anchor only (not retrained); used for calibration/threshold reference |
| Blind external baseline | Overall AUROC `0.533716` / AUPRC `0.601929`; strict unseen-pair n `323,151`, AUROC `0.530317` / AUPRC `0.590430` | Recomputed baseline parity exact (max abs prob diff `0.0`) |
| Calibration | Platt `a=0.8570848`, `b=-0.1518384` (raw-equiv 0.5441737); temperature `1.1577986` (raw-equiv 0.5); raw 0.36 | Same frozen calibration applied in enriched blind eval; GPU ablations will also report validation-tuned thresholds |
| 3-way GPU ablations | Not part of Review 1 | **Converged on CUDA (Tesla T4)**: a/b/c checkpoints + `ablation_results.json`; cold AUROC a `0.811213`, b `0.797891`, c `0.806834`; DrugBank AUROC b `0.639736`, c `0.640521` |
| End-to-end Jacobian stability & XAI | None | True autograd through mol/KG encoders + decoder for a/b/c, 50 cold-test probes each, finite-difference validation; see §7 |
| Test-set paired bootstrap inference | None | Regenerated per-sample test probabilities validated against `ablation_results.json` (parity max abs diff `8.63e-8`), shared stratified `n_boot=200`; see §8 |
| DrugBank cross-DB calibration audit | None | Raw `0.36` near-chance specificity; validation-tuned F1 recommended with ±0.10 abstention and domain-shift warning; see §9 |
| Serving integration (API + dashboard) | Review 1 only | 4-variant API + dashboard selector, fallback, metadata, calibration/abstention/domain-shift warnings; see §10 |
| Unseen-drug KG enrichment | None (unseen drugs had KG degree 0) | **Completed stretch**: 989/1,380 unseen drugs (71.67%) enriched with 41,677 ChEMBL/PubChem drug→protein edges (28,693 proteins), zero DDI edges/leakage, base KGs unchanged |
| Blind enriched zero-shot | Baseline only | Overall AUROC `0.527895` (Δ `-0.005821`), AUPRC `0.598332` (Δ `-0.003598`); strict AUROC `0.523632` (Δ `-0.006685`), AUPRC `0.584170` (Δ `-0.006260`); negative result reported |

## 7. True end-to-end Jacobian stability and XAI (variants a/b/c)

Script: `scripts/end2end_stability_xai.py` (uses `scripts/phase2_common.py`).
Protocol: 50 BioSNAP cold-test probe pairs per variant (25 positive / 25 negative, probe seed 11); gradients are backpropagated through the real `mol_encoder`, `kg_encoder`, and `pair_decoder` from each saved checkpoint using the cached unified features/graphs with the exact training/eval protocol. Finite-difference checks (`eps=0.001`, 50 probes) validate the autograd Jacobian estimates. New files use `*_end2end.*` names; pre-existing surrogate proxy files (`jacobian_stability.csv`, `xai_attribution.csv`, `xai_attribution.png`, `statistical_tests.csv`, `forest_plot.*`, etc.) are preserved untouched.

Outputs: `results/phase2/sir_checklist/jacobian_stability_end2end.csv`, `xai_attribution_end2end.csv`, `xai_attribution_end2end.png`, `stability_xai_end2end_details.json`.

| Variant | n_drugs / relations | Gating | Logit spectral mean | Chem term mean | Graph term mean | Extra term mean | Prob spectral mean | FD rel-err mean / max |
|---|---|---|---:|---:|---:|---:|---:|---:|
| a | 645 / 3 | off | 12.9756 | 12.7827 | 1.9693 | 0.4471 | 1.2555 | 0.00610 / 0.03268 |
| b | 4800 / 5 | off | 3.5396 | 3.4598 | 0.6740 | 0.0723 | 0.5271 | 0.00530 / 0.04070 |
| c | 4800 / 5 | on | 3.6193 | 3.5879 | 0.4060 | 0.0610 | 0.5379 | 0.00412 / 0.03263 |

Mean absolute gradient × input by modality (end-to-end; 50 pairs per variant):

| Modality | a | b | c |
|---|---:|---:|---:|
| `pair_extra_features` | 0.03040 | 0.00965 | 0.00860 |
| `kg_embedding_init_drug_rows` | 0.01853 | 0.00924 | 0.00818 |
| `mol_graph_input_feat` | 0.00577 | 0.00352 | 0.00163 |
| `chem_rdkit_feat_total` | 0.00513 | 0.00155 | 0.00161 |
| `mol_chem_rdkit_feat` | 0.00432 | 0.00104 | 0.00122 |
| `kg_chem_rdkit_prior` | 0.00162 | 0.00069 | 0.00056 |
| `kg_embedding_init_table_all_nodes` | 0.000044 | 0.000015 | 0.000014 |

Caveats: Jacobian spectral norms are local sensitivity diagnostics on sampled cold-test pairs, not guarantees of global Lipschitz robustness or calibration. End-to-end gradient×input reflects the deployed scoring path; earlier proxy columns are retained in the CSV only for provenance and are **not** directly comparable in magnitude (the proxy used a decoder/embedding surrogate, not full encoder backprop).

## 8. Test-set paired bootstrap statistical inference

Script: `scripts/test_set_statistics.py`. Raw per-sample test probabilities were regenerated from the Phase 2 CPU checkpoints with the exact evaluation protocol and validated against `ablation_results.json` (`statistical_tests_parity_test_set.csv`: 256 metric comparisons, max abs diff `8.632e-08`, 0 mismatches at tolerance `1e-4`). Shared stratified bootstrap resamples (preserving positive/negative counts; `n_boot=200`; split seeds 20261240/20261251/20261262) were evaluated across variants within each split.

Outputs: `results/phase2/sir_checklist/statistical_tests_test_set.csv` (56 rows), `test_predictions_phase2.npz`, `statistical_tests_parity_test_set.csv`, `statistical_tests_test_set_metadata.json`. Threshold-free metrics are AUROC/AUPRC/Brier/log-loss; binary metrics use each variant's validation-tuned best-F1 threshold.

Key paired comparisons (positive Δ means first variant higher; 95% bootstrap CI; two-sided bootstrap p with floor 1/201 ≈ 0.004975):

| Split | Metric | Comparison | Point A | Point B | Δ (A−B) | 95% CI | p |
|---|---|---|---:|---:|---:|---|---:|
| BioSNAP cold | AUROC | a vs b | 0.811213 | 0.797891 | +0.013321 | [0.009130, 0.016419] | 0.00995 |
| BioSNAP cold | AUROC | a vs c | 0.811213 | 0.806834 | +0.004379 | [0.000545, 0.007436] | 0.04975 |
| BioSNAP cold | AUROC | b vs c | 0.797891 | 0.806834 | -0.008942 | [-0.011006, -0.006803] | 0.00995 |
| BioSNAP cold | AUPRC | a vs b | 0.819131 | 0.805950 | +0.013182 | [0.008066, 0.016810] | 0.00995 |
| BioSNAP cold | AUPRC | b vs c | 0.805950 | 0.812325 | -0.006375 | [-0.008942, -0.003620] | 0.00995 |
| BioSNAP cold | F1 | a vs b | 0.754579 | 0.742727 | +0.011853 | [0.007642, 0.015713] | 0.00995 |
| BioSNAP cold | F1 | a vs c | 0.754579 | 0.752325 | +0.002254 | [-0.001815, 0.006427] | 0.32836 (n.s.) |
| BioSNAP cold | F1 | b vs c | 0.742727 | 0.752325 | -0.009598 | [-0.012985, -0.005916] | 0.00995 |
| BioSNAP warm | AUROC | a vs b | 0.988734 | 0.946553 | +0.042181 | [0.0383, 0.0464] | 0.00995 |
| BioSNAP warm | AUROC | a vs c | 0.988734 | 0.944683 | +0.044051 | [0.0407, 0.0486] | 0.00995 |
| BioSNAP warm | AUROC | b vs c | 0.946553 | 0.944683 | +0.001870 | [0.0006, 0.0032] | 0.01990 |
| DrugBank | AUROC | b vs c | 0.639736 | 0.640521 | -0.000785 | [-0.0069, 0.0060] | 0.77612 (n.s.) |
| DrugBank | AUPRC | b vs c | 0.624811 | 0.618124 | +0.006687 | [-0.0017, 0.0142] | 0.13930 (n.s.) |
| DrugBank | F1 | b vs c | 0.655316 | 0.643200 | +0.012116 | [0.0048, 0.0191] | 0.00995 |
| DrugBank | Specificity | b vs c | 0.388800 | 0.446600 | -0.057800 | [-0.0688, -0.0472] | 0.00995 |
| DrugBank | Brier | b vs c | 0.240565 | 0.241896 | -0.001331 | [-0.0035, 0.0005] | 0.209 (n.s.) |

Caveats: bootstrap p-values describe uncertainty over the fixed test sets under the saved model checkpoints; with `n_boot=200` the smallest attainable two-sided p-value is 0.004975. These are not clinical non-inferiority trials, and the DrugBank test set uses sampled positives + degree-matched hard negatives, not a natural prevalence stream.

## 9. DrugBank cross-DB calibration, threshold audit, and clinical UI policy

Script: `scripts/drugbank_calibration_audit.py`. Sources: `results/phase2/ablation_results.json` for `drugbank_heldout_test` (n=10,000) spanning variants b/c and four operating/calibration modes: legacy raw `0.36`, validation-tuned F1 raw threshold, Platt-calibrated @0.5, temperature-calibrated @0.5 (calibration fit on BioSNAP warm validation). Outputs: `results/phase2/sir_checklist/drugbank_calibration_summary.csv` (8 rows) and `drugbank_calibration_summary_metadata.json`.

| Variant | Mode | Threshold | AUROC | F1 | Precision | Recall | Specificity | Brier | NLL | Recommended cross-DB UI? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b | raw 0.36 | 0.3600 | 0.6397 | 0.6634 | 0.5333 | 0.8774 | 0.2322 | 0.2406 | 0.6880 | No |
| b | raw val-tuned F1 | 0.4150 | 0.6397 | 0.6553 | 0.5623 | 0.7852 | 0.3888 | 0.2406 | 0.6880 | **Yes** |
| b | Platt @0.5 | 0.5000 | 0.6397 | 0.6015 | 0.6116 | 0.5918 | 0.6242 | 0.2412 | 0.6917 | No |
| b | Temperature @0.5 | 0.5000 | 0.6397 | 0.5867 | 0.6175 | 0.5588 | 0.6538 | 0.2411 | 0.6912 | No |
| c | raw 0.36 | 0.3600 | 0.6405 | 0.6680 | 0.5397 | 0.8764 | 0.2526 | 0.2419 | 0.6931 | No |
| c | raw val-tuned F1 | 0.4646 | 0.6405 | 0.6432 | 0.5709 | 0.7364 | 0.4466 | 0.2419 | 0.6931 | **Yes** |
| c | Platt @0.5 | 0.5000 | 0.6405 | 0.5243 | 0.6450 | 0.4416 | 0.7570 | 0.2453 | 0.7015 | No |
| c | Temperature @0.5 | 0.5000 | 0.6405 | 0.6267 | 0.5921 | 0.6656 | 0.5414 | 0.2423 | 0.6952 | No |

Policy conclusions:
- **Recommended operating point**: raw validation-tuned F1 threshold — variant b `0.4150`, variant c `0.464629` (Review 1 anchor retains `0.36`). Platt and temperature calibration are fit on BioSNAP warm validation and do **not** improve DrugBank Brier/NLL (slightly worse); recall falls sharply (especially c Platt recall `0.4416`), so they are not recommended cross-DB.
- **Three-way decision with abstention**: ±0.10 band around the threshold (`b`: `[0.3150, 0.5150]`; `c`: `[0.364629, 0.564629]`): `p < lower` → below threshold; `lower <= p <= upper` → **ABSTAIN / manual pharmacist-clinician review**; `p > upper` → high-confidence alert. Observed DrugBank test decision fractions from regenerated raw probabilities (`test_predictions_phase2.npz`): b negative `0.1032` / abstain `0.4889` / alert `0.4079`; c negative `0.1927` / abstain `0.3945` / alert `0.4128`.
- **Persistent domain-shift warning**: code `CROSS_DB_OOD_DRUGBANK` is required for DrugBank/cross-domain use; AUROC ~0.64 and specificity remains weak (b `0.3888`, c `0.4466`) even at the tuned point. API/dashboard must show a persistent warning banner, label scores as research-use only, log overrides, and require local validation before any clinical deployment.
- Observed CDS policy is embedded in each recommended CSV row (`clinical_ui_policy`) and summarized in metadata.

## 10. FastAPI + Streamlit serving integration

Backend (`api/main.py`, rewritten):
- Serves `review1_anchor`, `phase2_a`, `phase2_b`, `phase2_c` with lazy per-variant `InferenceRuntime` instances (`_RUNTIMES` + lock); Review 1 anchor loads eagerly at startup; missing/failed Phase 2 checkpoints fall back to `review1_anchor` with `fallback_applied=true` and `fallback_reason`.
- New/updated endpoints: `GET /variants`; optional `variant` query on `/health`, `/drugs`, `/modality-coverage`; optional `variant` in `/predict-regimen` body/query. Request `threshold` is optional (`null` → served variant's validation-tuned threshold; Review 1 `0.36`).
- Responses preserve legacy fields and add: `requested_variant`, `served_variant`, `variant`, `variant_label`, `fallback_applied`, `fallback_reason`, `model_metadata` (checkpoint, full id, n_drugs, n_relations, gating, best epoch, threshold source), `calibration`, `warnings`, `domain_shift_warnings`, `abstention_band`, and per-interaction `in_abstention_band`, band bounds, `review_status` (`alert_high_confidence` / `abstain_manual_review` / `below_threshold`), `domain_shift_flags`, `domain_shift_warning`; top-level `regimen_review_summary`. Legacy `alert` remains `probability >= threshold`.
- Phase 2 catalog from `data/processed/multisource_v2/drugs.parquet` (4800 unique drugs); cold split membership matches BioSNAP cold test pairs; structure coverage 4093/4800 with 707 missing-structure drugs routed through missing-modality gating for variant c. Cold-pair parity against saved `test_predictions_phase2.npz` verified at 4-decimal response precision (a `0.0661`, b `0.1060`, c `0.1464` for pair `[0,17]`). Unseen SMILES requests (aspirin/acetaminophen) return `unseen_smiles_ood` warnings; Phase 2 auxiliary stats are built lazily once and cached.

Dashboard (`app/dashboard.py`):
- Sidebar variant selector (`review1_anchor`, `phase2_a`, `phase2_b`, `phase2_c`) with served/requested provenance, fallback banner, calibration/abstention-band caption, threshold default keyed by served variant, persistent domain-shift warnings, and variant-specific catalog filtering.
- Screening results show served/requested variant, threshold, abstention band, triage counts (`high-confidence alerts / abstain-manual-review / below threshold`), row-level `🟡 ABSTAIN / MANUAL REVIEW` / high-confidence alert tags, domain-shift flags, and plain-English review-status messages.
- Benchmark tab now displays Phase 2 converged ablation metrics, DrugBank calibration/threshold audit table + recommended policy, test-set paired bootstrap table (`n_boot=200`), end-to-end Jacobian/XAI tables + `xai_attribution_end2end.png`, plus the existing Review 1 offline cold/warm report and structure coverage panels.
- All flags are research-use / decision-support only; the dashboard prominently displays a `TRL 4 Research Decision-Support` pill and domain-shift warnings.

## 11. Section 3(k) architecture / technical disclosure

See `results/phase2/SECTION_3K_ARCHITECTURE_DISCLOSURE.md` for the concise technical-disclosure summary covering the two-tower multi-source architecture (RDKit chemical encoder + heterogeneous KG encoder + missing-modality gating + pair decoder), multi-source fusion/data construction, empirical validation evidence, serving safeguards, and explicit non-clinical-readiness caveats.

## 12. Artifact inventory and verification

- Frozen anchor `checkpoints/model.pt` SHA-256 unchanged: `0D24CE4E74DC3D5123312435B368FF202A842796479F5D41AF4192B00DBD6D9A`.
- Existing proxy files preserved (original SHA-256): `jacobian_stability.csv` `AF044DC9...C92401`, `xai_attribution.csv` `6C75C133...C8993`, `statistical_tests.csv` `BD028ED7...F5A15F`; new end-to-end/statistical outputs use distinct `*_end2end.*` / `*_test_set.*` / `test_predictions_phase2.npz` names.
- Verification commands (local `.venv\Scripts\python.exe`, CPU):
  - `python -m py_compile api/main.py app/dashboard.py scripts/phase2_common.py scripts/end2end_stability_xai.py scripts/test_set_statistics.py scripts/drugbank_calibration_audit.py scripts/run_phase2_ablations_gpu.py`
  - `python scripts/end2end_stability_xai.py --variants a b c --n-probes 50 --probe-seed 11`
  - `python scripts/test_set_statistics.py --n-boot 200`
  - `python scripts/drugbank_calibration_audit.py`
  - API smoke: start `uvicorn api.main:app --port 8000`, then `GET /variants`, `GET /health?variant=phase2_b`, `GET /health?variant=unknown` (fallback), `POST /predict-regimen` with catalog pairs and unseen SMILES.
  - Dashboard import check: `python -c "import app.dashboard"` (or `streamlit run app/dashboard.py`).

## 13. Completed vs pending / residual caveats

| Item | Status | Evidence / path |
|---|---|---|
| Guardrail verification (frozen anchor + 52 locked artifacts) | **Completed** | `results/phase2/data_manifest_v2.json`; anchor hash `0d24ce4e...d6d9a` |
| 11 self-loop cleanup + clean splits + leakage verification | **Completed** | `results/phase2/removed_self_loops.csv`, `data/processed/multisource_v2/`, `data_manifest_v2.json` |
| Converged 3-way GPU ablations (a/b/c) | **Completed** | `checkpoints/phase2/variant_{a,b,c}_best.pt`, `results/phase2/ablation_results.json`, `loss_curves_abc.png` |
| End-to-end Jacobian stability + XAI for a/b/c | **Completed** | `results/phase2/sir_checklist/{jacobian_stability_end2end.csv,xai_attribution_end2end.csv,xai_attribution_end2end.png,stability_xai_end2end_details.json}` |
| Test-set paired bootstrap inference (`n_boot=200`) | **Completed** | `results/phase2/sir_checklist/statistical_tests_test_set.csv`, `test_predictions_phase2.npz`, parity file/metadata |
| DrugBank cross-DB calibration/threshold audit | **Completed** | `results/phase2/sir_checklist/drugbank_calibration_summary.csv` + metadata |
| FastAPI variant serving + fallback/abstention/domain-shift warnings | **Completed** | `api/main.py` |
| Streamlit variant selector + calibration warnings + validation tab | **Completed** | `app/dashboard.py` |
| Stretch KG enrichment for 1,380 unseen drugs | **Completed** | `results/phase2/kg_enrichment_coverage.json`, `data/processed/kg_enrichment/` |
| Blind zero-shot evaluation on enriched KG | **Completed (negative result reported)** | `results/phase2/blind_enriched_results.json`, `results/phase2/cross_db_blind_enriched_probs.npz` |
| Retraining with enriched KG edges | **Pending / future work** | Requires new training experiment; current b/c use base `kg_unified.pt` |
| External clinical prospective validation / local-site calibration | **Pending / out of scope** | Not claimed; current evidence is retrospective benchmark + OOD audit only |

Residual caveats to keep attached to any result: (1) Phase 2 b/c are trained on sampled multi-source pairs and evaluated on DrugBank pairs sampled with degree-matched hard negatives, so AUROC ~0.64 is not natural-prevalence clinical accuracy; (2) BioSNAP cold AUROC remains ~0.80–0.81, modestly below the frozen Review 1 anchor's 0.8176 for b/c; (3) severity predictions remain exploratory; (4) attribution/Jacobian diagnostics are local probe-pair summaries, not per-patient causal explanations; (5) DrugBank/cross-domain serving requires persistent domain-shift warnings, the ±0.10 abstention band, and pharmacist/clinician review — this system is **not** clinically validated or ready for autonomous prescribing decisions.
