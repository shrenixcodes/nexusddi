# NEXUSDDI Dataset Card

Generated: `2026-12-26T09:39:09.125859+00:00`

## Overview

NEXUSDDI combines BioSNAP, Mendeley DDI, DrugBank DDI/metadata and an external blind DDI table for multi-source drug-drug interaction (DDI) modeling with structure-aware features, an explicit missing-structure modality path, severity supervision restricted to real labels, and shift/split/calibration auditing.

## Composition

| Quantity | Value |
|---|---|
| `unified_drugs` | 4800 |
| `unified_edges` | 1568075 |
| `unified_positive_edges` | 1513410 |
| `unified_negative_edges` | 54665 |
| `unified_severity_masked_edges` | 278405 |
| `unified_drugs_with_smiles` | 4093 |
| `unified_drugs_missing_smiles` | 707 |
| `long_edge_rows` | 1770733 |
| `blind_rows` | 337333 |
| `blind_both_unified_mapped_rows` | 335965 |

Severity class counts (real-label rows with `severity_loss_mask=1`): `{'0': 23817, '1': 220946, '2': 33642}`

Structure source counts across unified drugs: `{'pubchem:drugbank_id': 1901, 'local_drug_smiles_cache': 1343, 'unresolved': 699, 'biosnap_rdkit': 645, 'pubchem:name': 165, 'local_drug_smiles': 30, 'chembl:name': 9, 'unresolved_missing_structure': 8}`

Drug membership counts: `{'biosnap': 645, 'mendeley': 1866, 'drugbank': 4464, 'unified_total': 4800, 'biosnap_only': 296, 'drugbank_only': 2618, 'mendeley_only': 38, 'multi_source': 1848}`

KG counts: `{'num_nodes': 10995, 'num_drugs': 4800, 'num_relations': 5, 'relations': ['targets', 'targeted_by', 'ppi', 'drugbank_target', 'drugbank_enzyme'], 'n_biosnap_drugs': 645, 'n_biosnap_genes': 3648, 'n_drugbank_proteins': 2547, 'n_biosnap_edges': 37380, 'n_drugbank_target_edges': 8107, 'n_drugbank_enzyme_edges': 4132, 'n_drugs_with_targets': 2374, 'n_drugs_with_enzymes': 1386, 'total_edges': 49619}`

### DrugBank snapshot

| Field | Value |
|---|---|
| `file` | data/drugbank_drugs_dedup.csv |
| `n_rows` | 15235 |
| `n_unique_drugbank_ids` | 15235 |
| `duplicate_id_rows` | 0 |
| `created_min` | 2005-06-13 |
| `created_max` | 2023-01-03 |
| `updated_min` | 2020-06-12 |
| `updated_max` | 2023-01-04 |
| `type_counts` | {'small molecule': 12227, 'biotech': 3008} |
| `targets_nonnull_rate` | 0.47889727600918935 |
| `enzymes_nonnull_rate` | 0.09642271086314408 |

## Structure resolution and missing-modality handling

Resolution cascade per DrugBank edge drug: `drugbank-id` → `cas-number` → `name` through cached PubChem/ChEMBL lookups (plus optional local fallback), RDKit-validated. Required provenance columns in `structure_cache.parquet`: `['drugbank_id', 'source', 'query_key', 'inchikey', 'canonical_smiles', 'fetch_timestamp']`.

Coverage summary (exact values from `coverage_summary.json` / parquet):

```json
{
  "generated_at": "2026-12-25T20:24:26.111206+00:00",
  "edges_file": "C:\\Users\\chand\\NEXUSDDI\\data\\drugbank_edges_from_clean.csv",
  "drugs_file": "C:\\Users\\chand\\NEXUSDDI\\data\\drugbank_drugs_dedup.csv",
  "local_smiles_file": "C:\\Users\\chand\\NEXUSDDI\\.venv-2\\Lib\\site-packages\\numpy\\random\\tests\\data\\drug_smiles.csv",
  "cache_file": "data\\structure_cache\\query_cache.jsonl",
  "providers": [
    "local_drug_smiles",
    "pubchem",
    "chembl"
  ],
  "offline": false,
  "n_edge_drugs": 4479,
  "n_resolved_has_smiles": 3779,
  "n_unresolved_missing_structure": 700,
  "coverage_fraction": 0.8437151149810226,
  "structure_source_counts": {
    "pubchem:drugbank_id": 1936,
    "local_drug_smiles_cache": 1667,
    "unresolved": 700,
    "pubchem:name": 167,
    "chembl:name": 9
  },
  "provider_counts": {
    "pubchem": 2103,
    "local_drug_smiles_cache": 1667,
    "unresolved": 700,
    "chembl": 9
  },
  "drug_type_counts": {
    "small molecule": 3780,
    "biotech": 698,
    "unknown": 1
  },
  "resolved_by_drug_type": {
    "biotech": {
      "resolved": 68,
      "total": 698
    },
    "small molecule": {
      "resolved": 3711,
      "total": 3780
    },
    "unknown": {
      "resolved": 0,
      "total": 1
    }
  },
  "rdkit_invalid_provider_hits": 0,
  "feature_dim": 2223,
  "base_feature_dim": 2221,
  "warm_reference": "biosnap_warm_drugs:549",
  "warm_reference_smiles": 549,
  "n_valid_features": 3779,
  "n_missing_features": 700,
  "network_calls": 5271,
  "elapsed_seconds": 2360.46,
  "outputs": {
    "structure_cache_parquet": "data\\structure_cache\\structure_cache.parquet",
    "structure_features_npz": "data\\structure_cache\\structure_features.npz",
    "tanimoto_matrix_npy": "data\\structure_cache\\tanimoto_matrix.npy"
  }
}
```

Missing structures never get fabricated chemical features: the unified drug table carries `has_smiles=false` and an explicit `structure_source`, and the gating variant routes those drugs through `MolGATEncoder.missing_token` with masked chemistry priors in both encoders.

## Canonicalization, identity bridge, overlap and dedup

All edges are canonicalized to undirected `(min(id1,id2), max(id1,id2))` and invalid endpoints are filtered **before** splitting. Symmetric reverse message-passing edges are appended only inside `KGRGCNEncoder.forward`, never stored in split tables. Positive labels win on cross-source conflicts; severity labels exist only where a real label is present (DrugBank rows have `severity_loss_mask=0`).

Identity bridge: {"method": "BioSNAP RDKit canonical SMILES == DrugBank canonical SMILES", "n_biosnap_drugs": 645, "n_all_db_ids_considered": 4518, "n_db_ids_bridged_to_biosnap": 363, "n_new_drugbank_or_mendeley_nodes": 4155, "n_unified_drugs": 4800, "notes": "BioSNAP indices 0..644 preserved as unified indices. DrugBank and Mendeley IDs are assigned to existing BioSNAP nodes when canonical SMILES match, otherwise appended deterministically sorted by DrugBank ID."}

Pair overlap (canonical SMILES):

| Pair of sources | n_a | n_b | overlap | fraction_of_a | fraction_of_b | jaccard |
|---|---|---|---|---|---|---|
| `blind_positive_vs_biosnap_positive` | 191402 | 63473 | 6587 | 0.03441447842760264 | 0.10377640886676225 | 0.026529675215878335 |
| `blind_positive_vs_mendeley` | 191402 | 221834 | 186288 | 0.9732813659209413 | 0.8397630660764356 | 0.8208400162151682 |
| `blind_positive_vs_drugbank` | 191402 | 1209298 | 156678 | 0.8185807880795394 | 0.1295611172763041 | 0.12594471801945625 |
| `blind_all_vs_biosnap_positive` | 337333 | 63473 | 8443 | 0.025028680858380295 | 0.13301718841082036 | 0.021518338885165012 |
| `blind_all_vs_drugbank` | 337333 | 1209298 | 201130 | 0.5962357670313904 | 0.1663196333740732 | 0.14948335229776863 |
| `biosnap_positive_vs_mendeley` | 63473 | 221834 | 6915 | 0.10894396042411734 | 0.031171957409594563 | 0.024839075835512515 |
| `biosnap_positive_vs_drugbank` | 63473 | 1209298 | 12308 | 0.1939092212436784 | 0.010177805635997083 | 0.009764665841044124 |
| `mendeley_vs_drugbank` | 221834 | 1209298 | 181659 | 0.8188961115068024 | 0.15021855655099073 | 0.145388495789825 |

Dedup/filter accounting:

```json
{
  "biosnap": {
    "input_rows": 126946,
    "self_loops_dropped": 0,
    "invalid_endpoint_rows_dropped": 0,
    "unique_invalid_endpoints": 0,
    "rows_after_endpoint_filter": 126946,
    "unique_undirected_pairs": 126946,
    "duplicate_rows_collapsed": 0,
    "positive_pairs": 63473,
    "negative_pairs": 63473
  },
  "mendeley": {
    "input_rows": 222696,
    "self_loops_dropped": 0,
    "invalid_endpoint_rows_dropped": 0,
    "unique_invalid_endpoints": 0,
    "rows_after_endpoint_filter": 222696,
    "unique_undirected_pairs": 222271,
    "duplicate_rows_collapsed": 425,
    "same_orientation_duplicates": 425,
    "reverse_orientation_duplicates": 0,
    "n_rows": 222696,
    "positive_pairs": 221847,
    "type_mapping_source": "deterministic_keyword_fallback",
    "n_observed_types": 114,
    "type_mapping_diagnostics": {
      "ddi_types_path": "data\\DDI_types.xlsx",
      "ddi_types_exists": false,
      "ddi_types_merged_path": "data\\DDI_types_merged.xlsx",
      "ddi_types_merged_exists": false,
      "fallback_reason": "Mendeley xlsx files absent"
    },
    "severity_label_counts": {
      "0": 4456,
      "1": 204592,
      "2": 12799
    }
  },
  "drugbank": {
    "input_rows": 2867056,
    "self_loops_dropped": 0,
    "invalid_endpoint_rows_dropped": 534,
    "unique_invalid_endpoints": 1,
    "rows_after_endpoint_filter": 2866522,
    "unique_undirected_pairs": 1433261,
    "duplicate_rows_collapsed": 1433261,
    "same_orientation_duplicates": 0,
    "reverse_orientation_duplicates": 1433261,
    "post_bridge_duplicates_collapsed": 11321,
    "n_rows": 2867056,
    "positive_pairs": 1421940
  },
  "unified_edge_conflicts": {
    "n_pairs_with_source_label_conflict": 8808,
    "n_biosnap_negative_flipped_positive_by_other_source": 8808,
    "n_pairs_positive_in_multiple_sources": 192599,
    "n_biosnap_negatives_unchanged": 63473,
    "n_biosnap_positives_original": 63473
  }
}
```

Blind vs dataset/BioSNAP label agreement on exact unified-index pair matches:

```json
{
  "note": "Exact pair match on unified indices (mapped blind rows only); unified label uses positive-wins aggregation across sources, biosnap_label preserves the original BioSNAP label.",
  "blind_all_mapped_vs_unified_edges": {
    "n_overlap": 235301,
    "same_label": 189547,
    "conflicts": 45754,
    "blinded_positive_dataset_negative": 7,
    "blinded_negative_dataset_positive": 45747
  },
  "blind_all_mapped_vs_biosnap_all": {
    "n_overlap": 14182,
    "same_label": 8348,
    "conflicts": 5834,
    "blinded_positive_biosnap_negative": 3978,
    "blinded_negative_biosnap_positive": 1856
  }
}
```

## Split protocols

- `random`: rows=1568075, counts={'test': {'n': 156808, 'n_positive': 151341, 'n_negative': 5467}, 'train': {'n': 1254460, 'n_positive': 1210728, 'n_negative': 43732}, 'val': {'n': 156807, 'n_positive': 151341, 'n_negative': 5466}}, hard-negative eval file=`random_split_hard_negative_eval.parquet`, n_hard_negatives=20000
- `cold_start_96`: rows=1568075, counts={'test': {'n': 50808, 'n_positive': 50082, 'n_negative': 726}, 'train': {'n': 1504504, 'n_positive': 1450831, 'n_negative': 53673}, 'val': {'n': 12763, 'n_positive': 12497, 'n_negative': 266}}, hard-negative eval file=`cold_start_96_hard_negative_eval.parquet`, n_hard_negatives=20000
- `leave_one_source_out_biosnap`: rows=1568075, counts={'test': {'n': 126946, 'n_positive': 72281, 'n_negative': 54665}, 'train': {'n': 1441129, 'n_positive': 1441129, 'n_negative': 0}}, hard-negative eval file=`loso_biosnap_hard_negative_eval.parquet`, n_hard_negatives=20000
- `leave_one_source_out_drugbank`: rows=1568075, counts={'test': {'n': 1421940, 'n_positive': 1421940, 'n_negative': 0}, 'train': {'n': 146135, 'n_positive': 91470, 'n_negative': 54665}}, hard-negative eval file=`loso_drugbank_hard_negative_eval.parquet`, n_hard_negatives=20000
- `leave_one_source_out_mendeley`: rows=1568075, counts={'test': {'n': 221847, 'n_positive': 221847, 'n_negative': 0}, 'train': {'n': 1346228, 'n_positive': 1291563, 'n_negative': 54665}}, hard-negative eval file=`loso_mendeley_hard_negative_eval.parquet`, n_hard_negatives=20000

## Shift and calibration audit

Drug-level domain classifier CV AUROC: {"drugbank_vs_biosnap": 0.9986852679917775, "mendeley_vs_biosnap": 0.9709620500234717, "biosnap_vs_other_db": 1.0}

Pair-level domain classifier CV AUROC: {"pair_drugbank_vs_biosnap": 0.815594688888889, "pair_mendeley_vs_biosnap": 0.831354016111111, "pair_blind_mapped_positive_vs_biosnap_positive": 0.8318924294444445}

Calibration fit (BioSNAP warm val):

```json
{
  "fit_source": "biosnap_warm_val (frozen model.pt predictions)",
  "platt_scaling": {
    "a": 0.8570848492577405,
    "b": -0.15183835022625444,
    "nll": 0.26754343153121946,
    "success": true,
    "raw_threshold_equivalent_for_0.5": 0.5441737123275384
  },
  "temperature_scaling": {
    "temperature": 1.1577985658339112,
    "nll": 0.2685138989289907,
    "success": true,
    "raw_threshold_equivalent_for_0.5": 0.5
  },
  "what_is_compared": "The existing 0.36 raw-score threshold is compared with the raw-score cutoff equivalent to a calibrated probability threshold of 0.5 after Platt scaling and temperature scaling. Calibration is monotone, so AUROC/AUPRC are unchanged; F1/precision/recall/Brier/ECE change."
}
```

- `biosnap_cold_test` (n=26980): AUROC(raw@0.36)=0.817611441436846, F1(raw@0.36)=0.7423773751657092, AUPRC=0.8217377492448008, F1(calibrated Platt@0.5)=0.7125114811708798, F1(raw@Platt-equivalent)=0.7125114811708798
- `biosnap_warm_test` (n=9170): AUROC(raw@0.36)=0.954996010099028, F1(raw@0.36)=0.875578947368421, AUPRC=0.9586522124887497, F1(calibrated Platt@0.5)=0.8760053619302949, F1(raw@Platt-equivalent)=0.8760053619302949
- `blind_cross_db` (n=337333): AUROC(raw@0.36)=0.5337159227540687, F1(raw@0.36)=0.5670099200034523, AUPRC=0.601929291252803, F1(calibrated Platt@0.5)=0.49847649404336647, F1(raw@Platt-equivalent)=0.49847649404336647

## 3-way ablation summary

| Variant | Missing-modality gating | DrugBank rows | Cold AUROC | Cold F1 | Warm AUROC | DrugBank AUROC | Checkpoint |
|---|---|---|---|---|---|---|---|
| `a_biosnap_only` | False | 0 | 0.5975347375452095 | 0.6773703304245514 | 0.6778273056692271 | None | `ablation_a_biosnap_only.pt` |
| `b_multisource_masked` | False | 40000 | 0.5925498709207638 | 0.6800755805280693 | 0.6741871602489318 | 0.55304442 | `ablation_b_multisource_masked.pt` |
| `c_multisource_masked_has_smiles_gating` | True | 40000 | 0.5907191336098715 | 0.6797878899987668 | 0.6498894363358081 | 0.5730335799999999 | `ablation_c_multisource_masked_has_smiles_gating.pt` |

## Licenses and attribution

Repository snapshot license status: **unspecified_in_repo_snapshot**.

No LICENSE file or per-source license terms are present in this repository snapshot. Terms below are intentionally recorded as unspecified_in_repo_snapshot rather than invented; consult upstream dataset/provider terms before redistribution.

- **BioSNAP**: `unspecified_in_repo_snapshot` — BioSNAP DDI benchmark pairs, effect counts (severity bins) and KG, preprocessed in data/processed/.
- **Mendeley_DDI**: `unspecified_in_repo_snapshot` — Interaction type/source table; severity labels derived via DDI_types.xlsx mapping when present, else deterministic keyword fallback.
- **DrugBank**: `unspecified_in_repo_snapshot` — Drug metadata, targets/enzymes and binary DDI edge extract shipped in data/.
- **External_Blind_DDI**: `unspecified_in_repo_snapshot` — Held-out blind evaluation pairs (SMILES_a, SMILES_b, label).
- **PubChem**: `not_bundled_provider_terms_apply` — Optional cached structure lookup (structure_cache.parquet provenance); requires consulting PubChem terms.
- **ChEMBL**: `not_bundled_provider_terms_apply` — Optional cached structure lookup (structure_cache.parquet provenance); requires consulting ChEMBL terms.
- **RDKit**: `not_bundled_software_license` — Local canonicalization, fingerprints, descriptor and graph featurization tool; see installed package license.

## Provenance artifacts

Total recorded: 52 files (52 present). Full SHA-256/size/row metadata lives in `data_manifest.json`.

| Category | Path | Bytes | SHA-256 (prefix) | Rows |
|---|---|---|---|---|
| source | `data/DDI_data (1).csv` | 14951142 | `816c0dbbc434b31c…` | 222696 |
| source | `data/drugbank_drugs_dedup.csv` | 41517856 | `38fe764d1a79aaf7…` | 36067 |
| source | `data/drugbank_edges_from_clean.csv` | 45872922 | `df4030d51ab5b336…` | 2867056 |
| source | `data/drugbank_clean.csv` | 41832514 | `c4e72244fdfe7116…` | 37594 |
| source | `data/external_ddi.csv` | 38844985 | `949b05fd837d32ae…` | 337333 |
| biosnap_processed | `data/processed/drug_graphs.pt` | 3589788 | `0ec9bd86553255bd…` |  |
| biosnap_processed | `data/processed/kg.pt` | 898877 | `d7e009677c20857f…` |  |
| biosnap_processed | `data/processed/pairs.pt` | 1883297 | `2c623dc15ade02e0…` |  |
| structure_cache | `data/structure_cache/structure_cache.parquet` | 690498 | `263ba66c3ddda9dd…` | 4479 |
| structure_cache | `data/structure_cache/structure_features.npz` | 1935806 | `60085dcb2caaf22f…` |  |
| structure_cache | `data/structure_cache/coverage_summary.json` | 1860 | `2ad9a19ef9ff105b…` |  |
| structure_cache | `data/structure_cache/tanimoto_matrix.npy` | 80245892 | `1c17d380cf02edc2…` |  |
| multisource | `data/processed/multisource/drugs.parquet` | 415542 | `fe8bab4ed5154ccb…` | 4800 |
| multisource | `data/processed/multisource/edges_unified.parquet` | 4197067 | `4df674c00446c0b3…` | 1568075 |
| multisource | `data/processed/multisource/edges_long.parquet` | 4213425 | `11e8b1cc4a0960c1…` | 1770733 |
| multisource | `data/processed/multisource/blind_pairs.parquet` | 1403618 | `457d6a5c4101dda4…` | 337333 |
| multisource | `data/processed/multisource/drug_id_aliases.parquet` | 61292 | `172e90b73665d165…` | 5163 |
| multisource | `data/processed/multisource/summary.json` | 14766 | `1b697d8444c792a4…` |  |
| multisource | `data/processed/multisource/kg_unified.pt` | 1193085 | `3a291c69d4b59748…` |  |
| splits | `data/splits/cold_start_96.parquet` | 4299759 | `b6d65945145cb729…` | 1568075 |
| splits | `data/splits/cold_start_96_biosnap_eval.parquet` | 12084 | `280e12e5ad53dbe6…` | 2725 |
| splits | `data/splits/cold_start_96_hard_negative_eval.parquet` | 430763 | `f9242785320f3865…` | 40000 |
| splits | `data/splits/loso_biosnap.parquet` | 3977924 | `c9d0e80305db1b17…` | 1568075 |
| splits | `data/splits/loso_biosnap_hard_negative_eval.parquet` | 417201 | `3ce42090e5928175…` | 40000 |
| splits | `data/splits/loso_drugbank.parquet` | 3909391 | `32fef16d4e14b5b3…` | 1568075 |
| splits | `data/splits/loso_drugbank_hard_negative_eval.parquet` | 433807 | `2bf2fb44cdc566c5…` | 40000 |
| splits | `data/splits/loso_mendeley.parquet` | 2941201 | `735530f0c1102c40…` | 1568075 |
| splits | `data/splits/loso_mendeley_hard_negative_eval.parquet` | 313057 | `1558ef478e467829…` | 40000 |
| splits | `data/splits/random_split.parquet` | 4591351 | `c470d02993291656…` | 1568075 |
| splits | `data/splits/random_split_biosnap_eval.parquet` | 30520 | `51eefc78e8fca5bc…` | 12722 |
| splits | `data/splits/random_split_hard_negative_eval.parquet` | 446981 | `1554a0c20c1e968f…` | 40000 |
| splits | `data/splits/split_manifests.json` | 10773 | `500b4432252eac06…` |  |
| audit | `results/shift_audit/overlap_report.json` | 13981 | `b5910fc57a425a82…` |  |
| audit | `results/shift_audit/distribution_shift.json` | 11689 | `8ac7b68732cb2da9…` |  |
| audit | `results/shift_audit/domain_classifier.json` | 7979 | `36e372b2617d6004…` |  |
| audit | `results/shift_audit/frozen_eval_and_calibration.json` | 63504 | `a637af4476a642c2…` |  |
| audit | `results/shift_audit/audit_summary.json` | 1001 | `dc6b8b51e7057155…` |  |
| audit | `results/shift_audit/audit.log` | 12184 | `a94ad3466dc79184…` |  |
| ablations | `results/ablations/ablation_results.json` | 32782 | `f53157cea93f59c4…` |  |
| ablations | `results/ablations/ablation_summary.json` | 4914 | `6fd25c98c9820c2e…` |  |
| ablations | `results/ablations/ablation_summary.csv` | 2355 | `e96b749d35d0efde…` |  |
| ablations | `results/ablations/run_ablations.log` | 10613 | `1ead7c57c06c304d…` |  |
| ablations | `results/ablations/config_a_biosnap_only.json` | 650 | `6534e468a92ead91…` |  |
| ablations | `results/ablations/config_b_multisource_masked.json` | 778 | `648b499710cfcc58…` |  |
| ablations | `results/ablations/config_c_multisource_masked_has_smiles_gating.json` | 780 | `7d1a2dd53b262730…` |  |
| ablations_checkpoint | `checkpoints/ablation_a_biosnap_only.pt` | 16066573 | `ffd3a1c9087c1a12…` |  |
| ablations_checkpoint | `checkpoints/ablation_b_multisource_masked.pt` | 19499741 | `77e6be479e6411b0…` |  |
| ablations_checkpoint | `checkpoints/ablation_c_multisource_masked_has_smiles_gating.pt` | 19502386 | `b9b40b0fa4c405ff…` |  |
| checkpoint | `checkpoints/model.pt` | 16061661 | `0d24ce4e74dc3d51…` |  |
| checkpoint | `checkpoints/model_mixed_crossdb.pt` | 16788077 | `eea91758eba2d75d…` |  |
| audit_input | `results/sir_review_suite/cross_db_blind_probs.npz` | 2419463 | `f2a3ca0501417eb1…` |  |

## Limitations and caveats

- Image/sequence-only modalities (biotech DrugBank entries without small-molecule SMILES) cannot be represented by RDKit graphs; they are explicitly flagged `has_smiles=false` and routed through the learned missing-modality token rather than dropped.
- Severity supervision is exploratory: BioSNAP effect-count bins and Mendeley interaction-type keyword fallback are coarse proxies, and DrugBank rows carry no severity labels.
- External blind rows map to unified structures only when canonical SMILES overlap the resolved structure map; unresolved structures cannot participate in ID-level overlap accounting.
- Domain-classifier CV metrics quantify source separability on shared feature space, not causal mechanism.
- Calibration uses BioSNAP warm validation only; Platt/temperature mappings are monotone and do not change AUROC/AUPRC.
