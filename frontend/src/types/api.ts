export interface DrugSummary {
  drug_id: string;
  name: string | null;
  formula: string | null;
}

export interface NetworkDrug extends DrugSummary {
  known_interaction_count: number;
  group: number | null;
}

export interface NetworkResponse {
  drugs: NetworkDrug[];
  /** Each recorded pair once, as positions in `drugs`. */
  interactions: [number, number][];
  groups: { hub_drug_id: string; size: number }[];
}

export interface WarningItem {
  code: string;
  severity: string;
  message: string;
  applies_to?: string | null;
}

export interface VariantDescriptor {
  id: string;
  label: string;
  short_variant?: string | null;
  variant_full?: string | null;
  checkpoint: string;
  available: boolean;
  loaded: boolean;
  is_default: boolean;
  is_phase2: boolean;
  threshold: number | null;
  legacy_default_threshold?: number | null;
  best_epoch?: number | null;
  description: string;
}

export interface VariantsResponse {
  default_variant: string;
  fallback_variant: string;
  variants: VariantDescriptor[];
}

export type PredictionStatus = "ok" | "unknown_drug" | "model_unavailable";
/** The model's own verdict. A pair below the threshold may still be on record. */
export type PredictedLabel = "likely_interaction" | "below_threshold";
export type ReviewStatus = "alert_high_confidence" | "abstain_manual_review" | "below_threshold";

export interface EvidenceItem {
  type: "shared_interaction_partner" | "nearest_structural_neighbor";
  detail: string;
}

/** Exploratory three-class estimate from the decoder's severity head. */
export interface SeverityEstimate {
  predicted_class: number;
  label: string;
  probabilities: number[];
  exploratory: boolean;
}

export interface GateDimWeight {
  dim: number;
  gate_weight: number;
}

export interface DecoderExplanation {
  method: string;
  mean_gate_activation: number;
  top_embedding_dims: GateDimWeight[];
}

export interface ResolvedDrugInfo {
  slot: number | null;
  name: string;
  drug_id: string | null;
  smiles: string;
  source: string;
  has_smiles: boolean;
  structure_source: string;
  modality_badge: string;
  is_cold_drug: boolean;
  in_biosnap?: boolean | null;
  in_mendeley?: boolean | null;
  in_drugbank?: boolean | null;
}

export interface InteractionPredictRequest {
  drug_a?: string;
  drug_b?: string;
  drug_a_smiles?: string;
  drug_b_smiles?: string;
  drug_a_label?: string;
  drug_b_label?: string;
  variant?: string;
}

export interface InteractionPredictResponse {
  drug_a: string;
  drug_b: string;
  status: PredictionStatus;
  predicted_label: PredictedLabel | null;
  risk_score: number | null;
  threshold: number | null;
  tanimoto_similarity: number | null;
  /** Whether the source data records this pair, independent of the model. */
  recorded: boolean | null;
  recorded_side_effect_count: number | null;
  severity: SeverityEstimate | null;
  evidence: EvidenceItem[];
  model_version: string | null;
  unresolved_drug_ids: string[];
  disclaimer: string;
  requested_variant?: string | null;
  served_variant?: string | null;
  variant_label?: string | null;
  fallback_applied?: boolean;
  fallback_reason?: string | null;
  review_status?: ReviewStatus | null;
  in_abstention_band?: boolean | null;
  abstention_band?: [number, number] | null;
  domain_shift_flags?: string[];
  domain_shift_warning?: boolean;
  warnings?: WarningItem[];
  domain_shift_warnings?: WarningItem[];
  drug_a_info?: ResolvedDrugInfo | null;
  drug_b_info?: ResolvedDrugInfo | null;
  explanation?: DecoderExplanation | null;
}

export interface RegimenEntryInput {
  drug_id?: string;
  smiles?: string;
  label?: string;
}

export interface AbstentionBand {
  half_width: number;
  lower: number;
  upper: number;
  rule: string;
}

export interface RegimenReviewSummary {
  counts: Record<string, number>;
  total_pairs: number;
  any_abstain: boolean;
  any_domain_shift: boolean;
  abstention_band_lower: number;
  abstention_band_upper: number;
}

export interface PolypharmacyAnalyzeResponse {
  drug_ids: string[];
  pairwise_results: InteractionPredictResponse[];
  n_pairs_evaluated: number;
  n_likely_interactions: number;
  summary_method: string;
  higher_order_warning: string;
  disclaimer: string;
  requested_variant?: string | null;
  served_variant?: string | null;
  variant_label?: string | null;
  fallback_applied?: boolean;
  fallback_reason?: string | null;
  threshold?: number | null;
  abstention_band?: AbstentionBand | null;
  regimen_review_summary?: RegimenReviewSummary | null;
  drugs?: ResolvedDrugInfo[];
  warnings?: WarningItem[];
  domain_shift_warnings?: WarningItem[];
}

export interface MoleculeDescriptors {
  MolWt: number;
  MolLogP: number;
  TPSA: number;
  HDonors: number;
  HAcceptors: number;
  RotatableBonds: number;
}

export interface MoleculeBonds {
  total: number;
  single: number;
  double: number;
  triple: number;
  aromatic: number;
}

export interface MoleculeProfileResponse {
  valid: boolean;
  drug_id: string | null;
  name: string | null;
  smiles: string;
  formula: string | null;
  source: string;
  has_smiles: boolean;
  structure_source: string;
  modality_badge: string;
  is_cold_drug: boolean;
  known_interaction_count: number | null;
  heavy_atoms: number | null;
  bonds: MoleculeBonds | null;
  bond_summary: string;
  functional_groups: string[];
  brenk_pains_alerts: string[];
  descriptors: MoleculeDescriptors | null;
  svg_2d: string | null;
  molblock_3d: string | null;
}

export interface PairCompareResponse {
  drug_a: MoleculeProfileResponse;
  drug_b: MoleculeProfileResponse;
  shared_r2_bits: number;
  tanimoto_similarity: number | null;
  highlight_atoms_a: number[];
  highlight_atoms_b: number[];
  svg_2d_a: string | null;
  svg_2d_b: string | null;
  structure_note: string;
}

export interface ModelInfoResponse {
  model_available: boolean;
  architecture: string | null;
  n_drugs_known: number;
  /** Drugs held out of training entirely, to test cold-start generalization. */
  n_cold_drugs: number;
  n_recorded_interactions: number;
  feature_dim: number | null;
  embedding_dim: number | null;
  threshold: number | null;
  capabilities: string[];
  disclaimer: string;
  requested_variant?: string | null;
  served_variant?: string | null;
  variant_label?: string | null;
  fallback_applied?: boolean;
  fallback_reason?: string | null;
  use_missing_modality?: boolean;
  add_reverse_edges?: boolean;
  calibration?: Record<string, unknown>;
  warnings?: WarningItem[];
  domain_shift_warnings?: WarningItem[];
  modality_coverage?: Record<string, unknown>;
}

/** One evaluation slice: `1_cold` has one unseen drug per pair, `2_cold` has two. */
export interface SliceMetrics {
  name: string;
  n: number;
  auc: number | null;
  auprc: number | null;
  accuracy: number | null;
  f1: number | null;
}

export interface EvaluationRun {
  name: string;
  description: string;
  split: string;
  threshold: number | null;
  overall: SliceMetrics;
  slices: SliceMetrics[];
}

export interface SeverityMetrics {
  accuracy: number | null;
  macro_f1: number | null;
  exploratory: boolean;
}

export interface ModelMetricsResponse {
  model_available: boolean;
  epochs_run: number | null;
  best_epoch: number | null;
  selected_threshold: number | null;
  runs: EvaluationRun[];
  severity: SeverityMetrics | null;
  notes: string | null;
  requested_variant?: string | null;
  served_variant?: string | null;
  variant_label?: string | null;
  fallback_applied?: boolean;
  fallback_reason?: string | null;
}

export interface AblationRow {
  model: string;
  split: string;
  n: number;
  auroc: number;
  auprc: number;
  acc_0_5: number | null;
  f1_0_5: number | null;
  acc_at_threshold: number | null;
  f1_at_threshold: number | null;
  brier: number | null;
}

export interface Phase2SplitMetrics {
  split: string;
  n: number;
  auroc: number | null;
  auprc: number | null;
  f1_val_tuned: number | null;
  accuracy_val_tuned: number | null;
  f1_at_0_36: number | null;
  brier_val_tuned: number | null;
}

export interface Phase2VariantBenchmark {
  id: string;
  short_variant: string;
  variant_full: string;
  label: string;
  n_drugs: number;
  n_relations: number;
  use_missing_modality: boolean;
  add_reverse_edges: boolean;
  best_epoch: number | null;
  epochs_run: number | null;
  val_tuned_threshold: number | null;
  device: string | null;
  splits: Phase2SplitMetrics[];
}

export interface SotaRow {
  method: string;
  dataset: string;
  core_representation: string;
  task: string;
  key_metrics: string;
  limitation_contrast: string;
}

export interface BenchmarksResponse {
  review1_ablations: AblationRow[];
  phase2_ablations: Phase2VariantBenchmark[];
  sota_comparison: SotaRow[];
  dataset_cleanup: {
    unified_drugs?: number | null;
    unified_drugs_with_smiles?: number | null;
    unified_drugs_missing_smiles?: number | null;
    drug_membership_counts?: Record<string, number>;
    kg_nodes?: number | null;
    kg_edges?: number | null;
    kg_relations?: number | null;
    edges_before?: number | null;
    edges_after?: number | null;
    self_loops_removed?: number | null;
    zero_leakage_verified?: boolean;
    protocols?: string[];
  };
  cross_db_enrichment: {
    n_external_pairs?: number | null;
    unseen_external_drugs?: number | null;
    unseen_drugs_enriched?: number | null;
    drug_coverage_rate?: number | null;
    n_edge_rows?: number | null;
    n_unique_proteins?: number | null;
    baseline_auroc?: number | null;
    baseline_auprc?: number | null;
    enriched_auroc?: number | null;
    enriched_auprc?: number | null;
    delta_auroc?: number | null;
    delta_auprc?: number | null;
  };
  modality_coverage: Record<string, unknown>;
}
