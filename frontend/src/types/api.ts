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

export type PredictionStatus = "ok" | "unknown_drug" | "model_unavailable";
/** The model's own verdict. A pair below the threshold may still be on record. */
export type PredictedLabel = "likely_interaction" | "below_threshold";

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
}

export interface PolypharmacyAnalyzeResponse {
  drug_ids: string[];
  pairwise_results: InteractionPredictResponse[];
  n_pairs_evaluated: number;
  n_likely_interactions: number;
  summary_method: string;
  higher_order_warning: string;
  disclaimer: string;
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
}
