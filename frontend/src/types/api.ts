export interface DrugSummary {
  drug_id: string;
  name: string | null;
  formula: string | null;
}

export interface DrugDetail extends DrugSummary {
  has_structure: boolean;
  has_features: boolean;
  known_interaction_count: number;
}

export interface DrugSearchResponse {
  query: string;
  total_matches: number;
  results: DrugSummary[];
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
export type PredictedLabel = "likely_interaction" | "no_recorded_interaction";

export interface EvidenceItem {
  type: "shared_interaction_partner" | "nearest_structural_neighbor";
  detail: string;
}

export interface InteractionPredictResponse {
  drug_a: string;
  drug_b: string;
  status: PredictionStatus;
  predicted_label: PredictedLabel | null;
  risk_score: number | null;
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
  model_version: string | null;
  architecture: string | null;
  n_drugs_known: number;
  feature_dim: number | null;
  trained_at_utc: string | null;
  capabilities: string[];
}

export interface ConfusionMatrix {
  true_positive: number;
  false_positive: number;
  true_negative: number;
  false_negative: number;
}

export interface SplitMetrics {
  split: string;
  auroc: number | null;
  auprc: number | null;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  confusion_matrix: ConfusionMatrix | null;
  n_examples: number;
}

export interface ModelMetricsResponse {
  model_available: boolean;
  model_version: string | null;
  baseline_metrics: SplitMetrics[];
  graph_model_metrics: SplitMetrics[];
  split_strategy: string | null;
  notes: string | null;
}
