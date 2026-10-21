from __future__ import annotations

from pydantic import BaseModel


class ModelInfoResponse(BaseModel):
    model_available: bool
    model_version: str | None = None
    architecture: str | None = None
    n_drugs_known: int = 0
    feature_dim: int | None = None
    trained_at_utc: str | None = None
    capabilities: list[str]


class ConfusionMatrix(BaseModel):
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


class SplitMetrics(BaseModel):
    split: str
    auroc: float | None = None
    auprc: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    confusion_matrix: ConfusionMatrix | None = None
    n_examples: int = 0


class ModelMetricsResponse(BaseModel):
    model_available: bool
    model_version: str | None = None
    baseline_metrics: list[SplitMetrics] = []
    graph_model_metrics: list[SplitMetrics] = []
    split_strategy: str | None = None
    notes: str | None = None
