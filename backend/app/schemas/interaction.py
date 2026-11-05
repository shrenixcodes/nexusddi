from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PredictionStatus = Literal["ok", "unknown_drug", "model_unavailable"]
PredictedLabel = Literal["likely_interaction", "no_recorded_interaction"]
SeverityClass = Literal["none", "mild", "moderate", "severe", "life_threatening"]


class InteractionPredictRequest(BaseModel):
    drug_a: str = Field(..., min_length=1, description="DrugBank identifier")
    drug_b: str = Field(..., min_length=1, description="DrugBank identifier")


class EvidenceItem(BaseModel):
    type: Literal["shared_interaction_partner", "nearest_structural_neighbor"]
    detail: str


class InteractionPredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    status: PredictionStatus
    predicted_label: PredictedLabel | None = None
    risk_score: float | None = Field(
        None,
        description="Raw model output in [0,1]; an uncalibrated score, not a clinical probability",
    )
    interaction_probability: float | None = None
    interaction_label: int | None = None
    severity_prediction: SeverityClass | None = None
    severity_probabilities: dict[str, float] = Field(default_factory=dict)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    side_effect_evidence: list[str] = Field(default_factory=list)
    target_protein_evidence: list[str] = Field(default_factory=list)
    pathway_evidence: list[str] = Field(default_factory=list)
    explanation: dict[str, object] = Field(default_factory=dict)
    dataset_version: str | None = None
    model_version: str | None = None
    unresolved_drug_ids: list[str] = Field(default_factory=list)
    disclaimer: str


class SeverityPredictRequest(BaseModel):
    drug_a: str = Field(..., min_length=1)
    drug_b: str = Field(..., min_length=1)


class SeverityPredictResponse(BaseModel):
    drug_a: str
    drug_b: str
    status: PredictionStatus
    severity_prediction: SeverityClass | None = None
    severity_probabilities: dict[str, float] = Field(default_factory=dict)
    side_effect_evidence: list[str] = Field(default_factory=list)
    model_version: str | None = None
    dataset_version: str | None = None
    disclaimer: str
