from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PredictionStatus = Literal["ok", "unknown_drug", "model_unavailable"]
PredictedLabel = Literal["likely_interaction", "no_recorded_interaction"]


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
        None, description="Raw model output in [0,1]; an uncalibrated relevance score, not a clinical probability"
    )
    evidence: list[EvidenceItem] = Field(default_factory=list)
    model_version: str | None = None
    unresolved_drug_ids: list[str] = Field(default_factory=list)
    disclaimer: str
