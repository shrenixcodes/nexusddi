from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.interaction import InteractionPredictResponse

MIN_DRUGS = 2
MAX_DRUGS = 15


class PolypharmacyAnalyzeRequest(BaseModel):
    drug_ids: list[str] = Field(..., min_length=MIN_DRUGS, max_length=MAX_DRUGS)


class PolypharmacyAnalyzeResponse(BaseModel):
    drug_ids: list[str]
    pairwise_results: list[InteractionPredictResponse]
    n_pairs_evaluated: int
    n_likely_interactions: int
    summary_method: str = Field(
        ...,
        description="How n_likely_interactions was derived from pairwise_results",
    )
    higher_order_warning: str
    disclaimer: str
