from __future__ import annotations

from pydantic import BaseModel, Field


class DrugSummary(BaseModel):
    drug_id: str = Field(..., description="DrugBank identifier, e.g. DB00862")
    name: str | None = Field(None, description="Display name if known")
    formula: str | None = None


class DrugDetail(DrugSummary):
    has_structure: bool
    has_features: bool
    known_interaction_count: int = Field(
        ..., description="Number of drugs this one has a recorded interaction with in the training graph"
    )


class DrugSearchResponse(BaseModel):
    query: str
    total_matches: int
    results: list[DrugSummary]
