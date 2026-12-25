from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.drug import DrugSummary


class NetworkDrug(DrugSummary):
    known_interaction_count: int
    group: int | None = Field(None, description="Position in groups, or null if ungrouped")


class NetworkGroup(BaseModel):
    hub_drug_id: str = Field(
        ..., description="Member with the most recorded interactions inside the group"
    )
    size: int


class NetworkResponse(BaseModel):
    drugs: list[NetworkDrug]
    interactions: list[tuple[int, int]] = Field(
        ..., description="Recorded interactions as pairs of positions in drugs"
    )
    groups: list[NetworkGroup]
