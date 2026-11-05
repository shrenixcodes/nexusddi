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
        ..., description="Drugs this one has a recorded interaction with, in the training graph"
    )
    targets: list[str] = Field(default_factory=list)
    pathways: list[str] = Field(default_factory=list)
    side_effects: list[str] = Field(default_factory=list)
    smiles: str | None = None


class MolecularGraphResponse(BaseModel):
    drug_id: str
    smiles: str | None = None
    n_nodes: int = 0
    n_edges: int = 0
    node_features: list[list[float]] = Field(default_factory=list)
    edge_features: list[list[float]] = Field(default_factory=list)
    status: str


class BiologicalContextResponse(BaseModel):
    drug_id: str
    targets: list[str] = Field(default_factory=list)
    pathways: list[str] = Field(default_factory=list)
    side_effects: list[str] = Field(default_factory=list)
    related_drugs: list[str] = Field(default_factory=list)
    provenance: list[str] = Field(default_factory=list)


class DrugSearchResponse(BaseModel):
    query: str
    total_matches: int
    results: list[DrugSummary]
