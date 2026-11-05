from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import get_repository
from app.repositories.drug_repository import DrugRepository
from app.schemas.drug import (
    BiologicalContextResponse,
    DrugDetail,
    DrugSearchResponse,
    DrugSummary,
    MolecularGraphResponse,
)

router = APIRouter()


@router.get("/drugs/search", response_model=DrugSearchResponse)
def search_drugs(
    q: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(20, ge=1, le=100),
    repository: DrugRepository = Depends(get_repository),
) -> DrugSearchResponse:
    matches = repository.search(q, limit)
    return DrugSearchResponse(
        query=q,
        total_matches=len(matches),
        results=[DrugSummary(drug_id=r.drug_id, name=r.name, formula=r.formula) for r in matches],
    )


@router.get("/drugs/{drug_id}", response_model=DrugDetail)
def get_drug(drug_id: str, repository: DrugRepository = Depends(get_repository)) -> DrugDetail:
    record = repository.get(drug_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown drug id: {drug_id}")
    return DrugDetail(
        drug_id=record.drug_id,
        name=record.name,
        formula=record.formula,
        has_structure=record.formula is not None,
        has_features=record.feature_index is not None,
        known_interaction_count=repository.known_interaction_count(drug_id),
        smiles=record.smiles,
        targets=list(record.targets),
        pathways=list(record.pathways),
        side_effects=list(record.side_effects),
    )


@router.get("/drugs/{drug_id}/neighbors", response_model=DrugSearchResponse)
def get_drug_neighbors(
    drug_id: str,
    limit: int = Query(50, ge=1, le=200),
    repository: DrugRepository = Depends(get_repository),
) -> DrugSearchResponse:
    if repository.get(drug_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown drug id: {drug_id}")

    neighbor_ids = sorted(repository.neighbors(drug_id))
    results = []
    for neighbor_id in neighbor_ids[:limit]:
        neighbor = repository.get(neighbor_id)
        if neighbor is not None:
            results.append(
                DrugSummary(drug_id=neighbor.drug_id, name=neighbor.name, formula=neighbor.formula)
            )

    return DrugSearchResponse(query=drug_id, total_matches=len(neighbor_ids), results=results)


@router.get("/drugs/{drug_id}/molecular-graph", response_model=MolecularGraphResponse)
def molecular_graph(
    drug_id: str, repository: DrugRepository = Depends(get_repository)
) -> MolecularGraphResponse:
    record = repository.get(drug_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown drug id: {drug_id}")
    return MolecularGraphResponse(
        drug_id=drug_id,
        smiles=record.smiles,
        status="available" if record.smiles else "missing_structure",
    )


@router.get("/drugs/{drug_id}/biological-context", response_model=BiologicalContextResponse)
def biological_context(
    drug_id: str, repository: DrugRepository = Depends(get_repository)
) -> BiologicalContextResponse:
    if repository.get(drug_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown drug id: {drug_id}")
    context = repository.biological_context(drug_id)
    return BiologicalContextResponse(
        drug_id=drug_id,
        **context,
        provenance=["DrugBank", "TWOSIDES", "ChCh-Miner"],
    )
