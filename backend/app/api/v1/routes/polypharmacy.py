from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_model_service, get_repository
from app.repositories.drug_repository import DrugRepository
from app.schemas.polypharmacy import PolypharmacyAnalyzeRequest, PolypharmacyAnalyzeResponse
from app.services.model_service import ModelService
from app.services.polypharmacy_service import analyze_combination

router = APIRouter()


@router.post("/polypharmacy/analyze", response_model=PolypharmacyAnalyzeResponse)
def analyze(
    request: PolypharmacyAnalyzeRequest,
    repository: DrugRepository = Depends(get_repository),
    model_service: ModelService = Depends(get_model_service),
) -> PolypharmacyAnalyzeResponse:
    return analyze_combination(request.drug_ids, repository, model_service)
