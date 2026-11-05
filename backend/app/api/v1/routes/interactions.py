from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_model_service, get_repository
from app.repositories.drug_repository import DrugRepository
from app.schemas.interaction import (
    InteractionPredictRequest,
    InteractionPredictResponse,
    SeverityPredictRequest,
    SeverityPredictResponse,
)
from app.services.model_service import ModelService
from app.services.prediction_service import predict_interaction, predict_severity

router = APIRouter()


@router.post("/interactions/predict", response_model=InteractionPredictResponse)
def predict(
    request: InteractionPredictRequest,
    repository: DrugRepository = Depends(get_repository),
    model_service: ModelService = Depends(get_model_service),
) -> InteractionPredictResponse:
    return predict_interaction(request.drug_a, request.drug_b, repository, model_service)


@router.post("/interactions/severity", response_model=SeverityPredictResponse)
def severity(
    request: SeverityPredictRequest,
    repository: DrugRepository = Depends(get_repository),
    model_service: ModelService = Depends(get_model_service),
) -> SeverityPredictResponse:
    return predict_severity(request.drug_a, request.drug_b, repository, model_service)
