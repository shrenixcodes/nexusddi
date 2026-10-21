from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_model_service, get_repository
from app.repositories.drug_repository import DrugRepository
from app.schemas.interaction import InteractionPredictRequest, InteractionPredictResponse
from app.services.model_service import ModelService
from app.services.prediction_service import predict_interaction

router = APIRouter()


@router.post("/interactions/predict", response_model=InteractionPredictResponse)
def predict(
    request: InteractionPredictRequest,
    repository: DrugRepository = Depends(get_repository),
    model_service: ModelService = Depends(get_model_service),
) -> InteractionPredictResponse:
    return predict_interaction(request.drug_a, request.drug_b, repository, model_service)
