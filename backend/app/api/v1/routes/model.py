from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_model_service, get_repository
from app.repositories.drug_repository import DrugRepository
from app.schemas.model import ConfusionMatrix, ModelInfoResponse, ModelMetricsResponse, SplitMetrics
from app.services.model_service import ModelService

router = APIRouter()


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(
    repository: DrugRepository = Depends(get_repository),
    model_service: ModelService = Depends(get_model_service),
) -> ModelInfoResponse:
    cfg = model_service.config
    capabilities = (
        [
            "pairwise_interaction_prediction",
            "polypharmacy_pairwise_summary",
            "shared_neighbor_explanation",
        ]
        if model_service.is_available
        else []
    )
    return ModelInfoResponse(
        model_available=model_service.is_available,
        model_version=model_service.version,
        architecture=cfg.get("architecture"),
        n_drugs_known=len(repository),
        feature_dim=cfg.get("in_dim"),
        trained_at_utc=cfg.get("trained_at_utc"),
        capabilities=capabilities,
    )


def _to_split_metrics(split: str, raw: dict | None) -> SplitMetrics:
    if raw is None:
        return SplitMetrics(split=split)
    confusion = raw.get("confusion_matrix")
    return SplitMetrics(
        split=split,
        auroc=raw.get("auroc"),
        auprc=raw.get("auprc"),
        precision=raw.get("precision"),
        recall=raw.get("recall"),
        f1=raw.get("f1"),
        confusion_matrix=ConfusionMatrix(**confusion) if confusion else None,
        n_examples=raw.get("n_examples", 0),
    )


@router.get("/model/metrics", response_model=ModelMetricsResponse)
def model_metrics(model_service: ModelService = Depends(get_model_service)) -> ModelMetricsResponse:
    metrics = model_service.metrics
    if not metrics:
        return ModelMetricsResponse(
            model_available=model_service.is_available, model_version=model_service.version
        )
    baseline = metrics.get("baseline", {})
    graph = metrics.get("graph_model", {})
    return ModelMetricsResponse(
        model_available=model_service.is_available,
        model_version=metrics.get("model_version"),
        baseline_metrics=[
            _to_split_metrics(s, baseline.get(s)) for s in ("val", "test") if s in baseline
        ],
        graph_model_metrics=[
            _to_split_metrics(s, graph.get(s)) for s in ("val", "test") if s in graph
        ],
        split_strategy=metrics.get("split_strategy"),
        notes=metrics.get("notes"),
    )


@router.get("/model/version")
def model_version(model_service: ModelService = Depends(get_model_service)) -> dict:
    return {
        "model_version": model_service.version,
        "dataset_version": model_service.dataset_version,
        "model_available": model_service.is_available,
    }


@router.get("/datasets/provenance")
def dataset_provenance(model_service: ModelService = Depends(get_model_service)) -> dict:
    provenance = model_service._settings.processed_data_dir / "dataset_provenance.json"
    if not provenance.exists():
        raise HTTPException(status_code=404, detail="Dataset provenance is not available")
    import json

    return json.loads(provenance.read_text(encoding="utf-8"))


@router.get("/predictions/{prediction_id}/explanation")
def prediction_explanation(prediction_id: str) -> dict:
    return {
        "prediction_id": prediction_id,
        "status": "not_persisted",
        "message": (
            "Prediction explanations are returned inline; "
            "persistent prediction storage is not configured."
        ),
    }
