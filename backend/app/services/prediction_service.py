"""Orchestrates a single pairwise interaction prediction."""

from __future__ import annotations

from app.core.disclaimers import RESEARCH_PROTOTYPE_NOTICE
from app.repositories.drug_repository import DrugRepository
from app.schemas.interaction import InteractionPredictResponse
from app.services.explanation_service import build_evidence
from app.services.model_service import ModelService

RISK_THRESHOLD = 0.5


def predict_interaction(
    drug_a: str, drug_b: str, repository: DrugRepository, model_service: ModelService
) -> InteractionPredictResponse:
    unresolved = [d for d in (drug_a, drug_b) if repository.get(d) is None]
    if unresolved:
        return InteractionPredictResponse(
            drug_a=drug_a,
            drug_b=drug_b,
            status="unknown_drug",
            unresolved_drug_ids=unresolved,
            disclaimer=RESEARCH_PROTOTYPE_NOTICE,
        )

    risk_score = model_service.predict_pair(drug_a, drug_b)
    if risk_score is None:
        return InteractionPredictResponse(
            drug_a=drug_a,
            drug_b=drug_b,
            status="model_unavailable",
            disclaimer=RESEARCH_PROTOTYPE_NOTICE,
        )

    predicted_label = (
        "likely_interaction" if risk_score >= RISK_THRESHOLD else "no_recorded_interaction"
    )
    evidence = build_evidence(drug_a, drug_b, repository)

    return InteractionPredictResponse(
        drug_a=drug_a,
        drug_b=drug_b,
        status="ok",
        predicted_label=predicted_label,
        risk_score=risk_score,
        evidence=evidence,
        model_version=model_service.version,
        disclaimer=RESEARCH_PROTOTYPE_NOTICE,
    )
