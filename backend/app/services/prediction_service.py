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
        interaction_probability=risk_score,
        interaction_label=int(risk_score >= RISK_THRESHOLD),
        evidence=evidence,
        side_effect_evidence=sorted(
            set(repository.biological_context(drug_a)["side_effects"])
            | set(repository.biological_context(drug_b)["side_effects"])
        ),
        target_protein_evidence=sorted(
            set(repository.biological_context(drug_a)["targets"])
            | set(repository.biological_context(drug_b)["targets"])
        ),
        pathway_evidence=sorted(
            set(repository.biological_context(drug_a)["pathways"])
            | set(repository.biological_context(drug_b)["pathways"])
        ),
        explanation={
            "observed_evidence": "Dataset relationships and side effects",
            "model_derived_attribution": "Pairwise graph score",
        },
        model_version=model_service.version,
        dataset_version=model_service.dataset_version,
        disclaimer=RESEARCH_PROTOTYPE_NOTICE,
    )


def predict_severity(
    drug_a: str, drug_b: str, repository: DrugRepository, model_service: ModelService
):
    from app.schemas.interaction import SeverityPredictResponse

    unresolved = [d for d in (drug_a, drug_b) if repository.get(d) is None]
    if unresolved:
        return SeverityPredictResponse(
            drug_a=drug_a,
            drug_b=drug_b,
            status="unknown_drug",
            disclaimer=RESEARCH_PROTOTYPE_NOTICE,
        )
    probabilities = model_service.predict_severity(drug_a, drug_b)
    if probabilities is None:
        return SeverityPredictResponse(
            drug_a=drug_a,
            drug_b=drug_b,
            status="model_unavailable",
            disclaimer=RESEARCH_PROTOTYPE_NOTICE,
        )
    predicted = max(probabilities, key=probabilities.get)
    return SeverityPredictResponse(
        drug_a=drug_a,
        drug_b=drug_b,
        status="ok",
        severity_prediction=predicted,
        severity_probabilities=probabilities,
        side_effect_evidence=sorted(
            set(repository.biological_context(drug_a)["side_effects"])
            | set(repository.biological_context(drug_b)["side_effects"])
        ),
        model_version=model_service.version,
        dataset_version=model_service.dataset_version,
        disclaimer=RESEARCH_PROTOTYPE_NOTICE,
    )
