"""Combination-level analysis derived transparently from pairwise predictions.

This does not model genuine higher-order (three-way or more) pharmacological
interaction effects. It only reports what pairwise evidence supports, and
says so explicitly in every response via higher_order_warning.
"""

from __future__ import annotations

from itertools import combinations

from app.core.disclaimers import RESEARCH_PROTOTYPE_NOTICE, UNKNOWN_NOT_SAFE_NOTICE
from app.repositories.drug_repository import DrugRepository
from app.schemas.polypharmacy import PolypharmacyAnalyzeResponse
from app.services.model_service import ModelService
from app.services.prediction_service import predict_interaction

HIGHER_ORDER_WARNING = (
    "This result summarizes independent pairwise predictions only. It does "
    "not model combined (three-or-more-drug) pharmacological effects, and "
    "the absence of a flagged pair does not mean the full combination is safe."
)


def analyze_combination(
    drug_ids: list[str], repository: DrugRepository, model_service: ModelService
) -> PolypharmacyAnalyzeResponse:
    unique_ids = list(dict.fromkeys(drug_ids))
    pairwise_results = [
        predict_interaction(a, b, repository, model_service) for a, b in combinations(unique_ids, 2)
    ]
    n_likely = sum(1 for r in pairwise_results if r.predicted_label == "likely_interaction")

    return PolypharmacyAnalyzeResponse(
        drug_ids=unique_ids,
        pairwise_results=pairwise_results,
        n_pairs_evaluated=len(pairwise_results),
        n_likely_interactions=n_likely,
        summary_method=(
            f"Every pair among the {len(unique_ids)} selected drugs was scored independently; "
            f"{n_likely} of {len(pairwise_results)} pairs were predicted as a likely interaction. "
            + UNKNOWN_NOT_SAFE_NOTICE
        ),
        higher_order_warning=HIGHER_ORDER_WARNING,
        disclaimer=RESEARCH_PROTOTYPE_NOTICE,
    )
