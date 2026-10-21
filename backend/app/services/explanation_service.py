"""Builds evidence for a predicted interaction from real recorded data only.

No biological mechanism is ever generated here. Evidence is limited to
facts that exist in the training graph: other drugs both members of the
pair independently interact with, and structurally similar drugs with a
known interaction.
"""

from __future__ import annotations

import numpy as np

from app.repositories.drug_repository import DrugRepository
from app.schemas.interaction import EvidenceItem

STRUCTURAL_SIMILARITY_THRESHOLD = 0.5


def _display_name(drug_id: str, repository: DrugRepository) -> str:
    record = repository.get(drug_id)
    return (record.name if record and record.name else drug_id)


def shared_neighbor_evidence(
    drug_a: str, drug_b: str, repository: DrugRepository, limit: int = 5
) -> list[EvidenceItem]:
    shared = (repository.neighbors(drug_a) - {drug_b}) & (repository.neighbors(drug_b) - {drug_a})
    items = []
    for neighbor in sorted(shared)[:limit]:
        label = _display_name(neighbor, repository)
        items.append(
            EvidenceItem(
                type="shared_interaction_partner",
                detail=(
                    f"{label} is independently recorded as interacting with both "
                    f"{_display_name(drug_a, repository)} and {_display_name(drug_b, repository)}"
                ),
            )
        )
    return items


def nearest_structural_neighbor_evidence(
    drug_a: str, drug_b: str, repository: DrugRepository
) -> list[EvidenceItem]:
    target_features = repository.feature_vector(drug_a)
    if target_features is None:
        return []

    best_id: str | None = None
    best_similarity = -1.0
    for candidate in repository.neighbors(drug_b):
        if candidate == drug_a:
            continue
        candidate_features = repository.feature_vector(candidate)
        if candidate_features is None:
            continue
        denom = np.linalg.norm(target_features) * np.linalg.norm(candidate_features)
        if denom == 0:
            continue
        similarity = float(np.dot(target_features, candidate_features) / denom)
        if similarity > best_similarity:
            best_similarity, best_id = similarity, candidate

    if best_id is None or best_similarity < STRUCTURAL_SIMILARITY_THRESHOLD:
        return []

    return [
        EvidenceItem(
            type="nearest_structural_neighbor",
            detail=(
                f"{_display_name(drug_a, repository)} shares structural fingerprint similarity "
                f"({best_similarity:.2f}) with {_display_name(best_id, repository)}, which has a "
                f"recorded interaction with {_display_name(drug_b, repository)}"
            ),
        )
    ]


def build_evidence(drug_a: str, drug_b: str, repository: DrugRepository) -> list[EvidenceItem]:
    shared = shared_neighbor_evidence(drug_a, drug_b, repository)
    structural = nearest_structural_neighbor_evidence(drug_a, drug_b, repository)
    return shared + structural
