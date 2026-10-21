"""Honest measurement of how often shared-neighbor evidence is available.

This is the explainability method NexusDDI actually uses: for a predicted
pair (a, b), show drugs that both a and b are independently known to
interact with, as supporting context -- not a fabricated mechanism. This
module measures how often that evidence exists at all, so the API/frontend
can be upfront when it doesn't.
"""

from __future__ import annotations

from collections import defaultdict


def build_neighbor_map(pairs: list[tuple[str, str]]) -> dict[str, set[str]]:
    neighbors: dict[str, set[str]] = defaultdict(set)
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def shared_neighbors(a: str, b: str, neighbor_map: dict[str, set[str]]) -> set[str]:
    return (neighbor_map.get(a, set()) - {b}) & (neighbor_map.get(b, set()) - {a})


def coverage_report(
    pairs: list[tuple[str, str]], labels: list[int], neighbor_map: dict[str, set[str]]
) -> dict:
    covered = 0
    total_positive = 0
    for (a, b), label in zip(pairs, labels, strict=True):
        if label != 1:
            continue
        total_positive += 1
        if shared_neighbors(a, b, neighbor_map):
            covered += 1
    return {
        "positive_pairs_evaluated": total_positive,
        "positive_pairs_with_shared_neighbor_evidence": covered,
        "coverage_fraction": (covered / total_positive) if total_positive else None,
    }
