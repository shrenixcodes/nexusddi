"""Leakage-safe pair and drug-disjoint dataset splits."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Sequence


def split_interactions(
    records: Sequence[dict[str, object]],
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    seed: int = 42,
    strategy: str = "pair",
) -> list[str]:
    if not 0 <= train_fraction <= 1 and 0 <= val_fraction <= 1:
        raise ValueError("fractions must be between zero and one")
    if train_fraction + val_fraction > 1:
        raise ValueError("train_fraction + val_fraction must be <= 1")
    rng = random.Random(seed)
    if strategy == "drug":
        drugs = sorted({str(r[k]) for r in records for k in ("drug_a", "drug_b")})
        rng.shuffle(drugs)
        n_train, n_val = int(len(drugs) * train_fraction), int(len(drugs) * val_fraction)
        groups = {d: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
                  for i, d in enumerate(drugs)}
        return [groups[str(r["drug_a"])] if groups[str(r["drug_a"])] == groups[str(r["drug_b"])]
                else "test" for r in records]
    indices = list(range(len(records)))
    rng.shuffle(indices)
    n_train, n_val = int(len(indices) * train_fraction), int(len(indices) * val_fraction)
    result = ["test"] * len(records)
    for rank, index in enumerate(indices):
        result[index] = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"
    return result
