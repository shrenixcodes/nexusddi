"""Datasets, negative sampling, cold-start splits. (Phase 2 - stubs)"""
import random
from typing import Iterable


def sample_negatives(pos_pairs: set, drug_ids: list, ratio: int = 1, seed: int = 0):
    """Uniform negative sampling over unseen drug pairs."""
    rng = random.Random(seed)
    negs = set()
    target = len(pos_pairs) * ratio
    while len(negs) < target:
        a, b = rng.sample(drug_ids, 2)
        pair = (min(a, b), max(a, b))
        if pair not in pos_pairs:
            negs.add(pair)
    return list(negs)


def cold_start_split(drug_ids: Iterable, holdout_frac: float = 0.15, seed: int = 0):
    """Hold out whole drugs: test pairs contain >=1 drug never seen in training."""
    drugs = sorted(drug_ids)
    random.Random(seed).shuffle(drugs)
    k = int(len(drugs) * holdout_frac)
    return set(drugs[k:]), set(drugs[:k])  # (train_drugs, cold_drugs)
