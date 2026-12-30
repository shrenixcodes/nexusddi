"""Split protocols: random, 96-drug cold-start, leave-one-source-out, hard negatives."""

from __future__ import annotations

import random
from typing import Any, Hashable, Sequence

import numpy as np
import pandas as pd

from utils.pair_utils import (
    canonical_pair,
    positive_degrees,
    sample_degree_matched_hard_negatives,
)


def cold_start_split_drugs(
    all_drugs: Sequence[Hashable],
    *,
    n_cold: int = 96,
    val_frac: float = 0.25,
    seed: int = 0,
) -> dict[str, Any]:
    drugs = list(all_drugs)
    if isinstance(drugs[0], (np.integer, int)):
        drugs = sorted(int(d) for d in drugs)
    else:
        drugs = sorted(str(d) for d in drugs)
    rng = random.Random(seed)
    shuffled = drugs.copy()
    rng.shuffle(shuffled)
    k = min(int(n_cold), max(1, len(drugs) - 2))
    cold = set(shuffled[:k])
    warm = set(shuffled[k:])
    n_val_cold = max(1, int(round(k * val_frac))) if k > 1 else 0
    val_cold = set(shuffled[:n_val_cold])
    test_cold = set(shuffled[n_val_cold:k])
    return {
        "warm_drugs": warm,
        "cold_drugs": cold,
        "val_cold_drugs": val_cold,
        "test_cold_drugs": test_cold,
        "n_cold": k,
        "seed": seed,
    }


def split_pairs_by_cold_drugs(
    edges: pd.DataFrame,
    col_a: str,
    col_b: str,
    val_cold: set,
    test_cold: set,
) -> pd.DataFrame:
    """Assign every canonical undirected pair to train/val/test without pair leakage."""
    out = edges.copy()
    a = out[col_a].to_numpy()
    b = out[col_b].to_numpy()
    splits = np.full(len(out), "train", dtype=object)
    for i, (x, y) in enumerate(zip(a, b)):
        x_key = int(x) if isinstance(x, (int, np.integer)) else str(x)
        y_key = int(y) if isinstance(y, (int, np.integer)) else str(y)
        if x_key in test_cold or y_key in test_cold:
            splits[i] = "test"
        elif x_key in val_cold or y_key in val_cold:
            splits[i] = "val"
    out["split"] = splits
    return out


def split_pairs_random(
    edges: pd.DataFrame,
    *,
    fracs: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    stratify_col: str | None = "label",
) -> pd.DataFrame:
    """Pair-disjoint random split, stratified by label if requested."""

    def _assign(idx: np.ndarray) -> dict[int, str]:
        arr = idx.copy()
        rng = np.random.default_rng(seed + int(len(arr)))
        rng.shuffle(arr)
        n = len(arr)
        n_train = int(fracs[0] * n)
        n_val = int(fracs[1] * n)
        out = {}
        for pos, i in enumerate(arr):
            out[int(i)] = "train" if pos < n_train else ("val" if pos < n_train + n_val else "test")
        return out

    assignment: dict[int, str] = {}
    if stratify_col and stratify_col in edges.columns:
        for _, grp in edges.groupby(stratify_col, dropna=False):
            assignment.update(_assign(grp.index.to_numpy()))
    else:
        assignment = _assign(edges.index.to_numpy())
    out = edges.copy()
    out["split"] = [assignment[int(i)] for i in out.index]
    return out


def _source_set(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(v) for v in value}
    return {s.strip() for s in str(value).split("|") if s.strip()}


def leave_one_source_out_splits(
    edges: pd.DataFrame,
    *,
    sources_col: str = "sources",
    source_col: str = "source",
) -> dict[str, dict[str, Any]]:
    """Build leave-one-source-out (LOSO) train/test views.

    For held-out source S: test = all unique pairs with S in their source set;
    train = pairs whose source set does not contain S.  Shared multi-source
    pairs are therefore *excluded from train* and live only in the test view,
    preventing pair-level leakage.
    """
    if sources_col not in edges.columns:
        if source_col not in edges.columns:
            raise ValueError(f"edges missing both {sources_col!r} and {source_col!r}")
        sources_series = edges[source_col].astype(str)
    else:
        sources_series = edges[sources_col]
    sets = sources_series.map(_source_set)
    all_sources = sorted({s for st in sets for s in st})
    out: dict[str, dict[str, Any]] = {}
    for src in all_sources:
        in_src = sets.map(lambda s, _src=src: _src in s).to_numpy()
        test = edges.loc[in_src].copy()
        train = edges.loc[~in_src].copy()
        shared_in_test = int((sets[in_src].map(len) > 1).sum())
        out[src] = {
            "held_out_source": src,
            "train": train,
            "test": test,
            "meta": {
                "held_out_source": src,
                "n_train_pairs": int(len(train)),
                "n_test_pairs": int(len(test)),
                "n_test_rows_shared_with_other_sources": shared_in_test,
            },
        }
    return out


def add_hard_negative_eval_set(
    positives: pd.DataFrame,
    col_a: str,
    col_b: str,
    all_nodes: Sequence[Hashable],
    *,
    degree_map: dict[Hashable, int] | None = None,
    ratio: float = 1.0,
    seed: int = 0,
    exclude_pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
    split_label: str = "test",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach degree-matched hard negatives (label=0) to a positive pair table."""
    pos_pairs = [(int(a) if isinstance(a, (int, np.integer)) else a, int(b) if isinstance(b, (int, np.integer)) else b)
                 for a, b in zip(positives[col_a], positives[col_b])]
    if degree_map is None:
        degree_map = positive_degrees(pos_pairs)
    exclude = set(pos_pairs)
    if exclude_pairs:
        exclude |= {canonical_pair(a, b) for a, b in exclude_pairs}
    negs, stats = sample_degree_matched_hard_negatives(
        pos_pairs,
        all_nodes,
        degree_map=degree_map,
        exclude_pairs=exclude,
        ratio=ratio,
        seed=seed,
    )
    neg_df = pd.DataFrame(negs, columns=[col_a, col_b])
    neg_df["label"] = 0
    neg_df["split"] = split_label
    neg_df["is_hard_negative"] = True
    pos_df = positives.copy()
    pos_df["label"] = 1
    pos_df["is_hard_negative"] = False
    combined = pd.concat([pos_df, neg_df], ignore_index=True, sort=False)
    stats = {**stats, "n_positive": int(len(pos_df)), "n_hard_negative": int(len(neg_df))}
    return combined, stats
