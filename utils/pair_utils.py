"""Edge canonicalization, overlap accounting, and degree-matched hard negatives."""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from typing import Any, Hashable, Iterable, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def canonical_pair(a: Hashable, b: Hashable) -> tuple[Hashable, Hashable]:
    """Return an undirected pair with deterministic lexical/numeric ordering."""
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        ai, bi = int(a), int(b)
        return (ai, bi) if ai <= bi else (bi, ai)
    sa, sb = str(a), str(b)
    return (sa, sb) if sa <= sb else (sb, sa)


def canonical_str_pair(a: Any, b: Any) -> tuple[str, str]:
    sa, sb = str(a).strip(), str(b).strip()
    return (sa, sb) if sa <= sb else (sb, sa)


def canonicalize_edge_table(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    valid_ids: set[str] | None = None,
    keep_first: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Canonicalize an edge table to undirected ``(min, max)`` pairs before splitting.

    Steps:
      1. coerce endpoint columns to stripped strings;
      2. drop self-loops;
      3. optionally drop edges with an endpoint not in ``valid_ids``;
      4. canonicalize orientation;
      5. de-duplicate undirected pairs, retaining a count of collapsed rows.

    The returned stats record every dropped/duplicated category so the
    provenance manifest can defend the exact dedup arithmetic.
    """
    stats: dict[str, Any] = {
        "input_rows": int(len(df)),
        "self_loops_dropped": 0,
        "invalid_endpoint_rows_dropped": 0,
        "unique_invalid_endpoints": 0,
        "rows_after_endpoint_filter": 0,
        "unique_undirected_pairs": 0,
        "duplicate_rows_collapsed": 0,
        "same_orientation_duplicates": 0,
        "reverse_orientation_duplicates": 0,
    }
    if len(df) == 0:
        out = pd.DataFrame(columns=["id1", "id2"])
        return out, stats

    work = df.copy()
    work["_a"] = work[col_a].astype(str).str.strip()
    work["_b"] = work[col_b].astype(str).str.strip()

    self_mask = work["_a"] == work["_b"]
    stats["self_loops_dropped"] = int(self_mask.sum())
    work = work[~self_mask]

    if valid_ids is not None:
        invalid_mask = ~work["_a"].isin(valid_ids) | ~work["_b"].isin(valid_ids)
        stats["invalid_endpoint_rows_dropped"] = int(invalid_mask.sum())
        bad = pd.concat([work.loc[invalid_mask, "_a"], work.loc[invalid_mask, "_b"]])
        stats["unique_invalid_endpoints"] = int(bad[~bad.isin(valid_ids)].nunique())
        work = work[~invalid_mask]

    stats["rows_after_endpoint_filter"] = int(len(work))

    # Canonical orientation
    a_vals = work["_a"].to_numpy()
    b_vals = work["_b"].to_numpy()
    swap = a_vals > b_vals
    id1 = np.where(swap, b_vals, a_vals)
    id2 = np.where(swap, a_vals, b_vals)
    work["id1"] = id1
    work["id2"] = id2
    work["_swapped"] = swap

    # Track duplicate type: same orientation vs reversed relative to first occurrence
    seen: dict[tuple[str, str], int] = {}
    dup_same = 0
    dup_rev = 0
    first_idx: list[int] = []
    for idx, (a, b, sw) in enumerate(zip(a_vals, b_vals, swap)):
        key = (a, b) if not sw else (b, a)
        if key not in seen:
            seen[key] = idx
            first_idx.append(idx)
        else:
            prev_idx = seen[key]
            prev_sw = bool(work["_swapped"].iloc[prev_idx])
            if bool(sw) == prev_sw:
                dup_same += 1
            else:
                dup_rev += 1

    stats["same_orientation_duplicates"] = int(dup_same)
    stats["reverse_orientation_duplicates"] = int(dup_rev)
    stats["duplicate_rows_collapsed"] = int(dup_same + dup_rev)
    stats["unique_undirected_pairs"] = int(len(seen))

    out = work.iloc[first_idx].drop(columns=["_a", "_b", "_swapped"]).reset_index(drop=True)
    out[col_a] = out["id1"]
    out[col_b] = out["id2"]
    return out, stats


def positive_degrees(pairs: Iterable[tuple[Hashable, Hashable]]) -> dict[Hashable, int]:
    deg: dict[Hashable, int] = Counter()
    for a, b in pairs:
        deg[a] += 1
        deg[b] += 1
    return dict(deg)


def sample_degree_matched_hard_negatives(
    pos_pairs: Sequence[tuple[Hashable, Hashable]],
    all_nodes: Sequence[Hashable],
    *,
    degree_map: dict[Hashable, int] | None = None,
    exclude_pairs: set[tuple[Hashable, Hashable]] | None = None,
    ratio: float = 1.0,
    seed: int = 0,
    max_attempts: int = 40,
) -> tuple[list[tuple[Hashable, Hashable]], dict[str, Any]]:
    """Sample degree-matched hard negatives deterministically.

    For each positive ``(a, b)`` we sample a negative ``(a', b')`` where ``a'``
    is drawn from the same log2 positive-degree bin as ``a`` and ``b'`` from the
    bin of ``b``.  Known positive pairs and already-sampled negatives are
    rejected.  This removes the trivial degree/hubness shortcut that uniform
    random negatives leave in the data.
    """
    rng = random.Random(seed)
    nodes = list(all_nodes)
    if degree_map is None:
        degree_map = positive_degrees(pos_pairs)
    pos_set = {canonical_pair(a, b) for a, b in pos_pairs}
    excluded = set(pos_set)
    if exclude_pairs:
        excluded |= {canonical_pair(a, b) for a, b in exclude_pairs}

    # Degree buckets: log2(degree+1) keeps hubs matched to hubs and isolates to isolates.
    bin_members: dict[int, list[Hashable]] = defaultdict(list)
    for n in nodes:
        d = int(degree_map.get(n, 0))
        b = int(np.floor(np.log2(d + 1))) if d > 0 else 0
        bin_members[b].append(n)
    for b in bin_members:
        bin_members[b].sort(key=lambda x: str(x))
    sorted_bins = sorted(bin_members)

    def _pool(node: Hashable) -> list[Hashable]:
        d = int(degree_map.get(node, 0))
        b = int(np.floor(np.log2(d + 1))) if d > 0 else 0
        pool = bin_members.get(b, [])
        if len(pool) > 1:
            return pool
        # nearest non-empty bin
        nearest = min(sorted_bins, key=lambda x: (abs(x - b), x))
        return bin_members[nearest]

    target_n = int(round(len(pos_pairs) * ratio))
    negatives: list[tuple[Hashable, Hashable]] = []
    fallback_random = 0
    attempts_used = 0
    degree_diff_sum = 0.0
    pos_deg_sum = 0.0
    neg_deg_sum = 0.0

    if len(nodes) < 2 or target_n == 0:
        return negatives, {
            "requested": target_n,
            "generated": 0,
            "fallback_random": 0,
            "attempts": 0,
            "mean_abs_endpoint_degree_diff": None,
            "mean_positive_degree_sum": None,
            "mean_negative_degree_sum": None,
        }

    # Deterministic shuffle of positives for ratio != 1 sampling
    pos_list = list(pos_pairs)
    if len(pos_list) > target_n:
        rng.shuffle(pos_list)
        pos_list = pos_list[:target_n]

    for a, b in pos_list:
        if len(negatives) >= target_n:
            break
        da, db = int(degree_map.get(a, 0)), int(degree_map.get(b, 0))
        pool_a, pool_b = _pool(a), _pool(b)
        made = False
        for _ in range(max_attempts):
            attempts_used += 1
            na = pool_a[rng.randrange(len(pool_a))]
            nb = pool_b[rng.randrange(len(pool_b))]
            if na == nb:
                continue
            cand = canonical_pair(na, nb)
            if cand in excluded:
                continue
            excluded.add(cand)
            negatives.append((na, nb))
            ddn = abs(int(degree_map.get(na, 0)) - da) + abs(int(degree_map.get(nb, 0)) - db)
            degree_diff_sum += ddn
            pos_deg_sum += da + db
            neg_deg_sum += int(degree_map.get(na, 0)) + int(degree_map.get(nb, 0))
            made = True
            break
        if not made:
            # fallback: random non-positive pair
            for _ in range(max_attempts):
                attempts_used += 1
                na, nb = rng.sample(nodes, 2)
                cand = canonical_pair(na, nb)
                if cand in excluded:
                    continue
                excluded.add(cand)
                negatives.append((na, nb))
                ddn = abs(int(degree_map.get(na, 0)) - da) + abs(int(degree_map.get(nb, 0)) - db)
                degree_diff_sum += ddn
                pos_deg_sum += da + db
                neg_deg_sum += int(degree_map.get(na, 0)) + int(degree_map.get(nb, 0))
                fallback_random += 1
                break

    n_gen = max(len(negatives), 1)
    stats = {
        "requested": int(target_n),
        "generated": int(len(negatives)),
        "fallback_random": int(fallback_random),
        "attempts": int(attempts_used),
        "mean_abs_endpoint_degree_diff": float(degree_diff_sum / n_gen),
        "mean_positive_degree_sum": float(pos_deg_sum / n_gen),
        "mean_negative_degree_sum": float(neg_deg_sum / n_gen),
        "degree_bins": len(sorted_bins),
    }
    return negatives, stats
