"""Combine DDI edges and resolved drug features into a modeling-ready dataset.

Produces, under ml/data/processed/:
  - drug_features.npz   (written earlier by featurize.py)
  - drug_id_index.json  (written earlier by featurize.py)
  - ddi_edges.csv        drug_a, drug_b, label, split
  - dataset_provenance.json

Label semantics (documented here because it matters for every downstream
consumer): label=1 means the pair has a recorded interaction in SNAP
ChCh-Miner. label=0 means the pair was NOT found in that edge list, i.e.
"no interaction is currently recorded" -- this is an absence of evidence,
not a confirmed pharmacological fact, since ChCh-Miner is not exhaustive.
The frontend and API must not present label=0 predictions as a guarantee
of safety.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from preprocessing.config import DataConfig


def _load_valid_drug_ids(cfg: DataConfig) -> set[str]:
    id_index = json.loads((cfg.processed_dir / "drug_id_index.json").read_text(encoding="utf-8"))
    return set(id_index.keys())


def _load_edges(ddi_tsv: Path, valid_ids: set[str]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    edges: list[tuple[str, str]] = []
    with open(ddi_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            a, b = parts
            if a == b:
                continue
            if a not in valid_ids or b not in valid_ids:
                continue
            pair = (a, b) if a < b else (b, a)
            if pair in seen:
                continue
            seen.add(pair)
            edges.append(pair)
    return edges


def _sample_negatives(
    positive_pairs: set[tuple[str, str]], drug_ids: list[str], n_needed: int, seed: int
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    negatives: set[tuple[str, str]] = set()
    attempts = 0
    max_attempts = n_needed * 50 + 1000
    while len(negatives) < n_needed and attempts < max_attempts:
        attempts += 1
        a, b = rng.sample(drug_ids, 2)
        pair = (a, b) if a < b else (b, a)
        if pair in positive_pairs or pair in negatives:
            continue
        negatives.add(pair)
    return sorted(negatives)


def _assign_splits(n: int, train_frac: float, val_frac: float, seed: int) -> list[str]:
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    assignment = [""] * n
    for rank, idx in enumerate(indices):
        if rank < n_train:
            assignment[idx] = "train"
        elif rank < n_train + n_val:
            assignment[idx] = "val"
        else:
            assignment[idx] = "test"
    return assignment


def build_dataset(cfg: DataConfig, ddi_tsv: Path, force: bool = False) -> Path:
    cfg.ensure_dirs()
    out_path = cfg.processed_dir / "ddi_edges.csv"
    if out_path.exists() and not force:
        print(f"[build_dataset] already present at {out_path}, skipping (use force=True to redo)")
        return out_path

    valid_ids = _load_valid_drug_ids(cfg)
    drug_ids_list = sorted(valid_ids)
    positives = _load_edges(ddi_tsv, valid_ids)
    positive_set = set(positives)

    split_cfg = cfg.raw["splits"]
    n_negatives = int(len(positives) * split_cfg["negative_sampling_ratio"])
    negatives = _sample_negatives(positive_set, drug_ids_list, n_negatives, split_cfg["seed"])

    rows = [(a, b, 1) for a, b in positives] + [(a, b, 0) for a, b in negatives]
    splits = _assign_splits(
        len(rows), split_cfg["train_fraction"], split_cfg["val_fraction"], split_cfg["seed"]
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("drug_a,drug_b,label,split\n")
        f.writelines(
            f"{a},{b},{label},{split}\n"
            for (a, b, label), split in zip(rows, splits, strict=True)
        )

    provenance = {
        "n_drugs_in_graph": len(drug_ids_list),
        "n_positive_edges": len(positives),
        "n_negative_edges": len(negatives),
        "negative_sampling_note": (
            "Negatives are randomly sampled non-edges, i.e. pairs with no "
            "recorded interaction in the source dataset. This is an absence "
            "of evidence, not a verified safe combination."
        ),
        "split_fractions": {
            "train": split_cfg["train_fraction"],
            "val": split_cfg["val_fraction"],
            "test": split_cfg["test_fraction"],
        },
        "split_seed": split_cfg["seed"],
        "split_unit": "edge (drug pair); each pair appears in exactly one split",
    }
    (cfg.processed_dir / "dataset_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    print(f"[build_dataset] {len(positives)} positive + {len(negatives)} negative edges "
          f"over {len(drug_ids_list)} drugs -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    cfg = DataConfig.load()
    ddi_tsv = cfg.raw_dir / "chch_miner.tsv"
    build_dataset(cfg, ddi_tsv, force=force)
