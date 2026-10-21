"""Build the symmetric-normalized drug-drug adjacency used for GCN message passing.

Only train-split positive edges are used to build the graph. Validation and
test edges are excluded from message passing entirely -- otherwise the model
could "see" the very edges it is being evaluated on through graph structure,
which would leak label information even if those edges are masked out of
the loss.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from preprocessing.config import DataConfig


def load_id_index(cfg: DataConfig) -> dict[str, int]:
    return json.loads((cfg.processed_dir / "drug_id_index.json").read_text(encoding="utf-8"))


def load_feature_matrix(cfg: DataConfig) -> np.ndarray:
    with np.load(cfg.processed_dir / "drug_features.npz") as data:
        return data["features"]


def build_normalized_adjacency(cfg: DataConfig, id_index: dict[str, int]) -> torch.Tensor:
    n = len(id_index)
    adjacency = np.zeros((n, n), dtype=np.float32)
    edges_path = cfg.processed_dir / "ddi_edges.csv"
    with open(edges_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != "train" or row["label"] != "1":
                continue
            i, j = id_index[row["drug_a"]], id_index[row["drug_b"]]
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

    adjacency_with_self_loops = adjacency + np.eye(n, dtype=np.float32)
    degree = adjacency_with_self_loops.sum(axis=1)
    degree_inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 0
    degree_inv_sqrt[nonzero] = np.power(degree[nonzero], -0.5)
    d_mat = np.diag(degree_inv_sqrt)
    normalized = d_mat @ adjacency_with_self_loops @ d_mat
    return torch.tensor(normalized, dtype=torch.float32)


def load_pairs(cfg: DataConfig, split: str, id_index: dict[str, int]):
    edges_path = cfg.processed_dir / "ddi_edges.csv"
    idx_a, idx_b, labels = [], [], []
    with open(edges_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            idx_a.append(id_index[row["drug_a"]])
            idx_b.append(id_index[row["drug_b"]])
            labels.append(int(row["label"]))
    return (
        torch.tensor(idx_a, dtype=torch.long),
        torch.tensor(idx_b, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )
