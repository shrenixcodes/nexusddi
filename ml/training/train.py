"""Train the baseline and graph models, evaluate both, and save artifacts.

Run from ml/ with the ml virtualenv active:
    python training/train.py

Produces, under ml/models/artifacts/ (gitignored -- these are generated,
not source):
  - model.pt            graph model state dict (best val-AUROC checkpoint)
  - model_config.json   architecture + feature dims + training metadata
  - metrics.json        baseline + graph model metrics, explainability coverage
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import compute_metrics
from explainability.coverage import build_neighbor_map, coverage_report
from graphs.build_graph import (
    build_normalized_adjacency,
    load_feature_matrix,
    load_id_index,
    load_pairs,
)
from models.baseline import make_pair_features, train_baseline
from models.graph_model import GCNLinkPredictor
from preprocessing.config import DataConfig
from training.seed import set_seed

MODEL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "model.yaml"
MODEL_VERSION = "nexusddi-gcn-v1"


def _load_model_config() -> dict:
    with open(MODEL_CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_all_positive_pairs(cfg: DataConfig) -> list[tuple[str, str]]:
    import csv

    pairs = []
    with open(cfg.processed_dir / "ddi_edges.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] == "1":
                pairs.append((row["drug_a"], row["drug_b"]))
    return pairs


def _read_split_pairs_and_labels(
    cfg: DataConfig, split: str
) -> tuple[list[tuple[str, str]], list[int]]:
    import csv

    pairs, labels = [], []
    with open(cfg.processed_dir / "ddi_edges.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            pairs.append((row["drug_a"], row["drug_b"]))
            labels.append(int(row["label"]))
    return pairs, labels


def train_graph_model(
    model: GCNLinkPredictor,
    features: torch.Tensor,
    norm_adj: torch.Tensor,
    train_a: torch.Tensor,
    train_b: torch.Tensor,
    train_y: torch.Tensor,
    val_a: torch.Tensor,
    val_b: torch.Tensor,
    val_y: torch.Tensor,
    model_cfg: dict,
) -> dict:
    optimizer = torch.optim.Adam(
        model.parameters(), lr=model_cfg["learning_rate"], weight_decay=model_cfg["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_auroc = -1.0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, model_cfg["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(features, norm_adj, train_a, train_b)
        loss = loss_fn(logits, train_y)
        loss.backward()
        optimizer.step()

        if epoch % model_cfg["eval_every"] == 0 or epoch == model_cfg["max_epochs"]:
            model.eval()
            with torch.no_grad():
                val_logits = model(features, norm_adj, val_a, val_b)
                val_score = torch.sigmoid(val_logits).numpy()
            val_metrics = compute_metrics(val_y.numpy(), val_score)
            history.append({
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "val_auroc": val_metrics["auroc"],
            })
            print(f"[train_graph_model] epoch {epoch} train_loss={loss.item():.4f} "
                  f"val_auroc={val_metrics['auroc']}")

            if val_metrics["auroc"] is not None and val_metrics["auroc"] > best_val_auroc:
                best_val_auroc = val_metrics["auroc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += model_cfg["eval_every"]

            if epochs_without_improvement >= model_cfg["patience"]:
                print(f"[train_graph_model] early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {"best_val_auroc": best_val_auroc, "history": history}


def main() -> None:
    data_cfg = DataConfig.load()
    model_cfg_all = _load_model_config()
    set_seed(model_cfg_all["seed"])

    id_index = load_id_index(data_cfg)
    feature_matrix = load_feature_matrix(data_cfg)
    features_t = torch.tensor(feature_matrix, dtype=torch.float32)
    norm_adj = build_normalized_adjacency(data_cfg, id_index)

    train_a, train_b, train_y = load_pairs(data_cfg, "train", id_index)
    val_a, val_b, val_y = load_pairs(data_cfg, "val", id_index)
    test_a, test_b, test_y = load_pairs(data_cfg, "test", id_index)

    # --- baseline ---
    baseline_cfg = model_cfg_all["baseline"]
    X_train = make_pair_features(feature_matrix, train_a.numpy(), train_b.numpy())
    X_val = make_pair_features(feature_matrix, val_a.numpy(), val_b.numpy())
    X_test = make_pair_features(feature_matrix, test_a.numpy(), test_b.numpy())

    baseline_clf = train_baseline(
        X_train,
        train_y.numpy(),
        C=baseline_cfg["C"],
        max_iter=baseline_cfg["max_iter"],
        seed=model_cfg_all["seed"],
    )
    baseline_val_proba = baseline_clf.predict_proba(X_val)[:, 1]
    baseline_test_proba = baseline_clf.predict_proba(X_test)[:, 1]
    baseline_val_metrics = compute_metrics(val_y.numpy(), baseline_val_proba)
    baseline_test_metrics = compute_metrics(test_y.numpy(), baseline_test_proba)
    print(f"[train] baseline test AUROC={baseline_test_metrics['auroc']}")

    # --- graph model ---
    graph_cfg = model_cfg_all["graph_model"]
    model = GCNLinkPredictor(
        in_dim=feature_matrix.shape[1],
        hidden_dim=graph_cfg["hidden_dim"],
        embed_dim=graph_cfg["embed_dim"],
        dropout=graph_cfg["dropout"],
    )
    train_result = train_graph_model(
        model, features_t, norm_adj, train_a, train_b, train_y, val_a, val_b, val_y, graph_cfg
    )

    model.eval()
    with torch.no_grad():
        val_score = torch.sigmoid(model(features_t, norm_adj, val_a, val_b)).numpy()
        test_score = torch.sigmoid(model(features_t, norm_adj, test_a, test_b)).numpy()
    graph_val_metrics = compute_metrics(val_y.numpy(), val_score)
    graph_test_metrics = compute_metrics(test_y.numpy(), test_score)
    print(f"[train] graph model test AUROC={graph_test_metrics['auroc']}")

    # --- explainability coverage on test positives, using train-graph-only evidence ---
    train_pairs, _ = _read_split_pairs_and_labels(data_cfg, "train")
    train_labels = [int(x) for x in train_y.tolist()]
    train_positive_pairs = [
        (a, b) for (a, b), label in zip(train_pairs, train_labels, strict=True) if label == 1
    ]
    neighbor_map = build_neighbor_map(train_positive_pairs)
    test_pairs, test_labels = _read_split_pairs_and_labels(data_cfg, "test")
    explainability = coverage_report(test_pairs, test_labels, neighbor_map)
    print(f"[train] explainability coverage: {explainability}")

    # --- save artifacts ---
    artifacts_cfg = model_cfg_all["artifacts"]
    artifacts_dir = Path(__file__).resolve().parent.parent.parent / artifacts_cfg["dir"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), artifacts_dir / artifacts_cfg["model_file"])

    model_config_out = {
        "model_version": MODEL_VERSION,
        "architecture": graph_cfg["architecture"],
        "in_dim": feature_matrix.shape[1],
        "hidden_dim": graph_cfg["hidden_dim"],
        "embed_dim": graph_cfg["embed_dim"],
        "dropout": graph_cfg["dropout"],
        "n_drugs_known": len(id_index),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "seed": model_cfg_all["seed"],
    }
    (artifacts_dir / artifacts_cfg["config_file"]).write_text(
        json.dumps(model_config_out, indent=2), encoding="utf-8"
    )

    metrics_out = {
        "model_version": MODEL_VERSION,
        "split_strategy": (
            "Random edge-level split (train/val/test), seeded, with each drug "
            "pair assigned to exactly one split. Not scaffold-based: ChCh-Miner "
            "provides interaction labels, not molecular scaffolds annotated for "
            "this purpose, so a scaffold split was not applicable here."
        ),
        "baseline": {"val": baseline_val_metrics, "test": baseline_test_metrics},
        "graph_model": {"val": graph_val_metrics, "test": graph_test_metrics},
        "graph_model_training_history": train_result["history"],
        "explainability_coverage": explainability,
        "notes": (
            "Negative examples are randomly sampled non-edges (absence of a "
            "recorded interaction), not confirmed-safe pairs. See "
            "docs/methodology.md for full task definition and limitations."
        ),
    }
    (artifacts_dir / artifacts_cfg["metrics_file"]).write_text(
        json.dumps(metrics_out, indent=2), encoding="utf-8"
    )

    print(f"[train] artifacts written to {artifacts_dir}")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"[train] total time: {time.time() - start:.1f}s")
