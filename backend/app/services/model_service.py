"""Loads the trained graph model, if present, and serves pairwise risk scores.

Model artifacts are produced offline by ml/training/train.py. This service
never substitutes random weights or a hardcoded score when artifacts are
missing -- is_available stays False and callers must handle that explicitly.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

from app.core.config import Settings

logger = logging.getLogger(__name__)

ML_ROOT = Path(__file__).resolve().parents[3] / "ml"


class ModelService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._norm_adj: torch.Tensor | None = None
        self._features: torch.Tensor | None = None
        self._id_index: dict[str, int] = {}
        self._config: dict = {}
        self._metrics: dict = {}
        self._dataset_version: str | None = None
        self._load()

    def _load(self) -> None:
        config_path = self._settings.model_dir / "model_config.json"
        weights_path = self._settings.model_dir / "model.pt"
        metrics_path = self._settings.model_dir / "metrics.json"
        id_index_path = self._settings.processed_data_dir / "drug_id_index.json"
        features_path = self._settings.processed_data_dir / "drug_features.npz"

        required = [config_path, weights_path, id_index_path, features_path]
        if not all(p.exists() for p in required):
            logger.warning(
                "graph model artifacts not found under %s; predictions will report "
                "model_unavailable",
                self._settings.model_dir,
            )
            return

        if metrics_path.exists():
            self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self._dataset_version = self._metrics.get("dataset_version")

        self._config = json.loads(config_path.read_text(encoding="utf-8"))
        self._id_index = json.loads(id_index_path.read_text(encoding="utf-8"))

        if str(ML_ROOT) not in sys.path:
            sys.path.insert(0, str(ML_ROOT))
        from graphs.build_graph import build_normalized_adjacency  # noqa: E402
        from models.graph_model import GCNLinkPredictor  # noqa: E402
        from preprocessing.config import DataConfig  # noqa: E402

        data_cfg = DataConfig.load()
        self._norm_adj = build_normalized_adjacency(data_cfg, self._id_index)

        with np.load(features_path) as data:
            self._features = torch.tensor(data["features"], dtype=torch.float32)

        model = GCNLinkPredictor(
            in_dim=self._config["in_dim"],
            hidden_dim=self._config["hidden_dim"],
            embed_dim=self._config["embed_dim"],
            dropout=self._config["dropout"],
        )
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        self._model = model
        logger.info(
            "graph model loaded: version=%s n_drugs=%d",
            self._config.get("model_version"),
            len(self._id_index),
        )

    @property
    def is_available(self) -> bool:
        return self._model is not None

    @property
    def version(self) -> str | None:
        return self._config.get("model_version")

    @property
    def metrics(self) -> dict:
        return self._metrics

    @property
    def config(self) -> dict:
        return self._config

    def predict_pair(self, drug_a: str, drug_b: str) -> float | None:
        if not self.is_available:
            return None
        idx_a = self._id_index.get(drug_a)
        idx_b = self._id_index.get(drug_b)
        if idx_a is None or idx_b is None:
            return None
        with torch.no_grad():
            logits = self._model(
                self._features,
                self._norm_adj,
                torch.tensor([idx_a]),
                torch.tensor([idx_b]),
            )
            return float(torch.sigmoid(logits).item())

    @property
    def dataset_version(self) -> str | None:
        return self._dataset_version

    def predict_severity(self, drug_a: str, drug_b: str) -> dict[str, float] | None:
        """Return persisted severity-head output when a multitask artifact provides it."""
        if not self.is_available:
            return None
        severity = self._metrics.get("severity_predictions", {})
        pair_key = "|".join(sorted((drug_a, drug_b)))
        probabilities = severity.get(pair_key)
        if not isinstance(probabilities, dict):
            return None
        return {str(k): float(v) for k, v in probabilities.items()}
