"""In-memory drug metadata and graph adjacency, loaded from ml/data artifacts.

This repository is read-only at request time: all data is produced offline
by the ml/ pipeline (see ml/preprocessing). If the artifacts are missing
(pipeline never run), the repository reports zero drugs rather than
fabricating entries.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DrugRecord:
    drug_id: str
    name: str | None
    formula: str | None
    feature_index: int | None
    smiles: str | None = None
    targets: tuple[str, ...] = ()
    pathways: tuple[str, ...] = ()
    side_effects: tuple[str, ...] = ()


class DrugRepository:
    def __init__(self, processed_dir: Path, raw_dir: Path) -> None:
        self._processed_dir = processed_dir
        self._raw_dir = raw_dir
        self._records: dict[str, DrugRecord] = {}
        self._neighbors: dict[str, set[str]] = defaultdict(set)
        self._features: np.ndarray | None = None
        self._loaded = False
        self._load()

    def _load(self) -> None:
        id_index_path = self._processed_dir / "drug_id_index.json"
        structures_path = self._raw_dir / "structures.json"
        names_path = self._raw_dir / "names.json"
        metadata_path = self._raw_dir / "drug_metadata.json"
        edges_path = self._processed_dir / "ddi_edges.csv"
        features_path = self._processed_dir / "drug_features.npz"

        if not id_index_path.exists():
            logger.warning("drug_id_index.json not found at %s; drug repository is empty "
                            "until the ml data pipeline has been run", id_index_path)
            return

        id_index: dict[str, int] = json.loads(id_index_path.read_text(encoding="utf-8"))
        structures: dict[str, dict] = {}
        if structures_path.exists():
            structures = json.loads(structures_path.read_text(encoding="utf-8"))
        names: dict[str, str] = (
            json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else {}
        )
        metadata: dict[str, dict] = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )

        for drug_id, feature_index in id_index.items():
            self._records[drug_id] = DrugRecord(
                drug_id=drug_id,
                name=names.get(drug_id),
                formula=structures.get(drug_id, {}).get("formula"),
                feature_index=feature_index,
                smiles=metadata.get(drug_id, {}).get("smiles")
                or structures.get(drug_id, {}).get("smiles"),
                targets=tuple(metadata.get(drug_id, {}).get("targets", [])),
                pathways=tuple(metadata.get(drug_id, {}).get("pathways", [])),
                side_effects=tuple(metadata.get(drug_id, {}).get("side_effects", [])),
            )

        if edges_path.exists():
            with open(edges_path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row["label"] != "1":
                        continue
                    a, b = row["drug_a"], row["drug_b"]
                    self._neighbors[a].add(b)
                    self._neighbors[b].add(a)

        if features_path.exists():
            with np.load(features_path) as data:
                self._features = data["features"]

        self._loaded = True
        logger.info("drug repository loaded: %d drugs, %d known-interaction edges",
                    len(self._records), sum(len(v) for v in self._neighbors.values()) // 2)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def __len__(self) -> int:
        return len(self._records)

    def get(self, drug_id: str) -> DrugRecord | None:
        return self._records.get(drug_id)

    def all_ids(self) -> list[str]:
        return list(self._records.keys())

    def search(self, query: str, limit: int) -> list[DrugRecord]:
        q = query.strip().lower()
        if not q:
            return []
        matches = [
            record
            for record in self._records.values()
            if q in record.drug_id.lower() or (record.name and q in record.name.lower())
        ]
        matches.sort(key=lambda r: (r.name is None, r.drug_id))
        return matches[:limit]

    def neighbors(self, drug_id: str) -> set[str]:
        return self._neighbors.get(drug_id, set())

    def known_interaction_count(self, drug_id: str) -> int:
        return len(self._neighbors.get(drug_id, set()))

    def feature_vector(self, drug_id: str) -> np.ndarray | None:
        record = self._records.get(drug_id)
        if record is None or record.feature_index is None or self._features is None:
            return None
        return self._features[record.feature_index]

    def biological_context(self, drug_id: str) -> dict[str, list[str]]:
        record = self._records.get(drug_id)
        if record is None:
            return {"targets": [], "pathways": [], "side_effects": [], "related_drugs": []}
        return {
            "targets": list(record.targets),
            "pathways": list(record.pathways),
            "side_effects": list(record.side_effects),
            "related_drugs": sorted(self._neighbors.get(drug_id, set())),
        }
