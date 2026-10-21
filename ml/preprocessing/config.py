"""Loader for ml/configs/data.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ML_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ML_ROOT.parent
DEFAULT_CONFIG_PATH = ML_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class DataConfig:
    raw: dict

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "DataConfig":
        with open(path, encoding="utf-8") as f:
            return cls(raw=yaml.safe_load(f))

    @property
    def raw_dir(self) -> Path:
        return PROJECT_ROOT / self.raw["paths"]["raw_dir"]

    @property
    def processed_dir(self) -> Path:
        return PROJECT_ROOT / self.raw["paths"]["processed_dir"]

    @property
    def cache_dir(self) -> Path:
        return PROJECT_ROOT / self.raw["paths"]["cache_dir"]

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.processed_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)
