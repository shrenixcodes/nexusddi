"""End-to-end data preparation entrypoint.

Run from ml/ with the ml virtualenv active:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.build_dataset import build_dataset
from preprocessing.config import DataConfig
from preprocessing.download_ddi import download_ddi_edges
from preprocessing.featurize import featurize
from preprocessing.resolve_names import resolve_names
from preprocessing.resolve_structures import resolve_structures


def main() -> None:
    force = "--force" in sys.argv
    cfg = DataConfig.load()

    ddi_tsv = download_ddi_edges(cfg, force=force)
    structures_path = resolve_structures(cfg, ddi_tsv, force=force)
    resolve_names(cfg, structures_path, force=force)
    featurize(cfg, structures_path, force=force)
    build_dataset(cfg, ddi_tsv, force=force)

    print("[prepare_data] done.")


if __name__ == "__main__":
    main()
