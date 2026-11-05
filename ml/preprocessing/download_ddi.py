"""Download the SNAP ChCh-Miner drug-drug interaction edge list.

Source: Stanford SNAP Biomedical Network Dataset Collection, ChCh-Miner
(drug-drug interaction network derived from DrugBank). Free for research
and educational use. See docs/dataset.md for full provenance notes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

from preprocessing.config import DataConfig

UTC = timezone.utc


def download_ddi_edges(cfg: DataConfig, force: bool = False) -> Path:
    cfg.ensure_dirs()
    src = cfg.raw["ddi_source"]
    dest_gz = cfg.raw_dir / "chch_miner.tsv.gz"
    dest_tsv = cfg.raw_dir / "chch_miner.tsv"
    provenance_path = cfg.raw_dir / "chch_miner.provenance.json"

    if dest_tsv.exists() and provenance_path.exists() and not force:
        print(f"[download_ddi] already present at {dest_tsv}, skipping (use force=True to redo)")
        return dest_tsv

    print(f"[download_ddi] fetching {src['url']}")
    resp = requests.get(src["url"], timeout=60)
    resp.raise_for_status()
    dest_gz.write_bytes(resp.content)

    sha256 = hashlib.sha256(resp.content).hexdigest()

    with (
        gzip.open(dest_gz, "rt", encoding="utf-8") as fin,
        open(dest_tsv, "w", encoding="utf-8") as fout,
    ):
        n_rows = 0
        for line in fin:
            fout.write(line)
            n_rows += 1

    provenance = {
        "source_name": src["name"],
        "source_url": src["url"],
        "license": src["license"],
        "id_scheme": src["id_scheme"],
        "format": src["format"],
        "accessed_at_utc": datetime.now(UTC).isoformat(),
        "sha256_gz": sha256,
        "row_count": n_rows,
    }
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"[download_ddi] saved {n_rows} edges -> {dest_tsv}")
    print(f"[download_ddi] provenance -> {provenance_path}")
    return dest_tsv


if __name__ == "__main__":
    force = "--force" in sys.argv
    cfg = DataConfig.load()
    download_ddi_edges(cfg, force=force)
