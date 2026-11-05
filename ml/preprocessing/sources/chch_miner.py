"""Local-file adapter for SNAP ChCh-Miner interaction edges."""
from __future__ import annotations

import csv
from pathlib import Path

from preprocessing.identifiers import normalize_pair
from preprocessing.schemas import InteractionRecord, ProvenanceRecord
from preprocessing.sources._tabular import provenance_from_file

SOURCE_NAME = "SNAP ChCh-Miner"


def load_chch_miner_interactions(
    path: str | Path,
    *,
    source_name: str = SOURCE_NAME,
    license_text: str = "Free for research/educational use",
) -> tuple[list[InteractionRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    records: list[InteractionRecord] = []
    seen_pairs: set[tuple[str, str]] = set()
    with local_path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) != 2:
                continue
            pair = normalize_pair(row[0], row[1], scheme="drugbank")
            if pair is None or pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            records.append(
                InteractionRecord(
                    drug_a=pair[0],
                    drug_b=pair[1],
                    label=1,
                    source=source_name,
                )
            )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="drugbank",
        record_count=len(records),
    )
