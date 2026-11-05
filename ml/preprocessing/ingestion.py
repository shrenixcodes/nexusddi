"""Private-file-safe ingestion for DrugBank and TWOSIDES-like exports."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .identifiers import normalize_pair
from .schemas import InteractionRecord, ProvenanceRecord

UTC = timezone.utc


def private_data_path(path: str | Path, root: str | Path) -> Path:
    """Resolve a local data path and reject traversal outside ``root``."""
    base = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    candidate = candidate.resolve()
    if candidate != base and base not in candidate.parents:
        raise ValueError(f"data path escapes configured root: {path}")
    return candidate


def _read_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t") if sample.strip() else csv.excel
        yield from csv.DictReader(handle, dialect=dialect)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_columns(path: Path, required: tuple[str, ...]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t") if sample.strip() else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        columns = set(reader.fieldnames or [])
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"missing required columns in {path}: {missing}")


def ingest_interactions(
    path: str | Path,
    data_root: str | Path,
    source_name: str,
    license_text: str,
    id_columns: tuple[str, str] = ("drug_a", "drug_b"),
    scheme: str = "drugbank",
    label_column: str | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Read a private export without copying it and return normalized records + provenance."""
    local_path = private_data_path(path, data_root)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    _validate_columns(local_path, id_columns)
    records: list[dict[str, object]] = []
    for row in _read_rows(local_path):
        pair = normalize_pair(row.get(id_columns[0]), row.get(id_columns[1]), scheme)
        if pair is None:
            continue
        item: dict[str, object] = {"drug_a": pair[0], "drug_b": pair[1], "label": 1}
        if label_column and row.get(label_column) not in (None, ""):
            item["label"] = float(row[label_column])
        records.append(item)
    provenance_obj = ProvenanceRecord(
        source_name=source_name,
        source_version=None,
        source_url=None,
        license=license_text,
        retrieved_at_utc=datetime.now(UTC).isoformat(),
        local_file=str(local_path),
        sha256=_sha256(local_path),
        record_count=len(records),
        identifier_scheme=scheme,
    )
    provenance = provenance_obj.__dict__
    return records, provenance


def ingest_interaction_records(
    path: str | Path,
    data_root: str | Path,
    source_name: str,
    license_text: str,
    id_columns: tuple[str, str] = ("drug_a", "drug_b"),
    scheme: str = "drugbank",
    label_column: str | None = None,
) -> tuple[list[InteractionRecord], ProvenanceRecord]:
    """Typed wrapper around ``ingest_interactions`` for canonical preprocessing."""
    raw_records, raw_provenance = ingest_interactions(
        path=path,
        data_root=data_root,
        source_name=source_name,
        license_text=license_text,
        id_columns=id_columns,
        scheme=scheme,
        label_column=label_column,
    )
    records = [
        InteractionRecord(
            drug_a=str(row["drug_a"]),
            drug_b=str(row["drug_b"]),
            label=int(float(row["label"])),
            source=source_name,
        )
        for row in raw_records
    ]
    return records, ProvenanceRecord(**raw_provenance)


def write_provenance(path: str | Path, provenance: dict[str, object]) -> None:
    Path(path).write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
