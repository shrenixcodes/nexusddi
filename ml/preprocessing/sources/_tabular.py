from __future__ import annotations

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from preprocessing.schemas import ProvenanceRecord

UTC = timezone.utc


def read_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t") if sample.strip() else csv.excel
        yield from csv.DictReader(handle, dialect=dialect)


def validate_columns(path: Path, required: tuple[str, ...]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t") if sample.strip() else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        names = set(reader.fieldnames or [])
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"missing required columns in {path}: {missing}")


def provenance_from_file(
    *,
    path: Path,
    source_name: str,
    license_text: str,
    identifier_scheme: str,
    record_count: int,
    source_version: str | None = None,
    source_url: str | None = None,
) -> ProvenanceRecord:
    return ProvenanceRecord(
        source_name=source_name,
        source_version=source_version,
        source_url=source_url,
        license=license_text,
        retrieved_at_utc=datetime.now(UTC).isoformat(),
        local_file=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        record_count=record_count,
        identifier_scheme=identifier_scheme,
    )
