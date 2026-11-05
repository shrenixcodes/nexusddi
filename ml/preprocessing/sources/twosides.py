"""Local-file adapter for TWOSIDES interaction and adverse-event exports."""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import normalize_pair
from preprocessing.schemas import (
    SEVERITY_CLASSES,
    DrugSideEffectRecord,
    InteractionRecord,
    ProvenanceRecord,
)
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "TWOSIDES"


def load_twosides_interactions(
    path: str | Path,
    *,
    drug_a_column: str = "drug_a",
    drug_b_column: str = "drug_b",
    severity_column: str = "severity",
    source_name: str = SOURCE_NAME,
    license_text: str = "See TWOSIDES distribution terms",
) -> tuple[list[InteractionRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_a_column, drug_b_column))
    records: list[InteractionRecord] = []
    for row in read_rows(local_path):
        pair = normalize_pair(row.get(drug_a_column), row.get(drug_b_column), "drugbank")
        if pair is None:
            continue
        severity_raw = (row.get(severity_column) or "").strip().lower()
        severity = severity_raw if severity_raw in SEVERITY_CLASSES else None
        records.append(
            InteractionRecord(
                drug_a=pair[0],
                drug_b=pair[1],
                label=1,
                source=source_name,
                severity=severity,
                metadata={"raw_severity": severity_raw or None},
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="drugbank",
        record_count=len(records),
    )


def load_twosides_side_effects(
    path: str | Path,
    *,
    drug_a_column: str = "drug_a",
    drug_b_column: str = "drug_b",
    side_effect_column: str = "side_effect_id",
    frequency_column: str = "frequency",
    source_name: str = SOURCE_NAME,
    license_text: str = "See TWOSIDES distribution terms",
) -> tuple[list[DrugSideEffectRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_a_column, drug_b_column, side_effect_column))
    records: list[DrugSideEffectRecord] = []
    for row in read_rows(local_path):
        pair = normalize_pair(row.get(drug_a_column), row.get(drug_b_column), "drugbank")
        if pair is None:
            continue
        side_effect = (row.get(side_effect_column) or "").strip()
        if not side_effect:
            continue
        frequency = row.get(frequency_column)
        value = float(frequency) if frequency not in (None, "") else None
        for drug_id in pair:
            records.append(
                DrugSideEffectRecord(
                    drug_id=drug_id,
                    side_effect_id=side_effect,
                    relation="causes",
                    frequency=value,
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
