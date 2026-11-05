"""Local-file adapter for SIDER side-effect exports."""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import normalize_drugbank_id
from preprocessing.schemas import DrugSideEffectRecord, ProvenanceRecord
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "SIDER"


def load_sider_side_effects(
    path: str | Path,
    *,
    drug_column: str = "drugbank_id",
    side_effect_column: str = "side_effect_id",
    meddra_column: str = "meddra_id",
    source_name: str = SOURCE_NAME,
    license_text: str = "See SIDER terms",
) -> tuple[list[DrugSideEffectRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_column, side_effect_column))
    records: list[DrugSideEffectRecord] = []
    for row in read_rows(local_path):
        drug_id = normalize_drugbank_id(row.get(drug_column))
        side_effect = (row.get(side_effect_column) or "").strip()
        if drug_id is None or not side_effect:
            continue
        records.append(
            DrugSideEffectRecord(
                drug_id=drug_id,
                side_effect_id=side_effect,
                relation="causes",
                source=source_name,
                metadata={"meddra_id": (row.get(meddra_column) or "").strip() or None},
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="drugbank",
        record_count=len(records),
    )

