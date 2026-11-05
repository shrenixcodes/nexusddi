"""Local-file adapter for PubChem compound exports."""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import normalize_inchikey, normalize_pubchem_cid, resolve_canonical_drug_id
from preprocessing.schemas import DrugRecord, ProvenanceRecord
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "PubChem"


def load_pubchem_drugs(
    path: str | Path,
    *,
    cid_column: str = "cid",
    smiles_column: str = "smiles",
    name_column: str = "name",
    inchikey_column: str = "inchikey",
    inchi_column: str = "inchi",
    source_name: str = SOURCE_NAME,
    license_text: str = "Public domain / NCBI terms",
) -> tuple[list[DrugRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (cid_column,))
    records: list[DrugRecord] = []
    for row in read_rows(local_path):
        cid = normalize_pubchem_cid(row.get(cid_column))
        if cid is None:
            continue
        canonical_id = resolve_canonical_drug_id(
            inchikey=normalize_inchikey(row.get(inchikey_column)),
            pubchem_cid=cid,
        )
        if canonical_id is None:
            continue
        records.append(
            DrugRecord(
                canonical_id=canonical_id,
                name=row.get(name_column),
                smiles=row.get(smiles_column),
                inchikey=normalize_inchikey(row.get(inchikey_column)),
                inchi=row.get(inchi_column),
                pubchem_cid=cid,
                source=source_name,
                source_record_id=cid,
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="pubchem_cid",
        record_count=len(records),
    )

