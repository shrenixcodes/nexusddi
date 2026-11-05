"""Local-file adapter for authorized DrugBank exports.

This module reads user-provided files only. It does not download DrugBank data.
"""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import normalize_drugbank_id, resolve_canonical_drug_id
from preprocessing.ingestion import private_data_path
from preprocessing.schemas import DrugPathwayRecord, DrugRecord, DrugTargetRecord, ProvenanceRecord
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "DrugBank"


def load_drugbank_drugs(
    path: str | Path,
    *,
    data_root: str | Path,
    id_column: str = "drugbank_id",
    smiles_column: str = "smiles",
    name_column: str = "name",
    inchi_column: str = "inchi",
    inchikey_column: str = "inchikey",
    source_name: str = SOURCE_NAME,
    license_text: str = "Licensed access required",
) -> tuple[list[DrugRecord], ProvenanceRecord]:
    local_path = private_data_path(path, data_root)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (id_column,))
    records: list[DrugRecord] = []
    for row in read_rows(local_path):
        dbid = normalize_drugbank_id(row.get(id_column))
        if dbid is None:
            continue
        canonical = resolve_canonical_drug_id(
            inchikey=row.get(inchikey_column),
            drugbank_id=dbid,
        )
        if canonical is None:
            continue
        records.append(
            DrugRecord(
                canonical_id=canonical,
                name=row.get(name_column),
                smiles=row.get(smiles_column),
                inchi=row.get(inchi_column),
                inchikey=row.get(inchikey_column),
                drugbank_id=dbid,
                source=source_name,
                source_record_id=dbid,
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="drugbank",
        record_count=len(records),
    )


def load_drugbank_targets(
    path: str | Path,
    *,
    data_root: str | Path,
    drug_column: str = "drugbank_id",
    target_column: str = "target_id",
    relation_column: str = "relation",
    source_name: str = SOURCE_NAME,
    license_text: str = "Licensed access required",
) -> tuple[list[DrugTargetRecord], ProvenanceRecord]:
    local_path = private_data_path(path, data_root)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_column, target_column))
    records: list[DrugTargetRecord] = []
    for row in read_rows(local_path):
        dbid = normalize_drugbank_id(row.get(drug_column))
        target = (row.get(target_column) or "").strip()
        if dbid is None or not target:
            continue
        drug_id = resolve_canonical_drug_id(drugbank_id=dbid)
        if drug_id is None:
            continue
        records.append(
            DrugTargetRecord(
                drug_id=drug_id,
                target_id=target,
                relation=(row.get(relation_column) or "targets").strip(),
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


def load_drugbank_pathways(
    path: str | Path,
    *,
    data_root: str | Path,
    drug_column: str = "drugbank_id",
    pathway_column: str = "pathway_id",
    relation_column: str = "relation",
    source_name: str = SOURCE_NAME,
    license_text: str = "Licensed access required",
) -> tuple[list[DrugPathwayRecord], ProvenanceRecord]:
    local_path = private_data_path(path, data_root)
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_column, pathway_column))
    records: list[DrugPathwayRecord] = []
    for row in read_rows(local_path):
        dbid = normalize_drugbank_id(row.get(drug_column))
        pathway = (row.get(pathway_column) or "").strip()
        if dbid is None or not pathway:
            continue
        drug_id = resolve_canonical_drug_id(drugbank_id=dbid)
        if drug_id is None:
            continue
        records.append(
            DrugPathwayRecord(
                drug_id=drug_id,
                pathway_id=pathway,
                relation=(row.get(relation_column) or "associated_with").strip(),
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

