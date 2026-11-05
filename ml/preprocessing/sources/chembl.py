"""Local-file adapter for ChEMBL exports."""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import (
    normalize_chembl_id,
    normalize_gene_id,
    normalize_protein_id,
    resolve_canonical_drug_id,
)
from preprocessing.schemas import DrugRecord, DrugTargetRecord, ProvenanceRecord, TargetRecord
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "ChEMBL"


def load_chembl_drugs(
    path: str | Path,
    *,
    chembl_id_column: str = "chembl_id",
    name_column: str = "name",
    smiles_column: str = "smiles",
    inchikey_column: str = "inchikey",
    source_name: str = SOURCE_NAME,
    license_text: str = "CC BY-SA",
) -> tuple[list[DrugRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (chembl_id_column,))
    records: list[DrugRecord] = []
    for row in read_rows(local_path):
        chembl_id = normalize_chembl_id(row.get(chembl_id_column))
        if chembl_id is None:
            continue
        canonical = resolve_canonical_drug_id(
            inchikey=row.get(inchikey_column),
            chembl_id=chembl_id,
        )
        if canonical is None:
            continue
        records.append(
            DrugRecord(
                canonical_id=canonical,
                name=row.get(name_column),
                smiles=row.get(smiles_column),
                inchikey=row.get(inchikey_column),
                chembl_id=chembl_id,
                source=source_name,
                source_record_id=chembl_id,
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="chembl_id",
        record_count=len(records),
    )


def load_chembl_drug_targets(
    path: str | Path,
    *,
    drug_column: str = "drug_chembl_id",
    target_column: str = "target_uniprot_id",
    gene_column: str = "target_gene_symbol",
    relation_column: str = "relation",
    source_name: str = SOURCE_NAME,
    license_text: str = "CC BY-SA",
) -> tuple[list[DrugTargetRecord], list[TargetRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_column, target_column))
    relations: list[DrugTargetRecord] = []
    targets: dict[str, TargetRecord] = {}
    for row in read_rows(local_path):
        chembl_id = normalize_chembl_id(row.get(drug_column))
        if chembl_id is None:
            continue
        target_uniprot = normalize_protein_id(row.get(target_column))
        if target_uniprot is None:
            continue
        drug_canonical = resolve_canonical_drug_id(chembl_id=chembl_id)
        if drug_canonical is None:
            continue
        relation = (row.get(relation_column) or "targets").strip() or "targets"
        relations.append(
            DrugTargetRecord(
                drug_id=drug_canonical,
                target_id=f"UNIPROT:{target_uniprot}",
                relation=relation,
                source=source_name,
            )
        )
        target_id = f"UNIPROT:{target_uniprot}"
        if target_id not in targets:
            targets[target_id] = TargetRecord(
                canonical_id=target_id,
                name=row.get(gene_column),
                gene_symbol=normalize_gene_id(row.get(gene_column)),
                uniprot_id=target_uniprot,
                source=source_name,
            )
    return relations, list(targets.values()), provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="chembl_id/uniprot",
        record_count=len(relations),
    )

