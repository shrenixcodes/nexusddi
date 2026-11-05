"""Local-file adapter for Open Targets exports."""
from __future__ import annotations

from pathlib import Path

from preprocessing.identifiers import normalize_gene_id, normalize_protein_id, resolve_canonical_drug_id
from preprocessing.schemas import DrugPathwayRecord, ProvenanceRecord, TargetRecord
from preprocessing.sources._tabular import provenance_from_file, read_rows, validate_columns

SOURCE_NAME = "Open Targets"


def load_open_targets_pathways(
    path: str | Path,
    *,
    drug_column: str = "drug_id",
    pathway_column: str = "pathway_id",
    relation_column: str = "relation",
    evidence_column: str = "evidence_score",
    source_name: str = SOURCE_NAME,
    license_text: str = "CC0",
) -> tuple[list[DrugPathwayRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (drug_column, pathway_column))
    records: list[DrugPathwayRecord] = []
    for row in read_rows(local_path):
        drug_id = resolve_canonical_drug_id(
            pubchem_cid=row.get(drug_column),
            chembl_id=row.get(drug_column),
            drugbank_id=row.get(drug_column),
        )
        pathway = (row.get(pathway_column) or "").strip()
        if drug_id is None or not pathway:
            continue
        evidence = row.get(evidence_column)
        records.append(
            DrugPathwayRecord(
                drug_id=drug_id,
                pathway_id=pathway,
                relation=(row.get(relation_column) or "associated_with").strip(),
                evidence_score=float(evidence) if evidence not in (None, "") else None,
                source=source_name,
            )
        )
    return records, provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="mixed",
        record_count=len(records),
    )


def load_open_targets_targets(
    path: str | Path,
    *,
    target_column: str = "target_id",
    gene_column: str = "gene_id",
    source_name: str = SOURCE_NAME,
    license_text: str = "CC0",
) -> tuple[list[TargetRecord], ProvenanceRecord]:
    local_path = Path(path).expanduser().resolve()
    if not local_path.is_file():
        raise FileNotFoundError(local_path)
    validate_columns(local_path, (target_column,))
    records: dict[str, TargetRecord] = {}
    for row in read_rows(local_path):
        uniprot = normalize_protein_id(row.get(target_column))
        gene = normalize_gene_id(row.get(gene_column))
        if uniprot is None and gene is None:
            continue
        canonical = f"UNIPROT:{uniprot}" if uniprot else f"GENE:{gene}"
        if canonical in records:
            continue
        records[canonical] = TargetRecord(
            canonical_id=canonical,
            gene_symbol=gene,
            uniprot_id=uniprot,
            source=source_name,
        )
    return list(records.values()), provenance_from_file(
        path=local_path,
        source_name=source_name,
        license_text=license_text,
        identifier_scheme="uniprot/ensembl",
        record_count=len(records),
    )

