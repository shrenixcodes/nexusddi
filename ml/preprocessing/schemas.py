"""Canonical preprocessing schemas shared across data sources."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SEVERITY_CLASSES = ("none", "mild", "moderate", "severe", "life_threatening")


def _require_text(value: str, field_name: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{field_name} must not be blank")
    return text


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    return text if text else None


def _require_probability(value: float | None, field_name: str) -> None:
    if value is None:
        return
    if not 0 <= value <= 1:
        raise ValueError(f"{field_name} must be in [0,1], got {value}")


@dataclass(frozen=True)
class DrugRecord:
    canonical_id: str
    name: str | None = None
    smiles: str | None = None
    inchikey: str | None = None
    inchi: str | None = None
    pubchem_cid: str | None = None
    chembl_id: str | None = None
    drugbank_id: str | None = None
    source: str = "unknown"
    source_record_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical_id", _require_text(self.canonical_id, "canonical_id"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        object.__setattr__(self, "name", _normalize_optional_text(self.name))
        object.__setattr__(self, "smiles", _normalize_optional_text(self.smiles))
        object.__setattr__(self, "inchikey", _normalize_optional_text(self.inchikey))
        object.__setattr__(self, "inchi", _normalize_optional_text(self.inchi))
        object.__setattr__(self, "pubchem_cid", _normalize_optional_text(self.pubchem_cid))
        object.__setattr__(self, "chembl_id", _normalize_optional_text(self.chembl_id))
        object.__setattr__(self, "drugbank_id", _normalize_optional_text(self.drugbank_id))
        object.__setattr__(self, "source_record_id", _normalize_optional_text(self.source_record_id))


@dataclass(frozen=True)
class TargetRecord:
    canonical_id: str
    name: str | None = None
    gene_symbol: str | None = None
    uniprot_id: str | None = None
    ensembl_id: str | None = None
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical_id", _require_text(self.canonical_id, "canonical_id"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))


@dataclass(frozen=True)
class PathwayRecord:
    canonical_id: str
    name: str | None = None
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical_id", _require_text(self.canonical_id, "canonical_id"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))


@dataclass(frozen=True)
class SideEffectRecord:
    canonical_id: str
    name: str | None = None
    meddra_id: str | None = None
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "canonical_id", _require_text(self.canonical_id, "canonical_id"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))


@dataclass(frozen=True)
class DrugTargetRecord:
    drug_id: str
    target_id: str
    relation: str
    evidence_score: float | None = None
    source: str = "unknown"
    source_record_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drug_id", _require_text(self.drug_id, "drug_id"))
        object.__setattr__(self, "target_id", _require_text(self.target_id, "target_id"))
        object.__setattr__(self, "relation", _require_text(self.relation, "relation"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        _require_probability(self.evidence_score, "evidence_score")


@dataclass(frozen=True)
class DrugPathwayRecord:
    drug_id: str
    pathway_id: str
    relation: str
    evidence_score: float | None = None
    source: str = "unknown"
    source_record_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drug_id", _require_text(self.drug_id, "drug_id"))
        object.__setattr__(self, "pathway_id", _require_text(self.pathway_id, "pathway_id"))
        object.__setattr__(self, "relation", _require_text(self.relation, "relation"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        _require_probability(self.evidence_score, "evidence_score")


@dataclass(frozen=True)
class DrugSideEffectRecord:
    drug_id: str
    side_effect_id: str
    relation: str
    frequency: float | None = None
    severity: str | None = None
    evidence_score: float | None = None
    source: str = "unknown"
    source_record_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drug_id", _require_text(self.drug_id, "drug_id"))
        object.__setattr__(self, "side_effect_id", _require_text(self.side_effect_id, "side_effect_id"))
        object.__setattr__(self, "relation", _require_text(self.relation, "relation"))
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        _require_probability(self.frequency, "frequency")
        _require_probability(self.evidence_score, "evidence_score")
        if self.severity is not None and self.severity not in SEVERITY_CLASSES:
            raise ValueError(f"severity must be one of {SEVERITY_CLASSES}, got {self.severity}")


@dataclass(frozen=True)
class InteractionRecord:
    drug_a: str
    drug_b: str
    label: int
    source: str
    evidence_type: str | None = None
    severity: str | None = None
    source_record_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "drug_a", _require_text(self.drug_a, "drug_a"))
        object.__setattr__(self, "drug_b", _require_text(self.drug_b, "drug_b"))
        if self.drug_a == self.drug_b:
            raise ValueError("drug_a and drug_b must differ")
        if self.label not in (0, 1):
            raise ValueError(f"label must be binary 0/1, got {self.label}")
        object.__setattr__(self, "source", _require_text(self.source, "source"))
        if self.severity is not None and self.severity not in SEVERITY_CLASSES:
            raise ValueError(f"severity must be one of {SEVERITY_CLASSES}, got {self.severity}")


@dataclass(frozen=True)
class ProvenanceRecord:
    source_name: str
    source_version: str | None = None
    source_url: str | None = None
    license: str = ""
    retrieved_at_utc: str = ""
    local_file: str | None = None
    sha256: str | None = None
    record_count: int = 0
    identifier_scheme: str = "unknown"
    filters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_name", _require_text(self.source_name, "source_name"))
        object.__setattr__(self, "license", _require_text(self.license, "license"))
        object.__setattr__(self, "identifier_scheme", _require_text(self.identifier_scheme, "identifier_scheme"))
        if self.record_count < 0:
            raise ValueError("record_count must be >= 0")