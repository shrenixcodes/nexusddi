"""Canonicalisation of drug and database identifiers."""
from __future__ import annotations

import re
from typing import Any

_DB_RE = re.compile(r"^(?:DB)?(\d{1,8})$", re.IGNORECASE)
_CHEMBL_RE = re.compile(r"^(?:CHEMBL)?(\d{1,12})$", re.IGNORECASE)
_CID_RE = re.compile(r"^\d{1,12}$")
_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_UNIPROT_RE = re.compile(r"^[A-NR-Z][0-9][A-Z0-9]{3}[0-9]$")
_ENSEMBL_GENE_RE = re.compile(r"^ENSG\d{11}$", re.IGNORECASE)
_MISSING = {"", "NA", "N/A", "NONE", "NULL", "NAN"}


def _normalized_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in _MISSING:
        return None
    return text


def normalize_drug_id(value: Any, scheme: str = "drugbank") -> str | None:
    """Return a stable identifier, or ``None`` for missing/malformed values."""
    scheme_name = (scheme or "").strip().lower()
    if scheme_name in {"drugbank", "db"}:
        return normalize_drugbank_id(value)
    if scheme_name in {"chembl"}:
        return normalize_chembl_id(value)
    if scheme_name in {"pubchem", "pubchem_cid", "cid"}:
        return normalize_pubchem_cid(value)
    if scheme_name in {"inchikey"}:
        return normalize_inchikey(value)
    return _normalized_text(value)


def normalize_drugbank_id(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    match = _DB_RE.fullmatch(text)
    return f"DB{int(match.group(1)):05d}" if match else None


def normalize_chembl_id(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    match = _CHEMBL_RE.fullmatch(text)
    return f"CHEMBL{int(match.group(1))}" if match else None


def normalize_pubchem_cid(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    return str(int(text)) if _CID_RE.fullmatch(text) else None


def normalize_inchikey(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    return text if _INCHIKEY_RE.fullmatch(text) else None


def normalize_gene_id(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    if _ENSEMBL_GENE_RE.fullmatch(text):
        return text
    return text if text.isalnum() else None


def normalize_protein_id(value: Any) -> str | None:
    text = _normalized_text(value)
    if text is None:
        return None
    return text if _UNIPROT_RE.fullmatch(text) else None


def resolve_canonical_drug_id(
    *,
    inchikey: Any = None,
    pubchem_cid: Any = None,
    chembl_id: Any = None,
    drugbank_id: Any = None,
) -> str | None:
    """Return canonical ID with deterministic priority across data sources."""
    normalized_inchikey = normalize_inchikey(inchikey)
    if normalized_inchikey is not None:
        return f"INCHIKEY:{normalized_inchikey}"
    normalized_cid = normalize_pubchem_cid(pubchem_cid)
    if normalized_cid is not None:
        return f"PUBCHEM:{normalized_cid}"
    normalized_chembl = normalize_chembl_id(chembl_id)
    if normalized_chembl is not None:
        return f"CHEMBL:{normalized_chembl}"
    normalized_drugbank = normalize_drugbank_id(drugbank_id)
    if normalized_drugbank is not None:
        return f"DRUGBANK:{normalized_drugbank}"
    return None


def normalize_pair(a: Any, b: Any, scheme: str = "drugbank") -> tuple[str, str] | None:
    left, right = normalize_drug_id(a, scheme), normalize_drug_id(b, scheme)
    if left is None or right is None or left == right:
        return None
    return tuple(sorted((left, right)))
