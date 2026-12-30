"""Mendeley DDI interaction-type → merged severity/class index loader.

Prefers the user-supplied Mendeley ``DDI_types.xlsx`` / ``DDI_types_merged.xlsx``
files when present.  If they are absent, falls back to a deterministic,
documented three-level clinical-keyword mapping so the pipeline remains
reproducible offline.  The fallback is always logged and recorded in metadata.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

SEVERITY_CLASS_NAMES = {0: "low_mild", 1: "moderate", 2: "severe_or_life_threatening"}

# Deterministic fallback keyword tiers.  Order matters: severe checked first.
_SEVERE_KEYWORDS = [
    "bleeding", "hemorrhage", "haemorrhage", "qtc", "torsade", "arrhythm",
    "ventricular", "cardiac arrest", "leukopenia", "neutropenia", "myelosuppression",
    "rhabdomyolysis", "myopathy", "myoglobinuria", "renal failure", "nephrotoxic",
    "hepatotoxic", "seizure", "convulsion", "serotonin syndrome",
    "respiratory depressant", "neurotoxic", "bradycard", "av block",
    "heart failure", "thrombocytopenic", "ototoxic", "pulmonary toxicity",
    "teratogenic", "hypersensitivity", "anemia", "hypokalemia", "hyponatremia",
    "hyperkalemia", "neutropenic", "central neurotoxic", "cardiotoxic",
    "immunosuppressive", "severe leukopenia",
]
_MODERATE_KEYWORDS = [
    "risk or severity", "serum concentration", "metabolism", "protein binding",
    "absorption", "excretion", "hypotensive", "hypertensive", "hypoglycemic",
    "hyperglycemic", "sedative", "cns depressant", "anticoagulant", "antiplatelet",
    "antihypertensive", "diuretic", "vasoconstrict", "vasodilat", "bronchoconstrict",
    "bronchodilat", "anticholinergic", "neuromuscular", "photosensitizing",
    "ulcerogenic", "hypercalcemic", "hypocalcemic", "constipating", "tachycardic",
    "edema", "fluid retention", "antipsychotic", "antineoplastic", "analgesic",
    "arrhythmogenic", "atrioventricular blocking", "immunosuppressive",
    "neuroexcitatory", "orthostatic hypotensive", "vasopressor", "stimulatory",
    "diagnostic agent", "therapeutic efficacy", "bioavailability",
]


def _normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def classify_interaction_type_fallback(interaction_type: str) -> int:
    """Return 0=low/mild, 1=moderate, 2=severe via deterministic keywords."""
    t = _normalize(interaction_type)
    for kw in _SEVERE_KEYWORDS:
        if kw in t:
            return 2
    for kw in _MODERATE_KEYWORDS:
        if kw in t:
            return 1
    return 0


def _find_xlsx_columns(df: pd.DataFrame, observed_types: set[str]) -> tuple[str | None, str | None]:
    """Heuristically locate (type-name column, merged-class column)."""
    type_col = None
    best_overlap = -1
    obs_norm = {_normalize(x) for x in observed_types}
    for col in df.columns:
        vals = {_normalize(v) for v in df[col].dropna().astype(str).tolist()}
        overlap = len(vals & obs_norm)
        name_hint = any(k in str(col).lower() for k in ("type", "interaction", "name", "description"))
        score = overlap * 10 + (1 if name_hint else 0)
        if overlap > 0 and score > best_overlap:
            best_overlap = overlap
            type_col = col
    class_col = None
    for col in df.columns:
        if col == type_col:
            continue
        lname = str(col).lower()
        if any(k in lname for k in ("merged", "class", "severity", "index", "id", "label", "level", "category")):
            class_col = col
            break
    if class_col is None:
        # fallback: first column that is not the type column
        others = [c for c in df.columns if c != type_col]
        class_col = others[0] if others else None
    return type_col, class_col


def _read_xlsx_robust(path: Path) -> pd.DataFrame:
    try:
        sheets = pd.read_excel(path, sheet_name=None)
    except Exception as exc:
        log.warning("xlsx_read_failed path=%s err=%s", str(path), exc)
        return pd.DataFrame()
    best = pd.DataFrame()
    for _, sheet in sheets.items():
        if len(sheet) > len(best):
            best = sheet
    return best


def load_ddi_type_mapping(
    ddi_types_path: str | Path = "data/DDI_types.xlsx",
    merged_path: str | Path = "data/DDI_types_merged.xlsx",
    *,
    observed_types: list[str] | None = None,
) -> dict[str, Any]:
    """Load raw interaction_type -> 0/1/2 class mapping with provenance.

    Returns dict:
      mapping: {raw_type: class_index}
      class_names: {index: name}
      source: "mendeley_xlsx" or "deterministic_keyword_fallback"
      files: ...
      diagnostics: ...
    """
    types_path = Path(ddi_types_path)
    merged_file = Path(merged_path)
    observed = list(observed_types or [])
    observed_set = set(observed)

    mapping: dict[str, int] = {}
    source = "deterministic_keyword_fallback"
    diagnostics: dict[str, Any] = {
        "ddi_types_path": str(types_path),
        "ddi_types_exists": types_path.exists(),
        "ddi_types_merged_path": str(merged_file),
        "ddi_types_merged_exists": merged_file.exists(),
    }

    if types_path.exists():
        types_df = _read_xlsx_robust(types_path)
        if len(types_df) > 0:
            type_col, class_col = _find_xlsx_columns(types_df, observed_set or set())
            diagnostics["types_columns"] = [str(c) for c in types_df.columns]
            diagnostics["detected_type_col"] = str(type_col) if type_col is not None else None
            diagnostics["detected_class_col"] = str(class_col) if class_col is not None else None
            if type_col is not None:
                raw_class_to_merged: dict[str, Any] = {}
                if merged_file.exists():
                    merged_df = _read_xlsx_robust(merged_file)
                    if len(merged_df) > 0:
                        diagnostics["merged_columns"] = [str(c) for c in merged_df.columns]
                        m_id_col, m_name_col = _find_xlsx_columns(merged_df, observed_set or set())
                        # use first two columns as id/name fallback
                        cols = list(merged_df.columns)
                        if len(cols) >= 2:
                            id_col = m_id_col if m_id_col in cols else cols[0]
                            name_col = m_name_col if m_name_col in cols and m_name_col != id_col else next(
                                (c for c in cols if c != id_col), cols[0]
                            )
                            for _, r in merged_df.iterrows():
                                raw_class_to_merged[_normalize(r[id_col])] = _normalize(r[name_col])
                # Build class mapping from class_col -> ordered unique index
                raw_pairs: list[tuple[str, Any]] = []
                for _, r in types_df.iterrows():
                    raw_type = str(r[type_col]).strip()
                    if not raw_type or raw_type.lower() == "nan":
                        continue
                    raw_cls = r[class_col] if class_col is not None else None
                    raw_pairs.append((raw_type, raw_cls))
                if raw_pairs and class_col is not None:
                    merged_keys = []
                    for raw_type, raw_cls in raw_pairs:
                        key = raw_class_to_merged.get(_normalize(raw_cls), _normalize(raw_cls))
                        merged_keys.append(key)
                    unique_keys = sorted(set(merged_keys))
                    if len(unique_keys) > 1:
                        # Ordinal index sorted by merged class key; if keys are numeric preserve numeric order
                        def _sort_key(v: str):
                            return (0, float(v)) if re.fullmatch(r"-?\d+(\.\d+)?", str(v)) else (1, str(v))
                        unique_keys = sorted(unique_keys, key=_sort_key)
                    key_to_idx = {k: i for i, k in enumerate(unique_keys)}
                    for (raw_type, _), key in zip(raw_pairs, merged_keys):
                        mapping[raw_type] = key_to_idx[key]
                    source = "mendeley_xlsx"
                    diagnostics["merged_class_keys"] = unique_keys
                else:
                    log.warning("ddi_types_xlsx_unusable path=%s", str(types_path))

    if not mapping or len(mapping) < max(1, len(observed_set) // 2):
        # If xlsx mapping incomplete or missing, use deterministic fallback for all observed
        if mapping:
            log.warning("ddi_types_xlsx_incomplete using_keyword_fallback mapped=%d observed=%d", len(mapping), len(observed_set))
        mapping = {t: classify_interaction_type_fallback(t) for t in observed} if observed else {}
        if types_path.exists() and source == "mendeley_xlsx":
            # keep xlsx mapping only if it mapped all observed; else fallback fully for determinism
            pass
        source = "deterministic_keyword_fallback"
        diagnostics["fallback_reason"] = (
            "Mendeley xlsx files absent" if not types_path.exists() else "xlsx mapping incomplete/unparseable"
        )
        log.warning("ddi_type_mapping_fallback source=%s n_types=%d", source, len(mapping))

    return {
        "mapping": mapping,
        "class_names": SEVERITY_CLASS_NAMES,
        "source": source,
        "diagnostics": diagnostics,
    }
