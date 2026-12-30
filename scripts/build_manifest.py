"""Build the provenance manifest (data_manifest.json) and dataset_card.md.

Collects exact file hashes, row/edge counts, DrugBank snapshot dates, source
license notes, overlap/dedup statistics, split protocols, calibration/shift audit
results and the 3-way ablation summary.  Never fabricates values: missing
artifacts are recorded with ``exists: false`` and a warning.

Usage:
    python scripts/build_manifest.py --config configs/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from utils.logging_utils import add_logging_args, log_event, setup_logging

DEFAULTS = {
    "multisource_dir": str(ROOT / "data" / "processed" / "multisource"),
    "structure_cache_dir": str(ROOT / "data" / "structure_cache"),
    "biosnap_processed_dir": str(ROOT / "data" / "processed"),
    "splits_dir": str(ROOT / "data" / "splits"),
    "audit_dir": str(ROOT / "results" / "shift_audit"),
    "ablations_dir": str(ROOT / "results" / "ablations"),
    "checkpoint_dir": str(ROOT / "checkpoints"),
    "data_dir": str(ROOT / "data"),
    "output_manifest": str(ROOT / "data_manifest.json"),
    "output_card": str(ROOT / "dataset_card.md"),
    "hash_raw_sources": True,
    "row_count_raw_sources": True,
}

RAW_SOURCES = [
    ("mendeley_ddi_csv", "DDI_data (1).csv", "Mendeley Data DDI interactions snapshot used by this repository"),
    ("drugbank_drugs_dedup_csv", "drugbank_drugs_dedup.csv", "DrugBank drug metadata (deduplicated snapshot shipped in data/)"),
    ("drugbank_edges_csv", "drugbank_edges_from_clean.csv", "DrugBank DDI edge extract (shipped snapshot)"),
    ("drugbank_clean_csv", "drugbank_clean.csv", "DrugBank clean snapshot"),
    ("external_blind_csv", "external_ddi.csv", "External blind DDI evaluation table"),
]

LICENSES = {
    "repo_snapshot_license_status": "unspecified_in_repo_snapshot",
    "license_file_present": False,
    "note": (
        "No LICENSE file or per-source license terms are present in this repository snapshot. "
        "Terms below are intentionally recorded as unspecified_in_repo_snapshot rather than invented; "
        "consult upstream dataset/provider terms before redistribution."
    ),
    "sources": {
        "BioSNAP": {
            "license_in_repo_snapshot": "unspecified_in_repo_snapshot",
            "usage": "BioSNAP DDI benchmark pairs, effect counts (severity bins) and KG, preprocessed in data/processed/.",
        },
        "Mendeley_DDI": {
            "license_in_repo_snapshot": "unspecified_in_repo_snapshot",
            "usage": "Interaction type/source table; severity labels derived via DDI_types.xlsx mapping when present, else deterministic keyword fallback.",
        },
        "DrugBank": {
            "license_in_repo_snapshot": "unspecified_in_repo_snapshot",
            "usage": "Drug metadata, targets/enzymes and binary DDI edge extract shipped in data/.",
        },
        "External_Blind_DDI": {
            "license_in_repo_snapshot": "unspecified_in_repo_snapshot",
            "usage": "Held-out blind evaluation pairs (SMILES_a, SMILES_b, label).",
        },
        "PubChem": {
            "license_in_repo_snapshot": "not_bundled_provider_terms_apply",
            "usage": "Optional cached structure lookup (structure_cache.parquet provenance); requires consulting PubChem terms.",
        },
        "ChEMBL": {
            "license_in_repo_snapshot": "not_bundled_provider_terms_apply",
            "usage": "Optional cached structure lookup (structure_cache.parquet provenance); requires consulting ChEMBL terms.",
        },
        "RDKit": {
            "license_in_repo_snapshot": "not_bundled_software_license",
            "usage": "Local canonicalization, fingerprints, descriptor and graph featurization tool; see installed package license.",
        },
    },
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build NEXUSDDI provenance manifest and dataset card.")
    p.add_argument("--config", type=Path, default=None)
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, action="store_true", default=None)
        else:
            p.add_argument(flag, type=Path if k.startswith(("multisource", "structure", "biosnap", "splits", "audit", "ablations", "checkpoint", "data_", "output")) else str, default=None)
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config is not None:
        loaded = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in loaded.items() if k in DEFAULTS})
    for k in DEFAULTS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return args, cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(path)


def _csv_row_count(path: Path) -> int | None:
    try:
        with path.open("rb") as f:
            n = sum(1 for _ in f)
        return max(0, n - 1)
    except Exception:
        return None


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _add_file(
    artifacts: list[dict[str, Any]],
    *,
    category: str,
    path: Path,
    label: str,
    compute_hash: bool = True,
    compute_rows: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "category": category,
        "label": label,
        "path": _rel(path),
        "exists": bool(path.exists()),
    }
    if path.exists() and path.is_file():
        rec["bytes"] = int(path.stat().st_size)
        if compute_hash:
            rec["sha256"] = sha256_file(path)
        if compute_rows:
            suffix = path.suffix.lower()
            if suffix == ".parquet":
                try:
                    import pyarrow.parquet as pq

                    rec["rows"] = int(pq.ParquetFile(path).metadata.num_rows)
                except Exception:
                    try:
                        rec["rows"] = int(len(pd.read_parquet(path, columns=[pd.read_parquet(path).columns[0]])))
                    except Exception:
                        rec["rows"] = None
            elif suffix == ".csv":
                rec["rows"] = _csv_row_count(path)
            elif suffix == ".npz":
                try:
                    with np.load(path) as npz:
                        rec["arrays"] = {k: list(npz[k].shape) for k in npz.files}
                except Exception:
                    pass
    artifacts.append(rec)
    return rec


def _safe(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def build_manifest(cfg: dict[str, Any], logger) -> dict[str, Any]:
    t0 = time.time()
    ms_dir = Path(cfg["multisource_dir"])
    sc_dir = Path(cfg["structure_cache_dir"])
    bio_dir = Path(cfg["biosnap_processed_dir"])
    splits_dir = Path(cfg["splits_dir"])
    audit_dir = Path(cfg["audit_dir"])
    abl_dir = Path(cfg["ablations_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    data_dir = Path(cfg["data_dir"])

    warnings: list[str] = []
    artifacts: list[dict[str, Any]] = []

    # ---- raw/source files ---------------------------------------------------
    raw_entries = []
    for key, fname, desc in RAW_SOURCES:
        path = data_dir / fname
        rec = _add_file(
            artifacts,
            category="source",
            path=path,
            label=desc,
            compute_hash=bool(cfg.get("hash_raw_sources", True)),
            compute_rows=bool(cfg.get("row_count_raw_sources", True)),
        )
        rec["source_key"] = key
        raw_entries.append(rec)
        if not rec["exists"]:
            warnings.append(f"Source file missing: {_rel(path)}")
    # Optional local SMILES cache used as a fallback provider
    local_smiles = ROOT / ".venv-2" / "Lib" / "site-packages" / "numpy" / "random" / "tests" / "data" / "drug_smiles.csv"
    if local_smiles.exists():
        _add_file(artifacts, category="auxiliary", path=local_smiles, label="Optional local SMILES provider fallback cache", compute_hash=True, compute_rows=True)

    # ---- preprocessed BioSNAP base -----------------------------------------
    for fname, label in [
        ("drug_graphs.pt", "BioSNAP molecular graphs"),
        ("kg.pt", "BioSNAP knowledge graph"),
        ("pairs.pt", "BioSNAP DDI pairs/effect counts/cold split"),
    ]:
        p = bio_dir / fname
        rec = _add_file(artifacts, category="biosnap_processed", path=p, label=label, compute_hash=True, compute_rows=False)
        if not rec["exists"]:
            warnings.append(f"Expected processed BioSNAP artifact missing: {_rel(p)}")

    # ---- structure cache ----------------------------------------------------
    for fname, label in [
        ("structure_cache.parquet", "DrugBank-edge drug structure resolution provenance table"),
        ("structure_features.npz", "RDKit-validated 2,223-d chemical feature layer"),
        ("coverage_summary.json", "Structure coverage summary"),
        ("tanimoto_matrix.npy", "Pairwise Morgan-r2 Tanimoto matrix for cached drugs"),
    ]:
        p = sc_dir / fname
        rec = _add_file(
            artifacts,
            category="structure_cache",
            path=p,
            label=label,
            compute_hash=True,
            compute_rows=fname in ("structure_cache.parquet",),
        )
        if not rec["exists"]:
            warnings.append(f"Structure cache artifact missing: {_rel(p)}")

    coverage_summary = _read_json(sc_dir / "coverage_summary.json") or {}
    structure_cache_df = None
    pq_path = sc_dir / "structure_cache.parquet"
    if pq_path.exists():
        try:
            structure_cache_df = pd.read_parquet(pq_path)
        except Exception as exc:
            warnings.append(f"Could not read structure_cache.parquet: {exc}")

    # Structure coverage computed directly from parquet as a fallback/check.
    structure_computed: dict[str, Any] = {}
    if structure_cache_df is not None:
        n_total = int(len(structure_cache_df))
        has = structure_cache_df["has_smiles"].astype(bool) if "has_smiles" in structure_cache_df else pd.Series(False, index=structure_cache_df.index)
        structure_computed = {
            "n_drugs": n_total,
            "n_with_smiles": int(has.sum()),
            "n_missing": int((~has).sum()),
            "coverage_fraction": float(has.mean()) if n_total else 0.0,
            "source_counts": {
                str(k): int(v)
                for k, v in structure_cache_df.get("structure_source", pd.Series(dtype=str)).fillna("unknown").value_counts().items()
            },
        }

    # ---- multisource processed artifacts -----------------------------------
    for fname, label, rows in [
        ("drugs.parquet", "Unified drug table with structure provenance and source membership", True),
        ("edges_unified.parquet", "Canonical undirected unified edge table with severity mask", True),
        ("edges_long.parquet", "Long-format source edge table before aggregation", True),
        ("blind_pairs.parquet", "External blind pairs mapped to unified indices and canonical SMILES", True),
        ("drug_id_aliases.parquet", "DrugBank/BioSNAP ID to unified index alias map", True),
        ("summary.json", "Multi-source assembly summary, overlap and dedup statistics", False),
        ("kg_unified.pt", "Unified KG including DrugBank target/enzyme relations", False),
    ]:
        p = ms_dir / fname
        rec = _add_file(artifacts, category="multisource", path=p, label=label, compute_hash=True, compute_rows=rows)
        if not rec["exists"]:
            warnings.append(f"Multi-source artifact missing: {_rel(p)}")
    ms_summary = _read_json(ms_dir / "summary.json") or {}

    # ---- splits -------------------------------------------------------------
    if splits_dir.exists():
        for p in sorted(splits_dir.glob("*.parquet")):
            _add_file(artifacts, category="splits", path=p, label=f"Split/eval manifest {p.name}", compute_hash=True, compute_rows=True)
        p = splits_dir / "split_manifests.json"
        _add_file(artifacts, category="splits", path=p, label="Split protocol manifest", compute_hash=True, compute_rows=False)
    else:
        warnings.append(f"Splits directory missing: {_rel(splits_dir)}")
    split_manifests = _read_json(splits_dir / "split_manifests.json") or {}

    # ---- audit artifacts ----------------------------------------------------
    audit_outputs = {}
    for fname, label in [
        ("overlap_report.json", "Exact pair/drug overlap and dedup report"),
        ("distribution_shift.json", "Degree / missingness / structure coverage distribution-shift report"),
        ("domain_classifier.json", "Drug- and pair-level domain-shift classifiers"),
        ("frozen_eval_and_calibration.json", "Frozen model evaluation and threshold calibration audit"),
        ("audit_summary.json", "Shift/split audit run summary"),
        ("audit.log", "Full shift/split audit structured log"),
    ]:
        p = audit_dir / fname
        rec = _add_file(artifacts, category="audit", path=p, label=label, compute_hash=True, compute_rows=False)
        if not rec["exists"]:
            warnings.append(f"Audit artifact missing: {_rel(p)}")
        audit_outputs[fname] = _read_json(p)
    overlap_report = audit_outputs.get("overlap_report.json") or {}
    distribution_shift = audit_outputs.get("distribution_shift.json") or {}
    domain_classifier = audit_outputs.get("domain_classifier.json") or {}
    frozen_eval = audit_outputs.get("frozen_eval_and_calibration.json") or {}

    # ---- ablations ----------------------------------------------------------
    p = abl_dir / "ablation_results.json"
    rec = _add_file(artifacts, category="ablations", path=p, label="3-way ablation results JSON", compute_hash=True, compute_rows=False)
    if not rec["exists"]:
        warnings.append(f"Ablation results missing: {_rel(p)}")
    for fname in ["ablation_summary.json", "ablation_summary.csv", "run_ablations.log"]:
        pp = abl_dir / fname
        if pp.exists():
            _add_file(artifacts, category="ablations", path=pp, label=f"Ablation output {fname}", compute_hash=True, compute_rows=False)
    for p in sorted(abl_dir.glob("config_*.json")):
        _add_file(artifacts, category="ablations", path=p, label=f"Ablation variant config {p.name}", compute_hash=True)
    ablation_results = _read_json(abl_dir / "ablation_results.json") or {}
    ablation_summary_json = _read_json(abl_dir / "ablation_summary.json") or {}
    for p in sorted(ckpt_dir.glob("ablation_*.pt")):
        _add_file(artifacts, category="ablations_checkpoint", path=p, label=f"Ablation checkpoint {p.name}", compute_hash=True)
    # Existing frozen checkpoints referenced by audit/protocols
    for p in [ckpt_dir / "model.pt", ckpt_dir / "model_mixed_crossdb.pt"]:
        if p.exists():
            _add_file(artifacts, category="checkpoint", path=p, label=f"Frozen checkpoint {p.name}", compute_hash=True)
    for p in sorted((ROOT / "results" / "sir_review_suite").glob("cross_db_blind_probs.npz")):
        _add_file(artifacts, category="audit_input", path=p, label="Saved blind probabilities from frozen model", compute_hash=True)

    # ---- DrugBank snapshot dates/types -------------------------------------
    db_snapshot: dict[str, Any] = {}
    db_meta_path = data_dir / "drugbank_drugs_dedup.csv"
    if db_meta_path.exists():
        try:
            cols = ["drugbank-id", "type", "created", "updated", "targets", "enzymes"]
            use = [c for c in cols if c in pd.read_csv(db_meta_path, nrows=0).columns]
            dbm = pd.read_csv(db_meta_path, usecols=use, dtype=str)
            dbm["drugbank_id"] = dbm["drugbank-id"].astype(str).str.strip()
            n_rows = len(dbm)
            n_unique = int(dbm["drugbank_id"].nunique())
            created = pd.to_datetime(dbm.get("created"), errors="coerce", utc=False)
            updated = pd.to_datetime(dbm.get("updated"), errors="coerce", utc=False)
            targets_nonnull = dbm["targets"].notna().sum() if "targets" in dbm else 0
            enzymes_nonnull = dbm["enzymes"].notna().sum() if "enzymes" in dbm else 0
            db_snapshot = {
                "file": _rel(db_meta_path),
                "n_rows": int(n_rows),
                "n_unique_drugbank_ids": n_unique,
                "duplicate_id_rows": int(n_rows - n_unique),
                "created_min": created.min().strftime("%Y-%m-%d") if created.notna().any() else None,
                "created_max": created.max().strftime("%Y-%m-%d") if created.notna().any() else None,
                "updated_min": updated.min().strftime("%Y-%m-%d") if updated.notna().any() else None,
                "updated_max": updated.max().strftime("%Y-%m-%d") if updated.notna().any() else None,
                "type_counts": {str(k): int(v) for k, v in dbm["type"].fillna("unknown").value_counts().items()},
                "targets_nonnull_count": int(targets_nonnull),
                "targets_nonnull_rate": float(targets_nonnull / n_rows) if n_rows else None,
                "enzymes_nonnull_count": int(enzymes_nonnull),
                "enzymes_nonnull_rate": float(enzymes_nonnull / n_rows) if n_rows else None,
            }
        except Exception as exc:
            warnings.append(f"Could not compute DrugBank snapshot metadata: {exc}")

    # ---- compact result summaries ------------------------------------------
    counts = ms_summary.get("counts", {})
    checksum_complete = all(a["exists"] and a.get("sha256") for a in artifacts if a["exists"])
    dataset_counts = {
        "unified_drugs": counts.get("n_unified_drugs"),
        "unified_edges": counts.get("n_unified_edges"),
        "unified_positive_edges": counts.get("unified_positive_edges"),
        "unified_negative_edges": counts.get("unified_negative_edges"),
        "unified_severity_masked_edges": counts.get("unified_severity_masked_edges"),
        "unified_severity_class_counts": counts.get("unified_severity_class_counts"),
        "unified_drugs_with_smiles": counts.get("unified_drugs_with_smiles"),
        "unified_drugs_missing_smiles": counts.get("unified_drugs_missing_smiles"),
        "unified_structure_source_counts": counts.get("unified_structure_source_counts"),
        "long_edge_rows": counts.get("long_edge_rows"),
        "long_edge_source_counts": counts.get("long_edge_source_counts"),
        "blind_rows": counts.get("blind_rows"),
        "blind_both_unified_mapped_rows": counts.get("blind_both_unified_mapped_rows"),
        "drug_membership_counts": ms_summary.get("drug_membership_counts"),
        "kg": ms_summary.get("kg"),
    }

    ablation_variants_out: dict[str, Any] = {}
    for vname, vres in (ablation_results.get("variants") or {}).items():
        ablation_variants_out[vname] = {
            "best_epoch": vres.get("best_epoch"),
            "best_val_cold_auroc": vres.get("best_val_cold_auroc"),
            "best_val_threshold": vres.get("best_val_threshold"),
            "use_missing_modality": _safe(vres, "config", "use_missing_modality"),
            "has_smiles_gating": _safe(vres, "config", "has_smiles_gating"),
            "add_reverse_edges": _safe(vres, "config", "add_reverse_edges"),
            "protocol": vres.get("train_protocol"),
            "checkpoint": vres.get("checkpoint"),
            "checkpoint_sha256": vres.get("checkpoint_sha256"),
            "metrics": {
                k: {
                    "n": v.get("n"),
                    "auroc_at_0.36": _safe(v, "metrics_at_0.36", "auroc"),
                    "auprc_at_0.36": _safe(v, "metrics_at_0.36", "auprc"),
                    "f1_at_0.36": _safe(v, "metrics_at_0.36", "f1"),
                    "precision_at_0.36": _safe(v, "metrics_at_0.36", "precision"),
                    "recall_at_0.36": _safe(v, "metrics_at_0.36", "recall"),
                    "auroc_bootstrap_ci": _safe(v, "bootstrap_ci_at_0.36", "auroc"),
                    "f1_bootstrap_ci": _safe(v, "bootstrap_ci_at_0.36", "f1"),
                    "val_tuned_threshold": _safe(v, "thresholds", "val_tuned_best_f1"),
                    "auroc_at_val_tuned_threshold": _safe(v, "metrics_at_val_tuned_threshold", "auroc"),
                    "f1_at_val_tuned_threshold": _safe(v, "metrics_at_val_tuned_threshold", "f1"),
                    "severity_exploratory": v.get("severity_on_biosnap_positive_test_rows"),
                    "status": v.get("status"),
                }
                for k, v in (vres.get("metrics") or {}).items()
            },
        }

    manifest = {
        "schema_version": "1.0",
        "project": "NEXUSDDI",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "config": {
            k: (v if isinstance(v, (bool, int, float)) or v is None else str(v))
            for k, v in cfg.items()
        },
        "source_snapshots": raw_entries,
        "drugbank_snapshot": db_snapshot,
        "licenses": LICENSES,
        "structure_resolution": {
            "policy": (
                "DrugBank-edge drugs resolved via deterministic drugbank-id -> cas-number -> name cascade "
                "with cached PubChem/ChEMBL lookups plus optional local SMILES fallback; every resolved SMILES "
                "is RDKit-validated. Missing structures emit has_smiles=false and structure_source provenance and "
                "are routed through a learned missing-modality token + mask (never dropped or fabricated)."
            ),
            "coverage_summary_file": coverage_summary,
            "computed_from_parquet": structure_computed,
            "required_provenance_columns": [
                "drugbank_id", "source", "query_key", "inchikey", "canonical_smiles", "fetch_timestamp"
            ],
        },
        "dataset_counts": dataset_counts,
        "identity_bridge": ms_summary.get("identity_bridge", {}),
        "overlap_and_dedup": {
            "unified_conflicts": _safe(ms_summary, "dedup_and_filter_stats", "unified_edge_conflicts", default={}),
            "dedup_and_filter": ms_summary.get("dedup_and_filter_stats", {}),
            "pair_overlap_canonical_smiles": _safe(ms_summary, "overlap", "pairs_canonical_smiles", default={}),
            "pair_overlap_unified_index": _safe(ms_summary, "overlap", "pairs_unified_index", default={}),
            "drug_overlap": _safe(ms_summary, "overlap", "drugs", default={}),
            "blind_stats": ms_summary.get("blind_stats", {}),
            "blind_label_agreement": _safe(overlap_report, "blind_label_agreement", default={}),
        },
        "splits": {
            "manifest_file": _rel(splits_dir / "split_manifests.json"),
            "protocols": split_manifests.get("splits", {}),
        },
        "shift_audit": {
            "overlap_report": overlap_report,
            "distribution_shift": distribution_shift,
            "domain_classifier": domain_classifier,
            "frozen_eval_and_calibration": frozen_eval,
        },
        "ablation": {
            "results_file": _rel(abl_dir / "ablation_results.json"),
            "config": ablation_results.get("config"),
            "feature_cache_meta": ablation_results.get("feature_cache_meta"),
            "ablation_data_stats": ablation_results.get("ablation_data_stats"),
            "variants": ablation_variants_out,
            "summary_rows": ablation_summary_json.get("rows"),
        },
        "artifacts": {
            "n_files_recorded": len(artifacts),
            "n_existing": sum(1 for a in artifacts if a["exists"]),
            "all_existing_hashed": checksum_complete,
            "files": artifacts,
        },
        "warnings": warnings,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    return manifest


def _fmt_list(items: list[Any], limit: int = 12) -> str:
    if not items:
        return "_(none recorded)_"
    shown = items[:limit]
    txt = ", ".join(str(x) for x in shown)
    if len(items) > limit:
        txt += f", … ({len(items) - limit} more)"
    return txt


def render_dataset_card(manifest: dict[str, Any]) -> str:
    counts = manifest.get("dataset_counts", {})
    db = manifest.get("drugbank_snapshot", {})
    struct = manifest.get("structure_resolution", {})
    cov = struct.get("coverage_summary_file") or struct.get("computed_from_parquet") or {}
    ov = manifest.get("overlap_and_dedup", {})
    audit = manifest.get("shift_audit", {})
    ablation = manifest.get("ablation", {})
    artifacts = manifest.get("artifacts", {}).get("files", [])

    lines: list[str] = []
    lines.append("# NEXUSDDI Dataset Card")
    lines.append("")
    lines.append(f"Generated: `{manifest.get('generated_at')}`")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(
        "NEXUSDDI combines BioSNAP, Mendeley DDI, DrugBank DDI/metadata and an external blind DDI table "
        "for multi-source drug-drug interaction (DDI) modeling with structure-aware features, an explicit "
        "missing-structure modality path, severity supervision restricted to real labels, and shift/split/calibration auditing."
    )
    lines.append("")
    lines.append("## Composition")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---|")
    for key in [
        "unified_drugs",
        "unified_edges",
        "unified_positive_edges",
        "unified_negative_edges",
        "unified_severity_masked_edges",
        "unified_drugs_with_smiles",
        "unified_drugs_missing_smiles",
        "long_edge_rows",
        "blind_rows",
        "blind_both_unified_mapped_rows",
    ]:
        lines.append(f"| `{key}` | {counts.get(key)} |")
    lines.append("")
    lines.append("Severity class counts (real-label rows with `severity_loss_mask=1`): "
                 f"`{counts.get('unified_severity_class_counts')}`")
    lines.append("")
    lines.append("Structure source counts across unified drugs: "
                 f"`{counts.get('unified_structure_source_counts')}`")
    lines.append("")
    lines.append("Drug membership counts: "
                 f"`{counts.get('drug_membership_counts')}`")
    lines.append("")
    lines.append("KG counts: "
                 f"`{counts.get('kg')}`")
    lines.append("")
    lines.append("### DrugBank snapshot")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    for k in [
        "file", "n_rows", "n_unique_drugbank_ids", "duplicate_id_rows",
        "created_min", "created_max", "updated_min", "updated_max",
        "type_counts", "targets_nonnull_rate", "enzymes_nonnull_rate",
    ]:
        lines.append(f"| `{k}` | {db.get(k)} |")
    lines.append("")
    lines.append("## Structure resolution and missing-modality handling")
    lines.append("")
    lines.append(
        "Resolution cascade per DrugBank edge drug: `drugbank-id` → `cas-number` → `name` through cached "
        "PubChem/ChEMBL lookups (plus optional local fallback), RDKit-validated. Required provenance columns in "
        "`structure_cache.parquet`: "
        f"`{struct.get('required_provenance_columns')}`."
    )
    lines.append("")
    lines.append("Coverage summary (exact values from `coverage_summary.json` / parquet):")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(cov, indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append(
        "Missing structures never get fabricated chemical features: the unified drug table carries "
        "`has_smiles=false` and an explicit `structure_source`, and the gating variant routes those drugs "
        "through `MolGATEncoder.missing_token` with masked chemistry priors in both encoders."
    )
    lines.append("")
    lines.append("## Canonicalization, identity bridge, overlap and dedup")
    lines.append("")
    lines.append(
        "All edges are canonicalized to undirected `(min(id1,id2), max(id1,id2))` and invalid endpoints are "
        "filtered **before** splitting. Symmetric reverse message-passing edges are appended only inside "
        "`KGRGCNEncoder.forward`, never stored in split tables. Positive labels win on cross-source conflicts; "
        "severity labels exist only where a real label is present (DrugBank rows have `severity_loss_mask=0`)."
    )
    lines.append("")
    lines.append("Identity bridge: " + json.dumps(manifest.get("identity_bridge", {}), default=str))
    lines.append("")
    lines.append("Pair overlap (canonical SMILES):")
    lines.append("")
    lines.append("| Pair of sources | n_a | n_b | overlap | fraction_of_a | fraction_of_b | jaccard |")
    lines.append("|---|---|---|---|---|---|---|")
    for k, v in (ov.get("pair_overlap_canonical_smiles") or {}).items():
        lines.append(
            f"| `{k}` | {v.get('n_a')} | {v.get('n_b')} | {v.get('n_overlap')} | "
            f"{v.get('fraction_of_a')} | {v.get('fraction_of_b')} | {v.get('jaccard')} |"
        )
    lines.append("")
    lines.append("Dedup/filter accounting:")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(ov.get("dedup_and_filter", {}), indent=2, default=str))
    lines.append("```")
    lines.append("")
    if ov.get("blind_label_agreement"):
        lines.append("Blind vs dataset/BioSNAP label agreement on exact unified-index pair matches:")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(ov.get("blind_label_agreement", {}), indent=2, default=str))
        lines.append("```")
        lines.append("")
    lines.append("## Split protocols")
    lines.append("")
    split_protocols = (manifest.get("splits", {}).get("protocols") or {})
    for name, info in split_protocols.items():
        lines.append(
            f"- `{name}`: rows={info.get('n_rows')}, counts={info.get('split_counts')}, "
            f"hard-negative eval file=`{Path(str(info.get('hard_negative_eval_file'))).name}`, "
            f"n_hard_negatives={info.get('n_hard_negatives_generated')}"
        )
    lines.append("")
    lines.append("## Shift and calibration audit")
    lines.append("")
    dc = audit.get("domain_classifier") or {}
    lines.append("Drug-level domain classifier CV AUROC: " + json.dumps(
        {k: v.get("cv_auroc") for k, v in (dc.get("drug_level_classifiers") or {}).items()}, default=str))
    lines.append("")
    lines.append("Pair-level domain classifier CV AUROC: " + json.dumps(
        {k: v.get("cv_auroc") for k, v in (dc.get("pair_level_classifiers") or {}).items()}, default=str))
    lines.append("")
    fe = audit.get("frozen_eval_and_calibration") or {}
    lines.append("Calibration fit (BioSNAP warm val):")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(fe.get("calibration", {}), indent=2, default=str))
    lines.append("```")
    lines.append("")
    for split_key in ["biosnap_cold_test", "biosnap_warm_test", "blind_cross_db"]:
        blk = fe.get(split_key) or {}
        if blk:
            lines.append(
                f"- `{split_key}` (n={blk.get('n')}): AUROC(raw@0.36)="
                f"{_safe(blk, 'metrics_raw_at_existing_0.36', 'auroc')}, "
                f"F1(raw@0.36)={_safe(blk, 'metrics_raw_at_existing_0.36', 'f1')}, "
                f"AUPRC={_safe(blk, 'metrics_raw_at_existing_0.36', 'auprc')}, "
                f"F1(calibrated Platt@0.5)={_safe(blk, 'metrics_calibrated_platt_at_0.5', 'f1')}, "
                f"F1(raw@Platt-equivalent)={_safe(blk, 'metrics_raw_at_platt_equivalent_threshold', 'f1')}"
            )
    lines.append("")
    lines.append("## 3-way ablation summary")
    lines.append("")
    lines.append("| Variant | Missing-modality gating | DrugBank rows | Cold AUROC | Cold F1 | Warm AUROC | DrugBank AUROC | Checkpoint |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for vname, v in (ablation.get("variants") or {}).items():
        m = v.get("metrics") or {}
        lines.append(
            f"| `{vname}` | {v.get('use_missing_modality')} | "
            f"{(v.get('protocol') or {}).get('n_drugbank_train_rows')} | "
            f"{_safe(m, 'biosnap_cold_test', 'auroc_at_0.36')} | "
            f"{_safe(m, 'biosnap_cold_test', 'f1_at_0.36')} | "
            f"{_safe(m, 'biosnap_warm_test', 'auroc_at_0.36')} | "
            f"{_safe(m, 'drugbank_heldout_test', 'auroc_at_0.36')} | "
            f"`{Path(str(v.get('checkpoint'))).name}` |"
        )
    lines.append("")
    lines.append("## Licenses and attribution")
    lines.append("")
    lines.append(f"Repository snapshot license status: **{manifest['licenses']['repo_snapshot_license_status']}**.")
    lines.append("")
    lines.append(manifest["licenses"]["note"])
    lines.append("")
    for sname, sinfo in manifest["licenses"]["sources"].items():
        lines.append(f"- **{sname}**: `{sinfo.get('license_in_repo_snapshot')}` — {sinfo.get('usage')}")
    lines.append("")
    lines.append("## Provenance artifacts")
    lines.append("")
    lines.append(f"Total recorded: {manifest['artifacts']['n_files_recorded']} files "
                 f"({manifest['artifacts']['n_existing']} present). Full SHA-256/size/row metadata lives in "
                 "`data_manifest.json`.")
    lines.append("")
    lines.append("| Category | Path | Bytes | SHA-256 (prefix) | Rows |")
    lines.append("|---|---|---|---|---|")
    key_categories = {"source", "biosnap_processed", "structure_cache", "multisource", "splits", "audit", "ablations", "ablations_checkpoint", "checkpoint", "audit_input"}
    for a in artifacts:
        if a.get("category") not in key_categories or not a.get("exists"):
            continue
        sha = str(a.get("sha256", ""))[:16]
        lines.append(f"| {a.get('category')} | `{a.get('path')}` | {a.get('bytes')} | `{sha}…` | {a.get('rows', '')} |")
    lines.append("")
    lines.append("## Limitations and caveats")
    lines.append("")
    lines.append(
        "- Image/sequence-only modalities (biotech DrugBank entries without small-molecule SMILES) cannot be represented "
        "by RDKit graphs; they are explicitly flagged `has_smiles=false` and routed through the learned missing-modality token rather than dropped.\n"
        "- Severity supervision is exploratory: BioSNAP effect-count bins and Mendeley interaction-type keyword fallback "
        "are coarse proxies, and DrugBank rows carry no severity labels.\n"
        "- External blind rows map to unified structures only when canonical SMILES overlap the resolved structure map; "
        "unresolved structures cannot participate in ID-level overlap accounting.\n"
        "- Domain-classifier CV metrics quantify source separability on shared feature space, not causal mechanism.\n"
        "- Calibration uses BioSNAP warm validation only; Platt/temperature mappings are monotone and do not change AUROC/AUPRC."
    )
    if manifest.get("warnings"):
        lines.append("")
        lines.append("### Manifest warnings")
        lines.append("")
        for w in manifest["warnings"]:
            lines.append(f"- {w}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    args, cfg = parse_args(argv)
    logger = setup_logging("build_manifest", level=args.log_level, log_file=args.log_file)
    log_event(logger, "start", config={k: str(v) for k, v in cfg.items()})
    manifest = build_manifest(cfg, logger)
    out_manifest = Path(cfg["output_manifest"])
    out_card = Path(cfg["output_card"])
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    out_card.write_text(render_dataset_card(manifest), encoding="utf-8")
    log_event(
        logger,
        "completed",
        manifest=str(out_manifest),
        dataset_card=str(out_card),
        artifacts=manifest["artifacts"]["n_existing"],
        warnings=len(manifest["warnings"]),
    )


if __name__ == "__main__":
    main()
