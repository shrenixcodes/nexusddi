"""FastAPI inference server for NEXUSDDI multi-drug regimen screening.

Supports the frozen Review 1 anchor (``review1_anchor``) and the three Phase 2
ablation variants (``phase2_a``/``phase2_b``/``phase2_c``). Phase 2 runtimes are
loaded lazily on first use and cached in memory; if a Phase 2 checkpoint is
missing or fails to load, requests fall back to the frozen Review 1 anchor with
explicit fallback metadata in the response.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
from contextlib import asynccontextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from utils.rdkit_parser import smiles_to_graph

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

log = logging.getLogger("nexusddi_api")

ROOT = Path(__file__).resolve().parent.parent
PROC = Path(os.environ.get("NEXUSDDI_PROCESSED_DIR", ROOT / "data" / "processed"))
CKPT_PATH = Path(os.environ.get("NEXUSDDI_CKPT", ROOT / "checkpoints" / "model.pt"))
NAMES_PATH = PROC / "drug_names.json"
STRUCTURE_CACHE_DIR = ROOT / "data" / "structure_cache"
MULTISOURCE_DIR = ROOT / "data" / "processed" / "multisource"
MULTISOURCE_V2_DIR = ROOT / "data" / "processed" / "multisource_v2"
CACHE_DIR = ROOT / "data" / "processed" / "ablations_cache"
PHASE2_CKPT_DIR = ROOT / "checkpoints" / "phase2"
ABLATION_RESULTS_PATH = ROOT / "results" / "phase2" / "ablation_results.json"

DEFAULT_THRESHOLD = 0.36
DRUG_DIM = 512
EXTRA_PAIR_DIM = 5
FP4_BITS = 1024
FP6_BITS = 1024
MACCS_BITS = 167
N_DESC = 6
ABSTENTION_HALF_WIDTH = 0.10
DEFAULT_VARIANT = "review1_anchor"
SEV_LABELS = {0: "Low / Mild", 1: "Moderate", 2: "Severe"}

PHASE2_VARIANTS: dict[str, dict[str, Any]] = {
    "phase2_a": {
        "short": "a",
        "label": "BioSNAP Only",
        "variant_full": "a_biosnap_only",
        "checkpoint": PHASE2_CKPT_DIR / "variant_a_best.pt",
        "use_db": False,
        "n_drugs": 645,
    },
    "phase2_b": {
        "short": "b",
        "label": "Multi-Source",
        "variant_full": "b_multisource_masked",
        "checkpoint": PHASE2_CKPT_DIR / "variant_b_best.pt",
        "use_db": True,
        "n_drugs": 4800,
    },
    "phase2_c": {
        "short": "c",
        "label": "Multi-Source (Structure-Gated)",
        "variant_full": "c_multisource_masked_has_smiles_gating",
        "checkpoint": PHASE2_CKPT_DIR / "variant_c_best.pt",
        "use_db": True,
        "n_drugs": 4800,
    },
}

VARIANT_ALIASES: dict[str, str] = {
    "review1_anchor": "review1_anchor",
    "review1": "review1_anchor",
    "anchor": "review1_anchor",
    "review-1": "review1_anchor",
    "v1": "review1_anchor",
    "phase2_a": "phase2_a",
    "phase2a": "phase2_a",
    "variant_a": "phase2_a",
    "a": "phase2_a",
    "phase2_b": "phase2_b",
    "phase2b": "phase2_b",
    "variant_b": "phase2_b",
    "b": "phase2_b",
    "phase2_c": "phase2_c",
    "phase2c": "phase2_c",
    "variant_c": "phase2_c",
    "c": "phase2_c",
}


class RegimenItem(BaseModel):
    drug_id: str | int | None = Field(default=None, description="Catalog drug ID/index or STITCH/DB ID")
    smiles: str | None = Field(default=None, description="SMILES string for catalogued or unseen molecule")
    label: str | None = Field(default=None, description="Optional display name")

    @model_validator(mode="after")
    def check_identifier(self) -> "RegimenItem":
        if self.drug_id is None and not (self.smiles and self.smiles.strip()):
            raise ValueError("Provide either 'drug_id' or 'smiles'.")
        return self


class PredictRegimenRequest(BaseModel):
    drugs: list[RegimenItem] = Field(..., min_length=2, description="At least 2 drugs in regimen")
    variant: str | None = Field(
        default=None,
        description="Model variant: review1_anchor, phase2_a, phase2_b, phase2_c (aliases a/b/c accepted).",
    )
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional alert threshold; defaults to the served variant's operating threshold.",
    )
    top_k_explain: int = Field(default=5, ge=1, le=32)


class InferenceRuntime:
    """In-memory inference runtime for one checkpoint variant."""

    def __init__(self, variant_id: str, label: str) -> None:
        self.variant_id: str = variant_id
        self.label: str = label
        self.is_phase2: bool = variant_id.startswith("phase2_")
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold: float = DEFAULT_THRESHOLD
        self.drug_dim: int = DRUG_DIM
        self.chem_dim: int = 2223
        self.extra_pair_dim: int = EXTRA_PAIR_DIM
        self.n_drugs: int = 0
        self.drug_ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.smiles_list: list[str] = []
        self.has_smiles: list[bool] = []
        self.structure_source: list[str] = []
        self.cold_set: set[int] = set()
        self.val_cold_set: set[int] = set()
        self.test_cold_set: set[int] = set()
        self.warm_indices: list[int] = []

        # What the loaded checkpoint reports about itself, so the API never
        # quotes evaluation numbers that belong to a different set of weights.
        self.config: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}

        # Catalogue labels and the recorded interaction graph, both read straight
        # from the processed artifacts rather than predicted by the model.
        self.names: dict[str, dict[str, str]] = {}
        self.recorded: list[tuple[int, int]] = []
        self.partners: list[set[int]] = []
        self.effect_count: dict[tuple[int, int], int] = {}

        self.use_missing_modality: bool = False
        self.add_reverse_edges: bool = False
        self.reverse_relation_ids: Any = None
        self.checkpoint_path: str = ""
        self.checkpoint_variant: str | None = None
        self.checkpoint_sha256: str | None = None
        self.modality_coverage: dict[str, Any] = {}
        self.has_structure_t: torch.Tensor | None = None
        self.all_cold_mask_t: torch.Tensor | None = None

        self.mol_enc: MolGATEncoder | None = None
        self.kg_enc: KGRGCNEncoder | None = None
        self.decoder: PairDecoder | None = None

        self.base_feats_np: np.ndarray | None = None
        self.desc_mean: np.ndarray | None = None
        self.desc_std: np.ndarray | None = None
        self.rd_fps: list[Any] | None = None
        self.gen4: Any = None
        self.gen6: Any = None

        self.embeddings: torch.Tensor | None = None
        self.tanimoto: torch.Tensor | None = None
        self.max_warm: torch.Tensor | None = None
        self.top5_warm: torch.Tensor | None = None

        # Optional catalog membership metadata (Phase 2 unified catalog).
        self.in_biosnap: list[bool] | None = None
        self.in_mendeley: list[bool] | None = None
        self.in_drugbank: list[bool] | None = None
        self.source_ids: list[list[str]] | None = None
        self.catalog_drug_names: list[str | None] | None = None

        self.metadata: dict[str, Any] = {}
        self.calibration: dict[str, Any] = {}
        self.warnings: list[dict[str, Any]] = []
        self.domain_shift_warnings: list[dict[str, Any]] = []
        self.severity_note: str = "Exploratory (~0.32 accuracy); treat as non-clinical research signal."


_RUNTIMES: dict[str, InferenceRuntime] = {}
_RUNTIME_LOCK = threading.RLock()
_PHASE2_AUX: dict[str, Any] | None = None
_PHASE2_AUX_LOCK = threading.RLock()
_ABLATION_RESULTS_CACHE: dict[str, Any] | None = None


def _canonical_variant(name: str | None) -> str | None:
    if name is None:
        return None
    key = str(name).strip().lower()
    if not key:
        return None
    return VARIANT_ALIASES.get(key)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_raw_chem_and_fp(smiles: str | None, gen4: Any, gen6: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Return (fp_plus_maccs [2215], raw_desc [6], morgan_r2_fp_or_None)."""
    fp_maccs = np.zeros(FP4_BITS + FP6_BITS + MACCS_BITS, dtype=np.float32)
    raw_desc = np.zeros(N_DESC, dtype=np.float32)
    if not _HAS_RDKIT or not smiles:
        return fp_maccs, raw_desc, None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return fp_maccs, raw_desc, None

    fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
    fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros((MACCS_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    fp_maccs[:FP4_BITS] = fp4
    fp_maccs[FP4_BITS : FP4_BITS + FP6_BITS] = fp6
    fp_maccs[FP4_BITS + FP6_BITS :] = maccs_arr[:MACCS_BITS]

    raw_desc[:] = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        float(Descriptors.NumHDonors(mol)),
        float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.NumRotatableBonds(mol)),
    ]
    return fp_maccs, raw_desc, gen4.GetFingerprint(mol)


def load_drug_names() -> dict[str, dict[str, str]]:
    """Read the cached PubChem labels, if utils.resolve_names has been run."""
    if not NAMES_PATH.exists():
        return {}
    try:
        return json.loads(NAMES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _compute_warm_stats(sim_row: np.ndarray, warm_arr: np.ndarray) -> tuple[float, float]:
    if len(warm_arr) == 0:
        return 0.0, 0.0
    w_sims = sim_row[warm_arr]
    max_w = float(np.max(w_sims))
    k = min(5, len(w_sims))
    top5_w = float(np.mean(np.sort(w_sims)[-k:]))
    return max_w, top5_w


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_ablation_results() -> dict[str, Any] | None:
    global _ABLATION_RESULTS_CACHE
    with _RUNTIME_LOCK:
        if _ABLATION_RESULTS_CACHE is None:
            _ABLATION_RESULTS_CACHE = _read_json_if_exists(ABLATION_RESULTS_PATH)
        return _ABLATION_RESULTS_CACHE


def _collect_external_coverage() -> dict[str, Any]:
    """Load structure-cache / multi-source coverage summaries when present."""
    sc_summary = _read_json_if_exists(STRUCTURE_CACHE_DIR / "coverage_summary.json")
    sc_block: dict[str, Any] | None = None
    if sc_summary:
        sc_block = {
            k: sc_summary.get(k)
            for k in (
                "generated_at",
                "n_edge_drugs",
                "n_resolved_has_smiles",
                "n_unresolved_missing_structure",
                "coverage_fraction",
                "structure_source_counts",
                "provider_counts",
                "drug_type_counts",
                "resolved_by_drug_type",
                "rdkit_invalid_provider_hits",
                "feature_dim",
                "base_feature_dim",
                "warm_reference",
                "warm_reference_smiles",
                "n_valid_features",
                "n_missing_features",
            )
            if k in sc_summary
        }

    ms8_summary = _read_json_if_exists(MULTISOURCE_V2_DIR / "summary_clean.json")
    ms_summary = ms8_summary or _read_json_if_exists(MULTISOURCE_DIR / "summary.json")
    ms_block: dict[str, Any] | None = None
    if ms_summary:
        counts = ms_summary.get("counts") or {}
        ms_block = {
            "generated_at": ms_summary.get("generated_at"),
            "source": "multisource_v2/summary_clean.json" if ms8_summary else "multisource/summary.json",
            "n_unified_drugs": counts.get("n_unified_drugs"),
            "unified_drugs_with_smiles": counts.get("unified_drugs_with_smiles"),
            "unified_drugs_missing_smiles": counts.get("unified_drugs_missing_smiles"),
            "unified_structure_source_counts": counts.get("unified_structure_source_counts"),
            "unified_edges": counts.get("n_unified_edges"),
            "unified_edges_severity_masked": counts.get("unified_severity_masked_edges"),
            "drug_membership_counts": ms_summary.get("drug_membership_counts"),
            "kg": ms_summary.get("kg"),
            "phase2_cleanup": ms_summary.get("phase2_cleanup"),
        }
    return {
        "structure_cache": sc_block,
        "multisource": ms_block,
    }


def _modality_badge(runtime: InferenceRuntime, has_smiles: bool) -> str:
    if has_smiles:
        return "structure_available"
    if runtime.use_missing_modality:
        return "missing_structure_masked"
    return "missing_structure"


def _served_catalog_coverage(runtime: InferenceRuntime) -> dict[str, Any]:
    n = len(runtime.has_smiles)
    n_with = int(sum(1 for x in runtime.has_smiles if x))
    source_counts: dict[str, int] = {}
    for src in runtime.structure_source:
        source_counts[src] = source_counts.get(src, 0) + 1
    return {
        "n_drugs": n,
        "n_with_structure": n_with,
        "n_missing_structure": n - n_with,
        "coverage_fraction": float(n_with / n) if n else 0.0,
        "structure_source_counts": source_counts,
    }


def _build_modality_coverage_payload(runtime: InferenceRuntime) -> dict[str, Any]:
    payload = dict(runtime.modality_coverage)
    payload["variant"] = runtime.variant_id
    payload["served_variant"] = runtime.variant_id
    payload["served_catalog"] = _served_catalog_coverage(runtime)
    payload["gating"] = {
        "use_missing_modality": bool(runtime.use_missing_modality),
        "has_smiles_gating": bool(runtime.use_missing_modality),
        "add_reverse_edges": bool(runtime.add_reverse_edges),
        "reverse_relation_ids": runtime.reverse_relation_ids,
        "checkpoint": runtime.checkpoint_path,
        "checkpoint_variant": runtime.checkpoint_variant,
    }
    payload["badge_legend"] = {
        "structure_available": "RDKit-valid structure features present for this drug.",
        "missing_structure_masked": "No valid structure; routed through learned missing-modality token with chemistry masked.",
        "missing_structure": "No valid structure; this checkpoint was not trained with missing-modality gating.",
    }
    return payload


def _cold_split_from_pairs(pairs: dict[str, Any], seed: int = 0) -> tuple[set[int], set[int], set[int]]:
    """Mirror scripts.suite_common.cold_split_from_pairs without heavy imports."""
    cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])
    rng = random.Random(seed)
    cold_shuffled = cold_sorted.copy()
    rng.shuffle(cold_shuffled)
    n_val_cold = max(1, int(round(len(cold_shuffled) * 0.25)))
    val_cold = set(cold_shuffled[:n_val_cold])
    test_cold = set(cold_shuffled[n_val_cold:])
    return val_cold, test_cold, val_cold | test_cold


def _review1_metadata(runtime: InferenceRuntime, cfg: dict[str, Any], ckpt_sha: str) -> dict[str, Any]:
    return {
        "variant": runtime.variant_id,
        "variant_full": cfg.get("variant_full", "review1_frozen_anchor"),
        "label": runtime.label,
        "checkpoint": runtime.checkpoint_path,
        "checkpoint_sha256": ckpt_sha,
        "n_drugs": runtime.n_drugs,
        "n_relations": int(cfg.get("n_relations", 3)),
        "drug_dim": runtime.drug_dim,
        "chem_dim": runtime.chem_dim,
        "extra_pair_dim": runtime.extra_pair_dim,
        "use_missing_modality": bool(runtime.use_missing_modality),
        "has_smiles_gating": bool(runtime.use_missing_modality),
        "add_reverse_edges": bool(runtime.add_reverse_edges),
        "reverse_relation_ids": runtime.reverse_relation_ids,
        "threshold": runtime.threshold,
        "threshold_source": "checkpoint_config_default_raw_0.36",
        "frozen": True,
        "training_device": "unknown (frozen Review 1 snapshot)",
        "catalog_encoding": "all_cold_mask",
    }


def _phase2_metadata(
    runtime: InferenceRuntime,
    cfg: dict[str, Any],
    ckpt_sha: str,
    variant_def: dict[str, Any],
) -> dict[str, Any]:
    training = cfg.get("training") or {}
    return {
        "variant": runtime.variant_id,
        "variant_full": cfg.get("variant_full", variant_def.get("variant_full")),
        "label": runtime.label,
        "short_variant": variant_def.get("short"),
        "checkpoint": runtime.checkpoint_path,
        "checkpoint_sha256": ckpt_sha,
        "n_drugs": runtime.n_drugs,
        "n_relations": int(cfg.get("n_relations", 0)),
        "relation_names": cfg.get("relation_names"),
        "drug_dim": runtime.drug_dim,
        "chem_dim": runtime.chem_dim,
        "extra_pair_dim": runtime.extra_pair_dim,
        "use_missing_modality": bool(runtime.use_missing_modality),
        "has_smiles_gating": bool(runtime.use_missing_modality),
        "add_reverse_edges": bool(runtime.add_reverse_edges),
        "reverse_relation_ids": runtime.reverse_relation_ids,
        "threshold": runtime.threshold,
        "threshold_source": "validation_tuned_best_f1_on_biosnap_cold_validation",
        "legacy_default_threshold": DEFAULT_THRESHOLD,
        "best_epoch": training.get("best_epoch"),
        "epochs_run": training.get("epochs_run"),
        "epochs_configured": training.get("epochs_configured"),
        "training_device": training.get("device"),
        "training_cuda_device_name": training.get("cuda_device_name"),
        "seed": cfg.get("seed"),
        "catalog_encoding": "all_cold_mask",
        "feature_cache": "data/processed/ablations_cache/unified_features.npz",
        "frozen": False,
    }


def _phase2_calibration(
    runtime: InferenceRuntime,
    cfg: dict[str, Any],
    variant_def: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    short = variant_def.get("short", "")
    band_lo = max(0.0, runtime.threshold - ABSTENTION_HALF_WIDTH)
    band_hi = min(1.0, runtime.threshold + ABSTENTION_HALF_WIDTH)
    platt = cfg.get("platt")
    temp = cfg.get("temperature")
    calibration = {
        "operating_probability": "raw_sigmoid",
        "platt_temperature_applied": False,
        "operating_threshold": runtime.threshold,
        "recommended_operating_threshold": runtime.threshold,
        "recommended_operating_mode": "raw_val_tuned_f1",
        "threshold_source": "validation_tuned_best_f1_on_biosnap_cold_validation",
        "legacy_default_threshold": DEFAULT_THRESHOLD,
        "platt": platt,
        "temperature": temp,
        "platt_raw_equivalent_threshold": cfg.get("platt_raw_equivalent_threshold"),
        "temperature_raw_equivalent_threshold": cfg.get("temperature_raw_equivalent_threshold"),
        "calibration_fit_source": "biosnap_warm_val_logits",
        "abstention_half_width": ABSTENTION_HALF_WIDTH,
        "abstention_band": [band_lo, band_hi],
        "abstention_rule": (
            "p < lower => negative/low-risk; lower <= p <= upper => ABSTAIN/manual review; "
            "p > upper => alert/positive"
        ),
        "cross_db_platt_temperature_recommended": False,
        "source_audit": "results/phase2/sir_checklist/drugbank_calibration_summary.csv",
        "policy": (
            "Default to validation-tuned F1 raw-probability threshold with ±0.10 abstention/manual-review band; "
            "do not apply BioSNAP-fit Platt/temperature scaling cross-DB; show a persistent domain-shift warning "
            "for DrugBank/cross-domain use."
        ),
    }

    warnings: list[dict[str, Any]] = []
    domain_shift_warnings: list[dict[str, Any]] = []
    if short in ("b", "c"):
        msg = (
            "Cross-database / out-of-distribution use (DrugBank held-out): AUROC ~0.64 and specificity is low; "
            "do not use as standalone clinical decision support. Persistent domain-shift warning required; use the "
            "validation-tuned raw threshold with ±0.10 abstention/manual-review band and require local validation."
        )
        domain_shift_warnings.append(
            {
                "code": "CROSS_DB_OOD_DRUGBANK",
                "severity": "warning",
                "applies_to": "variant, drugbank/cross-domain inputs",
                "message": msg,
            }
        )
        warnings.append(
            {
                "code": "CROSS_DB_OOD_DRUGBANK",
                "severity": "warning",
                "message": msg,
            }
        )
        warnings.append(
            {
                "code": "CALIBRATION_RAW_THRESHOLD",
                "severity": "warning",
                "message": (
                    f"Raw sigmoid probabilities are served without Platt/temperature scaling. Operating threshold "
                    f"{runtime.threshold:.4f} was selected on BioSNAP cold validation; Platt/temperature calibration "
                    "was fit on BioSNAP warm validation and did not improve Brier/NLL cross-DB, so it is not applied."
                ),
            }
        )
    elif short == "a":
        msg = (
            "Variant a was trained on BioSNAP only. DrugBank/Mendeley catalog entries (if supplied via SMILES) and "
            "unseen molecules are out-of-distribution; treat predictions as research signals and prefer abstention review."
        )
        domain_shift_warnings.append(
            {
                "code": "CROSS_DOMAIN_OOD_NON_BIOSNAP",
                "severity": "warning",
                "applies_to": "non-BioSNAP/unseen inputs",
                "message": msg,
            }
        )
        warnings.append(
            {
                "code": "CALIBRATION_RAW_THRESHOLD",
                "severity": "warning",
                "message": (
                    f"Raw sigmoid probabilities are served without Platt/temperature scaling at the validation-tuned "
                    f"threshold {runtime.threshold:.4f} (selected on BioSNAP cold validation; model trained on BioSNAP only)."
                ),
            }
        )
    return calibration, warnings, domain_shift_warnings


def _phase2_aux_context() -> dict[str, Any]:
    """Lazily build exact Phase 2 feature statistics for unseen SMILES featurization."""
    global _PHASE2_AUX
    with _PHASE2_AUX_LOCK:
        if _PHASE2_AUX is not None:
            return _PHASE2_AUX
        if not _HAS_RDKIT:
            raise RuntimeError("RDKit is required for unseen SMILES featurization.")
        drugs = pd.read_parquet(MULTISOURCE_V2_DIR / "drugs.parquet")
        smiles = drugs["canonical_smiles"].fillna("").astype(str).tolist()
        with np.load(CACHE_DIR / "unified_features.npz") as npz:
            has_structure = npz["has_structure"].astype(bool)
        n = min(len(smiles), len(has_structure))
        gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
        gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)
        raw_desc = np.zeros((n, N_DESC), dtype=np.float32)
        rd_fps: list[Any] = [None] * n
        valid_mask = np.zeros(n, dtype=bool)
        for i in range(n):
            if not has_structure[i] or not smiles[i]:
                continue
            _, rdesc, rfp = _extract_raw_chem_and_fp(smiles[i], gen4, gen6)
            if rfp is None:
                continue
            valid_mask[i] = True
            raw_desc[i] = rdesc
            rd_fps[i] = rfp
        if valid_mask.any():
            desc_mean = raw_desc[valid_mask].mean(axis=0).astype(np.float32)
            raw_std = raw_desc[valid_mask].std(axis=0).astype(np.float32)
            desc_std = np.where(raw_std < 1e-6, 1.0, raw_std).astype(np.float32)
        else:
            desc_mean = np.zeros(N_DESC, dtype=np.float32)
            desc_std = np.ones(N_DESC, dtype=np.float32)

        pairs = torch.load(PROC / "pairs.pt", map_location="cpu", weights_only=False)
        cold_drugs = {int(d) for d in pairs.get("cold_drugs", [])}
        warm_set = sorted(
            i for i in range(min(645, n)) if i not in cold_drugs and smiles[i]
        )
        warm_ref_fps = [rd_fps[i] for i in warm_set if rd_fps[i] is not None]
        _PHASE2_AUX = {
            "desc_mean": desc_mean,
            "desc_std": desc_std,
            "rd_fps": rd_fps,
            "valid_mask": valid_mask,
            "warm_ref_fps": warm_ref_fps,
            "gen4": gen4,
            "gen6": gen6,
            "warm_reference_size": len(warm_ref_fps),
            "n_valid_structure": int(valid_mask.sum()),
        }
        return _PHASE2_AUX


def _load_review1_runtime() -> InferenceRuntime:
    runtime = InferenceRuntime("review1_anchor", "Standard (BioSNAP)")
    if not CKPT_PATH.exists():
        raise RuntimeError(f"Frozen Review 1 checkpoint not found: {CKPT_PATH}")

    graphs = torch.load(PROC / "drug_graphs.pt", weights_only=False)
    kg = torch.load(PROC / "kg.pt", weights_only=False)
    pairs = torch.load(PROC / "pairs.pt", weights_only=False)
    ckpt = torch.load(CKPT_PATH, map_location=runtime.device, weights_only=False)

    cfg = ckpt.get("config") or {}
    cfg = ckpt.get("config") or {}
    runtime.config = dict(cfg)
    runtime.metrics = dict(ckpt.get("metrics") or {})
    runtime.drug_dim = int(cfg.get("drug_dim", DRUG_DIM))
    runtime.extra_pair_dim = int(cfg.get("extra_pair_dim", EXTRA_PAIR_DIM))
    enc_dim = runtime.drug_dim // 2
    runtime.use_missing_modality = bool(
        cfg.get("use_missing_modality", cfg.get("has_smiles_gating", False))
    )
    runtime.add_reverse_edges = bool(cfg.get("add_reverse_edges", False))
    runtime.reverse_relation_ids = cfg.get("reverse_relation_ids")
    runtime.checkpoint_path = str(CKPT_PATH)
    runtime.checkpoint_variant = cfg.get("variant")
    runtime.checkpoint_sha256 = _sha256_file(CKPT_PATH)
    runtime.modality_coverage = _collect_external_coverage()

    ckpt_thresh = cfg.get("threshold", None)
    runtime.threshold = float(ckpt_thresh) if ckpt_thresh is not None else DEFAULT_THRESHOLD

    n_drugs = int(kg["num_drugs"])
    runtime.n_drugs = n_drugs
    raw_ids = pairs.get("drug_ids") or [str(i) for i in range(n_drugs)]
    runtime.drug_ids = [str(x) for x in raw_ids[:n_drugs]]
    runtime.id_to_idx = {str(i): i for i in range(n_drugs)}
    for idx, did in enumerate(runtime.drug_ids):
        runtime.id_to_idx.setdefault(did.strip().lower(), idx)

    cold_drugs = {int(d) for d in pairs.get("cold_drugs", [])}
    runtime.cold_set = cold_drugs
    runtime.val_cold_set = set(cold_drugs)
    runtime.test_cold_set = set(cold_drugs)
    runtime.warm_indices = [i for i in range(n_drugs) if i not in cold_drugs]

    runtime.names = load_drug_names()
    runtime.recorded = [
        (int(a), int(b))
        for a, b in (sorted(pair[:2]) for pair in pairs.get("pos", []))
        if int(a) != int(b) and int(b) < n_drugs
    ]
    runtime.partners = [set() for _ in range(n_drugs)]
    for a, b in runtime.recorded:
        runtime.partners[a].add(b)
        runtime.partners[b].add(a)
    runtime.effect_count = {
        (int(min(pair)), int(max(pair))): int(count)
        for pair, count in pairs.get("effect_count", {}).items()
        if len(pair) == 2
    }

    graph_list: list[Data] = [graphs[i] for i in range(n_drugs)]
    runtime.smiles_list = [getattr(g, "smiles", "") or "" for g in graph_list]

    runtime.gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS) if _HAS_RDKIT else None
    runtime.gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS) if _HAS_RDKIT else None

    fp_maccs_all = np.zeros((n_drugs, FP4_BITS + FP6_BITS + MACCS_BITS), dtype=np.float32)
    raw_desc_all = np.zeros((n_drugs, N_DESC), dtype=np.float32)
    valid_mask = np.zeros(n_drugs, dtype=bool)
    runtime.rd_fps = [None] * n_drugs

    for i, smi in enumerate(runtime.smiles_list):
        fpm, rdesc, rfp = _extract_raw_chem_and_fp(smi, runtime.gen4, runtime.gen6)
        fp_maccs_all[i] = fpm
        raw_desc_all[i] = rdesc
        if rfp is not None:
            valid_mask[i] = True
            runtime.rd_fps[i] = rfp

    if valid_mask.any():
        runtime.desc_mean = raw_desc_all[valid_mask].mean(axis=0)
        raw_std = raw_desc_all[valid_mask].std(axis=0)
        runtime.desc_std = np.where(raw_std < 1e-6, 1.0, raw_std)
    else:
        runtime.desc_mean = np.zeros(N_DESC, dtype=np.float32)
        runtime.desc_std = np.ones(N_DESC, dtype=np.float32)

    norm_desc = np.where(
        valid_mask[:, None],
        (raw_desc_all - runtime.desc_mean) / runtime.desc_std,
        0.0,
    )
    norm_desc = np.clip(norm_desc, -5.0, 5.0).astype(np.float32)
    runtime.base_feats_np = np.concatenate([fp_maccs_all, norm_desc], axis=1).astype(np.float32)

    tanimoto_np = np.zeros((n_drugs, n_drugs), dtype=np.float32)
    np.fill_diagonal(tanimoto_np, 1.0)
    valid_idx = np.where(valid_mask)[0]
    for pos_a, a in enumerate(valid_idx):
        fa = runtime.rd_fps[a]
        for b in valid_idx[pos_a + 1 :]:
            sim = float(DataStructs.TanimotoSimilarity(fa, runtime.rd_fps[b]))
            tanimoto_np[a, b] = sim
            tanimoto_np[b, a] = sim

    warm_arr = np.array(runtime.warm_indices, dtype=np.int64)
    max_warm_np = np.zeros(n_drugs, dtype=np.float32)
    top5_warm_np = np.zeros(n_drugs, dtype=np.float32)
    for i in range(n_drugs):
        mw, t5 = _compute_warm_stats(tanimoto_np[i], warm_arr)
        max_warm_np[i] = mw
        top5_warm_np[i] = t5

    full_chem_np = np.concatenate(
        [runtime.base_feats_np, max_warm_np[:, None], top5_warm_np[:, None]],
        axis=1,
    ).astype(np.float32)
    runtime.chem_dim = int(full_chem_np.shape[1])

    runtime.has_smiles = []
    runtime.structure_source = []
    for i, g in enumerate(graph_list):
        if hasattr(g, "has_structure"):
            try:
                has = bool(torch.as_tensor(g.has_structure).reshape(-1)[0].item())
            except Exception:
                has = bool(valid_mask[i])
        else:
            has = bool(valid_mask[i])
            g.has_structure = torch.tensor([has], dtype=torch.bool)
        src = getattr(g, "structure_source", None) or (
            "biosnap_rdkit" if has else "missing_structure"
        )
        runtime.has_smiles.append(has)
        runtime.structure_source.append(str(src))
        g.chem = torch.from_numpy(full_chem_np[i]).unsqueeze(0)

    in_dim = int(graph_list[0].x.shape[1]) if graph_list else 23
    edge_dim = int(graph_list[0].edge_attr.shape[1]) if graph_list else 6

    mol_enc = MolGATEncoder(
        in_dim=in_dim,
        edge_dim=edge_dim,
        chem_dim=runtime.chem_dim,
        out_dim=enc_dim,
        use_missing_modality=runtime.use_missing_modality,
    ).to(runtime.device)
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]),
        num_relations=int(kg["num_relations"]),
        chem_dim=runtime.chem_dim,
        n_drugs=n_drugs,
        out_dim=enc_dim,
        add_reverse_edges=runtime.add_reverse_edges,
        reverse_relation_ids=runtime.reverse_relation_ids,
    ).to(runtime.device)
    decoder = PairDecoder(drug_dim=runtime.drug_dim, extra_dim=runtime.extra_pair_dim).to(runtime.device)

    mol_enc.load_state_dict(ckpt["mol_encoder"])
    kg_enc.load_state_dict(ckpt["kg_encoder"])
    decoder.load_state_dict(ckpt["decoder"])

    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()

    runtime.mol_enc = mol_enc
    runtime.kg_enc = kg_enc
    runtime.decoder = decoder

    kg_edge_index = kg["edge_index"].to(runtime.device)
    kg_edge_type = kg["edge_type"].to(runtime.device)
    chem_dev = torch.from_numpy(full_chem_np).to(runtime.device)
    all_cold_mask = torch.tensor(
        [i in runtime.cold_set for i in range(n_drugs)],
        dtype=torch.bool,
        device=runtime.device,
    )
    runtime.all_cold_mask_t = all_cold_mask
    runtime.has_structure_t = torch.tensor(runtime.has_smiles, dtype=torch.bool, device=runtime.device)

    with torch.no_grad():
        loader = DataLoader(graph_list, batch_size=128, shuffle=False)
        zg_parts = []
        for b in loader:
            mol_kwargs: dict[str, Any] = {"chem_feat": b.chem.to(runtime.device)}
            if runtime.use_missing_modality:
                mol_kwargs["has_structure"] = b.has_structure.view(-1).to(runtime.device)
            zg_parts.append(
                mol_enc(
                    b.x.to(runtime.device),
                    b.edge_index.to(runtime.device),
                    b.edge_attr.to(runtime.device),
                    b.batch.to(runtime.device),
                    **mol_kwargs,
                )
            )
        zg = torch.cat(zg_parts, dim=0)
        zk = kg_enc(
            kg_edge_index,
            kg_edge_type,
            drug_chem_feat=chem_dev,
            id_dropout=0.0,
            cold_mask=all_cold_mask,
            has_structure=runtime.has_structure_t if runtime.use_missing_modality else None,
        )[:n_drugs]
        runtime.embeddings = torch.cat([zg, zk], dim=-1)

    runtime.tanimoto = torch.from_numpy(tanimoto_np).to(runtime.device)
    runtime.max_warm = torch.from_numpy(max_warm_np).to(runtime.device)
    runtime.top5_warm = torch.from_numpy(top5_warm_np).to(runtime.device)

    runtime.in_biosnap = [True] * n_drugs
    runtime.in_mendeley = [False] * n_drugs
    runtime.in_drugbank = [False] * n_drugs
    runtime.source_ids = [[did] for did in runtime.drug_ids]
    runtime.catalog_drug_names = [None] * n_drugs

    runtime.metadata = _review1_metadata(runtime, cfg, runtime.checkpoint_sha256 or "")
    band_lo = max(0.0, runtime.threshold - ABSTENTION_HALF_WIDTH)
    band_hi = min(1.0, runtime.threshold + ABSTENTION_HALF_WIDTH)
    runtime.calibration = {
        "operating_probability": "raw_sigmoid",
        "platt_temperature_applied": False,
        "operating_threshold": runtime.threshold,
        "recommended_operating_threshold": runtime.threshold,
        "recommended_operating_mode": "legacy_raw_0.36",
        "threshold_source": "checkpoint_config_default_raw_0.36",
        "legacy_default_threshold": DEFAULT_THRESHOLD,
        "platt": None,
        "temperature": None,
        "calibration_fit_source": "not_applicable_review1_frozen_anchor",
        "abstention_half_width": ABSTENTION_HALF_WIDTH,
        "abstention_band": [band_lo, band_hi],
        "abstention_rule": (
            "p < lower => negative/low-risk; lower <= p <= upper => ABSTAIN/manual review; "
            "p > upper => alert/positive"
        ),
        "cross_db_platt_temperature_recommended": False,
        "policy": (
            "Legacy Review 1 frozen anchor retained for reproducibility; raw 0.36 cutoff preserved. "
            "Abstention band is a UI guardrail only; no cross-database calibration audit exists for this anchor."
        ),
    }
    runtime.warnings = [
        {
            "code": "REVIEW1_FROZEN_ANCHOR",
            "severity": "info",
            "message": (
                "Serving the frozen Review 1 anchor checkpoints/model.pt (not retrained); legacy 0.36 raw "
                "threshold preserved for backward compatibility."
            ),
        },
        {
            "code": "CALIBRATION_UNVERIFIED",
            "severity": "warning",
            "message": (
                "Raw sigmoid probabilities are not calibrated for clinical risk; severity head is exploratory "
                "(~0.32 accuracy). The ±0.10 abstention band is a UI guardrail only for this anchor."
            ),
        },
    ]
    runtime.domain_shift_warnings = [
        {
            "code": "EXTERNAL_UNSEEN_OOD",
            "severity": "warning",
            "applies_to": "unseen SMILES / non-BioSNAP inputs",
            "message": (
                "Inputs outside the 645-drug BioSNAP catalog (unseen SMILES or external drug IDs) are "
                "out-of-distribution for the frozen Review 1 anchor; KG half is zero-padded for unseen molecules."
            ),
        }
    ]
    runtime.severity_note = (
        f"Exploratory (~{runtime.metrics['test_severity_accuracy']:.2f} accuracy); "
        "treat as non-clinical research signal."
        if runtime.metrics.get("test_severity_accuracy") is not None
        else "Exploratory (~0.32 accuracy); treat as non-clinical research signal."
    )
    return runtime


def _load_phase2_runtime(variant_id: str) -> InferenceRuntime:
    if variant_id not in PHASE2_VARIANTS:
        raise RuntimeError(f"Not a Phase 2 variant: {variant_id}")
    variant_def = PHASE2_VARIANTS[variant_id]
    ckpt_path: Path = variant_def["checkpoint"]
    if not ckpt_path.exists():
        raise RuntimeError(f"Phase 2 checkpoint not found: {ckpt_path}")

    runtime = InferenceRuntime(variant_id, str(variant_def["label"]))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or {}
    runtime.config = dict(cfg)
    runtime.metrics = dict(ckpt.get("metrics") or {})
    runtime.drug_dim = int(cfg.get("drug_dim", DRUG_DIM))
    runtime.extra_pair_dim = int(cfg.get("extra_pair_dim", EXTRA_PAIR_DIM))
    enc_dim = runtime.drug_dim // 2
    use_db = bool(variant_def.get("use_db"))
    runtime.use_missing_modality = bool(
        cfg.get("use_missing_modality", cfg.get("has_smiles_gating", variant_id == "phase2_c"))
    )
    runtime.add_reverse_edges = bool(cfg.get("add_reverse_edges", True))
    runtime.reverse_relation_ids = cfg.get(
        "reverse_relation_ids", [1, 0, 2, 3, 4] if use_db else [1, 0, 2]
    )
    runtime.checkpoint_path = str(ckpt_path)
    runtime.checkpoint_variant = cfg.get("variant", variant_def.get("short"))
    runtime.checkpoint_sha256 = _sha256_file(ckpt_path)
    runtime.modality_coverage = _collect_external_coverage()
    runtime.threshold = float(cfg.get("threshold", DEFAULT_THRESHOLD))

    graphs_all = torch.load(CACHE_DIR / "unified_graphs.pt", map_location="cpu", weights_only=False)
    with np.load(CACHE_DIR / "unified_features.npz") as npz:
        features_all = npz["features"]
        tanimoto_all = npz["tanimoto"]
        max_warm_all = npz["max_warm"]
        top5_warm_all = npz["top5_warm"]
        has_structure_all = npz["has_structure"].astype(bool)

    drugs = pd.read_parquet(MULTISOURCE_V2_DIR / "drugs.parquet")
    n_drugs = int(cfg.get("n_drugs", variant_def.get("n_drugs", 4800)))
    n_drugs = min(n_drugs, len(graphs_all), len(features_all), len(drugs))
    runtime.n_drugs = n_drugs

    kg_path = MULTISOURCE_V2_DIR / "kg_unified.pt" if use_db else PROC / "kg.pt"
    kg = torch.load(kg_path, map_location="cpu", weights_only=False)

    features = features_all[:n_drugs].astype(np.float32)
    tanimoto_np = tanimoto_all[:n_drugs, :n_drugs].astype(np.float32)
    max_warm_np = max_warm_all[:n_drugs].astype(np.float32)
    top5_warm_np = top5_warm_all[:n_drugs].astype(np.float32)
    has_structure = has_structure_all[:n_drugs].astype(bool)
    runtime.chem_dim = int(features.shape[1])

    graphs = [graphs_all[i] for i in range(n_drugs)]
    for i, g in enumerate(graphs):
        g.chem = torch.from_numpy(features[i]).unsqueeze(0)
        g.has_structure = torch.tensor([bool(has_structure[i])], dtype=torch.bool)
        if not hasattr(g, "smiles"):
            g.smiles = ""

    catalog_df = drugs.iloc[:n_drugs]
    runtime.drug_ids = [str(x) for x in catalog_df["drug_id"].astype(str).tolist()]
    runtime.smiles_list = [getattr(g, "smiles", "") or "" for g in graphs]
    runtime.has_smiles = [bool(x) for x in has_structure.tolist()]
    raw_sources = catalog_df["structure_source"].fillna("").astype(str).tolist()
    runtime.structure_source = [
        (raw_sources[i] if runtime.has_smiles[i] and raw_sources[i] else "missing_structure")
        for i in range(n_drugs)
    ]

    runtime.id_to_idx = {str(i): i for i in range(n_drugs)}
    for idx, did in enumerate(runtime.drug_ids):
        runtime.id_to_idx.setdefault(did.strip().lower(), idx)
    if "biosnap_drug_id" in catalog_df.columns:
        for idx, alias in enumerate(catalog_df["biosnap_drug_id"].fillna("").astype(str).tolist()):
            if alias:
                runtime.id_to_idx.setdefault(alias.strip().lower(), idx)
    for col in ("db_ids", "source_ids"):
        if col in catalog_df.columns:
            for idx, blob in enumerate(catalog_df[col].fillna("").astype(str).tolist()):
                for token in blob.split("|"):
                    token = token.strip().lower()
                    if token:
                        runtime.id_to_idx.setdefault(token, idx)

    runtime.in_biosnap = [bool(x) for x in catalog_df["in_biosnap"].fillna(False).astype(bool).tolist()]
    runtime.in_mendeley = [bool(x) for x in catalog_df["in_mendeley"].fillna(False).astype(bool).tolist()]
    runtime.in_drugbank = [bool(x) for x in catalog_df["in_drugbank"].fillna(False).astype(bool).tolist()]
    runtime.source_ids = [str(x).split("|") if str(x) else [] for x in catalog_df["source_ids"].fillna("").astype(str).tolist()]
    if "drugbank_name" in catalog_df.columns:
        runtime.catalog_drug_names = [
            (str(x) if pd.notna(x) and str(x).strip() else None) for x in catalog_df["drugbank_name"].tolist()
        ]
    else:
        runtime.catalog_drug_names = [None] * n_drugs
    base_names = load_drug_names()
    runtime.names = {}
    for idx, did in enumerate(runtime.drug_ids):
        if did in base_names:
            runtime.names[did] = base_names[did]
        elif runtime.catalog_drug_names[idx]:
            runtime.names[did] = {"name": runtime.catalog_drug_names[idx] or did}

    pairs = torch.load(PROC / "pairs.pt", map_location="cpu", weights_only=False)
    val_cold, test_cold, all_cold = _cold_split_from_pairs(pairs, seed=0)
    runtime.val_cold_set = set(val_cold)
    runtime.test_cold_set = set(test_cold)
    runtime.cold_set = set(all_cold)
    runtime.warm_indices = sorted(
        i for i in range(min(645, n_drugs)) if i not in runtime.cold_set
    )

    runtime.gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS) if _HAS_RDKIT else None
    runtime.gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS) if _HAS_RDKIT else None
    # Catalog RDKit fingerprints are built lazily via _phase2_aux_context() only if an unseen SMILES arrives.

    mol_enc = MolGATEncoder(
        in_dim=int(graphs[0].x.shape[1]) if graphs else 23,
        edge_dim=int(graphs[0].edge_attr.shape[1]) if graphs else 6,
        chem_dim=runtime.chem_dim,
        out_dim=enc_dim,
        use_missing_modality=runtime.use_missing_modality,
    ).to(runtime.device)
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]),
        num_relations=int(kg["num_relations"]),
        chem_dim=runtime.chem_dim,
        n_drugs=n_drugs,
        out_dim=enc_dim,
        add_reverse_edges=runtime.add_reverse_edges,
        reverse_relation_ids=runtime.reverse_relation_ids,
    ).to(runtime.device)
    decoder = PairDecoder(drug_dim=runtime.drug_dim, extra_dim=runtime.extra_pair_dim).to(runtime.device)

    mol_enc.load_state_dict(ckpt["mol_encoder"])
    kg_enc.load_state_dict(ckpt["kg_encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()
    runtime.mol_enc = mol_enc
    runtime.kg_enc = kg_enc
    runtime.decoder = decoder

    all_cold_mask = torch.zeros(n_drugs, dtype=torch.bool)
    for c in runtime.cold_set:
        if 0 <= c < n_drugs:
            all_cold_mask[c] = True
    all_cold_mask_dev = all_cold_mask.to(runtime.device)
    runtime.all_cold_mask_t = all_cold_mask_dev
    has_structure_t = torch.from_numpy(has_structure).to(runtime.device)
    runtime.has_structure_t = has_structure_t
    chem_dev = torch.from_numpy(features).float().to(runtime.device)
    kg_edge_index = kg["edge_index"].long().to(runtime.device)
    kg_edge_type = kg["edge_type"].long().to(runtime.device)

    with torch.no_grad():
        loader = DataLoader(graphs, batch_size=256, shuffle=False)
        zg_parts: list[torch.Tensor] = []
        for b in loader:
            mol_kwargs: dict[str, Any] = {"chem_feat": b.chem.to(runtime.device)}
            if runtime.use_missing_modality:
                mol_kwargs["has_structure"] = b.has_structure.view(-1).to(runtime.device)
            zg_parts.append(
                mol_enc(
                    b.x.to(runtime.device),
                    b.edge_index.to(runtime.device),
                    b.edge_attr.to(runtime.device),
                    b.batch.to(runtime.device),
                    **mol_kwargs,
                )
            )
        zg = torch.cat(zg_parts, dim=0)
        zk = kg_enc(
            kg_edge_index,
            kg_edge_type,
            drug_chem_feat=chem_dev,
            id_dropout=0.0,
            cold_mask=all_cold_mask_dev,
            has_structure=has_structure_t if runtime.use_missing_modality else None,
        )[:n_drugs]
        runtime.embeddings = torch.cat([zg, zk], dim=-1)

    runtime.tanimoto = torch.from_numpy(tanimoto_np).to(runtime.device)
    runtime.max_warm = torch.from_numpy(max_warm_np).to(runtime.device)
    runtime.top5_warm = torch.from_numpy(top5_warm_np).to(runtime.device)

    runtime.metadata = _phase2_metadata(
        runtime, cfg, runtime.checkpoint_sha256 or "", variant_def
    )
    calibration, warnings, domain_shift_warnings = _phase2_calibration(
        runtime, cfg, variant_def
    )
    runtime.calibration = calibration
    runtime.warnings = warnings
    runtime.domain_shift_warnings = domain_shift_warnings
    runtime.severity_note = (
        f"Exploratory (~{runtime.metrics['test_severity_accuracy']:.2f} accuracy); "
        "treat as non-clinical research signal."
        if runtime.metrics.get("test_severity_accuracy") is not None
        else "Exploratory (~0.32 accuracy); treat as non-clinical research signal."
    )
    return runtime


def _get_or_load_runtime(variant_id: str) -> InferenceRuntime:
    canonical = _canonical_variant(variant_id) or variant_id
    with _RUNTIME_LOCK:
        cached = _RUNTIMES.get(canonical)
        if cached is not None:
            return cached
        if canonical == "review1_anchor":
            runtime = _load_review1_runtime()
        elif canonical in PHASE2_VARIANTS:
            runtime = _load_phase2_runtime(canonical)
        else:
            raise RuntimeError(f"Unknown variant: {variant_id}")
        _RUNTIMES[canonical] = runtime
        return runtime


def _resolve_runtime(
    requested_variant: str | None,
) -> tuple[InferenceRuntime, str, str, bool, str | None]:
    requested_raw = str(requested_variant) if requested_variant else DEFAULT_VARIANT
    canonical = _canonical_variant(requested_raw)
    if canonical == "review1_anchor":
        try:
            runtime = _get_or_load_runtime("review1_anchor")
        except Exception as exc:  # pragma: no cover - fatal startup/data failure
            raise HTTPException(status_code=503, detail=f"Review 1 anchor unavailable: {exc}") from exc
        return runtime, requested_raw, runtime.variant_id, False, None

    if canonical is None:
        reason = f"Unknown variant {requested_raw!r}; served review1_anchor fallback."
        log.warning(reason)
        try:
            runtime = _get_or_load_runtime("review1_anchor")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=reason + f" Review 1 unavailable: {exc}") from exc
        return runtime, requested_raw, runtime.variant_id, True, reason

    try:
        runtime = _get_or_load_runtime(canonical)
        return runtime, requested_raw, runtime.variant_id, False, None
    except Exception as exc:
        reason = f"Failed to load variant {canonical!r}: {exc}; served review1_anchor fallback."
        log.exception(reason)
        try:
            runtime = _get_or_load_runtime("review1_anchor")
        except Exception as exc2:
            raise HTTPException(status_code=503, detail=reason + f" Review 1 unavailable: {exc2}") from exc2
        return runtime, requested_raw, runtime.variant_id, True, reason


def _warnings_with_fallback(
    runtime: InferenceRuntime, fallback_applied: bool, fallback_reason: str | None
) -> list[dict[str, Any]]:
    warnings = list(runtime.warnings)
    if fallback_applied and fallback_reason:
        warnings.insert(
            0,
            {
                "code": "FALLBACK_TO_REVIEW1_ANCHOR",
                "severity": "warning",
                "message": fallback_reason,
            },
        )
    return warnings


def _variant_descriptor(variant_id: str) -> dict[str, Any]:
    if variant_id == "review1_anchor":
        threshold = DEFAULT_THRESHOLD
        if _RUNTIMES.get(variant_id) is not None:
            threshold = _RUNTIMES[variant_id].threshold
        else:
            ckpt = None
            try:
                if CKPT_PATH.exists():
                    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
                    cfg = ckpt.get("config") or {}
                    threshold = float(cfg.get("threshold", DEFAULT_THRESHOLD))
            except Exception:
                threshold = DEFAULT_THRESHOLD
        return {
            "id": variant_id,
            "label": "Standard (BioSNAP)",
            "checkpoint": str(CKPT_PATH),
            "available": CKPT_PATH.exists(),
            "loaded": variant_id in _RUNTIMES,
            "is_default": True,
            "is_phase2": False,
            "threshold": threshold,
            "legacy_default_threshold": DEFAULT_THRESHOLD,
            "aliases": sorted(k for k, v in VARIANT_ALIASES.items() if v == variant_id and k != variant_id),
            "description": "Standard model for familiar and unseen BioSNAP drugs.",
        }

    variant_def = PHASE2_VARIANTS[variant_id]
    threshold = None
    best_epoch = None
    ablation = _read_ablation_results()
    if ablation:
        vv = (ablation.get("variants") or {}).get(variant_def.get("short"), {})
        cfg = vv.get("config") or {}
        if cfg.get("threshold") is not None:
            threshold = float(cfg["threshold"])
        elif vv.get("best_val_threshold") is not None:
            threshold = float(vv["best_val_threshold"])
        best_epoch = (cfg.get("training") or {}).get("best_epoch", vv.get("best_epoch"))
    return {
        "id": variant_id,
        "label": variant_def["label"],
        "short_variant": variant_def["short"],
        "variant_full": variant_def["variant_full"],
        "checkpoint": str(variant_def["checkpoint"]),
        "available": variant_def["checkpoint"].exists(),
        "loaded": variant_id in _RUNTIMES,
        "is_default": False,
        "is_phase2": True,
        "threshold": threshold,
        "legacy_default_threshold": DEFAULT_THRESHOLD,
        "best_epoch": best_epoch,
        "aliases": sorted(k for k, v in VARIANT_ALIASES.items() if v == variant_id and k != variant_id),
        "description": {
            "phase2_a": "BioSNAP-only model (645 catalog drugs).",
            "phase2_b": "Multi-source model using BioSNAP and cross-database drug records (4,800 catalog drugs).",
            "phase2_c": "Multi-source model with automatic handling for missing structures (4,800 catalog drugs).",
        }.get(variant_id, ""),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    with _RUNTIME_LOCK:
        _RUNTIMES.clear()
    # Preserve existing startup contract: Review 1 anchor is loaded eagerly and
    # Phase 2 variants are lazy-loaded on first request.
    _get_or_load_runtime("review1_anchor")
    yield
    with _RUNTIME_LOCK:
        _RUNTIMES.clear()


app = FastAPI(title="NEXUSDDI API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _featurize_unseen_smiles(
    runtime: InferenceRuntime, smiles: str
) -> tuple[torch.Tensor, float, float, str]:
    """Featurize an unseen SMILES string and compute its fused embedding + warm priors."""
    if not _HAS_RDKIT or runtime.mol_enc is None or runtime.embeddings is None:
        raise HTTPException(status_code=500, detail="RDKit or model state not initialized.")

    try:
        g = smiles_to_graph(smiles)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    gen4 = runtime.gen4 or rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    gen6 = runtime.gen6 or rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)
    fpm, rdesc, rfp = _extract_raw_chem_and_fp(smiles, gen4, gen6)
    if rfp is None:
        raise HTTPException(status_code=400, detail=f"Invalid SMILES for fingerprint generation: {smiles!r}")

    if runtime.is_phase2:
        aux = _phase2_aux_context()
        desc_mean = aux["desc_mean"]
        desc_std = aux["desc_std"]
        warm_ref_fps = aux["warm_ref_fps"]
        if warm_ref_fps:
            sims = np.asarray(
                DataStructs.BulkTanimotoSimilarity(rfp, warm_ref_fps), dtype=np.float32
            )
            max_w = float(sims.max())
            k = min(5, len(sims))
            top5_w = float(np.mean(np.sort(sims)[-k:]))
        else:
            max_w, top5_w = 0.0, 0.0
    else:
        assert runtime.desc_mean is not None and runtime.desc_std is not None
        desc_mean = runtime.desc_mean
        desc_std = runtime.desc_std
        sims_to_known = np.zeros(runtime.n_drugs, dtype=np.float32)
        for i, ref_fp in enumerate(runtime.rd_fps or []):
            if ref_fp is not None:
                sims_to_known[i] = float(DataStructs.TanimotoSimilarity(rfp, ref_fp))
        warm_arr = np.array(runtime.warm_indices, dtype=np.int64)
        max_w, top5_w = _compute_warm_stats(sims_to_known, warm_arr)

    norm_desc = np.clip((rdesc - desc_mean) / desc_std, -5.0, 5.0).astype(np.float32)
    base_vec = np.concatenate([fpm, norm_desc], axis=0).astype(np.float32)
    full_vec = np.concatenate([base_vec, np.array([max_w, top5_w], dtype=np.float32)], axis=0)

    batch_vec = torch.zeros(1, dtype=torch.long, device=runtime.device)
    chem_t = torch.from_numpy(full_vec).unsqueeze(0).to(runtime.device)

    with torch.no_grad():
        mol_kwargs: dict[str, Any] = {"chem_feat": chem_t}
        if runtime.use_missing_modality:
            mol_kwargs["has_structure"] = torch.tensor(
                [True], dtype=torch.bool, device=runtime.device
            )
        zg = runtime.mol_enc(
            g.x.to(runtime.device),
            g.edge_index.to(runtime.device),
            g.edge_attr.to(runtime.device),
            batch_vec,
            **mol_kwargs,
        )
        # Unseen molecule has no KG node; zero-pad KG half to match [zg, zk] contract.
        zk = torch.zeros_like(zg)
        emb = torch.cat([zg, zk], dim=-1).squeeze(0)

    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    return emb, max_w, top5_w, canon


def _rdkit_fp_for_catalog_index(runtime: InferenceRuntime, idx: int) -> Any:
    if runtime.rd_fps is not None and 0 <= idx < len(runtime.rd_fps):
        fp = runtime.rd_fps[idx]
        if fp is not None:
            return fp
    if runtime.is_phase2:
        aux = _phase2_aux_context()
        fps = aux.get("rd_fps") or []
        if 0 <= idx < len(fps):
            return fps[idx]
    return None


def _catalog_node_payload(runtime: InferenceRuntime, idx: int, slot: int, label: str | None) -> dict[str, Any]:
    has_smiles = bool(runtime.has_smiles[idx])
    node: dict[str, Any] = {
        "slot": slot,
        "name": label or runtime.drug_ids[idx],
        "drug_id": runtime.drug_ids[idx],
        "drug_index": idx,
        "smiles": runtime.smiles_list[idx],
        "source": "catalog",
        "has_smiles": has_smiles,
        "structure_source": runtime.structure_source[idx],
        "modality_badge": _modality_badge(runtime, has_smiles),
        "is_cold_drug": idx in runtime.cold_set,
    }
    if runtime.in_biosnap is not None:
        node["in_biosnap"] = bool(runtime.in_biosnap[idx])
    if runtime.in_mendeley is not None:
        node["in_mendeley"] = bool(runtime.in_mendeley[idx])
    if runtime.in_drugbank is not None:
        node["in_drugbank"] = bool(runtime.in_drugbank[idx])
    if runtime.source_ids is not None:
        node["source_ids"] = list(runtime.source_ids[idx])
    if runtime.catalog_drug_names is not None and runtime.catalog_drug_names[idx]:
        node["catalog_name"] = runtime.catalog_drug_names[idx]
    return node


def _node_domain_flags(node: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if node.get("source") == "unseen_smiles_rdkit":
        flags.append("unseen_smiles_ood")
    else:
        if node.get("in_biosnap") is False:
            flags.append("non_biosnap_catalog")
        if node.get("in_drugbank"):
            flags.append("drugbank_catalog")
        if node.get("in_mendeley"):
            flags.append("mendeley_catalog")
    return flags


@app.get("/variants")
def list_variants() -> dict[str, Any]:
    order = ["review1_anchor", "phase2_a", "phase2_b", "phase2_c"]
    return {
        "default_variant": DEFAULT_VARIANT,
        "fallback_variant": "review1_anchor",
        "variants": [_variant_descriptor(vid) for vid in order],
    }


@app.get("/health")
def health(variant: str | None = Query(default=None, description="Variant id (default review1_anchor)")) -> dict[str, Any]:
    runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(variant)
    sc_cov = runtime.modality_coverage.get("structure_cache") or {}
    ms_cov = runtime.modality_coverage.get("multisource") or {}
    served_cov = _served_catalog_coverage(runtime)
    return {
        "status": "ok",
        "device": str(runtime.device),
        "default_threshold": runtime.threshold,
        "requested_variant": requested,
        "served_variant": served,
        "variant": served,
        "variant_label": runtime.label,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
        "drug_dim": runtime.drug_dim,
        "chem_dim": runtime.chem_dim,
        "cached_drugs": runtime.n_drugs,
        "rdkit_available": _HAS_RDKIT,
        "checkpoint": runtime.checkpoint_path,
        "checkpoint_variant": runtime.checkpoint_variant,
        "checkpoint_sha256": runtime.checkpoint_sha256,
        "use_missing_modality": bool(runtime.use_missing_modality),
        "has_smiles_gating": bool(runtime.use_missing_modality),
        "add_reverse_edges": bool(runtime.add_reverse_edges),
        "reverse_relation_ids": runtime.reverse_relation_ids,
        "model_metadata": runtime.metadata,
        "calibration": runtime.calibration,
        "warnings": _warnings_with_fallback(runtime, fallback_applied, fallback_reason),
        "domain_shift_warnings": runtime.domain_shift_warnings,
        "modality_coverage": {
            "served_catalog_with_structure": served_cov["n_with_structure"],
            "served_catalog_missing_structure": served_cov["n_missing_structure"],
            "served_catalog_coverage_fraction": served_cov["coverage_fraction"],
            "structure_cache_coverage_fraction": sc_cov.get("coverage_fraction"),
            "structure_cache_n_edge_drugs": sc_cov.get("n_edge_drugs"),
            "structure_cache_n_resolved": sc_cov.get("n_resolved_has_smiles"),
            "structure_cache_n_missing": sc_cov.get("n_unresolved_missing_structure"),
            "multisource_unified_drugs_with_smiles": ms_cov.get("unified_drugs_with_smiles"),
            "multisource_unified_drugs_missing_smiles": ms_cov.get("unified_drugs_missing_smiles"),
        },
        "severity_note": runtime.severity_note,
    }


@app.get("/modality-coverage")
def modality_coverage(
    variant: str | None = Query(default=None, description="Variant id (default review1_anchor)")
) -> dict[str, Any]:
    """Expose structure-cache, multi-source and served-catalog modality coverage."""
    runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(variant)
    payload = _build_modality_coverage_payload(runtime)
    payload["requested_variant"] = requested
    payload["served_variant"] = served
    payload["fallback_applied"] = fallback_applied
    payload["fallback_reason"] = fallback_reason
    payload["warnings"] = _warnings_with_fallback(runtime, fallback_applied, fallback_reason)
    payload["model_metadata"] = runtime.metadata
    return payload


@app.get("/drugs")
def list_drugs(
    q: str | None = Query(default=None, description="Search by drug ID or SMILES substring"),
    limit: int = Query(default=100, ge=1, le=5000),
    variant: str | None = Query(default=None, description="Variant id (default review1_anchor)"),
) -> dict[str, Any]:
    runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(variant)
    query = (q or "").strip().lower()
    items = []
    for idx in range(runtime.n_drugs):
        did = runtime.drug_ids[idx]
        smi = runtime.smiles_list[idx]
        if query and query not in did.lower() and query not in smi.lower() and query != str(idx):
            continue
        items.append(
            {
                "index": idx,
                "drug_id": did,
                "smiles": smi,
                "has_smiles": bool(runtime.has_smiles[idx]),
                "structure_source": runtime.structure_source[idx],
                "modality_badge": _modality_badge(runtime, bool(runtime.has_smiles[idx])),
                "is_cold_drug": idx in runtime.cold_set,
            }
        )
        if len(items) >= limit:
            break
    return {
        "requested_variant": requested,
        "served_variant": served,
        "variant": served,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
        "total_cached": runtime.n_drugs,
        "returned": len(items),
        "drugs": items,
    }


@app.post("/predict-regimen")
def predict_regimen(
    req: PredictRegimenRequest,
    variant: str | None = Query(default=None, description="Optional variant query override"),
) -> dict[str, Any]:
    query_variant = variant if isinstance(variant, str) else None
    requested_variant = req.variant or query_variant or DEFAULT_VARIANT
    runtime, requested, served, fallback_applied, fallback_reason = _resolve_runtime(requested_variant)
    if runtime.decoder is None or runtime.embeddings is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    threshold = float(req.threshold) if req.threshold is not None else float(runtime.threshold)
    band_lo = max(0.0, threshold - ABSTENTION_HALF_WIDTH)
    band_hi = min(1.0, threshold + ABSTENTION_HALF_WIDTH)

    resolved_nodes: list[dict[str, Any]] = []
    node_embs: list[torch.Tensor] = []
    node_max_warm: list[float] = []
    node_top5_warm: list[float] = []
    known_indices: list[int | None] = []
    tanimoto_lookup: dict[tuple[int, int], float] = {}

    for pos_i, item in enumerate(req.drugs):
        matched_idx: int | None = None
        if item.drug_id is not None:
            key = str(item.drug_id).strip().lower()
            matched_idx = runtime.id_to_idx.get(key)
            if matched_idx is None and not item.smiles:
                raise HTTPException(status_code=404, detail=f"Unknown drug_id: {item.drug_id!r}")

        if matched_idx is not None:
            emb = runtime.embeddings[matched_idx]
            mw = float(runtime.max_warm[matched_idx].item())
            t5 = float(runtime.top5_warm[matched_idx].item())
            resolved_nodes.append(_catalog_node_payload(runtime, matched_idx, pos_i, item.label))
            node_embs.append(emb)
            node_max_warm.append(mw)
            node_top5_warm.append(t5)
            known_indices.append(matched_idx)
        else:
            assert item.smiles is not None
            emb, mw, t5, canon_smi = _featurize_unseen_smiles(runtime, item.smiles.strip())
            resolved_nodes.append(
                {
                    "slot": pos_i,
                    "name": item.label or f"Unseen_SMILES_{pos_i + 1}",
                    "drug_id": None,
                    "drug_index": None,
                    "smiles": canon_smi,
                    "source": "unseen_smiles_rdkit",
                    "has_smiles": True,
                    "structure_source": "rdkit_unseen_smiles",
                    "modality_badge": "structure_available",
                    "is_cold_drug": True,
                    "in_biosnap": False,
                    "in_mendeley": False,
                    "in_drugbank": False,
                    "source_ids": [],
                }
            )
            node_embs.append(emb)
            node_max_warm.append(mw)
            node_top5_warm.append(t5)
            known_indices.append(None)

    # Pairwise Tanimoto similarity across resolved regimen slots
    for i in range(len(resolved_nodes)):
        tanimoto_lookup[(i, i)] = 1.0
        for j in range(i + 1, len(resolved_nodes)):
            ki, kj = known_indices[i], known_indices[j]
            if ki is not None and kj is not None and runtime.tanimoto is not None:
                sim = float(runtime.tanimoto[ki, kj].item())
            elif _HAS_RDKIT:
                if ki is not None:
                    fp_i = _rdkit_fp_for_catalog_index(runtime, ki)
                else:
                    fp_i = runtime.gen4.GetFingerprint(
                        Chem.MolFromSmiles(resolved_nodes[i]["smiles"])
                    )
                if kj is not None:
                    fp_j = _rdkit_fp_for_catalog_index(runtime, kj)
                else:
                    fp_j = runtime.gen4.GetFingerprint(
                        Chem.MolFromSmiles(resolved_nodes[j]["smiles"])
                    )
                sim = float(DataStructs.TanimotoSimilarity(fp_i, fp_j)) if (fp_i and fp_j) else 0.0
            else:
                sim = 0.0
            tanimoto_lookup[(i, j)] = sim
            tanimoto_lookup[(j, i)] = sim

    pair_list = list(combinations(range(len(resolved_nodes)), 2))
    za = torch.stack([node_embs[i] for i, _ in pair_list], dim=0)
    zb = torch.stack([node_embs[j] for _, j in pair_list], dim=0)

    extra_rows = []
    for i, j in pair_list:
        sim_ab = tanimoto_lookup[(i, j)]
        mw_a, mw_b = node_max_warm[i], node_max_warm[j]
        t5_a, t5_b = node_top5_warm[i], node_top5_warm[j]
        extra_rows.append(
            [
                sim_ab,
                min(mw_a, mw_b),
                max(mw_a, mw_b),
                min(t5_a, t5_b),
                max(t5_a, t5_b),
            ]
        )
    extra_t = torch.tensor(extra_rows, dtype=torch.float32, device=runtime.device)

    with torch.no_grad():
        out = runtime.decoder(za, zb, extra_feat=extra_t)
        probs = out["prob"].cpu().numpy()
        sev_logits = out["severity_logits"].cpu().numpy()
        sev_probs = torch.softmax(out["severity_logits"], dim=-1).cpu().numpy()
        gates = out["explain_gate"].cpu().numpy()

    interactions = []
    review_counts = {
        "alert_high_confidence": 0,
        "abstain_manual_review": 0,
        "below_threshold": 0,
    }
    for idx_p, (i, j) in enumerate(pair_list):
        prob = float(probs[idx_p])
        sev_idx = int(sev_logits[idx_p].argmax())
        gate_vec = gates[idx_p]
        top_dims = np.argsort(gate_vec)[::-1][: req.top_k_explain]
        in_band = bool(band_lo <= prob <= band_hi)
        if prob > band_hi:
            review_status = "alert_high_confidence"
        elif prob >= band_lo:
            review_status = "abstain_manual_review"
        else:
            review_status = "below_threshold"
        review_counts[review_status] += 1
        node_flags = sorted(set(_node_domain_flags(resolved_nodes[i]) + _node_domain_flags(resolved_nodes[j])))
        interactions.append(
            {
                "drug_a": resolved_nodes[i],
                "drug_b": resolved_nodes[j],
                "probability": round(prob, 4),
                "alert": bool(prob >= threshold),
                "threshold_used": threshold,
                "in_abstention_band": in_band,
                "abstention_band_lower": band_lo,
                "abstention_band_upper": band_hi,
                "review_status": review_status,
                "domain_shift_flags": node_flags,
                "domain_shift_warning": bool(node_flags),
                "tanimoto_similarity": round(tanimoto_lookup[(i, j)], 4),
                "severity": {
                    "predicted_class": sev_idx,
                    "label": SEV_LABELS[sev_idx],
                    "probabilities": [round(float(x), 4) for x in sev_probs[idx_p]],
                    "exploratory": True,
                },
                "explanation": {
                    "method": "decoder_explain_gate_and_tanimoto",
                    "mean_gate_activation": round(float(gate_vec.mean()), 4),
                    "top_embedding_dims": [
                        {"dim": int(d), "gate_weight": round(float(gate_vec[d]), 4)}
                        for d in top_dims
                    ],
                },
            }
        )

    interactions.sort(key=lambda r: r["probability"], reverse=True)
    active_calibration = dict(runtime.calibration)
    active_calibration["active_threshold"] = threshold
    active_calibration["active_abstention_band"] = [band_lo, band_hi]
    return {
        "requested_variant": requested,
        "served_variant": served,
        "variant": served,
        "variant_label": runtime.label,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
        "model_metadata": runtime.metadata,
        "calibration": active_calibration,
        "warnings": _warnings_with_fallback(runtime, fallback_applied, fallback_reason),
        "domain_shift_warnings": runtime.domain_shift_warnings,
        "threshold": threshold,
        "abstention_band": {
            "half_width": ABSTENTION_HALF_WIDTH,
            "lower": band_lo,
            "upper": band_hi,
            "rule": (
                "p < lower => negative/low-risk; lower <= p <= upper => ABSTAIN/manual review; "
                "p > upper => alert/positive"
            ),
        },
        "regimen_size": len(resolved_nodes),
        "total_pairs_evaluated": len(interactions),
        "alerts_triggered": sum(1 for r in interactions if r["alert"]),
        "regimen_review_summary": {
            "counts": review_counts,
            "total_pairs": len(interactions),
            "any_abstain": review_counts["abstain_manual_review"] > 0,
            "any_domain_shift": any(r["domain_shift_warning"] for r in interactions),
            "abstention_band_lower": band_lo,
            "abstention_band_upper": band_hi,
        },
        "drugs": resolved_nodes,
        "interactions": interactions,
        "disclaimer": "Experimental research decision-support output (TRL 3-4); severity estimates are exploratory.",
    }


class _DefaultRuntimeProxy:
    """Expose the active default (review1_anchor) runtime as STATE for workspace callers."""

    def __getattr__(self, name: str) -> Any:
        return getattr(_get_or_load_runtime(DEFAULT_VARIANT), name)


STATE = _DefaultRuntimeProxy()

# The workspace router is registered last so it can reuse the screening path above.
from api.v1 import build_router  # noqa: E402

app.include_router(build_router(), prefix="/api/v1")
