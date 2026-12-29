"""Phase 2 GPU-ready 3-way ablation trainer for NEXUSDDI.

Trains variants a/b/c from the cleaned, self-loop-free multi-source snapshot
(``data/processed/multisource_v2``) with real end-to-end gradients and optional
CUDA mixed precision (``torch.cuda.amp.autocast``), gradient accumulation,
early stopping, and LR scheduling.

Variants
--------
a  BioSNAP-only (clean BioSNAP pairs + BioSNAP KG)
b  Multi-source masked (BioSNAP + DrugBank disjoint pairs; DrugBank-only rows
   keep severity_label=-100 / severity_loss_mask=0; no missing-modality gating)
c  Same as b plus has-structure / missing-modality gating

Outputs (defaults)
------------------
checkpoints/phase2/variant_{a,b,c}_best.pt
results/phase2/loss_curves_abc.png
results/phase2/ablation_summary.json
results/phase2/ablation_summary.csv

Usage:
    python scripts/run_phase2_ablations_gpu.py --device cuda \
        --epochs 50 --patience 10 --batch-size 4096 --output-dir results/phase2 \
        --checkpoint-dir checkpoints/phase2

A fast CPU validation smoke can be run into separate paths:
    python scripts/run_phase2_ablations_gpu.py --device cpu --epochs 1 \
        --batch-size 128 --max-batches-per-epoch 1 --bootstrap 0 \
        --output-dir results/phase2/smoke_cpu \
        --checkpoint-dir checkpoints/phase2/smoke_cpu
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.suite_common import (
    DEFAULT_ALERT_THRESHOLD,
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    SEV_BINS,
    SEV_WEIGHT,
    build_warm_val_test,
    cold_split_from_pairs,
    make_xy,
    set_seed,
    split_3way,
)
from utils.calibration import (
    apply_platt,
    apply_temperature,
    best_f1_threshold,
    binary_metrics,
    bootstrap_ci,
    fit_platt,
    fit_temperature,
    logit_from_prob,
    raw_threshold_equivalent,
)
from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.pair_utils import canonical_pair, positive_degrees, sample_degree_matched_hard_negatives
from utils.rdkit_parser import smiles_to_graph
from utils.structure import compute_feature_bundle, dummy_missing_graph

VARIANT_FULL = {
    "a": "a_biosnap_only",
    "b": "b_multisource_masked",
    "c": "c_multisource_masked_has_smiles_gating",
}
LANE_TO_SHORT = {v: k for k, v in VARIANT_FULL.items()}

# Phase 1 CPU smoke reference anchors (reported only for comparison).
PHASE1_CPU_SMOKE = {
    "a": {
        "biosnap_cold_test_auroc": 0.5975347375452095,
        "biosnap_warm_test_auroc": 0.6778273056692271,
        "drugbank_heldout_test_auroc": None,
    },
    "b": {
        "biosnap_cold_test_auroc": 0.5925498709207638,
        "biosnap_warm_test_auroc": 0.6741871602489318,
        "drugbank_heldout_test_auroc": 0.55304442,
    },
    "c": {
        "biosnap_cold_test_auroc": 0.5907,
        "biosnap_warm_test_auroc": 0.6499,
        "drugbank_heldout_test_auroc": 0.5730,
    },
}
FROZEN_ANCHOR_COLD_AUROC = 0.817611441436846

DEFAULTS = {
    "multisource_dir": str(ROOT / "data" / "processed" / "multisource_v2"),
    "biosnap_processed_dir": str(ROOT / "data" / "processed"),
    "output_dir": str(ROOT / "results" / "phase2"),
    "checkpoint_dir": str(ROOT / "checkpoints" / "phase2"),
    "cache_dir": str(ROOT / "data" / "processed" / "ablations_cache"),
    "device": "auto",
    "amp": True,
    "seed": 0,
    "epochs": 50,
    "patience": 10,
    "batch_size": 4096,
    "grad_accum_steps": 1,
    "max_batches_per_epoch": 0,
    "pair_chunk": 4096,
    "graph_batch": 256,
    "lr": 0.001,
    "weight_decay": 0.00001,
    "id_dropout": 0.10,
    "emb_dropout": 0.10,
    "scheduler": "cosine",
    "eta_min": 0.00001,
    "drugbank_positives": 20000,
    "drugbank_test_positives": 5000,
    "severity_weight": SEV_WEIGHT,
    "bootstrap": 200,
    "max_graph_atoms": 512,
}

SMOKE_KEYS = {
    "a": "a_biosnap_only",
    "b": "b_multisource_masked",
    "c": "c_multisource_masked_has_smiles_gating",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _resolve_device(requested: str) -> torch.device:
    req = str(requested).lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(req)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested (--device cuda) but torch.cuda.is_available() is False; "
            f"torch={torch.__version__}. Use --device cpu only for smoke runs or run on a GPU host/Colab."
        )
    return dev


def _device_metadata(dev: torch.device, use_amp: bool) -> dict[str, Any]:
    meta = {
        "device": str(dev.type),
        "requested_device": str(dev),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "amp_requested": bool(use_amp),
        "amp_enabled": bool(use_amp and dev.type == "cuda"),
        "amp_impl": "torch.cuda.amp.autocast" if (use_amp and dev.type == "cuda") else None,
    }
    if dev.type == "cuda":
        meta["cuda_device_name"] = torch.cuda.get_device_name(dev)
        meta["cuda_device_count"] = int(torch.cuda.device_count())
    return meta


def _amp_ctx(use_amp: bool):
    if use_amp:
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def _make_scaler(use_amp: bool):
    if not use_amp:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except Exception:
            pass
    return torch.cuda.amp.GradScaler(enabled=True)


# ---------------------------------------------------------------------------
# Feature cache (identical features to Phase 1; cache is read-only)
# ---------------------------------------------------------------------------
def build_or_load_cache(ms_dir: Path, biosnap_dir: Path, cache_dir: Path, cfg: dict[str, Any], logger):
    cache_dir.mkdir(parents=True, exist_ok=True)
    graphs_path = cache_dir / "unified_graphs.pt"
    features_path = cache_dir / "unified_features.npz"
    meta_path = cache_dir / "cache_meta.json"
    if graphs_path.exists() and features_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log_event(logger, "feature_cache_loaded", meta=meta)
        graphs = torch.load(graphs_path, map_location="cpu", weights_only=False)
        npz = np.load(features_path)
        feat = {k: npz[k] for k in npz.files}
        return graphs, feat, meta

    t0 = time.time()
    drugs = pd.read_parquet(ms_dir / "drugs.parquet")
    kg = torch.load(ms_dir / "kg_unified.pt", map_location="cpu", weights_only=False)
    biosnap_graphs = torch.load(biosnap_dir / "drug_graphs.pt", map_location="cpu", weights_only=False)
    biosnap_pairs = torch.load(biosnap_dir / "pairs.pt", map_location="cpu", weights_only=False)
    n_bio = int(kg["n_biosnap_drugs"])
    n_drugs = int(len(drugs))
    canonical_smiles = drugs["canonical_smiles"].fillna("").astype(str).tolist()
    has_smiles_feature = drugs["has_smiles"].astype(bool).to_numpy()

    graphs: list[Data] = []
    has_structure = np.zeros(n_drugs, dtype=bool)
    n_graph_failed = 0
    n_too_large = 0
    max_atoms = int(cfg.get("max_graph_atoms", 512))
    from rdkit import Chem

    for i in range(n_drugs):
        smi = canonical_smiles[i]
        g = None
        if smi and has_smiles_feature[i]:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and mol.GetNumAtoms() <= max_atoms:
                try:
                    g = smiles_to_graph(smi)
                except Exception:
                    g = None
            elif mol is not None:
                n_too_large += 1
        if g is None:
            if smi and has_smiles_feature[i]:
                n_graph_failed += 1
            g = dummy_missing_graph()
            g.has_structure = torch.tensor([False], dtype=torch.bool)
            g.smiles = ""
        else:
            has_structure[i] = True
            g.has_structure = torch.tensor([True], dtype=torch.bool)
            g.smiles = smi
        graphs.append(g)

    bio_drugs = drugs.iloc[:n_bio]
    warm_set_indices = sorted(
        int(i) for i in range(n_bio) if i not in set(int(x) for x in biosnap_pairs.get("cold_drugs", []))
    )
    warm_reference_smiles = [canonical_smiles[i] for i in warm_set_indices if canonical_smiles[i]]
    smi_for_feat = [s if (s and has_structure[i]) else "" for i, s in enumerate(canonical_smiles)]
    log_event(
        logger,
        "feature_build_start",
        n_drugs=n_drugs,
        n_has_smiles_feature=int(has_smiles_feature.sum()),
        n_graph_built=int(has_structure.sum()),
        n_graph_failed=n_graph_failed,
        n_too_large=n_too_large,
        warm_reference=len(warm_reference_smiles),
    )
    bundle = compute_feature_bundle(smi_for_feat, warm_reference_smiles=warm_reference_smiles)
    features = bundle["features"].astype(np.float32)
    features[~has_structure] = 0.0
    feat = {
        "features": features,
        "tanimoto": bundle["tanimoto"].astype(np.float32),
        "max_warm": bundle["max_warm"].astype(np.float32),
        "top5_warm": bundle["top5_warm"].astype(np.float32),
        "has_smiles_feature": has_smiles_feature.astype(bool),
        "has_structure": has_structure.astype(bool),
    }
    torch.save(graphs, graphs_path)
    np.savez_compressed(features_path, **feat)
    meta = {
        "n_drugs": n_drugs,
        "n_biosnap_drugs": n_bio,
        "n_has_smiles_feature": int(has_smiles_feature.sum()),
        "n_graph_built_has_structure": int(has_structure.sum()),
        "n_missing_structure": int((~has_structure).sum()),
        "n_graph_failed_with_smiles": int(n_graph_failed),
        "n_graph_too_large": n_too_large,
        "max_graph_atoms": max_atoms,
        "feature_dim": int(features.shape[1]),
        "tanimoto_shape": list(bundle["tanimoto"].shape),
        "warm_reference_size": len(warm_reference_smiles),
        "elapsed_seconds": round(time.time() - t0, 2),
        "graphs_file": str(graphs_path),
        "features_file": str(features_path),
    }
    _save_json(meta_path, meta)
    log_event(logger, "feature_build_done", **meta)
    return graphs, feat, meta


# ---------------------------------------------------------------------------
# Data preparation from cleaned multi-source snapshot
# ---------------------------------------------------------------------------
def prepare_ablation_data(ms_dir: Path, biosnap_dir: Path, cfg: dict[str, Any], logger):
    seed = int(cfg["seed"])
    drugs = pd.read_parquet(ms_dir / "drugs.parquet")
    edge_path = ms_dir / "edges_unified_clean.parquet"
    if not edge_path.exists():
        edge_path = ms_dir / "edges_unified.parquet"
    edges = pd.read_parquet(edge_path)
    n_selfloops = int((edges["id1"].astype(int) == edges["id2"].astype(int)).sum())
    if n_selfloops != 0:
        raise RuntimeError(
            f"Training data {edge_path} still contains {n_selfloops} self-loops; "
            "run scripts/cleanup_phase2_selfloops.py first."
        )
    kg_unified = torch.load(ms_dir / "kg_unified.pt", map_location="cpu", weights_only=False)
    kg_biosnap = torch.load(biosnap_dir / "kg.pt", map_location="cpu", weights_only=False)
    pairs = torch.load(biosnap_dir / "pairs.pt", map_location="cpu", weights_only=False)
    n_bio = int(kg_biosnap["num_drugs"])
    n_unified = int(len(drugs))

    # ---- BioSNAP exact 3-way cold split (mirrors suite_common/SplitBundle) ----
    val_cold, test_cold, all_cold = cold_split_from_pairs(pairs, seed=seed)
    pos_tr, pos_va_cold, pos_te_cold = split_3way(pairs["pos"], val_cold, test_cold, all_cold)
    neg_tr, neg_va_cold, neg_te_cold = split_3way(pairs["neg"], val_cold, test_cold, all_cold)
    train_pairs_bio, train_y_bio, _ = make_xy(pos_tr, neg_tr)
    val_cold_pairs, val_cold_y, _ = make_xy(pos_va_cold, neg_va_cold)
    cold_test_pairs, cold_test_y, _ = make_xy(pos_te_cold, neg_te_cold)
    warm_val_pairs, warm_val_y, warm_test_pairs, warm_test_y, _ = build_warm_val_test(pos_tr, neg_tr, seed=42)

    c1, c2 = SEV_BINS
    sev_of = {
        (min(int(k[0]), int(k[1])), max(int(k[0]), int(k[1]))): (0 if c <= c1 else 1 if c <= c2 else 2)
        for k, c in pairs["effect_count"].items()
    }

    def bio_sev(pairs_list: list[tuple[int, int]]) -> torch.Tensor:
        return torch.tensor(
            [sev_of.get((int(min(a, b)), int(max(a, b))), -100) for a, b in pairs_list],
            dtype=torch.long,
        )

    pos_tr_t = torch.tensor(pos_tr, dtype=torch.long).reshape(-1, 2)
    sev_pos_tr = bio_sev(pos_tr)
    train_sev_bio = torch.cat([sev_pos_tr, torch.full((len(neg_tr),), -100, dtype=torch.long)])
    train_sev_mask_bio = train_sev_bio >= 0

    cold_test_pos_sev = bio_sev(pos_te_cold)
    warm_test_labels = warm_test_y if isinstance(warm_test_y, np.ndarray) else warm_test_y.numpy()
    warm_test_pairs_np = warm_test_pairs.numpy()
    n_warm_pos = int((warm_test_labels == 1).sum())
    warm_test_pos_pairs = [tuple(int(x) for x in row) for row in warm_test_pairs_np[:n_warm_pos].tolist()]
    warm_test_pos_sev = bio_sev(warm_test_pos_pairs)

    # ---- DrugBank disjoint pairs (exclude any BioSNAP/Mendeley pair) ----
    db_pos_df = edges[
        (edges["source_drugbank"] == 1)
        & (edges["label"] == 1)
        & (edges["source_biosnap"] == 0)
        & (edges["source_mendeley"] == 0)
    ][["id1", "id2"]].drop_duplicates().reset_index(drop=True)
    keys = np.array([f"{int(a)}:{int(b)}:{seed}" for a, b in zip(db_pos_df["id1"], db_pos_df["id2"])])
    hashes = np.array([int(hashlib.sha1(k.encode()).hexdigest()[:8], 16) for k in keys])
    is_test_mask = (hashes % 100) < 20
    db_train_all = db_pos_df[~is_test_mask].reset_index(drop=True)
    db_test_all = db_pos_df[is_test_mask].reset_index(drop=True)
    rng = np.random.default_rng(seed + 123)
    cap_train = min(int(cfg["drugbank_positives"]), len(db_train_all))
    idx_tr = np.sort(rng.choice(len(db_train_all), size=cap_train, replace=False)) if cap_train else np.array([], dtype=int)
    db_train_pos = [(int(a), int(b)) for a, b in db_train_all.iloc[idx_tr].itertuples(index=False)]
    cap_test = min(int(cfg["drugbank_test_positives"]), len(db_test_all))
    idx_te = np.sort(rng.choice(len(db_test_all), size=cap_test, replace=False)) if cap_test else np.array([], dtype=int)
    db_test_pos = [(int(a), int(b)) for a, b in db_test_all.iloc[idx_te].itertuples(index=False)]

    all_positive_pairs = set(
        zip(
            edges.loc[edges["label"] == 1, "id1"].astype(int).tolist(),
            edges.loc[edges["label"] == 1, "id2"].astype(int).tolist(),
        )
    )
    all_positive_pairs = {canonical_pair(a, b) for a, b in all_positive_pairs if int(a) != int(b)}
    deg_db_train = positive_degrees(db_train_pos)
    all_nodes = np.arange(n_unified, dtype=np.int64)

    eval_pairs_excluded: set[tuple[int, int]] = set()
    for t in (val_cold_pairs, cold_test_pairs, warm_val_pairs, warm_test_pairs):
        if len(t):
            for row in t.detach().cpu().numpy().tolist():
                eval_pairs_excluded.add(canonical_pair(int(row[0]), int(row[1])))

    db_train_neg, db_train_neg_stats = sample_degree_matched_hard_negatives(
        db_train_pos,
        all_nodes,
        degree_map=deg_db_train,
        exclude_pairs=all_positive_pairs | eval_pairs_excluded,
        ratio=1.0,
        seed=seed + 201,
    )
    db_test_neg, db_test_neg_stats = sample_degree_matched_hard_negatives(
        db_test_pos,
        all_nodes,
        degree_map=positive_degrees(db_test_pos),
        exclude_pairs=all_positive_pairs | eval_pairs_excluded,
        ratio=1.0,
        seed=seed + 202,
    )
    for pair_list in (db_train_pos, db_train_neg, db_test_pos, db_test_neg):
        if any(int(a) == int(b) for a, b in pair_list):
            raise RuntimeError("Self-loop encountered in prepared ablation pairs")

    data = {
        "n_bio": n_bio,
        "n_unified": n_unified,
        "drugs": drugs,
        "kg_biosnap": kg_biosnap,
        "kg_unified": kg_unified,
        "val_cold": val_cold,
        "test_cold": test_cold,
        "all_cold": all_cold,
        "bio_train_pairs": train_pairs_bio.clone().long(),
        "bio_train_y": train_y_bio.clone().long(),
        "bio_train_sev": train_sev_bio,
        "bio_train_sev_mask": train_sev_mask_bio,
        "val_cold_pairs": val_cold_pairs,
        "val_cold_y": val_cold_y,
        "cold_test_pairs": cold_test_pairs,
        "cold_test_y": cold_test_y,
        "warm_test_pairs": warm_test_pairs,
        "warm_test_y": warm_test_y,
        "warm_val_pairs": warm_val_pairs,
        "warm_val_y": warm_val_y,
        "cold_test_pos_sev": cold_test_pos_sev,
        "warm_test_pos_sev": warm_test_pos_sev,
        "n_cold_test_pos": len(pos_te_cold),
        "n_warm_test_pos": len(warm_test_pos_pairs),
        "db_train_pos": db_train_pos,
        "db_train_neg": db_train_neg,
        "db_test_pos": db_test_pos,
        "db_test_neg": db_test_neg,
        "db_all_positive_pairs_count": len(all_positive_pairs),
        "db_unique_disjoint_count": int(len(db_pos_df)),
        "db_train_unique_count": int(len(db_train_all)),
        "db_test_unique_count": int(len(db_test_all)),
        "clean_edges_path": str(edge_path),
        "clean_edges_self_loops": n_selfloops,
        "db_stats": {
            "n_db_unique_disjoint": int(len(db_pos_df)),
            "n_db_train_available": int(len(db_train_all)),
            "n_db_test_available": int(len(db_test_all)),
            "n_db_train_pos_sample": len(db_train_pos),
            "n_db_train_neg_sample": len(db_train_neg),
            "n_db_test_pos_sample": len(db_test_pos),
            "n_db_test_neg_sample": len(db_test_neg),
            "db_train_neg_sampling": db_train_neg_stats,
            "db_test_neg_sampling": db_test_neg_stats,
            "all_positive_pairs_excluded_from_hard_negatives": len(all_positive_pairs),
        },
    }
    log_event(
        logger,
        "ablation_data_prepared",
        clean_edges_path=str(edge_path),
        clean_edges_self_loops=n_selfloops,
        **data["db_stats"],
        n_bio_train=len(train_pairs_bio),
        n_cold_test=len(cold_test_pairs),
        n_warm_test=len(warm_test_pairs),
    )
    return data


def _pair_extra(pair_tensor, tanimoto, max_warm, top5_warm):
    a, b = pair_tensor[:, 0], pair_tensor[:, 1]
    return torch.stack(
        [
            tanimoto[a, b],
            torch.minimum(max_warm[a], max_warm[b]),
            torch.maximum(max_warm[a], max_warm[b]),
            torch.minimum(top5_warm[a], top5_warm[b]),
            torch.maximum(top5_warm[a], top5_warm[b]),
        ],
        dim=-1,
    )


def _build_variant_training_tensors(variant_full: str, data: dict[str, Any]):
    if variant_full == "a_biosnap_only":
        pairs = data["bio_train_pairs"]
        y = data["bio_train_y"]
        sev = data["bio_train_sev"]
        sev_mask = data["bio_train_sev_mask"]
        return pairs, y, sev, sev_mask, {
            "n_drugbank_train_rows": 0,
            "n_drugbank_train_rows_severity_masked_zero": 0,
            "n_biosnap_train_real_severity_rows": int(sev_mask.sum()),
            "n_total_train_rows": int(len(pairs)),
        }
    db_pos = data["db_train_pos"]
    db_neg = data["db_train_neg"]
    db_pairs = torch.tensor(db_pos + db_neg, dtype=torch.long).reshape(-1, 2)
    db_y = torch.cat([torch.ones(len(db_pos), dtype=torch.long), torch.zeros(len(db_neg), dtype=torch.long)])
    db_sev = torch.full((len(db_pairs),), -100, dtype=torch.long)
    db_sev_mask = torch.zeros(len(db_pairs), dtype=torch.bool)
    pairs = torch.cat([data["bio_train_pairs"], db_pairs], dim=0)
    y = torch.cat([data["bio_train_y"], db_y], dim=0)
    sev = torch.cat([data["bio_train_sev"], db_sev], dim=0)
    sev_mask = torch.cat([data["bio_train_sev_mask"], db_sev_mask], dim=0)
    return pairs, y, sev, sev_mask, {
        "n_drugbank_train_rows": int(len(db_pairs)),
        "n_drugbank_train_rows_severity_masked_zero": int(len(db_pairs)),
        "n_biosnap_train_real_severity_rows": int(data["bio_train_sev_mask"].sum()),
        "n_total_train_rows": int(len(pairs)),
    }


def _full_binary_metrics(y_true, y_prob, threshold: float) -> dict[str, Any]:
    out = binary_metrics(y_true, y_prob, threshold)
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    pos = y == 1
    neg = y == 0
    out["specificity"] = float(np.mean(pred[neg] == 0)) if neg.any() else float("nan")
    out["false_negative_rate"] = float(np.mean(pred[pos] == 0)) if pos.any() else float("nan")
    out["false_positive_rate"] = float(np.mean(pred[neg] == 1)) if neg.any() else float("nan")
    out["tp"] = int(np.sum((pred == 1) & (y == 1)))
    out["tn"] = int(np.sum((pred == 0) & (y == 0)))
    out["fp"] = int(np.sum((pred == 1) & (y == 0)))
    out["fn"] = int(np.sum((pred == 0) & (y == 1)))
    return out


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def train_variant(
    variant_short: str,
    data: dict[str, Any],
    graphs_full: list[Data],
    feat: dict[str, np.ndarray],
    cfg: dict[str, Any],
    dev: torch.device,
    dev_meta: dict[str, Any],
    logger,
):
    variant_full = VARIANT_FULL[variant_short]
    seed = int(cfg["seed"])
    set_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    use_amp = bool(dev_meta.get("amp_enabled", False))
    use_db = variant_short != "a"
    use_gating = variant_short == "c"
    n_drugs = data["n_unified"] if use_db else data["n_bio"]
    kg = data["kg_unified"] if use_db else data["kg_biosnap"]
    features = feat["features"][:n_drugs].astype(np.float32)
    tanimoto = feat["tanimoto"][:n_drugs, :n_drugs].astype(np.float32)
    max_warm = feat["max_warm"][:n_drugs].astype(np.float32)
    top5_warm = feat["top5_warm"][:n_drugs].astype(np.float32)
    has_structure = feat["has_structure"][:n_drugs].astype(bool)
    graphs = graphs_full[:n_drugs]

    chem_feats = torch.from_numpy(features).float().to(dev)
    tan_dev = torch.from_numpy(tanimoto).float().to(dev)
    mw_dev = torch.from_numpy(max_warm).float().to(dev)
    t5_dev = torch.from_numpy(top5_warm).float().to(dev)
    has_structure_t = torch.from_numpy(has_structure).to(dev)
    n_unified = data["n_unified"]
    all_cold_mask_full = torch.zeros(n_unified, dtype=torch.bool)
    for c in data["all_cold"]:
        all_cold_mask_full[int(c)] = True
    all_cold_mask = all_cold_mask_full[:n_drugs].to(dev)

    reverse_map = [1, 0, 2, 3, 4] if use_db else [1, 0, 2]
    mol_enc = MolGATEncoder(
        in_dim=23,
        edge_dim=6,
        chem_dim=int(features.shape[1]),
        out_dim=256,
        use_missing_modality=use_gating,
    ).to(dev)
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]),
        num_relations=int(kg["num_relations"]),
        chem_dim=int(features.shape[1]),
        n_drugs=n_drugs,
        out_dim=256,
        add_reverse_edges=True,
        reverse_relation_ids=reverse_map,
    ).to(dev)
    decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(dev)
    params = list(mol_enc.parameters()) + list(kg_enc.parameters()) + list(decoder.parameters())
    optim = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["epochs"])
    scheduler_name = str(cfg.get("scheduler", "cosine")).lower()
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=max(1, epochs), eta_min=float(cfg.get("eta_min", 1e-5))
        )
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="max", factor=0.5, patience=max(1, int(cfg["patience"]) // 3), min_lr=float(cfg.get("eta_min", 0.0))
        )
    elif scheduler_name == "none":
        scheduler = None
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    scaler = _make_scaler(use_amp)

    pairs, y_all, sev_all, sev_mask_all, train_protocol = _build_variant_training_tensors(variant_full, data)
    n_train = len(pairs)
    real_sev = sev_all[sev_mask_all]
    if len(real_sev):
        counts = torch.bincount(real_sev.clamp(min=0), minlength=3).float().clamp(min=1.0)
        sev_weights = counts.sum() / (3.0 * counts)
    else:
        sev_weights = torch.ones(3)

    kg_ei = kg["edge_index"].long().to(dev)
    kg_et = kg["edge_type"].long().to(dev)
    for i, g in enumerate(graphs):
        g.chem = torch.from_numpy(features[i]).float().unsqueeze(0)
        g.has_structure = torch.tensor([bool(has_structure[i])], dtype=torch.bool)
        if not hasattr(g, "smiles"):
            g.smiles = ""

    batch_size = max(1, int(cfg["batch_size"]))
    grad_accum = max(1, int(cfg["grad_accum_steps"]))
    max_batches = int(cfg.get("max_batches_per_epoch", 0))
    log_event(
        logger,
        "variant_train_start",
        variant=variant_short,
        variant_full=variant_full,
        device=dev_meta["device"],
        device_name=dev_meta.get("cuda_device_name", "cpu"),
        amp_enabled=use_amp,
        seed=seed,
        lr=float(cfg["lr"]),
        scheduler=scheduler_name,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        effective_batch_size=batch_size * grad_accum,
        max_batches_per_epoch=max_batches,
        n_drugs=n_drugs,
        n_train_rows=int(n_train),
        use_has_smiles_gating=use_gating,
        add_reverse_edges=True,
        n_kg_nodes=int(kg["num_nodes"]),
        n_kg_edges=int(kg["edge_type"].numel()),
        epochs=epochs,
        patience=int(cfg["patience"]),
        **train_protocol,
    )

    def encode_all(has_gating: bool, cold_mask=None, id_dropout: float = 0.0):
        loader = DataLoader(graphs, batch_size=int(cfg["graph_batch"]), shuffle=False)
        parts = []
        for b in loader:
            has_st = b.has_structure.view(-1).to(dev) if has_gating else None
            z = mol_enc(
                b.x.to(dev),
                b.edge_index.to(dev),
                b.edge_attr.to(dev),
                b.batch.to(dev),
                chem_feat=b.chem.to(dev),
                has_structure=has_st,
            )
            parts.append(z)
        zg = torch.cat(parts, dim=0)
        zk = kg_enc(
            kg_ei,
            kg_et,
            drug_chem_feat=chem_feats,
            id_dropout=id_dropout,
            cold_mask=cold_mask,
            has_structure=has_structure_t if has_gating else None,
        )[:n_drugs]
        return torch.cat([zg, zk], dim=-1)

    def predict_all(emb, pair_tensor):
        logits, probs, sevs = [], [], []
        with torch.no_grad():
            for st in range(0, len(pair_tensor), 16384):
                p = pair_tensor[st:st + 16384].to(dev)
                extra = _pair_extra(p, tan_dev, mw_dev, t5_dev)
                out = decoder(emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)
                logits.append(out["logit"].float().cpu().numpy())
                probs.append(out["prob"].float().cpu().numpy())
                sevs.append(out["severity_logits"].float().cpu().numpy())
        if not probs:
            return (
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
            )
        return np.concatenate(logits), np.concatenate(probs), np.concatenate(sevs)

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    best_val_threshold = DEFAULT_ALERT_THRESHOLD
    history: list[dict[str, Any]] = []
    t_start = time.time()
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        mol_enc.train()
        kg_enc.train()
        decoder.train()
        epoch_seed = seed * 1000 + epoch
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(epoch_seed))
        chunks = [perm[i:i + batch_size] for i in range(0, n_train, batch_size)]
        if max_batches > 0:
            chunks = chunks[:max_batches]
        n_chunks = len(chunks)
        optim.zero_grad(set_to_none=True)
        total_loss = total_bce = total_sev = 0.0
        total_pairs = 0
        lr_epoch = float(optim.param_groups[0]["lr"])
        micro_counter = 0
        for chunk_i, chunk_idx in enumerate(chunks):
            p_all = pairs[chunk_idx]
            y_step = y_all[chunk_idx].to(dev)
            s_step = sev_all[chunk_idx].to(dev)
            m_step = sev_mask_all[chunk_idx].to(dev)
            with _amp_ctx(use_amp):
                emb = encode_all(use_gating, cold_mask=None, id_dropout=float(cfg["id_dropout"]))
                if float(cfg["emb_dropout"]) > 0:
                    emb = F.dropout(emb, p=float(cfg["emb_dropout"]), training=True)
                p = p_all.to(dev)
                swap = torch.rand(p.size(0), device=dev) < 0.5
                p = torch.where(swap[:, None], p.flip(1), p)
                extra = _pair_extra(p, tan_dev, mw_dev, t5_dev)
                out = decoder(emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)
                bce = F.binary_cross_entropy_with_logits(out["logit"], y_step.float())
                if bool(m_step.any()) and float(cfg["severity_weight"]) > 0:
                    sev_loss = F.cross_entropy(
                        out["severity_logits"][m_step], s_step[m_step].clamp(min=0), weight=sev_weights.to(dev)
                    )
                else:
                    sev_loss = torch.zeros((), device=dev)
                loss = bce + float(cfg["severity_weight"]) * sev_loss
                loss_for_backward = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()
            n_pairs = int(len(chunk_idx))
            total_loss += float(loss.item()) * n_pairs
            total_bce += float(bce.item()) * n_pairs
            total_sev += float(sev_loss.item()) * n_pairs
            total_pairs += n_pairs
            micro_counter += 1
            is_last = chunk_i == n_chunks - 1
            if (micro_counter % grad_accum == 0) or is_last:
                if scaler is not None:
                    scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                if scaler is not None:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
                micro_counter = 0

        mol_enc.eval()
        kg_enc.eval()
        decoder.eval()
        with torch.no_grad():
            emb_eval = encode_all(use_gating, cold_mask=None, id_dropout=0.0)
            val_logits, val_probs, _ = predict_all(emb_eval, data["val_cold_pairs"])
        val_auc = float(binary_metrics(data["val_cold_y"], val_probs, DEFAULT_ALERT_THRESHOLD)["auroc"])
        val_t, _ = best_f1_threshold(data["val_cold_y"], val_probs)
        if scheduler is not None:
            if scheduler_name == "plateau":
                scheduler.step(val_auc)
            else:
                scheduler.step()
        next_lr = float(optim.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "loss": round(total_loss / max(1, total_pairs), 5),
            "bce": round(total_bce / max(1, total_pairs), 5),
            "severity_weighted_loss": round(float(cfg["severity_weight"]) * total_sev / max(1, total_pairs), 5),
            "n_pairs_seen": int(total_pairs),
            "n_optimizer_batches": int(n_chunks),
            "lr": round(lr_epoch, 8),
            "next_lr": round(next_lr, 8),
            "val_cold_auroc": round(val_auc, 6),
            "val_cold_best_f1_threshold": round(float(val_t), 6),
            "elapsed_s": round(time.time() - t_start, 2),
        }
        history.append(row)
        log_event(logger, "epoch_done", variant=variant_short, device=dev_meta["device"], **row)
        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_epoch = epoch
            best_val_threshold = float(val_t)
            best_state = {
                "mol_encoder": {k: v.detach().cpu().clone() for k, v in mol_enc.state_dict().items()},
                "kg_encoder": {k: v.detach().cpu().clone() for k, v in kg_enc.state_dict().items()},
                "decoder": {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()},
            }
        if int(cfg["patience"]) > 0 and epoch - best_epoch >= int(cfg["patience"]):
            log_event(
                logger,
                "early_stop",
                variant=variant_short,
                epoch=epoch,
                best_epoch=best_epoch,
                patience=int(cfg["patience"]),
            )
            break

    if best_state is None:
        best_state = {
            "mol_encoder": {k: v.detach().cpu().clone() for k, v in mol_enc.state_dict().items()},
            "kg_encoder": {k: v.detach().cpu().clone() for k, v in kg_enc.state_dict().items()},
            "decoder": {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()},
        }
        best_state_epoch = epochs_run
    else:
        best_state_epoch = best_epoch

    mol_enc.load_state_dict(best_state["mol_encoder"])
    kg_enc.load_state_dict(best_state["kg_encoder"])
    decoder.load_state_dict(best_state["decoder"])
    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()

    def decode_eval(pairs_t, need_cold_mask: bool = False):
        with torch.no_grad():
            emb = encode_all(use_gating, cold_mask=(all_cold_mask if need_cold_mask else None), id_dropout=0.0)
            return predict_all(emb, pairs_t)

    # ---- Calibration fit on BioSNAP warm validation (exact audit convention) ----
    with torch.no_grad():
        emb_warm = encode_all(use_gating, cold_mask=None, id_dropout=0.0)
        warm_val_logits, warm_val_probs, _ = predict_all(emb_warm, data["warm_val_pairs"])
        warm_test_logits, warm_test_probs, warm_test_sevs = predict_all(emb_warm, data["warm_test_pairs"])
    y_warm_val = np.asarray(data["warm_val_y"]).astype(np.int64)
    warm_val_logits = np.asarray(warm_val_logits, dtype=np.float64)
    platt = fit_platt(warm_val_logits, y_warm_val)
    temperature = fit_temperature(warm_val_logits, y_warm_val)
    platt_threshold = raw_threshold_equivalent(platt, 0.5)
    temp_threshold = raw_threshold_equivalent(temperature, 0.5)

    def eval_block(
        name: str,
        pairs_t,
        y_arr,
        pos_sev_true=None,
        need_cold_mask: bool = False,
        precomputed: tuple | None = None,
    ):
        if precomputed is not None:
            logits, probs, sevs = precomputed
        else:
            logits, probs, sevs = decode_eval(pairs_t, need_cold_mask=need_cold_mask)
        logits = np.asarray(logits, dtype=np.float64)
        probs = np.asarray(probs, dtype=np.float64)
        p_platt = apply_platt(logits, platt["a"], platt["b"])
        p_temp = apply_temperature(logits, temperature["temperature"])
        y_arr = np.asarray(y_arr, dtype=np.int64)
        block: dict[str, Any] = {
            "n": int(len(y_arr)),
            "pos_rate": float(np.mean(y_arr)) if len(y_arr) else float("nan"),
            "thresholds": {
                "existing_0.36": DEFAULT_ALERT_THRESHOLD,
                "val_tuned_best_f1": float(best_val_threshold),
                "platt_calibrated_0.5": 0.5,
                "platt_raw_equivalent": float(platt_threshold),
                "temperature_calibrated_0.5": 0.5,
                "temperature_raw_equivalent": float(temp_threshold),
            },
            "calibration_params": {
                "fit_source": "biosnap_warm_val_logits",
                "platt": platt,
                "temperature": temperature,
                "n_fit": int(len(y_warm_val)),
            },
            "metrics_at_0.36": _full_binary_metrics(y_arr, probs, DEFAULT_ALERT_THRESHOLD),
            "metrics_at_val_tuned_threshold": _full_binary_metrics(y_arr, probs, best_val_threshold),
            "metrics_platt_calibrated_at_0.5": _full_binary_metrics(y_arr, p_platt, 0.5),
            "metrics_temperature_calibrated_at_0.5": _full_binary_metrics(y_arr, p_temp, 0.5),
            "metrics_raw_at_platt_equivalent_threshold": _full_binary_metrics(y_arr, probs, platt_threshold),
            "metrics_raw_at_temperature_equivalent_threshold": _full_binary_metrics(y_arr, probs, temp_threshold),
        }
        if int(cfg["bootstrap"]) > 0:
            block["bootstrap_ci_at_0.36"] = bootstrap_ci(
                y_arr,
                probs,
                threshold=DEFAULT_ALERT_THRESHOLD,
                n_boot=int(cfg["bootstrap"]),
                seed=seed + 31,
                metrics=("auroc", "auprc", "f1", "precision", "recall"),
            )
        if pos_sev_true is not None:
            n_pos = len(pos_sev_true)
            if len(sevs) >= n_pos and n_pos > 0:
                sev_pred = sevs[:n_pos].argmax(axis=-1)
                sev_true = pos_sev_true.numpy()
                mask = sev_true >= 0
                if mask.any():
                    block["severity_on_biosnap_positive_test_rows"] = {
                        "n_masked_rows": int(mask.sum()),
                        "accuracy": float((sev_pred[mask] == sev_true[mask]).mean()),
                        "macro_f1": float(f1_score(sev_true[mask], sev_pred[mask], average="macro", zero_division=0)),
                        "note": "exploratory severity head; trained only on real labels",
                    }
        return block, probs, sevs

    eval_results: dict[str, Any] = {}
    cold_logits, cold_probs, _ = decode_eval(data["cold_test_pairs"], need_cold_mask=True)
    block, _, _ = eval_block(
        "biosnap_cold_test",
        data["cold_test_pairs"],
        np.asarray(data["cold_test_y"]),
        pos_sev_true=data["cold_test_pos_sev"],
        need_cold_mask=True,
        precomputed=(cold_logits, cold_probs, _),
    )
    eval_results["biosnap_cold_test"] = block

    block, _, _ = eval_block(
        "biosnap_warm_test",
        data["warm_test_pairs"],
        np.asarray(data["warm_test_y"]),
        pos_sev_true=data["warm_test_pos_sev"],
        precomputed=(warm_test_logits, warm_test_probs, warm_test_sevs),
    )
    eval_results["biosnap_warm_test"] = block

    if use_db:
        db_y_arr = np.array([1] * len(data["db_test_pos"]) + [0] * len(data["db_test_neg"]), dtype=np.int64)
        db_pairs_t = torch.tensor(data["db_test_pos"] + data["db_test_neg"], dtype=torch.long).reshape(-1, 2)
        if len(db_pairs_t):
            block, _, _ = eval_block(
                "drugbank_heldout_test",
                db_pairs_t,
                db_y_arr,
                pos_sev_true=None,
                need_cold_mask=False,
            )
            block["protocol"] = (
                "DrugBank pairs disjoint from BioSNAP/Mendeley from cleaned edges_unified_clean.parquet, "
                "deterministic 80/20 hash split, sampled positives + degree-matched hard negatives"
            )
            eval_results["drugbank_heldout_test"] = block
        else:
            eval_results["drugbank_heldout_test"] = {"status": "not_available"}
    else:
        eval_results["drugbank_heldout_test"] = {
            "status": "not_applicable",
            "reason": "BioSNAP-only model has no unified DrugBank nodes; variant (a) evaluated on BioSNAP cold/warm test.",
        }

    elapsed = time.time() - t_start
    config = {
        "variant": variant_short,
        "variant_full": variant_full,
        "drug_dim": DRUG_DIM,
        "chem_dim": int(features.shape[1]),
        "extra_pair_dim": EXTRA_PAIR_DIM,
        "n_drugs": int(n_drugs),
        "n_relations": int(kg["num_relations"]),
        "relation_names": list(kg.get("relations", [])),
        "threshold": float(best_val_threshold),
        "default_alert_threshold": DEFAULT_ALERT_THRESHOLD,
        "platt_raw_equivalent_threshold": float(platt_threshold),
        "temperature_raw_equivalent_threshold": float(temp_threshold),
        "platt": platt,
        "temperature": temperature,
        "sev_bins": list(SEV_BINS),
        "seed": seed,
        "use_missing_modality": bool(use_gating),
        "has_smiles_gating": bool(use_gating),
        "add_reverse_edges": True,
        "reverse_relation_ids": reverse_map,
        "ablation_protocol": train_protocol,
        "training": {
            "device": dev_meta["device"],
            "cuda_device_name": dev_meta.get("cuda_device_name"),
            "amp_enabled": use_amp,
            "amp_impl": dev_meta.get("amp_impl"),
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "max_batches_per_epoch": max_batches,
            "epochs_configured": epochs,
            "epochs_run": epochs_run,
            "best_epoch": int(best_state_epoch),
            "patience": int(cfg["patience"]),
            "lr": float(cfg["lr"]),
            "scheduler": scheduler_name,
            "eta_min": float(cfg.get("eta_min", 0.0)),
            "wall_clock_seconds": round(elapsed, 3),
            "clean_edges_path": data["clean_edges_path"],
        },
    }
    return {
        "variant": variant_short,
        "variant_full": variant_full,
        "config": config,
        "best_epoch": int(best_state_epoch),
        "best_val_cold_auroc": float(best_val_auc),
        "best_val_threshold": float(best_val_threshold),
        "history": history,
        "metrics": eval_results,
        "state": best_state,
        "train_protocol": train_protocol,
        "elapsed_seconds": round(elapsed, 3),
        "device_meta": dev_meta,
    }


def _summarize_variant(short: str, res: dict[str, Any]) -> dict[str, Any]:
    m = res.get("metrics", {})
    cfg = res.get("config", {})
    tr = cfg.get("training", {})
    row: dict[str, Any] = {
        "variant": short,
        "variant_full": res.get("variant_full", VARIANT_FULL.get(short)),
        "device": res.get("device_meta", {}).get("device", tr.get("device")),
        "device_name": res.get("device_meta", {}).get("cuda_device_name", "cpu"),
        "amp_enabled": res.get("device_meta", {}).get("amp_enabled", tr.get("amp_enabled")),
        "seed": cfg.get("seed"),
        "epochs_configured": tr.get("epochs_configured"),
        "epochs_run": tr.get("epochs_run", len(res.get("history", []))),
        "best_epoch": res.get("best_epoch"),
        "wall_clock_seconds": res.get("elapsed_seconds"),
        "best_val_cold_auroc": res.get("best_val_cold_auroc"),
        "best_val_threshold": res.get("best_val_threshold"),
        "platt_a": cfg.get("platt", {}).get("a"),
        "platt_b": cfg.get("platt", {}).get("b"),
        "platt_raw_equivalent_threshold": cfg.get("platt_raw_equivalent_threshold"),
        "temperature": cfg.get("temperature", {}).get("temperature"),
        "temperature_raw_equivalent_threshold": cfg.get("temperature_raw_equivalent_threshold"),
    }
    for split_name in ["biosnap_cold_test", "biosnap_warm_test", "drugbank_heldout_test"]:
        blk = m.get(split_name, {})
        if "metrics_at_0.36" not in blk:
            row[f"{split_name}_status"] = blk.get("status", "not_available")
            continue
        for strategy, key in [
            ("at_0.36", "metrics_at_0.36"),
            ("val_tuned", "metrics_at_val_tuned_threshold"),
            ("platt", "metrics_platt_calibrated_at_0.5"),
            ("temperature", "metrics_temperature_calibrated_at_0.5"),
        ]:
            met = blk.get(key, {})
            for k in ["auroc", "auprc", "precision", "recall", "specificity", "f1", "false_negative_rate", "accuracy", "brier", "nll"]:
                if k in met:
                    row[f"{split_name}_{k}_{strategy}"] = met.get(k)
        ci = blk.get("bootstrap_ci_at_0.36", {})
        if "auroc" in ci:
            row[f"{split_name}_auroc_ci_low"] = ci["auroc"].get("ci_lower")
            row[f"{split_name}_auroc_ci_high"] = ci["auroc"].get("ci_upper")
        sev = blk.get("severity_on_biosnap_positive_test_rows", {})
        if sev:
            row[f"{split_name}_severity_acc"] = sev.get("accuracy")
            row[f"{split_name}_severity_macro_f1"] = sev.get("macro_f1")
    # Comparisons vs Phase 1 CPU smoke and frozen anchor
    for split_name, ref_key in [
        ("biosnap_cold_test", "biosnap_cold_test_auroc"),
        ("biosnap_warm_test", "biosnap_warm_test_auroc"),
        ("drugbank_heldout_test", "drugbank_heldout_test_auroc"),
    ]:
        point_key = f"{split_name}_auroc_at_0.36" if f"{split_name}_auroc_at_0.36" in row else f"{split_name}_auroc_val_tuned"
        point = row.get(point_key)
        ref = PHASE1_CPU_SMOKE.get(short, {}).get(ref_key)
        if point is not None and ref is not None:
            row[f"{split_name}_auroc_delta_vs_phase1_cpu_smoke"] = float(point - ref)
    cold_point = row.get("biosnap_cold_test_auroc_at_0.36", row.get("biosnap_cold_test_auroc_val_tuned"))
    if cold_point is not None:
        row["biosnap_cold_test_auroc_delta_vs_frozen_anchor"] = float(cold_point - FROZEN_ANCHOR_COLD_AUROC)
    return row


def _plot_loss_curves(all_results: dict[str, dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"a": "#1f77b4", "b": "#ff7f0e", "c": "#2ca02c"}
    for short in ["a", "b", "c"]:
        if short not in all_results:
            continue
        hist = all_results[short].get("history", [])
        if not hist:
            continue
        ep = [h["epoch"] for h in hist]
        loss = [h["loss"] for h in hist]
        auc = [h["val_cold_auroc"] for h in hist]
        axes[0].plot(ep, loss, marker="o", ms=3, color=colors[short], label=f"variant {short}")
        axes[1].plot(ep, auc, marker="o", ms=3, color=colors[short], label=f"variant {short}")
    axes[0].set_title("Phase 2 training loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (BCE + weighted severity)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Phase 2 BioSNAP cold validation AUROC")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val cold AUROC")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    meta_lines = []
    for short in ["a", "b", "c"]:
        if short in all_results:
            dm = all_results[short].get("device_meta", {})
            meta_lines.append(
                f"{short}: device={dm.get('device','?')} amp={dm.get('amp_enabled','?')} best_epoch={all_results[short].get('best_epoch')}"
            )
    if meta_lines:
        fig.text(0.5, 0.01, " | ".join(meta_lines), ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Phase 2 converged 3-way ablation trainer (GPU-ready).")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding defaults.")
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, action="store_true", default=None)
            p.add_argument("--no-" + k.replace("_", "-"), action="store_false", dest=k, default=None)
        elif isinstance(v, int):
            p.add_argument(flag, type=int, default=None)
        elif isinstance(v, float):
            p.add_argument(flag, type=float, default=None)
        else:
            p.add_argument(flag, type=str, default=None)
    p.add_argument("--variants", nargs="+", default=None, choices=["a", "b", "c"])
    p.add_argument("--skip-existing", action="store_true")
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = copy.deepcopy(DEFAULTS)
    if args.config is not None:
        loaded = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in loaded.items() if k in DEFAULTS})
    for k in DEFAULTS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    if args.variants is not None:
        cfg["variants"] = list(args.variants)
    else:
        cfg["variants"] = ["a", "b", "c"]
    cfg["skip_existing"] = bool(args.skip_existing)
    return args, cfg


def main(argv=None) -> int:
    args, cfg = parse_args(argv)
    t_main = time.time()
    out_dir = Path(cfg["output_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(
        "run_phase2_ablations_gpu",
        level=args.log_level,
        log_file=args.log_file or str(out_dir / "run_phase2_ablations.log"),
    )
    dev = _resolve_device(cfg["device"])
    use_amp = bool(cfg["amp"]) and dev.type == "cuda"
    dev_meta = _device_metadata(dev, use_amp)
    log_event(
        logger,
        "start",
        config={k: v for k, v in cfg.items() if k != "log_file"},
        device_meta=dev_meta,
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    ms_dir = Path(cfg["multisource_dir"])
    biosnap_dir = Path(cfg["biosnap_processed_dir"])
    cache_dir = Path(cfg["cache_dir"])
    graphs, feat, cache_meta = build_or_load_cache(ms_dir, biosnap_dir, cache_dir, cfg, logger)
    data = prepare_ablation_data(ms_dir, biosnap_dir, cfg, logger)

    result_path = out_dir / "ablation_results.json"
    all_results: dict[str, Any] = {}
    if result_path.exists():
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            all_results = prev.get("variants", {}) if isinstance(prev, dict) else {}
        except Exception:
            all_results = {}

    for short in cfg["variants"]:
        ckpt_path = ckpt_dir / f"variant_{short}_best.pt"
        if bool(cfg.get("skip_existing")) and short in all_results and ckpt_path.exists():
            log_event(logger, "variant_reused", variant=short, checkpoint=str(ckpt_path))
            continue
        log_event(logger, "variant_start", variant=short, variant_full=VARIANT_FULL[short])
        res = train_variant(short, data, graphs, feat, cfg, dev, dev_meta, logger)
        torch.save(
            {
                **res["state"],
                "config": res["config"],
                "metrics": res["metrics"],
                "history": res["history"],
                "best_epoch": res["best_epoch"],
                "best_val_cold_auroc": res["best_val_cold_auroc"],
                "best_val_threshold": res["best_val_threshold"],
                "train_protocol": res["train_protocol"],
                "variant": short,
                "variant_full": res["variant_full"],
                "device_meta": dev_meta,
                "seed": int(cfg["seed"]),
                "elapsed_seconds": res["elapsed_seconds"],
            },
            ckpt_path,
        )
        res_out = {k: v for k, v in res.items() if k != "state"}
        res_out["checkpoint"] = str(ckpt_path)
        res_out["checkpoint_sha256"] = _sha256(ckpt_path)
        all_results[short] = res_out
        _save_json(out_dir / f"config_{short}.json", res["config"])

        rows = [_summarize_variant(k, v) for k, v in all_results.items()]
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "phase": "phase2_converged_ablations",
            "device_meta": dev_meta,
            "phase1_cpu_smoke_reference": PHASE1_CPU_SMOKE,
            "frozen_anchor_biosnap_cold_auroc_reference": FROZEN_ANCHOR_COLD_AUROC,
            "rows": rows,
        }
        out_json = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "variants": all_results,
            "config": {k: v for k, v in cfg.items() if k != "log_file"},
            "device_meta": dev_meta,
            "feature_cache_meta": cache_meta,
            "ablation_data_stats": data["db_stats"],
            "clean_edges_path": data["clean_edges_path"],
        }
        _save_json(result_path, out_json)
        _save_json(out_dir / "ablation_summary.json", summary)
        pd.DataFrame(summary["rows"]).to_csv(out_dir / "ablation_summary.csv", index=False)
        _plot_loss_curves(all_results, out_dir / "loss_curves_abc.png")
        log_event(
            logger,
            "variant_completed",
            variant=short,
            device=dev_meta["device"],
            best_epoch=res["best_epoch"],
            epochs_run=len(res["history"]),
            best_val_cold_auroc=res["best_val_cold_auroc"],
            cold_auroc=res["metrics"]["biosnap_cold_test"]["metrics_at_0.36"]["auroc"],
            warm_auroc=res["metrics"]["biosnap_warm_test"]["metrics_at_0.36"]["auroc"],
            drugbank_auroc=res["metrics"].get("drugbank_heldout_test", {}).get("metrics_at_0.36", {}).get("auroc"),
            elapsed_s=res["elapsed_seconds"],
        )

    rows = [_summarize_variant(k, v) for k, v in all_results.items()]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "phase2_converged_ablations",
        "device_meta": dev_meta,
        "phase1_cpu_smoke_reference": PHASE1_CPU_SMOKE,
        "frozen_anchor_biosnap_cold_auroc_reference": FROZEN_ANCHOR_COLD_AUROC,
        "rows": rows,
    }
    _save_json(out_dir / "ablation_summary.json", summary)
    pd.DataFrame(rows).to_csv(out_dir / "ablation_summary.csv", index=False)
    _plot_loss_curves(all_results, out_dir / "loss_curves_abc.png")
    log_event(
        logger,
        "completed",
        variants=list(all_results.keys()),
        output_dir=str(out_dir),
        checkpoint_dir=str(ckpt_dir),
        wall_clock_seconds_total=round(time.time() - t_main, 2),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
