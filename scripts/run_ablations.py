"""Three-way ablation trainer for NEXUSDDI (real training, no fabricated metrics).

Variants
--------
a_biosnap_only
    BioSNAP positives/negatives only, BioSNAP KG.
b_multisource_masked
    BioSNAP + DrugBank edges (canonical, filtered, pair-disjoint split); DrugBank
    rows carry severity_loss_mask=0 so the severity head is trained on real labels
    only; missing structures use zero/dummy fallback (no gating).
c_multisource_masked_has_smiles_gating
    Same as (b) plus explicit has_smiles gating: missing structures are routed
    through MolGATEncoder.missing_token and masked chemistry priors in both
    MolGATEncoder and KGRGCNEncoder (learned missing-modality token + mask;
    missing structures are never dropped or fabricated).

For every variant the symmetric reverse message-passing edges are added *inside*
KGRGCNEncoder.forward (never stored in dataset/split tables).  Pair gradients
are accumulated in chunks against a detached embedding replica, then propagated
once through the encoders, making CPU training feasible while remaining a real
end-to-end gradient update.

Usage:
    python scripts/run_ablations.py --config configs/ablations.json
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.suite_common import (
    CKPT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    GRAPH_BATCH,
    SEV_BINS,
    SEV_WEIGHT,
    build_warm_val_test,
    cold_split_from_pairs,
    make_xy,
    make_xy_np,
    set_seed,
    split_3way,
)
from utils.calibration import best_f1_threshold, binary_metrics, bootstrap_ci
from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.pair_utils import canonical_pair, positive_degrees, sample_degree_matched_hard_negatives
from utils.rdkit_parser import smiles_to_graph
from utils.structure import compute_feature_bundle, dummy_missing_graph

DEFAULTS = {
    "multisource_dir": str(ROOT / "data" / "processed" / "multisource"),
    "biosnap_processed_dir": str(ROOT / "data" / "processed"),
    "output_dir": str(ROOT / "results" / "ablations"),
    "checkpoint_dir": str(ROOT / "checkpoints"),
    "cache_dir": str(ROOT / "data" / "processed" / "ablations_cache"),
    "seed": 0,
    "epochs": 6,
    "steps_per_epoch": 4,
    "pair_chunk": 4096,
    "graph_batch": 128,
    "lr": 0.001,
    "weight_decay": 0.00001,
    "id_dropout": 0.10,
    "emb_dropout": 0.10,
    "patience": 4,
    "drugbank_positives": 20000,
    "drugbank_test_positives": 5000,
    "severity_weight": SEV_WEIGHT,
    "bootstrap": 200,
    "max_graph_atoms": 512,
    "variants": [
        "a_biosnap_only",
        "b_multisource_masked",
        "c_multisource_masked_has_smiles_gating",
    ],
}


# ---------------------------------------------------------------------------
# Data / feature cache
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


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

    # Build PyG graphs. Missing/unparseable structures get a dummy graph and
    # has_structure=False; they are never silently dropped.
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

    # Chem features: exact 2,223-d layer with BioSNAP warm reference.
    bio_drugs = drugs.iloc[:n_bio]
    warm_set_indices = sorted(int(i) for i in range(n_bio) if i not in set(int(x) for x in biosnap_pairs.get("cold_drugs", [])))
    warm_reference_smiles = [canonical_smiles[i] for i in warm_set_indices if canonical_smiles[i]]
    # Build smi list with '' and set missing to '' to avoid RDKit errors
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
        "n_graph_too_large": int(n_too_large),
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


def prepare_ablation_data(ms_dir: Path, biosnap_dir: Path, cfg: dict[str, Any], logger):
    """Prepare deterministic pair splits with zero pair leakage across sources."""
    seed = int(cfg["seed"])
    drugs = pd.read_parquet(ms_dir / "drugs.parquet")
    edges = pd.read_parquet(ms_dir / "edges_unified.parquet")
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
        return torch.tensor([sev_of.get((int(min(a, b)), int(max(a, b))), -100) for a, b in pairs_list], dtype=torch.long)

    pos_tr_t = torch.tensor(pos_tr, dtype=torch.long).reshape(-1, 2)
    sev_pos_tr = bio_sev(pos_tr)
    train_sev_bio = torch.cat([sev_pos_tr, torch.full((len(neg_tr),), -100, dtype=torch.long)])
    train_sev_mask_bio = (train_sev_bio >= 0).to(torch.bool)

    cold_test_pos_pairs = pos_te_cold
    cold_test_pos_sev = bio_sev(cold_test_pos_pairs)
    # make_xy places positives before negatives, so the first n_warm_pos rows of
    # warm_test_pairs are the warm positives.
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
    # Deterministic 80/20 split by hashed key + seed
    keys = np.array(
        [f"{int(a)}:{int(b)}:{seed}" for a, b in zip(db_pos_df["id1"], db_pos_df["id2"])]
    )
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

    # Mendeley is not part of this 3-way ablation training; record overlap
    # exclusion stats to keep the protocol explicit.
    all_positive_pairs = set(
        zip(
            edges.loc[edges["label"] == 1, "id1"].astype(int).tolist(),
            edges.loc[edges["label"] == 1, "id2"].astype(int).tolist(),
        )
    )
    deg_bio = positive_degrees((int(a), int(b)) for a, b in zip(pos_tr_t[:, 0].tolist(), pos_tr_t[:, 1].tolist()))
    deg_db_train = positive_degrees(db_train_pos)
    all_nodes = np.arange(n_unified, dtype=np.int64)
    bio_nodes = np.arange(n_bio, dtype=np.int64)

    # Exclude all evaluated BioSNAP val/test pairs from DrugBank negative sampling
    # so a held-out evaluation pair is never seen as a training negative.
    eval_pairs_excluded: set[tuple[int, int]] = set()
    for t in (val_cold_pairs, cold_test_pairs, warm_val_pairs, warm_test_pairs):
        if len(t):
            for row in t.detach().cpu().numpy().tolist():
                eval_pairs_excluded.add(canonical_pair(int(row[0]), int(row[1])))

    # DrugBank negative sampling (exclude all known positives; degree-matched)
    db_train_neg, db_train_neg_stats = sample_degree_matched_hard_negatives(
        db_train_pos,
        all_nodes,
        degree_map=deg_db_train,
        exclude_pairs=all_positive_pairs | eval_pairs_excluded,
        ratio=1.0,
        seed=seed + 201,
    )
    # Test negatives: exclude all positives and held-out evaluation pairs
    db_test_neg, db_test_neg_stats = sample_degree_matched_hard_negatives(
        db_test_pos,
        all_nodes,
        degree_map=positive_degrees(db_test_pos),
        exclude_pairs=all_positive_pairs | eval_pairs_excluded,
        ratio=1.0,
        seed=seed + 202,
    )
    # BioSNAP summary degree map for evals
    deg_all_pos = positive_degrees((int(a), int(b)) for a, b in zip(edges.loc[edges["label"] == 1, "id1"].astype(int), edges.loc[edges["label"] == 1, "id2"].astype(int)))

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
    log_event(logger, "ablation_data_prepared", **data["db_stats"], n_bio_train=len(train_pairs_bio), n_cold_test=len(cold_test_pairs), n_warm_test=len(warm_test_pairs))
    return data


# ---------------------------------------------------------------------------
# Model training helpers
# ---------------------------------------------------------------------------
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


def _build_variant_training_tensors(variant: str, data: dict[str, Any]):
    if variant == "a_biosnap_only":
        pairs = data["bio_train_pairs"]
        y = data["bio_train_y"]
        sev = data["bio_train_sev"]
        sev_mask = data["bio_train_sev_mask"]
        return pairs, y, sev, sev_mask, {
            "n_drugbank_train_rows": 0,
            "n_drugbank_train_rows_severity_masked_zero": 0,
            "n_biosnap_train_real_severity_rows": int(sev_mask.sum()),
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


def train_variant(
    variant: str,
    data: dict[str, Any],
    graphs_full: list[Data],
    feat: dict[str, np.ndarray],
    cfg: dict[str, Any],
    logger,
):
    seed = int(cfg["seed"])
    set_seed(seed)
    use_db = variant != "a_biosnap_only"
    use_gating = variant == "c_multisource_masked_has_smiles_gating"
    n_drugs = data["n_unified"] if use_db else data["n_bio"]
    kg = data["kg_unified"] if use_db else data["kg_biosnap"]
    features = feat["features"][:n_drugs].astype(np.float32)
    tanimoto = feat["tanimoto"][:n_drugs, :n_drugs].astype(np.float32)
    max_warm = feat["max_warm"][:n_drugs].astype(np.float32)
    top5_warm = feat["top5_warm"][:n_drugs].astype(np.float32)
    has_structure = feat["has_structure"][:n_drugs].astype(bool)
    graphs = graphs_full[:n_drugs]
    # Ensure graph flags match slice
    for i, g in enumerate(graphs):
        if not hasattr(g, "has_structure"):
            g.has_structure = torch.tensor([bool(has_structure[i])], dtype=torch.bool)
    dev = torch.device("cpu")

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

    if use_db:
        reverse_map = [1, 0, 2, 3, 4]
    else:
        reverse_map = [1, 0, 2]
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs), eta_min=1e-5)

    pairs, y_all, sev_all, sev_mask_all, train_protocol = _build_variant_training_tensors(variant, data)
    n_train = len(pairs)
    # Severity weights from real-label positives only (masked rows excluded)
    real_sev = sev_all[sev_mask_all]
    if len(real_sev):
        counts = torch.bincount(real_sev.clamp(min=0), minlength=3).float().clamp(min=1.0)
        sev_weights = (counts.sum() / (3.0 * counts))
    else:
        sev_weights = torch.ones(3)

    log_event(
        logger,
        "variant_train_start",
        variant=variant,
        n_drugs=n_drugs,
        n_train_rows=int(n_train),
        use_has_smiles_gating=use_gating,
        add_reverse_edges=True,
        n_kg_nodes=int(kg["num_nodes"]),
        n_kg_edges=int(kg["edge_type"].numel()),
        epochs=epochs,
        steps_per_epoch=int(cfg["steps_per_epoch"]),
        **train_protocol,
    )

    def encode_all(has_gating: bool, cold_mask=None, id_dropout: float = 0.0):
        loader = DataLoader(graphs, batch_size=int(cfg["graph_batch"]), shuffle=False)
        parts = []
        for b in loader:
            has_st = b.has_structure.view(-1).to(dev) if has_gating else None
            z = mol_enc(
                b.x.to(dev), b.edge_index.to(dev), b.edge_attr.to(dev), b.batch.to(dev),
                chem_feat=b.chem.to(dev), has_structure=has_st,
            )
            parts.append(z)
        zg = torch.cat(parts, dim=0)
        zk = kg_enc(
            kg["edge_index"].to(dev),
            kg["edge_type"].to(dev),
            drug_chem_feat=chem_feats,
            id_dropout=id_dropout,
            cold_mask=cold_mask,
            has_structure=has_structure_t if has_gating else None,
        )[:n_drugs]
        emb = torch.cat([zg, zk], dim=-1)
        return emb

    def predict_all(emb, pair_tensor, cold_mask=None):
        probs, sevs = [], []
        with torch.no_grad():
            for st in range(0, len(pair_tensor), 8192):
                p = pair_tensor[st:st + 8192].to(dev)
                extra = _pair_extra(p, tan_dev, mw_dev, t5_dev)
                out = decoder(emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)
                probs.append(out["prob"].cpu().numpy())
                sevs.append(out["severity_logits"].cpu().numpy())
        return np.concatenate(probs), np.concatenate(sevs)

    # Attach genuine per-drug chemical vectors to every graph (needed for the
    # MolGATEncoder chem_proj branch); missing structures remain zero-filled and
    # are masked by has_structure in the gating variant.
    for i, g in enumerate(graphs):
        g.chem = torch.from_numpy(features[i]).float().unsqueeze(0)
        g.has_structure = torch.tensor([bool(has_structure[i])], dtype=torch.bool)
        if not hasattr(g, "smiles"):
            g.smiles = ""

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    best_val_threshold = DEFAULT_ALERT_THRESHOLD
    history: list[dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        mol_enc.train(); kg_enc.train(); decoder.train()
        perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        steps = max(1, int(cfg["steps_per_epoch"]))
        step_chunks = torch.chunk(perm, steps)
        total_loss = total_bce = total_sev = 0.0
        n_chunks = 0
        for step_idx, chunk_idx in enumerate(step_chunks):
            if len(chunk_idx) == 0:
                continue
            p_all = pairs[chunk_idx]  # CPU
            y_step = y_all[chunk_idx].to(dev)
            s_step = sev_all[chunk_idx].to(dev)
            m_step = sev_mask_all[chunk_idx].to(dev)
            # Full encoder pass with grad for this macro-batch
            emb_graph = encode_all(
                use_gating,
                cold_mask=None,
                id_dropout=float(cfg["id_dropout"]),
            )
            if float(cfg["emb_dropout"]) > 0:
                emb_graph = F.dropout(emb_graph, p=float(cfg["emb_dropout"]), training=True)
            emb_leaf = emb_graph.detach().requires_grad_(True)
            micro = int(cfg["pair_chunk"])
            n_micro = max(1, math.ceil(len(chunk_idx) / micro))
            step_bce = step_sev = 0.0
            for m_i in range(n_micro):
                sl = slice(m_i * micro, min((m_i + 1) * micro, len(chunk_idx)))
                p = p_all[sl].to(dev)
                # Symmetric random swap augmentation per micro-batch
                swap = torch.rand(p.size(0), device=dev) < 0.5
                p = torch.where(swap[:, None], p.flip(1), p)
                yb = y_step[sl]
                sb = s_step[sl]
                mb = m_step[sl]
                extra = _pair_extra(p, tan_dev, mw_dev, t5_dev)
                out = decoder(emb_leaf[p[:, 0]], emb_leaf[p[:, 1]], extra_feat=extra)
                bce = F.binary_cross_entropy_with_logits(out["logit"], yb.float())
                if bool(mb.any()) and float(cfg["severity_weight"]) > 0:
                    sev_loss = F.cross_entropy(out["severity_logits"][mb], sb[mb].clamp(min=0), weight=sev_weights.to(dev))
                else:
                    sev_loss = torch.zeros((), device=dev)
                loss = (bce + float(cfg["severity_weight"]) * sev_loss) / n_micro
                loss.backward()
                step_bce += float(bce.item()) / n_micro
                step_sev += float(sev_loss.item()) / n_micro
            # Propagate accumulated embedding gradients through both encoders once
            emb_graph.backward(emb_leaf.grad)
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            total_bce += step_bce
            total_sev += step_sev
            total_loss += step_bce + float(cfg["severity_weight"]) * step_sev
            n_chunks += 1
        scheduler.step()

        mol_enc.eval(); kg_enc.eval(); decoder.eval()
        with torch.no_grad():
            emb_eval = encode_all(use_gating, cold_mask=None, id_dropout=0.0)
            val_probs, _ = predict_all(emb_eval, data["val_cold_pairs"])
        val_auc = float(binary_metrics(data["val_cold_y"], val_probs, DEFAULT_ALERT_THRESHOLD)["auroc"])
        val_t, _ = best_f1_threshold(data["val_cold_y"], val_probs)
        history.append(
            {
                "epoch": epoch,
                "loss": round(total_loss / max(1, n_chunks), 4),
                "bce": round(total_bce / max(1, n_chunks), 4),
                "severity_weighted_loss": round(float(cfg["severity_weight"]) * total_sev / max(1, n_chunks), 4),
                "val_cold_auroc": round(val_auc, 4),
                "val_cold_best_f1_threshold": round(float(val_t), 4),
                "elapsed_s": round(time.time() - t_start, 2),
            }
        )
        log_event(logger, "epoch_done", variant=variant, **history[-1])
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
            log_event(logger, "early_stop", variant=variant, epoch=epoch, best_epoch=best_epoch)
            break

    # Restore best state and evaluate
    mol_enc.load_state_dict(best_state["mol_encoder"])
    kg_enc.load_state_dict(best_state["kg_encoder"])
    decoder.load_state_dict(best_state["decoder"])
    mol_enc.eval(); kg_enc.eval(); decoder.eval()

    def decode_eval_pairset(pairs_t, cold_mask=None, need_cold_mask=False):
        with torch.no_grad():
            emb = encode_all(use_gating, cold_mask=(all_cold_mask if need_cold_mask else None), id_dropout=0.0)
            probs, sevs = predict_all(emb, pairs_t)
        return probs, sevs

    def eval_block(name: str, pairs_t, y_arr, threshold_val: float, pos_sev_true=None, need_cold_mask=False):
        probs, sevs = decode_eval_pairset(pairs_t, need_cold_mask=need_cold_mask)
        block = {
            "n": int(len(y_arr)),
            "pos_rate": float(np.mean(y_arr)),
            "thresholds": {"existing_0.36": DEFAULT_ALERT_THRESHOLD, "val_tuned_best_f1": float(threshold_val)},
            "metrics_at_0.36": binary_metrics(y_arr, probs, DEFAULT_ALERT_THRESHOLD),
            "metrics_at_val_tuned_threshold": binary_metrics(y_arr, probs, threshold_val),
        }
        if int(cfg["bootstrap"]) > 0:
            block["bootstrap_ci_at_0.36"] = bootstrap_ci(
                y_arr, probs, threshold=DEFAULT_ALERT_THRESHOLD, n_boot=int(cfg["bootstrap"]), seed=seed + 31
            )
        if pos_sev_true is not None and need_cold_mask:
            # sevs first n_pos rows correspond to positive pairs (positives first)
            n_pos = len(pos_sev_true)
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
    block, _, _ = eval_block(
        "cold_test", data["cold_test_pairs"], np.asarray(data["cold_test_y"]), best_val_threshold,
        pos_sev_true=data["cold_test_pos_sev"], need_cold_mask=True,
    )
    eval_results["biosnap_cold_test"] = block
    block, _, _ = eval_block(
        "warm_test", data["warm_test_pairs"], np.asarray(data["warm_test_y"]), best_val_threshold,
        pos_sev_true=data["warm_test_pos_sev"], need_cold_mask=False,
    )
    eval_results["biosnap_warm_test"] = block
    # severity evaluation for warm test uses positive rows; derive from warm embeddings
    with torch.no_grad():
        emb_warm = encode_all(use_gating, cold_mask=None, id_dropout=0.0)
        warm_sevs = predict_all(emb_warm, data["warm_test_pairs"])[1]
    n_warm_pos = int(len(data["warm_test_pos_sev"]))
    warm_pred = warm_sevs[:n_warm_pos].argmax(axis=-1)
    warm_true = data["warm_test_pos_sev"].numpy()
    wm = warm_true >= 0
    if wm.any():
        eval_results["biosnap_warm_test"]["severity_on_biosnap_positive_test_rows"] = {
            "n_masked_rows": int(wm.sum()),
            "accuracy": float((warm_pred[wm] == warm_true[wm]).mean()),
            "macro_f1": float(f1_score(warm_true[wm], warm_pred[wm], average="macro", zero_division=0)),
            "note": "exploratory severity head; trained only on real labels",
        }

    if use_db:
        db_y_arr = np.array([1] * len(data["db_test_pos"]) + [0] * len(data["db_test_neg"]), dtype=np.int64)
        db_pairs_t = torch.tensor(data["db_test_pos"] + data["db_test_neg"], dtype=torch.long).reshape(-1, 2)
        if len(db_pairs_t):
            block, _, _ = eval_block(
                "drugbank_heldout_test", db_pairs_t, db_y_arr, best_val_threshold,
                pos_sev_true=None, need_cold_mask=False,
            )
            block["protocol"] = "DrugBank pairs disjoint from BioSNAP/Mendeley, deterministic 80/20 hash split, sampled positives + degree-matched hard negatives"
            eval_results["drugbank_heldout_test"] = block
    else:
        eval_results["drugbank_heldout_test"] = {
            "status": "not_applicable",
            "reason": "BioSNAP-only model has no unified DrugBank nodes; variant (a) evaluated on BioSNAP cold/warm test.",
        }

    config = {
        "variant": variant,
        "drug_dim": DRUG_DIM,
        "chem_dim": int(features.shape[1]),
        "extra_pair_dim": EXTRA_PAIR_DIM,
        "n_drugs": int(n_drugs),
        "n_relations": int(kg["num_relations"]),
        "relation_names": list(kg.get("relations", [])),
        "threshold": float(best_val_threshold),
        "default_alert_threshold": DEFAULT_ALERT_THRESHOLD,
        "sev_bins": list(SEV_BINS),
        "seed": seed,
        "use_missing_modality": bool(use_gating),
        "has_smiles_gating": bool(use_gating),
        "add_reverse_edges": True,
        "reverse_relation_ids": reverse_map,
        "ablation_protocol": train_protocol,
    }
    return {
        "variant": variant,
        "config": config,
        "best_epoch": int(best_epoch),
        "best_val_cold_auroc": float(best_val_auc),
        "best_val_threshold": float(best_val_threshold),
        "history": history,
        "metrics": eval_results,
        "state": best_state,
        "train_protocol": train_protocol,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }


def summarize_ablation(results: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for variant, res in results.items():
        m = res.get("metrics", {})
        row = {
            "variant": variant,
            "best_epoch": res.get("best_epoch"),
            "best_val_cold_auroc": res.get("best_val_cold_auroc"),
            "use_missing_modality": res["config"].get("use_missing_modality"),
            "add_reverse_edges": res["config"].get("add_reverse_edges"),
        }
        for split_name in ["biosnap_cold_test", "biosnap_warm_test", "drugbank_heldout_test"]:
            blk = m.get(split_name, {})
            if "metrics_at_0.36" in blk:
                met = blk["metrics_at_0.36"]
                for k in ["auroc", "auprc", "f1", "precision", "recall"]:
                    row[f"{split_name}_{k}_at_0.36"] = met.get(k)
                ci = blk.get("bootstrap_ci_at_0.36", {})
                if "auroc" in ci:
                    row[f"{split_name}_auroc_ci_low"] = ci["auroc"].get("ci_lower")
                    row[f"{split_name}_auroc_ci_high"] = ci["auroc"].get("ci_upper")
                sev = blk.get("severity_on_biosnap_positive_test_rows", {})
                if sev:
                    row[f"{split_name}_severity_acc"] = sev.get("accuracy")
                    row[f"{split_name}_severity_macro_f1"] = sev.get("macro_f1")
            else:
                row[f"{split_name}_status"] = blk.get("status", "not_available")
        rows.append(row)
    return {"rows": rows}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run NEXUSDDI 3-way multi-source ablation.")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding defaults.")
    for k, v in DEFAULTS.items():
        if k == "variants":
            continue
        if isinstance(v, bool):
            p.add_argument("--" + k.replace("_", "-"), action="store_true", default=None)
        elif isinstance(v, int):
            p.add_argument("--" + k.replace("_", "-"), type=int, default=None)
        elif isinstance(v, float):
            p.add_argument("--" + k.replace("_", "-"), type=float, default=None)
        else:
            p.add_argument("--" + k.replace("_", "-"), type=str, default=None)
    p.add_argument("--variants", nargs="+", default=None)
    p.add_argument("--skip-existing", action="store_true")
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = copy.deepcopy(DEFAULTS)
    if args.config is not None:
        loaded = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.update(loaded)
    for k in DEFAULTS:
        if k == "variants":
            continue
        v = getattr(args, k.replace("-", "_"), None)
        if v is not None:
            cfg[k] = v
    if args.variants is not None:
        cfg["variants"] = args.variants
    cfg["skip_existing"] = bool(args.skip_existing)
    return args, cfg


def main(argv=None) -> None:
    args, cfg = parse_args(argv)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging("run_ablations", level=args.log_level, log_file=args.log_file or str(out_dir / "run_ablations.log"))
    log_event(logger, "start", config=cfg)
    ms_dir = Path(cfg["multisource_dir"])
    biosnap_dir = Path(cfg["biosnap_processed_dir"])
    cache_dir = Path(cfg["cache_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    graphs, feat, cache_meta = build_or_load_cache(ms_dir, biosnap_dir, cache_dir, cfg, logger)
    data = prepare_ablation_data(ms_dir, biosnap_dir, cfg, logger)

    all_results: dict[str, Any] = {}
    result_path = out_dir / "ablation_results.json"
    if result_path.exists():
        try:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            all_results = prev.get("variants", {}) if isinstance(prev, dict) else {}
        except Exception:
            all_results = {}

    for variant in cfg["variants"]:
        ckpt_path = ckpt_dir / f"ablation_{variant}.pt"
        if bool(cfg.get("skip_existing")) and variant in all_results and ckpt_path.exists():
            log_event(logger, "variant_reused", variant=variant, checkpoint=str(ckpt_path))
            continue
        log_event(logger, "variant_start", variant=variant)
        res = train_variant(variant, data, graphs, feat, cfg, logger)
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
            },
            ckpt_path,
        )
        res_out = {k: v for k, v in res.items() if k != "state"}
        res_out["checkpoint"] = str(ckpt_path)
        res_out["checkpoint_sha256"] = _sha256(ckpt_path)
        all_results[variant] = res_out
        _save_json(out_dir / f"config_{variant}.json", res["config"])
        # write incremental results after each variant
        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "variants": all_results,
            "config": {k: v for k, v in cfg.items() if k != "log_file"},
            "feature_cache_meta": cache_meta,
            "ablation_data_stats": data["db_stats"],
        }
        _save_json(result_path, out)
        summary = summarize_ablation(all_results)
        pd.DataFrame(summary["rows"]).to_csv(out_dir / "ablation_summary.csv", index=False)
        log_event(
            logger,
            "variant_completed",
            variant=variant,
            best_epoch=res["best_epoch"],
            best_val_cold_auroc=res["best_val_cold_auroc"],
            cold_auroc=res["metrics"]["biosnap_cold_test"]["metrics_at_0.36"]["auroc"],
            warm_auroc=res["metrics"]["biosnap_warm_test"]["metrics_at_0.36"]["auroc"],
            drugbank_auroc=res["metrics"].get("drugbank_heldout_test", {}).get("metrics_at_0.36", {}).get("auroc"),
            elapsed_s=res["elapsed_seconds"],
        )

    summary = summarize_ablation(all_results)
    _save_json(out_dir / "ablation_summary.json", summary)
    pd.DataFrame(summary["rows"]).to_csv(out_dir / "ablation_summary.csv", index=False)
    log_event(logger, "completed", variants=list(all_results.keys()), output_dir=str(out_dir))


if __name__ == "__main__":
    main()
