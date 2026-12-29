"""Shared Phase 2 checkpoint/data helpers for checklist audit scripts.

Reads only existing Phase 2 artifacts (cleaned multisource_v2 snapshot, feature
cache and variant checkpoints) and reproduces the exact evaluation protocol
used by ``scripts/run_phase2_ablations_gpu.py``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.run_phase2_ablations_gpu import (
    DEFAULTS,
    VARIANT_FULL,
    prepare_ablation_data,
)
from scripts.suite_common import DRUG_DIM, EXTRA_PAIR_DIM

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "processed" / "ablations_cache"
MS_DIR = ROOT / "data" / "processed" / "multisource_v2"
BIOSNAP_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints" / "phase2"
SIR_DIR = ROOT / "results" / "phase2" / "sir_checklist"


def _logger() -> logging.Logger:
    logger = logging.getLogger("nexusddi_phase2_common")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    logger.setLevel(logging.INFO)
    return logger


def load_cache(cache_dir: Path = CACHE_DIR) -> tuple[list[Data], dict[str, np.ndarray]]:
    graphs = torch.load(cache_dir / "unified_graphs.pt", map_location="cpu", weights_only=False)
    npz = np.load(cache_dir / "unified_features.npz")
    feat = {k: npz[k] for k in npz.files}
    return graphs, feat


def load_ablation_data() -> dict[str, Any]:
    cfg = {
        "seed": int(DEFAULTS["seed"]),
        "drugbank_positives": int(DEFAULTS["drugbank_positives"]),
        "drugbank_test_positives": int(DEFAULTS["drugbank_test_positives"]),
    }
    return prepare_ablation_data(MS_DIR, BIOSNAP_DIR, cfg, _logger())


def checkpoint_path(variant: str) -> Path:
    return CKPT_DIR / f"variant_{variant}_best.pt"


def load_variant_bundle(
    variant: str,
    data: dict[str, Any],
    graphs_full: list[Data],
    feat: dict[str, np.ndarray],
    dev: torch.device,
) -> dict[str, Any]:
    """Build real encoders/decoder for a Phase 2 variant and load checkpoint weights."""
    ckpt_path = checkpoint_path(variant)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    use_db = variant != "a"
    use_gating = bool(cfg.get("use_missing_modality", variant == "c"))
    n_drugs = int(cfg.get("n_drugs", data["n_unified"] if use_db else data["n_bio"]))
    kg = data["kg_unified"] if use_db else data["kg_biosnap"]

    features = feat["features"][:n_drugs].astype(np.float32)
    tanimoto = feat["tanimoto"][:n_drugs, :n_drugs].astype(np.float32)
    max_warm = feat["max_warm"][:n_drugs].astype(np.float32)
    top5_warm = feat["top5_warm"][:n_drugs].astype(np.float32)
    has_structure = feat["has_structure"][:n_drugs].astype(bool)

    reverse_map = cfg.get("reverse_relation_ids")
    if reverse_map is None:
        reverse_map = [1, 0, 2, 3, 4] if use_db else [1, 0, 2]

    chem_feats = torch.from_numpy(features).float().to(dev)
    tan_dev = torch.from_numpy(tanimoto).float().to(dev)
    mw_dev = torch.from_numpy(max_warm).float().to(dev)
    t5_dev = torch.from_numpy(top5_warm).float().to(dev)
    has_structure_t = torch.from_numpy(has_structure).to(dev)

    all_cold_mask = torch.zeros(n_drugs, dtype=torch.bool)
    for c in data["all_cold"]:
        ci = int(c)
        if 0 <= ci < n_drugs:
            all_cold_mask[ci] = True
    all_cold_mask = all_cold_mask.to(dev)

    graphs = [graphs_full[i] for i in range(n_drugs)]
    for i, g in enumerate(graphs):
        g.chem = torch.from_numpy(features[i]).float().unsqueeze(0)
        g.has_structure = torch.tensor([bool(has_structure[i])], dtype=torch.bool)
        if not hasattr(g, "smiles"):
            g.smiles = ""

    mol_enc = MolGATEncoder(
        in_dim=23,
        edge_dim=6,
        chem_dim=int(features.shape[1]),
        out_dim=DRUG_DIM // 2,
        use_missing_modality=use_gating,
    ).to(dev)
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]),
        num_relations=int(kg["num_relations"]),
        chem_dim=int(features.shape[1]),
        n_drugs=n_drugs,
        out_dim=DRUG_DIM // 2,
        add_reverse_edges=True,
        reverse_relation_ids=reverse_map,
    ).to(dev)
    decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(dev)

    mol_enc.load_state_dict(ckpt["mol_encoder"])
    kg_enc.load_state_dict(ckpt["kg_encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()

    return {
        "variant": variant,
        "variant_full": ckpt.get("variant_full", VARIANT_FULL.get(variant)),
        "ckpt": ckpt,
        "ckpt_path": ckpt_path,
        "config": cfg,
        "use_db": use_db,
        "use_gating": use_gating,
        "n_drugs": n_drugs,
        "kg": kg,
        "features": features,
        "tanimoto": tanimoto,
        "max_warm": max_warm,
        "top5_warm": top5_warm,
        "has_structure": has_structure,
        "reverse_map": list(reverse_map),
        "mol_enc": mol_enc,
        "kg_enc": kg_enc,
        "decoder": decoder,
        "chem_feats": chem_feats,
        "tan_dev": tan_dev,
        "mw_dev": mw_dev,
        "t5_dev": t5_dev,
        "has_structure_t": has_structure_t,
        "all_cold_mask": all_cold_mask,
        "graphs": graphs,
    }


def pair_extra_tensor(
    pair_tensor: torch.Tensor,
    tanimoto: torch.Tensor,
    max_warm: torch.Tensor,
    top5_warm: torch.Tensor,
) -> torch.Tensor:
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


@torch.no_grad()
def encode_all_drugs(bundle: dict[str, Any], cold: bool) -> torch.Tensor:
    """Encode every catalog drug exactly as in the Phase 2 evaluation protocol."""
    dev = next(bundle["mol_enc"].parameters()).device
    loader = DataLoader(bundle["graphs"], batch_size=256, shuffle=False)
    parts: list[torch.Tensor] = []
    for b in loader:
        has_st = b.has_structure.view(-1).to(dev) if bundle["use_gating"] else None
        z = bundle["mol_enc"](
            b.x.to(dev),
            b.edge_index.to(dev),
            b.edge_attr.to(dev),
            b.batch.to(dev),
            chem_feat=b.chem.to(dev),
            has_structure=has_st,
        )
        parts.append(z)
    zg = torch.cat(parts, dim=0)
    kg = bundle["kg"]
    zk = bundle["kg_enc"](
        kg["edge_index"].long().to(dev),
        kg["edge_type"].long().to(dev),
        drug_chem_feat=bundle["chem_feats"],
        id_dropout=0.0,
        cold_mask=bundle["all_cold_mask"] if cold else None,
        has_structure=bundle["has_structure_t"] if bundle["use_gating"] else None,
    )[: bundle["n_drugs"]]
    return torch.cat([zg, zk], dim=-1)


@torch.no_grad()
def predict_pairs(
    bundle: dict[str, Any],
    emb: torch.Tensor,
    pair_tensor: torch.Tensor,
    chunk: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = emb.device
    logits: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    sevs: list[np.ndarray] = []
    for st in range(0, len(pair_tensor), chunk):
        p = pair_tensor[st : st + chunk].to(dev)
        extra = pair_extra_tensor(p, bundle["tan_dev"], bundle["mw_dev"], bundle["t5_dev"])
        out = bundle["decoder"](emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)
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


def binary_metrics_full(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.36) -> dict[str, float]:
    from scripts.run_phase2_ablations_gpu import _full_binary_metrics

    return _full_binary_metrics(y_true, y_prob, threshold)


def sample_stratified_indices(y: np.ndarray, n_total: int, seed: int = 0) -> np.ndarray:
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_pos = min(len(pos), n_total // 2)
    n_neg = min(len(neg), n_total - n_pos)
    sel = np.concatenate(
        [
            rng.choice(pos, size=n_pos, replace=False),
            rng.choice(neg, size=n_neg, replace=False),
        ]
    )
    return np.sort(sel)
