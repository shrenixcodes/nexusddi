"""Shared utilities for the NEXUSDDI SIR review suite.

This module intentionally re-implements the data/split helpers from ``train.py``
and ``evaluate.py`` instead of importing them, because importing ``train.py``
executes the full training loop (which would overwrite ``checkpoints/model.pt``).

Everything here is deterministic and reads the frozen checkpoint read-only.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    _HAS_RDKIT = False

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "results" / "sir_review_suite"

# Mirrors train.py exactly
SEED = 0
VAL_COLD_FRAC = 0.25
GRAPH_BATCH = 128
PAIR_BATCH = 2048
DRUG_DIM = 512
FP4_BITS = 1024
FP6_BITS = 1024
MACCS_BITS = 167
N_DESC = 6
EXTRA_PAIR_DIM = 5
SEV_BINS = [33, 80]
SEV_WEIGHT = 0.05
WARM_SPLIT_SEED = 42  # evaluate.py build_warm_val_test default
DEFAULT_ALERT_THRESHOLD = 0.36


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Feature construction (verbatim logic from train.py)
# ---------------------------------------------------------------------------
def build_chem_and_sim(graph_list, warm_indices):
    """Build per-drug chemical vectors and pairwise Tanimoto similarity matrix."""
    n = len(graph_list)
    base_dim = (FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC) if _HAS_RDKIT else 1030
    feats = np.zeros((n, base_dim), dtype=np.float32)
    tanimoto = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(tanimoto, 1.0)

    if not _HAS_RDKIT:
        warm_arr = np.array(sorted(warm_indices), dtype=np.int64)
        warm_sim = tanimoto[:, warm_arr] if len(warm_arr) > 0 else np.zeros((n, 1), dtype=np.float32)
        max_warm = warm_sim.max(axis=1, keepdims=True).astype(np.float32)
        top5_warm = (
            np.sort(warm_sim, axis=1)[:, -min(5, warm_sim.shape[1]) :].mean(axis=1, keepdims=True).astype(np.float32)
        )
        full_feats = np.concatenate([feats, max_warm, top5_warm], axis=1).astype(np.float32)
        return (
            torch.from_numpy(full_feats),
            torch.from_numpy(tanimoto),
            torch.from_numpy(max_warm[:, 0]),
            torch.from_numpy(top5_warm[:, 0]),
            full_feats.shape[1],
        )

    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)
    raw_desc = np.zeros((n, N_DESC), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)
    rd_fps = [None] * n

    for i, g in enumerate(graph_list):
        smi = getattr(g, "smiles", None)
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue
        fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
        fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs = MACCSkeys.GenMACCSKeys(mol)
        maccs_arr = np.zeros((MACCS_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
        maccs_arr = maccs_arr[:MACCS_BITS]

        offset = 0
        feats[i, offset : offset + FP4_BITS] = fp4
        offset += FP4_BITS
        feats[i, offset : offset + FP6_BITS] = fp6
        offset += FP6_BITS
        feats[i, offset : offset + MACCS_BITS] = maccs_arr

        raw_desc[i] = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
        ]
        valid_mask[i] = True
        rd_fps[i] = gen4.GetFingerprint(mol)

    if valid_mask.any():
        mean = raw_desc[valid_mask].mean(axis=0)
        std = np.where(raw_desc[valid_mask].std(axis=0) < 1e-6, 1.0, raw_desc[valid_mask].std(axis=0))
        norm_desc = np.where(valid_mask[:, None], (raw_desc - mean) / std, 0.0)
        feats[:, -N_DESC:] = np.clip(norm_desc, -5.0, 5.0)

    valid_idx = np.where(valid_mask)[0]
    for idx_a, a in enumerate(valid_idx):
        fa = rd_fps[a]
        for b in valid_idx[idx_a + 1 :]:
            sim = float(DataStructs.TanimotoSimilarity(fa, rd_fps[b]))
            tanimoto[a, b] = sim
            tanimoto[b, a] = sim

    warm_arr = np.array(sorted(warm_indices), dtype=np.int64)
    warm_sim = tanimoto[:, warm_arr] if len(warm_arr) > 0 else np.zeros((n, 1), dtype=np.float32)
    max_warm = warm_sim.max(axis=1, keepdims=True).astype(np.float32)
    top5_warm = (
        np.sort(warm_sim, axis=1)[:, -min(5, warm_sim.shape[1]) :].mean(axis=1, keepdims=True).astype(np.float32)
    )

    full_feats = np.concatenate([feats, max_warm, top5_warm], axis=1).astype(np.float32)
    return (
        torch.from_numpy(full_feats),
        torch.from_numpy(tanimoto),
        torch.from_numpy(max_warm[:, 0]),
        torch.from_numpy(top5_warm[:, 0]),
        full_feats.shape[1],
    )


# ---------------------------------------------------------------------------
# Data / split construction (mirrors train.py + evaluate.py)
# ---------------------------------------------------------------------------
def cold_split_from_pairs(pairs, seed: int = SEED):
    cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])
    rng = random.Random(seed)
    cold_shuffled = cold_sorted.copy()
    rng.shuffle(cold_shuffled)
    n_val_cold = max(1, int(round(len(cold_shuffled) * VAL_COLD_FRAC)))
    val_cold = set(cold_shuffled[:n_val_cold])
    test_cold = set(cold_shuffled[n_val_cold:])
    all_cold = val_cold | test_cold
    return val_cold, test_cold, all_cold


def split_3way(pair_list, val_cold, test_cold, all_cold):
    tr, va, te = [], [], []
    for a, b in pair_list:
        a, b = int(a), int(b)
        if a in test_cold or b in test_cold:
            te.append((a, b))
        elif a in val_cold or b in val_cold:
            va.append((a, b))
        elif a not in all_cold and b not in all_cold:
            tr.append((a, b))
    return tr, va, te


def make_xy(pos_lst, neg_lst):
    p_t = torch.tensor(pos_lst, dtype=torch.long).reshape(-1, 2)
    n_t = torch.tensor(neg_lst, dtype=torch.long).reshape(-1, 2)
    x_t = torch.cat([p_t, n_t], dim=0)
    y_t = torch.cat([torch.ones(len(p_t)), torch.zeros(len(n_t))], dim=0)
    return x_t, y_t, p_t


def make_xy_np(pos_lst, neg_lst):
    p_t = torch.tensor(pos_lst, dtype=torch.long).reshape(-1, 2)
    n_t = torch.tensor(neg_lst, dtype=torch.long).reshape(-1, 2)
    x_t = torch.cat([p_t, n_t], dim=0)
    y_t = np.concatenate([np.ones(len(p_t)), np.zeros(len(n_t))]).astype(np.int64)
    return x_t, y_t


def build_warm_val_test(pos_warm, neg_warm, seed: int = WARM_SPLIT_SEED):
    """Exact copy of evaluate.py build_warm_val_test."""
    rng = random.Random(seed)
    p_copy = list(pos_warm)
    n_copy = list(neg_warm)
    rng.shuffle(p_copy)
    rng.shuffle(n_copy)

    def split_80_10_10(items):
        n = len(items)
        n_tr = int(0.8 * n)
        n_va = int(0.1 * n)
        return items[:n_tr], items[n_tr : n_tr + n_va], items[n_tr + n_va :]

    _, p_va, p_te = split_80_10_10(p_copy)
    _, n_va, n_te = split_80_10_10(n_copy)
    va_pairs, va_y, _ = make_xy(p_va, n_va)
    te_pairs, te_y, _ = make_xy(p_te, n_te)
    return va_pairs, va_y.numpy(), te_pairs, te_y.numpy(), p_te


class SplitBundle:
    """Holds everything needed for the exact 3-way cold-start split (seed 0)."""

    def __init__(self, seed: int = SEED, warm_seed: int = WARM_SPLIT_SEED):
        self.seed = seed
        self.warm_seed = warm_seed
        graphs = torch.load(PROC / "drug_graphs.pt", map_location="cpu", weights_only=False)
        self.kg = torch.load(PROC / "kg.pt", map_location="cpu", weights_only=False)
        self.pairs = torch.load(PROC / "pairs.pt", map_location="cpu", weights_only=False)
        self.n_drugs = int(self.kg["num_drugs"])
        self.graph_list = [graphs[i] for i in range(self.n_drugs)]

        self.val_cold, self.test_cold, self.all_cold = cold_split_from_pairs(self.pairs, seed=seed)
        self.warm_set = set(range(self.n_drugs)) - self.all_cold

        (self.chem_feats_cpu, self.tanimoto_cpu, self.max_warm_cpu,
         self.top5_warm_cpu, self.chem_dim) = build_chem_and_sim(self.graph_list, self.warm_set)

        for i, g in enumerate(self.graph_list):
            g.chem = self.chem_feats_cpu[i].unsqueeze(0)

        self.pos_tr, self.pos_va_cold, self.pos_te_cold = split_3way(
            self.pairs["pos"], self.val_cold, self.test_cold, self.all_cold
        )
        self.neg_tr, self.neg_va_cold, self.neg_te_cold = split_3way(
            self.pairs["neg"], self.val_cold, self.test_cold, self.all_cold
        )

        self.val_cold_pairs, self.val_cold_y, _ = make_xy(self.pos_va_cold, self.neg_va_cold)
        self.test_cold_pairs, self.test_cold_y, self.pos_te_cold_t = make_xy(
            self.pos_te_cold, self.neg_te_cold
        )
        self.train_pairs, self.train_y, _ = make_xy(self.pos_tr, self.neg_tr)

        self.warm_val_pairs, self.warm_val_y, self.warm_test_pairs, self.warm_test_y, self.p_warm_te = (
            build_warm_val_test(self.pos_tr, self.neg_tr, seed=warm_seed)
        )

        # Severity labels (same as train.py / evaluate.py)
        c1, c2 = SEV_BINS
        self.sev_of = {
            (min(int(k[0]), int(k[1])), max(int(k[0]), int(k[1]))): (
                0 if c <= c1 else 1 if c <= c2 else 2
            )
            for k, c in self.pairs["effect_count"].items()
        }

        self.all_cold_mask = torch.tensor(
            [i in self.all_cold for i in range(self.n_drugs)], dtype=torch.bool
        )


# ---------------------------------------------------------------------------
# Model loading & inference
# ---------------------------------------------------------------------------
def load_models_from_checkpoint(ckpt_path, kg, n_drugs, chem_dim, dev, state_kind="full"):
    """Load frozen model components.

    state_kind="full": checkpoint saved by train.py (model.pt) with config.
    state_kind="state": checkpoint saved by run_5seed_cold.py (model_seed*.pt)
                        containing only mol_encoder/kg_encoder/decoder state dicts.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if state_kind == "state" or "config" not in ckpt:
        sd = ckpt
        mol_sd = sd["mol_encoder"]
        mol_chem_dim = 0
        if "chem_proj.0.weight" in mol_sd:
            mol_chem_dim = int(mol_sd["chem_proj.0.weight"].shape[1])
        drug_dim = int(sd["decoder"]["pa.weight"].shape[1])
        enc_dim = drug_dim // 2
        extra_dim = EXTRA_PAIR_DIM
        mol_enc = MolGATEncoder(
            in_dim=23, edge_dim=6, chem_dim=mol_chem_dim, out_dim=enc_dim
        ).to(dev)
        kg_enc = KGRGCNEncoder(
            num_nodes=kg["num_nodes"],
            num_relations=kg["num_relations"],
            chem_dim=chem_dim,
            n_drugs=n_drugs,
            out_dim=enc_dim,
        ).to(dev)
        decoder = PairDecoder(drug_dim=drug_dim, extra_dim=extra_dim).to(dev)
        mol_enc.load_state_dict(sd["mol_encoder"])
        kg_enc.load_state_dict(sd["kg_encoder"])
        decoder.load_state_dict(sd["decoder"])
        ckpt = {"config": {"drug_dim": drug_dim, "chem_dim": chem_dim,
                           "extra_pair_dim": extra_dim, "n_drugs": n_drugs,
                           "threshold": DEFAULT_ALERT_THRESHOLD}}
    else:
        cfg = ckpt.get("config") or {}
        drug_dim = int(cfg.get("drug_dim", DRUG_DIM))
        extra_dim = int(cfg.get("extra_pair_dim", EXTRA_PAIR_DIM))
        enc_dim = drug_dim // 2
        mol_enc = MolGATEncoder(
            in_dim=23, edge_dim=6, chem_dim=chem_dim, out_dim=enc_dim
        ).to(dev)
        kg_enc = KGRGCNEncoder(
            num_nodes=kg["num_nodes"],
            num_relations=kg["num_relations"],
            chem_dim=chem_dim,
            n_drugs=n_drugs,
            out_dim=enc_dim,
        ).to(dev)
        decoder = PairDecoder(drug_dim=drug_dim, extra_dim=extra_dim).to(dev)
        mol_enc.load_state_dict(ckpt["mol_encoder"])
        kg_enc.load_state_dict(ckpt["kg_encoder"])
        decoder.load_state_dict(ckpt["decoder"])

    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()
    return mol_enc, kg_enc, decoder, ckpt


@torch.no_grad()
def compute_encoder_parts(mol_enc, kg_enc, bundle: SplitBundle, dev, graph_list=None):
    """Return raw zg (GAT) and zk (RGCN) drug embeddings, each [n_drugs, 256]."""
    gl = graph_list if graph_list is not None else bundle.graph_list
    loader = DataLoader(gl, batch_size=GRAPH_BATCH, shuffle=False)
    mol_parts = [
        mol_enc(
            b.x.to(dev),
            b.edge_index.to(dev),
            b.edge_attr.to(dev),
            b.batch.to(dev),
            chem_feat=b.chem.to(dev),
        )
        for b in loader
    ]
    zg = torch.cat(mol_parts, dim=0)
    zk = kg_enc(
        bundle.kg["edge_index"].to(dev),
        bundle.kg["edge_type"].to(dev),
        drug_chem_feat=bundle.chem_feats_cpu.to(dev),
        id_dropout=0.0,
        cold_mask=bundle.all_cold_mask.to(dev),
    )[: bundle.n_drugs]
    return zg, zk


def make_mode_embedding(zg, zk, mode: str):
    if mode == "hybrid_fusion":
        return torch.cat([zg, zk], dim=-1)
    if mode == "gat_only":
        return torch.cat([zg, torch.zeros_like(zk)], dim=-1)
    if mode == "rgcn_only":
        return torch.cat([torch.zeros_like(zg), zk], dim=-1)
    raise ValueError(f"Unknown mode {mode}")


def pair_extra_features(pair_tensor, tanimoto, max_warm, top5_warm, dev):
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


def predict_pairs_np(emb, decoder, pair_tensor, tanimoto, max_warm, top5_warm, dev, chunk=8192):
    """Return (prob, severity_logits) numpy arrays for pairs."""
    probs, sevs = [], []
    with torch.no_grad():
        for start in range(0, len(pair_tensor), chunk):
            p = pair_tensor[start : start + chunk].to(dev)
            extra = pair_extra_features(p, tanimoto, max_warm, top5_warm, dev)
            out = decoder(emb[p[:, 0]], emb[p[:, 1]], extra_feat=extra)
            probs.append(out["prob"].detach().cpu().numpy())
            sevs.append(out["severity_logits"].detach().cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(sevs, axis=0)


def get_embeddings_for_mode(mol_enc, kg_enc, bundle, dev, mode):
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    return make_mode_embedding(zg, zk, mode)


def all_predictions_for_embedding(emb, decoder, bundle: SplitBundle, dev):
    """Predict on val_cold, test_cold, warm_val, warm_test using bundle's features."""
    tan = bundle.tanimoto_cpu.to(dev)
    mw = bundle.max_warm_cpu.to(dev)
    t5 = bundle.top5_warm_cpu.to(dev)
    out = {}
    for name, pairs in [
        ("cold_val", bundle.val_cold_pairs),
        ("cold_test", bundle.test_cold_pairs),
        ("warm_val", bundle.warm_val_pairs),
        ("warm_test", bundle.warm_test_pairs),
    ]:
        prob, sev = predict_pairs_np(emb, decoder, pairs, tan, mw, t5, dev)
        out[name] = (prob, sev)
    return out


# ---------------------------------------------------------------------------
# Metrics / thresholds
# ---------------------------------------------------------------------------
def find_best_f1_threshold(y_true, y_prob, lo=0.10, hi=0.90, n=81):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(lo, hi, n):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def find_best_acc_threshold(y_true, y_prob, lo=0.10, hi=0.90, n=81):
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(lo, hi, n):
        acc = accuracy_score(y_true, (y_prob >= t).astype(int))
        if acc > best_acc:
            best_acc = float(acc)
            best_t = float(t)
    return best_t, best_acc


def binary_metrics(y_true, y_prob, val_y=None, val_prob=None, threshold=None):
    """Core binary metrics; optional val-tuned thresholds and fixed threshold."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    p05 = (y_prob >= 0.5).astype(int)
    out = {
        "n": int(len(y_true)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "acc_0.5": float(accuracy_score(y_true, p05)),
        "f1_0.5": float(f1_score(y_true, p05, zero_division=0)),
        "precision_0.5": float(precision_score(y_true, p05, zero_division=0)),
        "recall_0.5": float(recall_score(y_true, p05, zero_division=0)),
        "brier": float(np.mean((y_prob - y_true) ** 2)),
    }
    if val_y is not None and val_prob is not None:
        t_acc, _ = find_best_acc_threshold(val_y, val_prob)
        t_f1, _ = find_best_f1_threshold(val_y, val_prob)
        p_acc = (y_prob >= t_acc).astype(int)
        p_f1 = (y_prob >= t_f1).astype(int)
        out.update(
            {
                "val_tuned_acc_threshold": float(t_acc),
                "acc_at_val_tuned_acc_t": float(accuracy_score(y_true, p_acc)),
                "f1_at_val_tuned_acc_t": float(f1_score(y_true, p_acc, zero_division=0)),
                "val_tuned_f1_threshold": float(t_f1),
                "acc_at_val_tuned_f1_t": float(accuracy_score(y_true, p_f1)),
                "f1_at_val_tuned_f1_t": float(f1_score(y_true, p_f1, zero_division=0)),
                "precision_at_val_tuned_f1_t": float(precision_score(y_true, p_f1, zero_division=0)),
                "recall_at_val_tuned_f1_t": float(recall_score(y_true, p_f1, zero_division=0)),
            }
        )
    if threshold is not None:
        p_t = (y_prob >= float(threshold)).astype(int)
        out.update(
            {
                "threshold_used": float(threshold),
                "acc_at_threshold": float(accuracy_score(y_true, p_t)),
                "f1_at_threshold": float(f1_score(y_true, p_t, zero_division=0)),
                "precision_at_threshold": float(precision_score(y_true, p_t, zero_division=0)),
                "recall_at_threshold": float(recall_score(y_true, p_t, zero_division=0)),
                "false_negative_rate_at_threshold": float(
                    np.mean(p_t[y_true == 1] == 0) if np.any(y_true == 1) else np.nan
                ),
                "false_positive_rate_at_threshold": float(
                    np.mean(p_t[y_true == 0] == 1) if np.any(y_true == 0) else np.nan
                ),
            }
        )
    return out


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
