"""Phase 2 stretch: blind zero-shot evaluation on the enriched extended KG.

Frozen-anchor evaluation only: ``checkpoints/model.pt`` is read and never
modified. The extended BioSNAP KG adds:

  * node 0..644: original BioSNAP drugs (unchanged embeddings / edges)
  * node 645..2024: 1,380 unseen external drug nodes (zero-init embeddings)
  * node 2025..5672: original BioSNAP genes shifted by +1,380
  * node 5673..: new target/enzyme/transporter protein nodes from Phase 2
    ChEMBL/PubChem enrichment, initialized with hash-seeded empirical gene
    embeddings from the original BioSNAP gene rows.

Frozen ``kg_encoder`` state dict is padded for the extended node table; the
``drug_chem_proj`` prior remains applied to the 645 BioSNAP drugs only. Unseen
external drugs without enrichment edges keep a zero KG half (matching the
baseline blind protocol); enriched unseen drugs use the extended RGCN output.

Outputs:
    results/phase2/blind_enriched_results.json
    results/phase2/cross_db_blind_enriched_probs.npz
    results/phase2/blind_enriched.log

Usage:
    python scripts/evaluate_blind_enriched.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hashlib as _hashlib

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Batch

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.cross_db_eval import (
    bootstrap_ci_binary,
    get_biosnap_desc_stats,
    rdkit_features_for_smiles,
)
from scripts.suite_common import (
    CKPT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    FP4_BITS,
    OUT_DIR,
    SEV_BINS,
    SplitBundle,
    compute_encoder_parts,
    load_models_from_checkpoint,
)
from utils.calibration import apply_platt, apply_temperature, binary_metrics, logit_from_prob
from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.rdkit_parser import smiles_to_graph

FROZEN_ANCHOR_SHA256 = "0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a"
BASELINE_OVERALL_AUROC = 0.5337159227540687
BASELINE_OVERALL_AUPRC = 0.6019292912528029
BASELINE_STRICT_AUROC = 0.5303167524284574
BASELINE_STRICT_N = 323151

DEFAULTS = {
    "external_csv": str(ROOT / "data" / "external_ddi.csv"),
    "enriched_kg": str(ROOT / "data" / "processed" / "kg_enrichment" / "kg_biosnap_extended_enriched.pt"),
    "base_kg": str(ROOT / "data" / "processed" / "kg.pt"),
    "checkpoint": str(ROOT / "checkpoints" / "model.pt"),
    "baseline_npz": str(ROOT / "results" / "sir_review_suite" / "cross_db_blind_probs.npz"),
    "baseline_json": str(ROOT / "results" / "sir_review_suite" / "cross_db_results.json"),
    "calibration_json": str(ROOT / "results" / "shift_audit" / "frozen_eval_and_calibration.json"),
    "out_json": str(ROOT / "results" / "phase2" / "blind_enriched_results.json"),
    "out_npz": str(ROOT / "results" / "phase2" / "cross_db_blind_enriched_probs.npz"),
    "device": "auto",
    "seed": 0,
    "bootstrap": 0,
}

PROTOCOL_NOTES = [
    "Frozen BioSNAP model.pt zero-shot; no retraining and no checkpoint modification.",
    "External drugs seen in BioSNAP (326) reuse their frozen BioSNAP hybrid embedding.",
    "Unseen external drugs (1,380) receive frozen GAT chemistry embeddings from their RDKit molecular graphs.",
    "Unenriched unseen external drugs keep a zero KG half exactly matching the baseline blind protocol.",
    "Enriched unseen external drugs use the extended KG RGCN output (frozen padded kg_encoder) over ChEMBL/PubChem target/enzyme/transporter protein edges.",
    "Only drug->protein edges were added to the extended KG; zero drug-drug/DDI edges were added, so test-pair DDI leakage is zero by construction.",
]


def sha256_file(path: Path) -> str:
    h = _hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def resolve_device(requested: str) -> torch.device:
    req = str(requested).lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(req)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return dev


def device_meta(dev: torch.device) -> dict[str, Any]:
    meta = {
        "device": str(dev.type),
        "requested_device": str(dev),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
    }
    if dev.type == "cuda":
        meta["cuda_device_name"] = torch.cuda.get_device_name(dev)
        meta["cuda_device_count"] = int(torch.cuda.device_count())
    return meta


def canonical_pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _metric_point(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(len(y), 1)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "n": int(len(y)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }


def metrics_block(
    y: np.ndarray,
    raw_prob: np.ndarray,
    thresholds: dict[str, float],
    calibration: dict[str, Any],
    bootstrap: int = 0,
    boot_seed: int = 20261226,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(raw_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    logits = logit_from_prob(p)
    platt = calibration.get("platt", {})
    temp = calibration.get("temperature", {})
    p_platt = apply_platt(logits, float(platt.get("a", 1.0)), float(platt.get("b", 0.0)))
    p_temp = apply_temperature(logits, float(temp.get("temperature", 1.0)))
    t_platt = float(thresholds.get("platt_raw_equivalent_for_calibrated_0.5", 0.5))
    t_temp = float(thresholds.get("temperature_raw_equivalent_for_calibrated_0.5", 0.5))
    out: dict[str, Any] = {
        "n": int(len(y)),
        "positives": int(np.sum(y == 1)),
        "negatives": int(np.sum(y == 0)),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "mean_predicted_prob": float(np.mean(p)),
        "metrics_at_0.36": _metric_point(y, p, DEFAULT_ALERT_THRESHOLD),
        "metrics_at_0.50_raw": _metric_point(y, p, 0.50),
        "metrics_platt_calibrated_at_0.5": _metric_point(y, p_platt, 0.50),
        "metrics_temperature_calibrated_at_0.5": _metric_point(y, p_temp, 0.50),
        "metrics_raw_at_platt_equivalent_threshold": _metric_point(y, p, t_platt),
        "metrics_raw_at_temperature_equivalent_threshold": _metric_point(y, p, t_temp),
    }
    if bootstrap and int(bootstrap) > 0:
        out["bootstrap_ci"] = bootstrap_ci_binary(
            y, p, n_boot=int(bootstrap), seed=int(boot_seed)
        )
    return out


def _diff_metrics(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ["auroc", "auprc", "brier"]:
        if k in a and k in b and a[k] is not None and b[k] is not None:
            out[k] = float(a[k] - b[k])
    for strat in [
        "metrics_at_0.36",
        "metrics_at_0.50_raw",
        "metrics_platt_calibrated_at_0.5",
        "metrics_temperature_calibrated_at_0.5",
        "metrics_raw_at_platt_equivalent_threshold",
        "metrics_raw_at_temperature_equivalent_threshold",
    ]:
        if strat in a and strat in b:
            out[strat] = {
                k: float(a[strat][k] - b[strat][k])
                for k in ["precision", "recall", "specificity", "f1", "accuracy", "fpr", "fnr"]
                if k in a[strat] and k in b[strat]
            }
    return out


def build_padded_kg_encoder_state(
    orig_state: dict[str, torch.Tensor],
    kg_ext: dict[str, Any],
    n_bio_drugs: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    emb_old = orig_state["emb.weight"]
    old_num_nodes = int(emb_old.shape[0])
    n_old_genes = old_num_nodes - n_bio_drugs
    n_ext = int(kg_ext["n_external_drug_nodes"])
    new_prot_start = old_num_nodes + n_ext
    num_nodes = int(kg_ext["num_nodes"])
    prot_map = kg_ext.get("protein_key_to_node", {})
    emb_new = torch.zeros((num_nodes, int(emb_old.shape[1])), dtype=emb_old.dtype)
    # 0..644 BioSNAP drugs unchanged
    emb_new[:n_bio_drugs] = emb_old[:n_bio_drugs]
    # 645..644+n_ext unseen external drugs: zero initialization
    emb_new[n_bio_drugs : n_bio_drugs + n_ext] = 0.0
    # shifted original BioSNAP genes
    emb_new[n_bio_drugs + n_ext : new_prot_start] = emb_old[n_bio_drugs:]
    # hash-seeded empirical gene embeddings for new protein nodes
    for pk, node in prot_map.items():
        node = int(node)
        digest = _hashlib.sha256(f"phase2_enriched_protein_v1:{pk}".encode("utf-8")).digest()
        src_local = int.from_bytes(digest[:8], "big") % n_old_genes
        emb_new[node] = emb_old[n_bio_drugs + src_local]
    sd_new = {k: v.clone() for k, v in orig_state.items() if k != "emb.weight"}
    sd_new["emb.weight"] = emb_new
    info = {
        "embs_init": "zero_init",
        "new_protein_embeddings": (
            "hash-seeded empirical copy from original BioSNAP gene embeddings: "
            "src_local = int(sha256('phase2_enriched_protein_v1:'+protein_key)[:8].big) % n_old_genes"
        ),
        "old_num_nodes": int(old_num_nodes),
        "n_old_genes": int(n_old_genes),
        "n_bio_drugs": int(n_bio_drugs),
        "n_external_drug_nodes": int(n_ext),
        "new_protein_start_node": int(new_prot_start),
        "n_new_protein_nodes": int(num_nodes - new_prot_start),
        "new_num_nodes": int(num_nodes),
    }
    return sd_new, info


def strict_mask_for_external(
    bundle: SplitBundle, df: pd.DataFrame
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Reproduce blind_bottleneck_diagnostics overlap mask exactly."""
    canon_bio = [
        Chem.MolToSmiles(Chem.MolFromSmiles(getattr(g, "smiles", "")))
        for g in bundle.graph_list
    ]
    pairs = bundle.pairs
    bio_keys = set()
    for a, b in list(pairs["pos"]) + list(pairs["neg"]):
        bio_keys.add(canonical_pair_key(canon_bio[int(a)], canon_bio[int(b)]))
    ext_keys = []
    for sa, sb in zip(df["smiles_a"].astype(str), df["smiles_b"].astype(str)):
        ma, mb = Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)
        ca = Chem.MolToSmiles(ma) if ma is not None else sa
        cb = Chem.MolToSmiles(mb) if mb is not None else sb
        ext_keys.append(canonical_pair_key(ca, cb))
    mask = np.array([k not in bio_keys for k in ext_keys], dtype=bool)
    info = {
        "n_biosnap_canonical_pairs": int(len(bio_keys)),
        "rule": (
            "Exclude any external row whose canonical unordered pair "
            "(min(canon_a,canon_b), max(...)) appears in BioSNAP pairs['pos'] or pairs['neg'] "
            "(covers all BioSNAP splits)."
        ),
    }
    return mask, int(mask.sum()), info


def _pair_inputs_for_external(
    df: pd.DataFrame,
    ext_smiles: list[str],
    ext_fp4: np.ndarray,
    ext_max_warm: np.ndarray,
    ext_top5: np.ndarray,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    smi_to_pos = {s: i for i, s in enumerate(ext_smiles)}
    a = df["smiles_a"].astype(str).map(smi_to_pos).to_numpy()
    b = df["smiles_b"].astype(str).map(smi_to_pos).to_numpy()
    if np.isnan(a.astype(float)).any() or np.isnan(b.astype(float)).any():
        missing_a = sorted(set(df["smiles_a"].astype(str)) - set(smi_to_pos))
        missing_b = sorted(set(df["smiles_b"].astype(str)) - set(smi_to_pos))
        raise RuntimeError(f"Unmapped external SMILES: a={missing_a[:3]} b={missing_b[:3]}")
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    pairs = torch.tensor(np.stack([a, b], axis=1), dtype=torch.long)
    dot = (ext_fp4[a] * ext_fp4[b]).sum(axis=1)
    sa = ext_fp4[a].sum(axis=1)
    sb = ext_fp4[b].sum(axis=1)
    tan_ab = dot / np.maximum(sa + sb - dot, 1e-8)
    extra = np.stack(
        [
            tan_ab,
            np.minimum(ext_max_warm[a], ext_max_warm[b]),
            np.maximum(ext_max_warm[a], ext_max_warm[b]),
            np.minimum(ext_top5[a], ext_top5[b]),
            np.maximum(ext_top5[a], ext_top5[b]),
        ],
        axis=1,
    ).astype(np.float32)
    return pairs, torch.from_numpy(extra).float().to(dev)


def predict_pairs(
    emb: torch.Tensor,
    decoder: torch.nn.Module,
    pairs: torch.Tensor,
    extra_t: torch.Tensor,
    dev: torch.device,
    chunk: int = 8192,
) -> np.ndarray:
    probs = []
    with torch.no_grad():
        for st in range(0, len(pairs), chunk):
            pb = pairs[st : st + chunk].to(dev)
            eb = extra_t[st : st + chunk].to(dev)
            out = decoder(emb[pb[:, 0]], emb[pb[:, 1]], extra_feat=eb)
            probs.append(out["prob"].detach().cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float64)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Blind zero-shot evaluation on enriched extended KG.")
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, int):
            p.add_argument(flag, type=int, default=None)
        else:
            p.add_argument(flag, type=str, default=None)
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS)
    for k in DEFAULTS:
        val = getattr(args, k, None)
        if val is not None:
            cfg[k] = val
    return args, cfg


def main(argv=None) -> int:
    args, cfg = parse_args(argv)
    t0 = time.time()
    out_json = Path(cfg["out_json"])
    out_npz = Path(cfg["out_npz"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(
        "evaluate_blind_enriched",
        level=args.log_level,
        log_file=args.log_file or str(out_json.parent / "blind_enriched.log"),
    )
    dev = resolve_device(cfg["device"])
    dev_meta = device_meta(dev)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    log_event(logger, "start", config=cfg, device_meta=dev_meta)

    # ---- Frozen checkpoint provenance ----
    ckpt_path = Path(cfg["checkpoint"])
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != FROZEN_ANCHOR_SHA256:
        raise RuntimeError(
            f"Frozen anchor hash mismatch: {ckpt_sha} != {FROZEN_ANCHOR_SHA256}; refusing to evaluate."
        )
    ckpt_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt_raw.get("config", {})

    # ---- External data & exact baseline feature parity ----
    df = pd.read_csv(cfg["external_csv"], dtype={"smiles_a": str, "smiles_b": str})
    y = df["label"].astype(int).to_numpy(dtype=np.int64)
    ext_smiles = sorted(set(df["smiles_a"].astype(str)) | set(df["smiles_b"].astype(str)))
    ext_canon = []
    for s in ext_smiles:
        m = Chem.MolFromSmiles(s)
        ext_canon.append(Chem.MolToSmiles(m) if m is not None else None)

    bundle = SplitBundle(seed=0, warm_seed=42)
    canon_to_bio: dict[str, int] = {}
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        if mol is not None:
            canon_to_bio[Chem.MolToSmiles(mol)] = i

    ref_mean, ref_std, bio_fps = get_biosnap_desc_stats(bundle)
    warm_idx = sorted(bundle.warm_set)
    warm_ref_fps = [bio_fps[i] for i in warm_idx]
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    warm_arrays = []
    for i in warm_idx:
        mol = Chem.MolFromSmiles(getattr(bundle.graph_list[i], "smiles", ""))
        warm_arrays.append(gen4.GetFingerprintAsNumPy(mol).astype(np.float32))
    warm_arrays = np.stack(warm_arrays, axis=0) if warm_arrays else None
    _, ext_full_chem, ext_fp4, ext_fps, ext_max_warm, ext_top5, valid = rdkit_features_for_smiles(
        ext_smiles, ref_mean, ref_std, warm_ref_fps, warm_arrays
    )
    log_event(
        logger,
        "external_features_built",
        n_pairs=int(len(df)),
        n_unique_drugs=int(len(ext_smiles)),
        n_valid=int(np.sum(valid)),
    )

    # ---- Frozen base model components ----
    mol_enc, kg_enc_base, decoder, ckpt = load_models_from_checkpoint(
        ckpt_path, bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg_bio, zk_bio = compute_encoder_parts(mol_enc, kg_enc_base, bundle, dev)
    emb_bio_hybrid = torch.cat([zg_bio, zk_bio], dim=-1)  # [645, 512]
    half = int(emb_bio_hybrid.shape[1] // 2)

    # External molecular graph GAT embeddings (exact baseline path for unseen drugs).
    valid_graphs: list[tuple[int, Any]] = []
    for j, s in enumerate(ext_smiles):
        if ext_canon[j] is not None and ext_canon[j] in canon_to_bio:
            continue
        try:
            g = smiles_to_graph(s)
            g.chem = torch.from_numpy(ext_full_chem[j]).float().unsqueeze(0)
            valid_graphs.append((j, g))
        except Exception:
            pass
    zg_ext_unseen = torch.zeros((len(ext_smiles), half), dtype=torch.float32)
    if valid_graphs:
        big = Batch.from_data_list([g for _, g in valid_graphs]).to(dev)
        with torch.no_grad():
            z_u = mol_enc(
                big.x, big.edge_index, big.edge_attr, big.batch, chem_feat=big.chem
            ).cpu()
        for row_idx, (j, _) in enumerate(valid_graphs):
            zg_ext_unseen[j] = z_u[row_idx]
    zg_ext_unseen = zg_ext_unseen.to(dev)

    # Assemble baseline-parity embeddings for all external unique SMILES.
    n_ext_unique = len(ext_smiles)
    emb_unenriched = torch.zeros((n_ext_unique, DRUG_DIM), dtype=torch.float32, device=dev)
    is_seen = np.zeros(n_ext_unique, dtype=bool)
    seen_bio_idx = np.full(n_ext_unique, -1, dtype=np.int64)
    for j, c in enumerate(ext_canon):
        if c is not None and c in canon_to_bio:
            bi = int(canon_to_bio[c])
            is_seen[j] = True
            seen_bio_idx[j] = bi
            emb_unenriched[j] = emb_bio_hybrid[bi].to(dev)
        else:
            emb_unenriched[j, :half] = zg_ext_unseen[j]
            emb_unenriched[j, half:] = 0.0

    pairs, extra_t = _pair_inputs_for_external(
        df, ext_smiles, ext_fp4, ext_max_warm, ext_top5, dev
    )
    prob_unenriched = predict_pairs(emb_unenriched, decoder, pairs, extra_t, dev)

    # ---- Baseline artifact parity check ----
    baseline_npz = np.load(cfg["baseline_npz"])
    baseline_y = baseline_npz["y_true"].astype(np.int64)
    baseline_prob = baseline_npz["y_prob"].astype(np.float64)
    baseline_prob_gat = baseline_npz["y_prob_gat_only"].astype(np.float64)
    if len(baseline_y) != len(y) or not np.array_equal(baseline_y, y):
        raise RuntimeError("Baseline NPZ labels do not align with external CSV labels")
    parity_abs = np.abs(prob_unenriched - baseline_prob)
    parity = {
        "n": int(len(y)),
        "max_abs_prob_diff_recomputed_vs_saved_baseline": float(parity_abs.max()),
        "mean_abs_prob_diff_recomputed_vs_saved_baseline": float(parity_abs.mean()),
        "allclose_atol_1e-5": bool(np.allclose(prob_unenriched, baseline_prob, atol=1e-5, rtol=0.0)),
        "recomputed_auroc": float(roc_auc_score(y, prob_unenriched)),
        "saved_baseline_auroc": float(roc_auc_score(y, baseline_prob)),
        "recomputed_auprc": float(average_precision_score(y, prob_unenriched)),
        "saved_baseline_auprc": float(average_precision_score(y, baseline_prob)),
    }
    log_event(
        logger,
        "baseline_parity_checked",
        max_abs_prob_diff=parity["max_abs_prob_diff_recomputed_vs_saved_baseline"],
        allclose=parity["allclose_atol_1e-5"],
        auroc=parity["recomputed_auroc"],
    )

    # ---- Strict unseen-pair mask ----
    strict_mask, n_strict, strict_info = strict_mask_for_external(bundle, df)
    baseline_strict_auroc = float(roc_auc_score(y[strict_mask], baseline_prob[strict_mask]))
    parity["strict_unseen_pair"] = {
        "n": int(n_strict),
        "saved_baseline_strict_auroc": baseline_strict_auroc,
        "recomputed_strict_auroc": float(roc_auc_score(y[strict_mask], prob_unenriched[strict_mask])),
        "expected_strict_n": int(BASELINE_STRICT_N),
        "strict_n_matches": bool(n_strict == BASELINE_STRICT_N),
        "strict_auroc_matches": bool(abs(baseline_strict_auroc - BASELINE_STRICT_AUROC) < 1e-6),
        "mask_rule": strict_info["rule"],
    }

    # ---- Extended enriched KG loading & padded frozen encoder ----
    kg_ext_path = Path(cfg["enriched_kg"])
    if not kg_ext_path.exists():
        raise FileNotFoundError(
            f"Enriched KG not found at {kg_ext_path}. Run scripts/enrich_unseen_kg.py first."
        )
    kg_ext = torch.load(kg_ext_path, map_location="cpu", weights_only=False)
    base_kg_sha = sha256_file(Path(cfg["base_kg"]))
    if kg_ext.get("base_kg_sha256") and kg_ext["base_kg_sha256"] != base_kg_sha:
        raise RuntimeError("Base BioSNAP kg.pt hash changed since enrichment; refusing evaluation")
    unseen_eval_smiles = sorted(
        {c for j, c in enumerate(ext_canon) if c is not None and c not in canon_to_bio}
    )
    unseen_kg_smiles = sorted(str(s) for s in kg_ext.get("unseen_smiles", []))
    if unseen_eval_smiles != unseen_kg_smiles:
        raise RuntimeError(
            "Enriched KG unseen_smiles do not match evaluation unseen external drugs "
            f"({len(unseen_kg_smiles)} vs {len(unseen_eval_smiles)})"
        )
    n_bio_drugs = int(kg_ext.get("n_biosnap_drugs", 645))
    n_ext_kg = int(kg_ext["n_external_drug_nodes"])
    smi_to_kg_drug_node = {
        str(s): int(n_bio_drugs + i) for i, s in enumerate(unseen_kg_smiles)
    }
    enriched_drug_nodes = set(int(x) for x in kg_ext.get("enriched_drug_nodes", []))
    sd_ext, pad_info = build_padded_kg_encoder_state(
        ckpt_raw["kg_encoder"], kg_ext, n_bio_drugs
    )
    kg_enc_ext = KGRGCNEncoder(
        num_nodes=int(kg_ext["num_nodes"]),
        num_relations=int(kg_ext.get("num_relations", 3)),
        chem_dim=int(bundle.chem_dim),
        n_drugs=n_bio_drugs,
        out_dim=half,
    ).to(dev)
    kg_enc_ext.load_state_dict(sd_ext, strict=True)
    kg_enc_ext.eval()
    with torch.no_grad():
        kg_ei = kg_ext["edge_index"].long().to(dev)
        kg_et = kg_ext["edge_type"].long().to(dev)
        zk_ext_all = kg_enc_ext(
            kg_ei,
            kg_et,
            drug_chem_feat=bundle.chem_feats_cpu.to(dev),
            id_dropout=0.0,
            cold_mask=bundle.all_cold_mask.to(dev),
        )
    base_bio_diff = float((zk_ext_all[:n_bio_drugs] - zk_bio).abs().max().item())
    log_event(
        logger,
        "enriched_kg_encoded",
        kg_num_nodes=int(kg_ext["num_nodes"]),
        kg_num_drugs=int(kg_ext["num_drugs"]),
        n_new_protein_nodes=int(pad_info["n_new_protein_nodes"]),
        enriched_unique_drugs=int(sum(1 for x in enriched_drug_nodes if x >= n_bio_drugs)),
        base_biosnap_kg_embedding_max_abs_diff=base_bio_diff,
    )

    # ---- Enriched embeddings for external unique SMILES ----
    enriched_mask_drugs = np.zeros(n_ext_unique, dtype=bool)  # first half (GAT)
    enriched_kg_node_mask = np.zeros(n_ext_unique, dtype=bool)
    emb_enriched = emb_unenriched.clone()
    for j, c in enumerate(ext_canon):
        if c is None or c in canon_to_bio:
            continue
        node = smi_to_kg_drug_node.get(c)
        if node is not None and node in enriched_drug_nodes:
            enriched_kg_node_mask[j] = True
            emb_enriched[j, :half] = zg_ext_unseen[j]
            emb_enriched[j, half:] = zk_ext_all[node].to(dev)
        # unenriched unseen stay GAT half + zero KG half exactly as baseline
    prob_enriched = predict_pairs(emb_enriched, decoder, pairs, extra_t, dev)

    # Also compute GAT-only ablation for enriched dataset? baseline npz saved; no need,
    # but save mask and slices.
    log_event(
        logger,
        "enriched_probs_computed",
        n_rows=int(len(y)),
        n_enriched_unseen_drugs=int(enriched_kg_node_mask.sum()),
        elapsed_seconds=round(time.time() - t0, 1),
    )

    # ---- Calibration params & thresholds (frozen anchor, fit on BioSNAP warm val) ----
    cal_path = Path(cfg["calibration_json"])
    cal_blind: dict[str, Any] = {}
    if cal_path.exists():
        try:
            cal_all = json.loads(cal_path.read_text(encoding="utf-8"))
            cal_blind = dict(cal_all.get("blind_cross_db", {}))
        except Exception:
            cal_blind = {}
    thresholds = cal_blind.get("thresholds") or {
        "existing_raw_0.36": DEFAULT_ALERT_THRESHOLD,
        "platt_raw_equivalent_for_calibrated_0.5": 0.5,
        "temperature_raw_equivalent_for_calibrated_0.5": 0.5,
    }
    calibration = cal_blind.get("calibration_params") or {
        "platt": {"a": 1.0, "b": 0.0},
        "temperature": {"temperature": 1.0},
        "fit_source": "none",
    }
    thresholds["existing_raw_0.36"] = DEFAULT_ALERT_THRESHOLD

    boot = int(cfg.get("bootstrap", 0) or 0)
    base_overall = metrics_block(
        y, baseline_prob, thresholds, calibration, bootstrap=boot, boot_seed=20261226
    )
    base_strict = metrics_block(
        y[strict_mask], baseline_prob[strict_mask], thresholds, calibration,
        bootstrap=boot, boot_seed=20261227,
    )
    unenriched_overall = metrics_block(
        y, prob_unenriched, thresholds, calibration, bootstrap=0
    )
    unenriched_strict = metrics_block(
        y[strict_mask], prob_unenriched[strict_mask], thresholds, calibration, bootstrap=0
    )
    enriched_overall = metrics_block(
        y, prob_enriched, thresholds, calibration, bootstrap=boot, boot_seed=20261228
    )
    enriched_strict = metrics_block(
        y[strict_mask], prob_enriched[strict_mask], thresholds, calibration,
        bootstrap=boot, boot_seed=20261229,
    )

    # ---- Slice metrics (baseline vs enriched) ----
    row_a = df["smiles_a"].astype(str).map({s: i for i, s in enumerate(ext_smiles)}).to_numpy()
    row_b = df["smiles_b"].astype(str).map({s: i for i, s in enumerate(ext_smiles)}).to_numpy()
    seen_a, seen_b = is_seen[row_a], is_seen[row_b]
    enr_a, enr_b = enriched_kg_node_mask[row_a], enriched_kg_node_mask[row_b]
    slice_masks = {
        "both_seen": seen_a & seen_b,
        "one_seen": seen_a ^ seen_b,
        "none_seen": (~seen_a) & (~seen_b),
        "any_enriched_unseen": enr_a | enr_b,
        "both_enriched_unseen": enr_a & enr_b,
        "no_enriched_unseen": ~(enr_a | enr_b),
        "strict_unseen_pair": strict_mask,
    }
    slice_metrics: dict[str, Any] = {}
    for name, m in slice_masks.items():
        n_m = int(m.sum())
        if n_m == 0 or len(np.unique(y[m])) < 2:
            slice_metrics[name] = {"n": n_m, "status": "single_class_or_empty"}
            continue
        base_auc = float(roc_auc_score(y[m], baseline_prob[m]))
        enr_auc = float(roc_auc_score(y[m], prob_enriched[m]))
        base_ap = float(average_precision_score(y[m], baseline_prob[m]))
        enr_ap = float(average_precision_score(y[m], prob_enriched[m]))
        slice_metrics[name] = {
            "n": n_m,
            "positives": int(np.sum(y[m] == 1)),
            "positive_rate": float(np.mean(y[m])),
            "baseline_auroc": base_auc,
            "enriched_auroc": enr_auc,
            "delta_auroc": float(enr_auc - base_auc),
            "baseline_auprc": base_ap,
            "enriched_auprc": enr_ap,
            "delta_auprc": float(enr_ap - base_ap),
        }

    # ---- Save probability arrays ----
    np.savez_compressed(
        out_npz,
        y_true=y,
        y_prob_baseline=baseline_prob.astype(np.float32),
        y_prob_baseline_gat_only=baseline_prob_gat.astype(np.float32),
        y_prob_unenriched_recomputed=prob_unenriched.astype(np.float32),
        y_prob_enriched=prob_enriched.astype(np.float32),
        strict_unseen_pair_mask=strict_mask,
        external_drug_is_seen_biosnap=is_seen,
        external_drug_is_enriched_unseen=enriched_kg_node_mask,
        external_unique_smiles=np.array(ext_smiles, dtype=str),
    )
    log_event(logger, "probs_saved", path=str(out_npz))

    # Reference baseline values from saved JSON (if available; diagnostics).
    baseline_json_path = Path(cfg["baseline_json"])
    baseline_json_ref: dict[str, Any] = {}
    if baseline_json_path.exists():
        try:
            bj = json.loads(baseline_json_path.read_text(encoding="utf-8")).get("blind_cross_db", {})
            baseline_json_ref = {
                "overall_auroc": bj.get("auroc"),
                "overall_auprc": bj.get("auprc"),
                "strict_unseen_pair_auroc": (
                    (bj.get("strict_unseen_pair_metrics") or {}).get("hybrid") or {}
                ).get("auroc"),
                "strict_unseen_pair_auprc": (
                    (bj.get("strict_unseen_pair_metrics") or {}).get("hybrid") or {}
                ).get("auprc"),
                "strict_unseen_pair_n": (
                    (bj.get("strict_unseen_pair_metrics") or {}).get("hybrid") or {}
                ).get("n"),
            }
        except Exception:
            baseline_json_ref = {}

    # Summary deltas vs required baseline anchors
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "phase2_blind_enriched_evaluation",
        "elapsed_seconds": round(time.time() - t0, 3),
        "device_meta": dev_meta,
        "seed": seed,
        "checkpoint": {
            "path": str(ckpt_path),
            "sha256": ckpt_sha,
            "expected_sha256": FROZEN_ANCHOR_SHA256,
            "immutable_anchor_ok": bool(ckpt_sha == FROZEN_ANCHOR_SHA256),
            "config": ckpt_cfg,
        },
        "external_csv": str(cfg["external_csv"]),
        "n_pairs": int(len(df)),
        "label_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "n_unique_external_drugs": int(n_ext_unique),
        "n_biosnap_seen_external_drugs": int(is_seen.sum()),
        "n_unseen_external_drugs": int(n_ext_unique - int(is_seen.sum())),
        "n_enriched_unseen_drugs_in_extended_kg": int(len([x for x in enriched_drug_nodes if x >= n_bio_drugs])),
        "n_enriched_unseen_drugs_used_in_external": int(enriched_kg_node_mask.sum()),
        "n_unenriched_unseen_drugs_used_in_external": int(
            (n_ext_unique - int(is_seen.sum())) - int(enriched_kg_node_mask.sum())
        ),
        "enriched_kg": {
            "path": str(kg_ext_path),
            "sha256": sha256_file(kg_ext_path),
            "base_kg_sha256": base_kg_sha,
            "base_kg_unchanged_since_enrichment": bool(
                kg_ext.get("base_kg_sha256") == base_kg_sha
            ),
            "num_nodes": int(kg_ext["num_nodes"]),
            "num_drugs": int(kg_ext["num_drugs"]),
            "num_relations": int(kg_ext.get("num_relations", 3)),
            "relations": list(kg_ext.get("relations", [])),
            "n_biosnap_drugs": int(n_bio_drugs),
            "n_external_drug_nodes": int(n_ext_kg),
            "n_new_protein_nodes": int(pad_info["n_new_protein_nodes"]),
            "n_enrichment_drug_protein_pairs": int(kg_ext.get("n_enrichment_drug_protein_pairs", 0)),
            "n_enrichment_edges": int(kg_ext.get("n_enrichment_edges", 0)),
            "n_enriched_drug_nodes": int(len(enriched_drug_nodes)),
            "state_dict_padding": pad_info,
            "base_biosnap_kg_embedding_max_abs_diff_enriched_vs_base": base_bio_diff,
        },
        "protocol": PROTOCOL_NOTES,
        "thresholds": thresholds,
        "calibration_params": calibration,
        "parity_check": parity,
        "baseline_reference_from_json": baseline_json_ref,
        "baseline_npz_overall": base_overall,
        "baseline_npz_strict_unseen_pair": base_strict,
        "unenriched_recomputed_overall": unenriched_overall,
        "unenriched_recomputed_strict_unseen_pair": unenriched_strict,
        "enriched_overall": enriched_overall,
        "enriched_strict_unseen_pair": enriched_strict,
        "deltas_enriched_vs_baseline_npz": {
            "overall": _diff_metrics(enriched_overall, base_overall),
            "strict_unseen_pair": _diff_metrics(enriched_strict, base_strict),
        },
        "deltas_unenriched_recomputed_vs_baseline_npz": {
            "overall": _diff_metrics(unenriched_overall, base_overall),
            "strict_unseen_pair": _diff_metrics(unenriched_strict, base_strict),
        },
        "required_baseline_anchors": {
            "overall_auroc": BASELINE_OVERALL_AUROC,
            "overall_auprc": BASELINE_OVERALL_AUPRC,
            "strict_unseen_pair_auroc": BASELINE_STRICT_AUROC,
            "strict_unseen_pair_n": BASELINE_STRICT_N,
            "enriched_overall_auroc": float(enriched_overall["auroc"]),
            "enriched_overall_auprc": float(enriched_overall["auprc"]),
            "enriched_strict_unseen_pair_auroc": float(enriched_strict["auroc"]),
            "enriched_strict_unseen_pair_auprc": float(enriched_strict["auprc"]),
            "delta_overall_auroc_vs_baseline": float(enriched_overall["auroc"] - BASELINE_OVERALL_AUROC),
            "delta_overall_auprc_vs_baseline": float(enriched_overall["auprc"] - BASELINE_OVERALL_AUPRC),
            "delta_strict_unseen_pair_auroc_vs_baseline": float(
                enriched_strict["auroc"] - BASELINE_STRICT_AUROC
            ),
            "delta_strict_unseen_pair_auprc_vs_baseline": float(
                enriched_strict["auprc"] - baseline_json_ref.get("strict_unseen_pair_auprc", float("nan"))
            ) if baseline_json_ref.get("strict_unseen_pair_auprc") is not None else None,
        },
        "slice_metrics": slice_metrics,
        "artifacts": {
            "results_json": str(out_json),
            "probs_npz": str(out_npz),
            "probs_npz_sha256": sha256_file(out_npz),
        },
        "warnings": [],
    }
    if not parity["allclose_atol_1e-5"]:
        summary["warnings"].append(
            "Recomputed unenriched probabilities differ from saved baseline NPZ by more than 1e-5."
        )
    if not parity["strict_unseen_pair"]["strict_n_matches"]:
        summary["warnings"].append("Strict unseen-pair row count differs from baseline 323,151.")
    if not parity["strict_unseen_pair"]["strict_auroc_matches"]:
        summary["warnings"].append("Baseline strict AUROC differs from expected 0.5303167524.")
    if base_bio_diff > 1e-4:
        summary["warnings"].append(
            "Base BioSNAP KG embeddings changed when new enrichment nodes were added; inspect graph isolation."
        )
    save_json(out_json, summary)
    log_event(
        logger,
        "completed",
        results_json=str(out_json),
        baseline_overall_auroc=base_overall["auroc"],
        enriched_overall_auroc=enriched_overall["auroc"],
        delta_overall_auroc=enriched_overall["auroc"] - base_overall["auroc"],
        baseline_strict_auroc=base_strict["auroc"],
        enriched_strict_auroc=enriched_strict["auroc"],
        delta_strict_auroc=enriched_strict["auroc"] - base_strict["auroc"],
        n_enriched_unseen=int(enriched_kg_node_mask.sum()),
        warnings=summary["warnings"],
    )
    print(
        json.dumps(
            {
                "results_json": str(out_json),
                "probs_npz": str(out_npz),
                "n_pairs": int(len(df)),
                "n_enriched_unseen_drugs": int(enriched_kg_node_mask.sum()),
                "baseline_overall_auroc": round(float(base_overall["auroc"]), 6),
                "enriched_overall_auroc": round(float(enriched_overall["auroc"]), 6),
                "delta_overall_auroc": round(float(enriched_overall["auroc"] - base_overall["auroc"]), 6),
                "baseline_overall_auprc": round(float(base_overall["auprc"]), 6),
                "enriched_overall_auprc": round(float(enriched_overall["auprc"]), 6),
                "delta_overall_auprc": round(float(enriched_overall["auprc"] - base_overall["auprc"]), 6),
                "baseline_strict_auroc": round(float(base_strict["auroc"]), 6),
                "enriched_strict_auroc": round(float(enriched_strict["auroc"]), 6),
                "delta_strict_auroc": round(float(enriched_strict["auroc"] - base_strict["auroc"]), 6),
                "parity_allclose": parity["allclose_atol_1e-5"],
                "parity_max_abs_diff": parity["max_abs_prob_diff_recomputed_vs_saved_baseline"],
                "base_kg_emb_max_diff": base_bio_diff,
                "warnings": summary["warnings"],
            },
            indent=2,
        )
    )
    return 0 if not summary["warnings"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
