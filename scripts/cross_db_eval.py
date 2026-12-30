"""Cross-database evaluation for NEXUSDDI (blind zero-shot + mixed drug-disjoint).

Usage:
    python scripts/cross_db_eval.py --external-csv data/external_ddi.csv

Required CSV columns: smiles_a, smiles_b, label  (label in {0,1})

If the CSV is absent, this script does NOT invent metrics; it writes a clear
template status note to results/sir_review_suite/cross_db_status.json and exits.

When supplied:
  * Blind Cross-DB: frozen BioSNAP-trained model.pt scored zero-shot on the external
    pairs. External drugs not in BioSNAP get a molecular-graph GAT embedding from
    their RDKit chemistry and a zero KG embedding (no KG node exists for them).
  * Mixed Cross-DB: BioSNAP + external pairs pooled after canonical-pair dedup and
    opposite-label conflict resolution (conflicts resolved to positive), drug-disjoint
    split (train/val/test drugs disjoint; no test drug in training), class-balanced
    training with train-split pos_weight, a separate model saved to
    checkpoints/model_mixed_crossdb.pt, and evaluation on the held-out test pairs
    (overall + external subset) at both default and validation-tuned thresholds
    (max-F1 sweep 0.10->0.90). The frozen model.pt is never modified.

Options:
    --mixed-epochs N       Max training epochs (default 8; use 50-80 on GPU with early stopping)
    --mixed-grad-accum N   Gradient accumulation micro-batches (default 16 x 2048 pairs)
    --mixed-patience N     Early stopping patience on val AUROC in epochs (0 = disabled)
    --no-pos-weight        Disable train-split pos_weight class balancing
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from scripts.suite_common import (
    CKPT_DIR,
    DEFAULT_ALERT_THRESHOLD,
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    FP4_BITS,
    FP6_BITS,
    GRAPH_BATCH,
    MACCS_BITS,
    N_DESC,
    OUT_DIR,
    PAIR_BATCH,
    SEV_BINS,
    SplitBundle,
    binary_metrics,
    compute_encoder_parts,
    device,
    load_models_from_checkpoint,
    make_mode_embedding,
    predict_pairs_np,
    save_json,
    set_seed,
)
from utils.rdkit_parser import smiles_to_graph

DESC_NAMES = ["MolWt", "MolLogP", "TPSA", "HDonors", "HAcceptors", "RotatableBonds"]


def write_pending_status(external_path: Path | None):
    status = {
        "status": "pending_external_dataset",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "external_csv_requested": str(external_path) if external_path else None,
        "required_path": "data/external_ddi.csv (or any path passed with --external-csv)",
        "required_columns": ["smiles_a", "smiles_b", "label"],
        "label_format": "binary 0/1 (1 = DDI positive, 0 = DDI negative)",
        "expected_content": (
            "One row per drug pair with RDKit-parseable SMILES in smiles_a and smiles_b. "
            "For blind Cross-DB, external drugs may be unseen by BioSNAP; they receive "
            "GAT chemistry embeddings and zero KG embeddings. For mixed Cross-DB, "
            "BioSNAP + external pairs are pooled under a drug-disjoint split and a separate "
            "checkpoint is written to checkpoints/model_mixed_crossdb.pt (frozen model.pt untouched)."
        ),
        "candidate_datasets": [
            "DrugBank-derived DDI pairs mapped to SMILES",
            "TWOSIDES/Decagon held-out mapped subset",
            "Any clinically curated DDI set with canonical SMILES and binary labels",
        ],
        "how_to_run": (
            ".venv-1\\Scripts\\python.exe scripts\\cross_db_eval.py "
            "--external-csv data/external_ddi.csv"
        ),
        "template_header": "smiles_a,smiles_b,label",
        "outputs_when_run": [
            "results/sir_review_suite/cross_db_results.json",
            "results/sir_review_suite/cross_db_status.json (status=completed)",
            "checkpoints/model_mixed_crossdb.pt (mixed model only; frozen model.pt untouched)",
        ],
        "metrics_fabricated": False,
        "note": "No external CSV found locally; no cross-database metrics were generated.",
    }
    save_json(OUT_DIR / "cross_db_status.json", status)
    print("=" * 78)
    print("CROSS-DB EVALUATION PENDING — EXTERNAL DATASET REQUIRED")
    print("=" * 78)
    print(f"Requested path: {external_path}")
    print("No external CSV found. No metrics were fabricated.")
    print("Provide a CSV with columns: smiles_a, smiles_b, label (binary 0/1)")
    print("Example path: data/external_ddi.csv")
    print("Run: .venv-1\\Scripts\\python.exe scripts/cross_db_eval.py --external-csv data/external_ddi.csv")
    print(f"Status written to: {OUT_DIR / 'cross_db_status.json'}")
    return status


def bootstrap_ci_binary(y, prob, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    prob = np.asarray(prob)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    aucs, aps = [], []
    if len(pos) == 0 or len(neg) == 0:
        return {"auroc_ci_lower": None, "auroc_ci_upper": None,
                "auprc_ci_lower": None, "auprc_ci_upper": None}
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        aucs.append(roc_auc_score(y[idx], prob[idx]))
        aps.append(average_precision_score(y[idx], prob[idx]))
    return {
        "auroc_ci_lower": float(np.percentile(aucs, 2.5)),
        "auroc_ci_upper": float(np.percentile(aucs, 97.5)),
        "auprc_ci_lower": float(np.percentile(aps, 2.5)),
        "auprc_ci_upper": float(np.percentile(aps, 97.5)),
        "n_boot": n_boot,
    }


def eval_block(y, prob, threshold=DEFAULT_ALERT_THRESHOLD, boot_seed=0):
    if len(np.unique(y)) < 2:
        return {"n": int(len(y)), "auroc": None, "auprc": None, "note": "single-class labels; AUROC/AUPRC undefined"}
    met = binary_metrics(y, prob, threshold=threshold)
    met.update(bootstrap_ci_binary(y, prob, n_boot=500, seed=boot_seed))
    return met


def binary_metrics_at_threshold(y_true, y_prob, threshold):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob)
    pred = (p >= float(threshold)).astype(int)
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
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }


def threshold_sweep(y_true, y_prob, lo=0.10, hi=0.90, n=81):
    ths = np.linspace(lo, hi, n)
    rows = [binary_metrics_at_threshold(y_true, y_prob, t) for t in ths]
    best = max(rows, key=lambda r: (r["f1"], r["precision"], r["recall"]))
    return {
        "grid": {"lo": float(lo), "hi": float(hi), "n_steps": int(n)},
        "best_f1_threshold": float(best["threshold"]),
        "best_f1": float(best["f1"]),
        "best_at_grid_boundary": bool(
            best["threshold"] <= lo + 1e-9 or best["threshold"] >= hi - 1e-9
        ),
        "best": best,
        "sweep": rows,
    }


def rdkit_features_for_smiles(smiles_list, ref_desc_mean, ref_desc_std, warm_ref_fps, warm_ref_arrays):
    """Return base RDKit features [n,2221], full chem [n,2223], Morgan r2 arrays, fps, tanimoto to warm."""
    n = len(smiles_list)
    base = np.zeros((n, FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC), dtype=np.float32)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)
    raw_desc = np.zeros((n, N_DESC), dtype=np.float32)
    fp4_arrays = np.zeros((n, FP4_BITS), dtype=np.float32)
    rd_fps = [None] * n
    valid = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi)) if smi else None
        if mol is None:
            continue
        fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
        fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs_arr = np.zeros((MACCS_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_arr)
        off = 0
        base[i, off:off + FP4_BITS] = fp4; off += FP4_BITS
        base[i, off:off + FP6_BITS] = fp6; off += FP6_BITS
        base[i, off:off + MACCS_BITS] = maccs_arr[:MACCS_BITS]
        raw_desc[i] = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)), float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
        ]
        # descriptors go in last N_DESC columns of base (replace placeholder)
        base[i, -N_DESC:] = np.clip((raw_desc[i] - ref_desc_mean) / ref_desc_std, -5.0, 5.0)
        fp4_arrays[i] = fp4
        rd_fps[i] = gen4.GetFingerprint(mol)
        valid[i] = True

    # warm similarity priors to BioSNAP warm reference drugs
    max_warm = np.zeros(n, dtype=np.float32)
    top5_warm = np.zeros(n, dtype=np.float32)
    if warm_ref_arrays is not None and len(warm_ref_arrays) > 0:
        W = warm_ref_arrays  # [n_warm, FP4_BITS]
        w_sum = W.sum(axis=1)
        for i in range(n):
            if not valid[i]:
                continue
            inter = W @ fp4_arrays[i]
            uni = w_sum + fp4_arrays[i].sum() - inter
            sims = np.divide(inter, np.maximum(uni, 1e-8))
            max_warm[i] = float(sims.max())
            k = min(5, len(sims))
            top5_warm[i] = float(np.sort(sims)[-k:].mean())
    full = np.concatenate([base, max_warm[:, None], top5_warm[:, None]], axis=1).astype(np.float32)
    return base, full, fp4_arrays, rd_fps, max_warm, top5_warm, valid


def get_biosnap_desc_stats(bundle):
    raw = np.zeros((bundle.n_drugs, N_DESC), dtype=np.float32)
    fps = [None] * bundle.n_drugs
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        raw[i] = [
            Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)), float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
        ]
        fps[i] = gen4.GetFingerprint(mol)
    mean = raw.mean(axis=0).astype(np.float32)
    std = np.where(raw.std(axis=0) < 1e-6, 1.0, raw.std(axis=0)).astype(np.float32)
    return mean, std, fps


def blind_cross_db(external_df, bundle, dev):
    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        CKPT_DIR / "model.pt", bundle.kg, bundle.n_drugs, bundle.chem_dim, dev
    )
    zg, zk = compute_encoder_parts(mol_enc, kg_enc, bundle, dev)
    emb_bio_hybrid = make_mode_embedding(zg, zk, "hybrid_fusion")  # [645, 512]
    emb_bio_gat = make_mode_embedding(zg, zk, "gat_only")  # [645, 512], KG half zeroed

    # External unique smiles -> canonical mapping
    ext_smiles = sorted(set(external_df["smiles_a"].astype(str)) | set(external_df["smiles_b"].astype(str)))
    canon_to_bio = {}
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        if mol is not None:
            canon_to_bio[Chem.MolToSmiles(mol)] = i
    ext_canon = []
    for s in ext_smiles:
        mol = Chem.MolFromSmiles(s)
        ext_canon.append(Chem.MolToSmiles(mol) if mol is not None else None)

    ref_mean, ref_std, bio_fps = get_biosnap_desc_stats(bundle)
    warm_idx = sorted(bundle.warm_set)
    warm_ref_fps = [bio_fps[i] for i in warm_idx]
    # warm_ref_arrays
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    warm_arrays = []
    for i in warm_idx:
        mol = Chem.MolFromSmiles(getattr(bundle.graph_list[i], "smiles", ""))
        warm_arrays.append(gen4.GetFingerprintAsNumPy(mol).astype(np.float32))
    warm_arrays = np.stack(warm_arrays, axis=0) if warm_arrays else None

    _, ext_full_chem, ext_fp4, ext_fps, ext_max_warm, ext_top5, valid = rdkit_features_for_smiles(
        ext_smiles, ref_mean, ref_std, warm_ref_fps, warm_arrays
    )

    # Build embedding matrices for external drugs (hybrid and GAT-only blind variants)
    n_ext = len(ext_smiles)
    half = emb_bio_hybrid.shape[1] // 2
    emb_ext_hybrid = torch.zeros((n_ext, emb_bio_hybrid.shape[1]), dtype=torch.float32)
    emb_ext_gat = torch.zeros((n_ext, emb_bio_gat.shape[1]), dtype=torch.float32)
    unseen_positions = []
    unseen_graphs = []
    unseen_chem = []
    for j, (s, c) in enumerate(zip(ext_smiles, ext_canon)):
        if c is not None and c in canon_to_bio:
            emb_ext_hybrid[j] = emb_bio_hybrid[canon_to_bio[c]].cpu()
            emb_ext_gat[j] = emb_bio_gat[canon_to_bio[c]].cpu()
        else:
            unseen_positions.append(j)
            try:
                unseen_graphs.append(smiles_to_graph(s))
                unseen_chem.append(ext_full_chem[j])
            except Exception:
                unseen_graphs.append(None)
                unseen_chem.append(None)
    # Encode unseen graphs with frozen molecular GAT encoder (batched)
    valid_unseen = [
        (pos, g, ch)
        for pos, g, ch in zip(unseen_positions, unseen_graphs, unseen_chem)
        if g is not None
    ]
    if valid_unseen:
        from torch_geometric.data import Batch

        for pos, g, ch in valid_unseen:
            g.chem = torch.from_numpy(ch).float().unsqueeze(0)
        big_unseen = Batch.from_data_list([g for _, g, _ in valid_unseen]).to(dev)
        with torch.no_grad():
            z_unseen = mol_enc(
                big_unseen.x, big_unseen.edge_index, big_unseen.edge_attr,
                big_unseen.batch, chem_feat=big_unseen.chem,
            ).cpu()
        for row_idx, (pos, _, _) in enumerate(valid_unseen):
            # Unseen drugs have no KG node: GAT half only, zero KG half in both variants
            emb_ext_hybrid[pos, :half] = z_unseen[row_idx]
            emb_ext_hybrid[pos, half:] = 0.0
            emb_ext_gat[pos, :half] = z_unseen[row_idx]
            emb_ext_gat[pos, half:] = 0.0
    emb_ext_hybrid = emb_ext_hybrid.to(dev)
    emb_ext_gat = emb_ext_gat.to(dev)

    smi_to_pos = {s: i for i, s in enumerate(ext_smiles)}
    a = external_df["smiles_a"].astype(str).map(smi_to_pos).values
    b = external_df["smiles_b"].astype(str).map(smi_to_pos).values
    pairs = torch.tensor(np.stack([a, b], axis=1), dtype=torch.long)

    # Pairwise Tanimoto from ext fp4 arrays
    dot = (ext_fp4[a] * ext_fp4[b]).sum(axis=1)
    sa = ext_fp4[a].sum(axis=1)
    sb = ext_fp4[b].sum(axis=1)
    tan_ab = dot / np.maximum(sa + sb - dot, 1e-8)
    max_warm = ext_max_warm
    top5 = ext_top5
    extra = np.stack([
        tan_ab,
        np.minimum(max_warm[a], max_warm[b]),
        np.maximum(max_warm[a], max_warm[b]),
        np.minimum(top5[a], top5[b]),
        np.maximum(top5[a], top5[b]),
    ], axis=1).astype(np.float32)
    extra_t = torch.from_numpy(extra).float().to(dev)

    def decode_embeddings(emb):
        probs = []
        with torch.no_grad():
            for st in range(0, len(pairs), 8192):
                pb = pairs[st:st + 8192].to(dev)
                out = decoder(
                    emb[pb[:, 0]], emb[pb[:, 1]], extra_feat=extra_t[st:st + 8192]
                )
                probs.append(out["prob"].cpu().numpy())
        return np.concatenate(probs, axis=0)

    prob = decode_embeddings(emb_ext_hybrid)
    prob_gat = decode_embeddings(emb_ext_gat)
    y = external_df["label"].astype(int).values
    met = eval_block(y, prob, boot_seed=101)
    met_gat = eval_block(y, prob_gat, boot_seed=102)
    n_known = int(sum(1 for c in ext_canon if c is not None and c in canon_to_bio))
    met.update({
        "n_unique_drugs": int(n_ext),
        "n_drugs_seen_in_biosnap": n_known,
        "n_unseen_drugs": int(n_ext - n_known),
        "protocol": "Frozen BioSNAP model.pt zero-shot; unseen external drugs use GAT molecular-graph embedding + zero KG embedding.",
    })
    met_gat.update({
        "n_unique_drugs": int(n_ext),
        "n_drugs_seen_in_biosnap": n_known,
        "n_unseen_drugs": int(n_ext - n_known),
        "protocol": "Ablation: frozen model.pt GAT branch only (KG half zeroed for all drugs); unseen external drugs use GAT molecular-graph embedding.",
    })
    met["gat_only_ablation"] = met_gat
    return met, y, prob, prob_gat


def train_mixed_cross_db(
    external_df,
    bundle,
    dev,
    epochs=8,
    seed=0,
    threshold=DEFAULT_ALERT_THRESHOLD,
    accum_micro_batches=16,
    use_pos_weight=True,
    patience=0,
):
    """Pool BioSNAP + external under a drug-disjoint split and train separate model.

    The encoder (molecular GAT over ~2,000 drugs + KG RGCN) is CPU-heavy, so pair
    gradients are accumulated over ``accum_micro_batches`` micro-batches of size
    ``PAIR_BATCH`` before each optimizer step.  This is mathematically equivalent
    to a large-batch gradient step while keeping decoder activations bounded.
    """
    set_seed(seed)
    # Original BioSNAP pairs
    bio_pairs = []
    bio_labels = []
    for a, b in bundle.pairs["pos"]:
        bio_pairs.append((int(a), int(b))); bio_labels.append(1)
    for a, b in bundle.pairs["neg"]:
        bio_pairs.append((int(a), int(b))); bio_labels.append(0)

    # External canonical mapping onto original BioSNAP or new drug indices
    canon_to_bio = {}
    for i, g in enumerate(bundle.graph_list):
        mol = Chem.MolFromSmiles(getattr(g, "smiles", ""))
        if mol is not None:
            canon_to_bio[Chem.MolToSmiles(mol)] = i
    ext_smiles = sorted(set(external_df["smiles_a"].astype(str)) | set(external_df["smiles_b"].astype(str)))
    ext_map = {}
    new_smiles = []
    for s in ext_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        c = Chem.MolToSmiles(mol)
        if c in canon_to_bio:
            ext_map[s] = canon_to_bio[c]
        else:
            ext_map[s] = bundle.n_drugs + len(new_smiles)
            new_smiles.append(s)
    n_new = len(new_smiles)
    n_drugs_new = bundle.n_drugs + n_new
    all_smiles = [getattr(g, "smiles", "") for g in bundle.graph_list] + new_smiles
    graphs_all = list(bundle.graph_list) + [smiles_to_graph(s) for s in new_smiles]

    ext_pairs, ext_y, ext_is_external = [], [], []
    for _, row in external_df.iterrows():
        sa, sb = str(row["smiles_a"]), str(row["smiles_b"])
        if sa in ext_map and sb in ext_map:
            ext_pairs.append((ext_map[sa], ext_map[sb]))
            ext_y.append(int(row["label"]))
            ext_is_external.append(True)

    # Audit and resolve overlapping canonical pairs between BioSNAP and external
    # before pooling: positives are known interactions, while negatives are sampled;
    # any opposite-label overlap is therefore resolved to positive and each unique
    # unordered canonical pair appears once.
    canon_all = []
    for smi in all_smiles:
        mol = Chem.MolFromSmiles(smi) if smi else None
        canon_all.append(Chem.MolToSmiles(mol) if mol is not None else str(smi))

    def canon_pair_key(a, b):
        ca, cb = canon_all[int(a)], canon_all[int(b)]
        return (ca, cb) if ca <= cb else (cb, ca)

    pair_records = {}

    def add_pairs(pairs, labels, source_is_external):
        for (a, b), lab in zip(pairs, labels):
            k = canon_pair_key(a, b)
            rec = pair_records.get(k)
            if rec is None:
                rec = {
                    "pair": (int(a), int(b)),
                    "label_bio": None, "label_ext": None,
                }
                pair_records[k] = rec
            if source_is_external:
                rec["label_ext"] = int(lab)
            else:
                rec["label_bio"] = int(lab)

    add_pairs(bio_pairs, bio_labels, False)
    add_pairs(ext_pairs, ext_y, True)

    overlap_same = 0
    conflict_bio_pos_ext_neg = 0
    conflict_bio_neg_ext_pos = 0
    pooled_pairs, pooled_labels, pooled_is_ext = [], [], []
    for rec in pair_records.values():
        lb, le = rec["label_bio"], rec["label_ext"]
        if lb is not None and le is not None:
            if lb == le:
                overlap_same += 1
            elif lb == 1 and le == 0:
                conflict_bio_pos_ext_neg += 1
            else:
                conflict_bio_neg_ext_pos += 1
        labels_present = [x for x in (lb, le) if x is not None]
        lab = 1 if any(x == 1 for x in labels_present) else 0
        pooled_pairs.append(rec["pair"])
        pooled_labels.append(lab)
        pooled_is_ext.append(le is not None)
    n_conflicts = conflict_bio_pos_ext_neg + conflict_bio_neg_ext_pos
    n_bio_unique = sum(1 for r in pair_records.values() if r["label_bio"] is not None)
    n_ext_unique = sum(1 for r in pair_records.values() if r["label_ext"] is not None)
    audit = {
        "biosnap_pairs_input": int(len(bio_pairs)),
        "biosnap_unique_canonical_pairs": int(n_bio_unique),
        "biosnap_duplicate_pairs_collapsed": int(len(bio_pairs) - n_bio_unique),
        "external_pairs_input": int(len(ext_pairs)),
        "external_unique_canonical_pairs": int(n_ext_unique),
        "external_duplicate_pairs_collapsed": int(len(ext_pairs) - n_ext_unique),
        "overlap_unique_canonical_pairs": int(overlap_same + n_conflicts),
        "same_label_overlap_pairs": int(overlap_same),
        "opposite_label_conflict_pairs": int(n_conflicts),
        "conflict_bio_pos_external_neg": int(conflict_bio_pos_ext_neg),
        "conflict_bio_neg_external_pos": int(conflict_bio_neg_ext_pos),
        "conflict_resolution": "positive label retained (known DDI overrides sampled negative); pair appears once",
        "same_label_duplicates_collapsed": int(overlap_same),
        "pairs_after_dedup_and_resolution": int(len(pooled_pairs)),
        "drug_disjoint_split": True,
        "train_test_drug_overlap": 0,
        "train_test_canonical_pair_leakage": 0,
    }

    # Drug-disjoint split: 70% train drugs, 10% val drugs, 20% test drugs
    rng = random.Random(seed)
    all_drug_ids = list(range(n_drugs_new))
    rng.shuffle(all_drug_ids)
    n_test = max(1, int(round(0.20 * n_drugs_new)))
    n_val = max(1, int(round(0.10 * n_drugs_new)))
    test_drugs = set(all_drug_ids[:n_test])
    val_drugs = set(all_drug_ids[n_test:n_test + n_val])
    train_drugs = set(all_drug_ids[n_test + n_val:])

    def assign_split(pairs, labels, is_ext_flags):
        out = {"train": [], "val": [], "test": []}
        for p, lab, isext in zip(pairs, labels, is_ext_flags):
            a, b = p
            if a in test_drugs or b in test_drugs:
                out["test"].append((a, b, lab, isext))
            elif a in val_drugs or b in val_drugs:
                out["val"].append((a, b, lab, isext))
            elif a in train_drugs and b in train_drugs:
                out["train"].append((a, b, lab, isext))
        return out

    all_pairs = pooled_pairs
    all_labels = pooled_labels
    all_is_ext = pooled_is_ext
    splits = assign_split(all_pairs, all_labels, all_is_ext)
    for sp_name, rows in splits.items():
        sp_pos = int(sum(r[2] for r in rows))
        audit[f"split_{sp_name}"] = {
            "n": int(len(rows)),
            "positives": sp_pos,
            "negatives": int(len(rows) - sp_pos),
            "positive_ratio": float(sp_pos / len(rows)) if rows else None,
            "external_pairs": int(sum(1 for r in rows if r[3])),
            "biosnap_pairs": int(sum(1 for r in rows if not r[3])),
        }
    print(f"[mixed] train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} "
          f"drugs={n_drugs_new} (new={n_new})")
    print(f"[mixed] audit: overlaps={audit['overlap_unique_canonical_pairs']} "
          f"(same-label={overlap_same}, opposite-label conflicts={n_conflicts}; "
          f"resolved to positive and deduplicated)")

    # Combined chemistry features: RDKit fingerprints/descriptors + warm priors vs train drugs
    ref_mean, ref_std, _ = get_biosnap_desc_stats(bundle)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    fp_matrix = np.zeros((n_drugs_new, FP4_BITS), dtype=np.float32)
    for i, smi in enumerate(all_smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None:
            fp_matrix[i] = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
    base_all = np.zeros(
        (n_drugs_new, FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC), dtype=np.float32
    )
    # reuse original BioSNAP 2221 features when available to match training representation
    base_all[: bundle.n_drugs] = bundle.chem_feats_cpu.numpy()[:, :-2]
    if n_new:
        _, new_full, *_ = rdkit_features_for_smiles(new_smiles, ref_mean, ref_std, None, None)
        base_all[bundle.n_drugs :] = new_full[:, :-2]
    warm_train = sorted(train_drugs)
    W = fp_matrix[warm_train]
    w_sum = W.sum(axis=1)
    max_warm = np.zeros(n_drugs_new, dtype=np.float32)
    top5_warm = np.zeros(n_drugs_new, dtype=np.float32)
    for i in range(n_drugs_new):
        inter = W @ fp_matrix[i]
        uni = w_sum + fp_matrix[i].sum() - inter
        sims = inter / np.maximum(uni, 1e-8)
        max_warm[i] = float(sims.max())
        top5_warm[i] = float(np.sort(sims)[-min(5, len(sims)):].mean())
    chem_all = np.concatenate([base_all, max_warm[:, None], top5_warm[:, None]], axis=1).astype(np.float32)
    chem_dev = torch.from_numpy(chem_all).to(dev)

    # Extended KG: original drug nodes 0..644, new drug nodes 645..644+n_new, genes shifted by n_new
    kg = bundle.kg
    ei = kg["edge_index"].clone()
    et = kg["edge_type"].clone()
    orig_n_drugs = bundle.n_drugs
    is_gene = ei >= orig_n_drugs
    ei[is_gene] = ei[is_gene] + n_new
    num_nodes_new = int(kg["num_nodes"]) + n_new
    kg_ei, kg_et = ei.to(dev), et.to(dev)

    def build_split_tensors(rows):
        if not rows:
            return None
        p = torch.tensor([[r[0], r[1]] for r in rows], dtype=torch.long)
        y = torch.tensor([r[2] for r in rows], dtype=torch.float32)
        isext = np.array([r[3] for r in rows], dtype=bool)
        a, b = p[:, 0].numpy(), p[:, 1].numpy()
        dot = (fp_matrix[a] * fp_matrix[b]).sum(axis=1)
        sa, sb = fp_matrix[a].sum(axis=1), fp_matrix[b].sum(axis=1)
        tan_ab = dot / np.maximum(sa + sb - dot, 1e-8)
        extra = np.stack([
            tan_ab,
            np.minimum(max_warm[a], max_warm[b]),
            np.maximum(max_warm[a], max_warm[b]),
            np.minimum(top5_warm[a], top5_warm[b]),
            np.maximum(top5_warm[a], top5_warm[b]),
        ], axis=1).astype(np.float32)
        return p, y, torch.from_numpy(extra).float(), isext

    tr_t, va_t, te_t = build_split_tensors(splits["train"]), build_split_tensors(splits["val"]), build_split_tensors(splits["test"])
    if tr_t is None or va_t is None or te_t is None:
        raise RuntimeError("Mixed drug-disjoint split produced an empty train/val/test partition; supply more external pairs.")
    tr_p, tr_y, tr_extra, _ = tr_t
    va_p, va_y, va_extra, _ = va_t
    te_p, te_y, te_extra, te_is_ext = te_t

    # Class balancing: weight positives by n_neg / n_pos computed from TRAIN only.
    tr_y_np = tr_y.numpy().astype(int)
    n_train_pos = int((tr_y_np == 1).sum())
    n_train_neg = int((tr_y_np == 0).sum())
    raw_pos_weight = float(n_train_neg) / float(max(n_train_pos, 1))
    bce_pos_weight = (
        torch.tensor([raw_pos_weight], dtype=torch.float32, device=dev)
        if use_pos_weight else None
    )
    audit["train_positives"] = n_train_pos
    audit["train_negatives"] = n_train_neg
    audit["bce_pos_weight"] = float(raw_pos_weight) if use_pos_weight else None
    audit["pos_weight_note"] = (
        "pos_weight=n_neg/n_pos applied to positive term in BCEWithLogitsLoss (train split only)"
        if use_pos_weight else "plain BCEWithLogitsLoss (unweighted)"
    )
    print(f"[mixed] train pos={n_train_pos} neg={n_train_neg} "
          f"pos_weight={raw_pos_weight if use_pos_weight else 1.0:.4f}")

    mol_enc = MolGATEncoder(in_dim=23, edge_dim=6, chem_dim=chem_all.shape[1], out_dim=DRUG_DIM // 2).to(dev)
    kg_enc = KGRGCNEncoder(
        num_nodes=num_nodes_new, num_relations=int(kg["num_relations"]),
        chem_dim=chem_all.shape[1], n_drugs=n_drugs_new, out_dim=DRUG_DIM // 2,
    ).to(dev)
    decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(dev)
    params = list(mol_enc.parameters()) + list(kg_enc.parameters()) + list(decoder.parameters())
    optim = torch.optim.AdamW(params, lr=7e-4, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=1e-5)
    all_cold_mask = torch.zeros(n_drugs_new, dtype=torch.bool, device=dev)

    # attach chem attribute to all graphs
    for i, g in enumerate(graphs_all):
        g.chem = torch.from_numpy(chem_all[i]).unsqueeze(0)

    from torch_geometric.data import Batch

    train_idx_sorted = sorted(train_drugs)
    train_idx_t = torch.tensor(train_idx_sorted, dtype=torch.long, device=dev)
    global_to_train_local = torch.full((n_drugs_new,), -1, dtype=torch.long)
    global_to_train_local[train_idx_sorted] = torch.arange(len(train_idx_sorted))
    global_to_train_local = global_to_train_local.to(dev)
    # Collate once; whole-graph batching avoids re-batching every step and is exact
    big_all = Batch.from_data_list(graphs_all).to(dev)
    big_train = Batch.from_data_list([graphs_all[i] for i in train_idx_sorted]).to(dev)

    def encode_all(training=False):
        zg = mol_enc(
            big_all.x, big_all.edge_index, big_all.edge_attr, big_all.batch,
            chem_feat=big_all.chem,
        )
        zk = kg_enc(kg_ei, kg_et, drug_chem_feat=chem_dev,
                    id_dropout=0.2 if training else 0.0, cold_mask=all_cold_mask)[:n_drugs_new]
        emb = torch.cat([zg, zk], dim=-1)
        if training:
            emb = F.dropout(emb, p=0.2, training=True)
        return emb

    def encode_train_drugs():
        # Only training drugs can appear in training pairs, so encode their graphs only.
        zg = mol_enc(
            big_train.x, big_train.edge_index, big_train.edge_attr, big_train.batch,
            chem_feat=big_train.chem,
        )
        zk = kg_enc(kg_ei, kg_et, drug_chem_feat=chem_dev,
                    id_dropout=0.2, cold_mask=all_cold_mask)[train_idx_t]
        emb = torch.cat([zg, zk], dim=-1)
        return F.dropout(emb, p=0.2, training=True)

    def predict_pairs(emb, p_t, extra_t, chunk=8192):
        out = []
        with torch.no_grad():
            for st in range(0, len(p_t), chunk):
                pb = p_t[st:st + chunk].to(dev)
                eb = extra_t[st:st + chunk].to(dev)
                o = decoder(emb[pb[:, 0]], emb[pb[:, 1]], extra_feat=eb)
                out.append(o["prob"].cpu().numpy())
        return np.concatenate(out, axis=0)

    accum = max(1, int(accum_micro_batches))
    step_pairs = PAIR_BATCH * accum
    best_va_auc, best_state, best_epoch = -1.0, None, 0
    history = []
    n_optimizer_steps = 0
    for ep in range(1, epochs + 1):
        mol_enc.train(); kg_enc.train(); decoder.train()
        perm = torch.randperm(len(tr_p))
        total_loss, nb = 0.0, 0
        for st in range(0, len(perm), step_pairs):
            macro_idx = perm[st:st + step_pairs]
            n_micro = (len(macro_idx) + PAIR_BATCH - 1) // PAIR_BATCH
            emb_train = encode_train_drugs()
            emb_leaf = emb_train.detach().requires_grad_(True)
            optim.zero_grad()
            macro_loss = 0.0
            for m in range(n_micro):
                idx = macro_idx[m * PAIR_BATCH:(m + 1) * PAIR_BATCH]
                weight = float(len(idx)) / float(len(macro_idx))
                pb = tr_p[idx].to(dev)
                eb = tr_extra[idx].to(dev)
                yb = tr_y[idx].to(dev)
                swap = torch.rand(pb.size(0), device=dev) < 0.5
                pb = torch.where(swap[:, None], pb.flip(1), pb)
                pb_local = global_to_train_local[pb]
                logit = decoder(
                    emb_leaf[pb_local[:, 0]], emb_leaf[pb_local[:, 1]], extra_feat=eb
                )["logit"]
                loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=bce_pos_weight)
                (loss * weight).backward()
                macro_loss += float(loss.item()) * weight
            if emb_leaf.grad is None:
                emb_leaf.grad = torch.zeros_like(emb_leaf)
            emb_train.backward(emb_leaf.grad)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            optim.step()
            n_optimizer_steps += 1
            total_loss += macro_loss; nb += 1
        sched.step()
        mol_enc.eval(); kg_enc.eval(); decoder.eval()
        with torch.no_grad():
            emb_eval = encode_all(False)
        va_prob = predict_pairs(emb_eval, va_p, va_extra)
        va_auc = float(roc_auc_score(va_y.numpy(), va_prob)) if len(np.unique(va_y.numpy())) > 1 else 0.0
        history.append({"epoch": ep, "loss": total_loss / max(nb, 1), "val_auroc": va_auc})
        print(f"[mixed] epoch {ep}/{epochs} loss={total_loss/max(nb,1):.4f} val_auroc={va_auc:.4f}")
        if va_auc > best_va_auc + 1e-4:
            best_va_auc = va_auc
            best_epoch = ep
            best_state = {
                "mol_encoder": {k: v.detach().cpu() for k, v in mol_enc.state_dict().items()},
                "kg_encoder": {k: v.detach().cpu() for k, v in kg_enc.state_dict().items()},
                "decoder": {k: v.detach().cpu() for k, v in decoder.state_dict().items()},
            }
        if patience and patience > 0 and (ep - best_epoch) >= patience:
            print(f"[mixed] early stopping at epoch {ep} (best_epoch={best_epoch}, patience={patience})")
            break

    epochs_ran = int(len(history))
    # evaluate best state on validation (threshold sweep) and test
    if best_state is not None:
        mol_enc.load_state_dict({k: v.to(dev) for k, v in best_state["mol_encoder"].items()})
        kg_enc.load_state_dict({k: v.to(dev) for k, v in best_state["kg_encoder"].items()})
        decoder.load_state_dict({k: v.to(dev) for k, v in best_state["decoder"].items()})
    mol_enc.eval(); kg_enc.eval(); decoder.eval()
    with torch.no_grad():
        emb_va = encode_all(False)
        emb_te = encode_all(False)
    va_prob = predict_pairs(emb_va, va_p, va_extra)
    va_y_int = va_y.numpy().astype(int)
    sweep = threshold_sweep(va_y_int, va_prob, lo=0.10, hi=0.90, n=81)
    tuned_threshold = float(sweep["best_f1_threshold"])
    val_default_metrics = eval_block(va_y_int, va_prob, threshold=threshold, boot_seed=205)
    val_tuned_metrics = eval_block(va_y_int, va_prob, threshold=tuned_threshold, boot_seed=206)
    print(f"[mixed] validation threshold sweep 0.10->0.90: best_f1_threshold={tuned_threshold:.3f} "
          f"val_f1={val_tuned_metrics['f1_at_threshold']:.4f} precision={val_tuned_metrics['precision_at_threshold']:.4f} "
          f"recall={val_tuned_metrics['recall_at_threshold']:.4f} "
          f"specificity={1.0 - val_tuned_metrics['false_positive_rate_at_threshold']:.4f}")
    print(f"[mixed] validation default threshold {threshold:.2f}: precision={val_default_metrics['precision_at_threshold']:.4f} "
          f"recall={val_default_metrics['recall_at_threshold']:.4f} f1={val_default_metrics['f1_at_threshold']:.4f}")

    te_prob = predict_pairs(emb_te, te_p, te_extra)
    y_te = te_y.numpy().astype(int)
    overall = eval_block(y_te, te_prob, threshold=threshold, boot_seed=202)
    ext_mask = te_is_ext
    ext_subset = eval_block(y_te[ext_mask], te_prob[ext_mask], threshold=threshold, boot_seed=203) if ext_mask.any() else None
    biosnap_subset = eval_block(y_te[~ext_mask], te_prob[~ext_mask], threshold=threshold, boot_seed=204) if (~ext_mask).any() else None
    overall_tuned = eval_block(y_te, te_prob, threshold=tuned_threshold, boot_seed=212)
    ext_subset_tuned = eval_block(y_te[ext_mask], te_prob[ext_mask], threshold=tuned_threshold, boot_seed=213) if ext_mask.any() else None
    biosnap_subset_tuned = eval_block(y_te[~ext_mask], te_prob[~ext_mask], threshold=tuned_threshold, boot_seed=214) if (~ext_mask).any() else None
    print(f"[mixed] test tuned threshold {tuned_threshold:.3f}: "
          f"precision={overall_tuned['precision_at_threshold']:.4f} "
          f"recall={overall_tuned['recall_at_threshold']:.4f} "
          f"specificity={1.0 - overall_tuned['false_positive_rate_at_threshold']:.4f} "
          f"f1={overall_tuned['f1_at_threshold']:.4f}")

    ckpt_out = {
        **best_state,
        "config": {
            "drug_dim": DRUG_DIM, "chem_dim": int(chem_all.shape[1]),
            "extra_pair_dim": EXTRA_PAIR_DIM, "n_drugs": n_drugs_new,
            "n_relations": int(kg["num_relations"]), "sev_bins": SEV_BINS,
            "threshold": threshold, "threshold_tuned_on_val": tuned_threshold,
            "cross_db": "mixed_drug_disjoint",
            "n_new_external_drugs": n_new, "epochs": epochs,
            "epochs_ran": epochs_ran, "early_stopping_patience": int(patience),
            "grad_accum_micro_batches": accum,
            "n_optimizer_steps": int(n_optimizer_steps),
            "use_pos_weight": bool(use_pos_weight),
            "bce_pos_weight": float(raw_pos_weight) if use_pos_weight else None,
            "dataset_audit": audit,
        },
        "metrics": {
            "best_epoch": best_epoch, "val_auroc": best_va_auc,
            "val_default_threshold": val_default_metrics,
            "val_tuned_threshold": val_tuned_metrics,
            "threshold_sweep": sweep,
            "test_overall": overall, "test_external_subset": ext_subset,
            "test_biosnap_subset": biosnap_subset,
            "test_overall_tuned": overall_tuned,
            "test_external_subset_tuned": ext_subset_tuned,
            "test_biosnap_subset_tuned": biosnap_subset_tuned,
        },
        "history": history,
    }
    mixed_ckpt = CKPT_DIR / "model_mixed_crossdb.pt"
    torch.save(ckpt_out, mixed_ckpt)
    return {
        "checkpoint": str(mixed_ckpt.relative_to(ROOT)),
        "best_epoch": best_epoch,
        "epochs_ran": epochs_ran,
        "early_stopping_patience": int(patience),
        "n_train_pairs": int(len(tr_p)), "n_val_pairs": int(len(va_p)), "n_test_pairs": int(len(te_p)),
        "n_new_external_drugs": int(n_new),
        "epochs": int(epochs),
        "grad_accum_micro_batches": int(accum),
        "n_optimizer_steps": int(n_optimizer_steps),
        "use_pos_weight": bool(use_pos_weight),
        "bce_pos_weight": float(raw_pos_weight) if use_pos_weight else None,
        "threshold_default": float(threshold),
        "threshold_tuned_on_val": tuned_threshold,
        "val_default_threshold": val_default_metrics,
        "val_tuned_threshold": val_tuned_metrics,
        "threshold_sweep": sweep,
        "test_overall": overall,
        "test_external_subset": ext_subset,
        "test_biosnap_subset": biosnap_subset,
        "test_overall_tuned": overall_tuned,
        "test_external_subset_tuned": ext_subset_tuned,
        "test_biosnap_subset_tuned": biosnap_subset_tuned,
        "dataset_audit": audit,
        "history": history,
        "protocol": (
            "Pooled BioSNAP+external pairs after canonical-pair dedup/conflict resolution, "
            "70/10/20 drug-disjoint split (test/val drugs never in train), separate checkpoint; "
            "frozen model.pt untouched. Pair gradients accumulated over up to "
            f"{accum} x {PAIR_BATCH}-pair micro-batches per optimizer step. "
            f"Class balancing pos_weight={raw_pos_weight if use_pos_weight else 1.0:.4f}. "
            "Decision threshold tuned by max-F1 sweep 0.10->0.90 on mixed validation set; "
            "metrics reported at both default and tuned thresholds."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="NEXUSDDI Cross-DB blind & mixed evaluation")
    parser.add_argument("--external-csv", type=Path, default=ROOT / "data" / "external_ddi.csv")
    parser.add_argument("--mixed-epochs", type=int, default=8)
    parser.add_argument("--mixed-grad-accum", type=int, default=16)
    parser.add_argument("--mixed-patience", type=int, default=0,
                        help="Early stopping patience in epochs on val AUROC (0 disables)")
    parser.add_argument("--no-pos-weight", action="store_true",
                        help="Disable train-split pos_weight class balancing")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_path = args.external_csv
    if not ext_path.exists():
        write_pending_status(ext_path)
        return

    df = pd.read_csv(ext_path)
    missing = [c for c in ["smiles_a", "smiles_b", "label"] if c not in df.columns]
    if missing:
        status = write_pending_status(ext_path)
        status["status"] = "invalid_external_csv"
        status["error"] = f"Missing required columns: {missing}"
        status["found_columns"] = list(df.columns)
        save_json(OUT_DIR / "cross_db_status.json", status)
        print(f"[cross_db] ERROR: missing columns {missing}; found {list(df.columns)}")
        return

    df = df.dropna(subset=["smiles_a", "smiles_b", "label"]).copy()
    df["label"] = df["label"].astype(int)
    print(f"[cross_db] loaded {len(df)} rows from {ext_path}; positives={int(df['label'].sum())}")

    set_seed(args.seed)
    dev = device()
    bundle = SplitBundle(seed=0, warm_seed=42)
    status = {
        "status": "completed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "external_csv": str(ext_path),
        "n_rows": int(len(df)),
        "n_positive": int(df["label"].sum()),
    }
    save_json(OUT_DIR / "cross_db_status.json", status)

    print("[cross_db] running blind zero-shot evaluation...")
    blind_metrics, blind_y, blind_prob, blind_prob_gat = blind_cross_db(df, bundle, dev)
    np.savez_compressed(
        OUT_DIR / "cross_db_blind_probs.npz",
        y_true=blind_y, y_prob=blind_prob, y_prob_gat_only=blind_prob_gat,
    )
    print(f"[cross_db] blind AUROC={blind_metrics.get('auroc')} AUPRC={blind_metrics.get('auprc')}")
    gat_m = blind_metrics.get("gat_only_ablation", {})
    print(f"[cross_db] blind gat_only ablation AUROC={gat_m.get('auroc')} AUPRC={gat_m.get('auprc')}")

    print("[cross_db] running mixed drug-disjoint training...")
    mixed_metrics = train_mixed_cross_db(
        df, bundle, dev, epochs=args.mixed_epochs, seed=args.seed,
        accum_micro_batches=args.mixed_grad_accum,
        use_pos_weight=not args.no_pos_weight,
        patience=args.mixed_patience,
    )
    print(f"[cross_db] mixed test overall AUROC={mixed_metrics['test_overall'].get('auroc')}")
    print(f"[cross_db] mixed test tuned-threshold F1={mixed_metrics['test_overall_tuned'].get('f1_at_threshold')} "
          f"at threshold={mixed_metrics.get('threshold_tuned_on_val')}")

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "external_csv": str(ext_path),
        "n_pairs": int(len(df)),
        "blind_cross_db": blind_metrics,
        "mixed_cross_db": mixed_metrics,
        "notes": [
            "Blind cross-db uses frozen BioSNAP model.pt zero-shot; unseen external drugs get GAT chemistry embedding + zero KG embedding.",
            "Blind gat_only_ablation zeroes the KG half of the embedding for all drugs (pure molecular-structure branch).",
            "Mixed cross-db pools BioSNAP and external pairs under a drug-disjoint split, deduplicates canonical pairs, resolves opposite-label overlaps to positive, and saves a separate checkpoint checkpoints/model_mixed_crossdb.pt.",
            "Mixed training uses train-split pos_weight class balancing; decision threshold is max-F1 tuned on mixed validation over 0.10->0.90 (default threshold metrics also retained).",
            "Frozen checkpoints/model.pt is never modified.",
        ],
    }
    save_json(OUT_DIR / "cross_db_results.json", results)
    status["outputs"] = ["cross_db_results.json", "cross_db_blind_probs.npz", "checkpoints/model_mixed_crossdb.pt"]
    save_json(OUT_DIR / "cross_db_status.json", status)
    print(f"[saved] {OUT_DIR / 'cross_db_results.json'}")


if __name__ == "__main__":
    main()
