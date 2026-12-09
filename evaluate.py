"""Evaluate NexusDDI checkpoint across warm/cold splits, thresholds, severity, and ablations."""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from train import (
    DRUG_DIM,
    EXTRA_PAIR_DIM,
    GRAPH_BATCH,
    SEV_BINS,
    VAL_COLD_FRAC,
    build_chem_and_sim,
    make_xy,
    split_3way,
)

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def set_seed(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def find_best_acc_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        acc = accuracy_score(y_true, (y_prob >= t).astype(int))
        if acc > best_acc:
            best_acc = float(acc)
            best_t = float(t)
    return best_t, best_acc


def binary_metrics_dict(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    val_y: np.ndarray | None = None,
    val_prob: np.ndarray | None = None,
    preset_threshold: float | None = None,
) -> dict:
    out = {
        "n": int(len(y_true)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "acc_0.5": float(accuracy_score(y_true, (y_prob >= 0.5).astype(int))),
        "f1_0.5": float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)),
    }

    if val_y is not None and val_prob is not None:
        acc_t, _ = find_best_acc_threshold(val_y, val_prob)
        f1_t, _ = find_best_f1_threshold(val_y, val_prob)
        out["val_tuned_acc_threshold"] = acc_t
        out["acc_at_val_acc_t"] = float(accuracy_score(y_true, (y_prob >= acc_t).astype(int)))
        out["val_tuned_f1_threshold"] = f1_t
        out["f1_at_val_f1_t"] = float(f1_score(y_true, (y_prob >= f1_t).astype(int), zero_division=0))

    if preset_threshold is not None:
        out["threshold_used"] = float(preset_threshold)
        out["acc_at_threshold"] = float(
            accuracy_score(y_true, (y_prob >= preset_threshold).astype(int))
        )
        out["f1_at_threshold"] = float(
            f1_score(y_true, (y_prob >= preset_threshold).astype(int), zero_division=0)
        )

    return out


def severity_metrics_dict(sev_true: np.ndarray, sev_logits: np.ndarray) -> dict:
    sev_pred = sev_logits.argmax(axis=-1)
    return {
        "n_positive_pairs": int(len(sev_true)),
        "accuracy": float(accuracy_score(sev_true, sev_pred)),
        "macro_f1": float(f1_score(sev_true, sev_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(sev_true, sev_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(sev_true, sev_pred, labels=[0, 1, 2]).tolist(),
    }


def load_models_from_checkpoint(ckpt_path: Path, kg: dict, n_drugs: int, chem_dim: int, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    drug_dim = int(cfg.get("drug_dim", DRUG_DIM))
    extra_dim = int(cfg.get("extra_pair_dim", EXTRA_PAIR_DIM))
    enc_dim = drug_dim // 2

    mol_enc = MolGATEncoder(in_dim=23, edge_dim=6, chem_dim=chem_dim, out_dim=enc_dim).to(device)
    kg_enc = KGRGCNEncoder(
        num_nodes=kg["num_nodes"],
        num_relations=kg["num_relations"],
        chem_dim=chem_dim,
        n_drugs=n_drugs,
        out_dim=enc_dim,
    ).to(device)
    decoder = PairDecoder(drug_dim=drug_dim, extra_dim=extra_dim).to(device)

    mol_enc.load_state_dict(ckpt["mol_encoder"])
    kg_enc.load_state_dict(ckpt["kg_encoder"])
    decoder.load_state_dict(ckpt["decoder"])

    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()
    return mol_enc, kg_enc, decoder, ckpt


def build_embeddings(
    mode: str,
    mol_enc: MolGATEncoder,
    kg_enc: KGRGCNEncoder,
    graph_list: list,
    kg_edge_index: torch.Tensor,
    kg_edge_type: torch.Tensor,
    chem_feats_dev: torch.Tensor,
    all_cold_mask: torch.Tensor,
    n_drugs: int,
    device: torch.device,
) -> torch.Tensor:
    with torch.no_grad():
        loader = DataLoader(graph_list, batch_size=GRAPH_BATCH, shuffle=False)
        zg = torch.cat(
            [
                mol_enc(
                    b.x.to(device),
                    b.edge_index.to(device),
                    b.edge_attr.to(device),
                    b.batch.to(device),
                    chem_feat=b.chem.to(device),
                )
                for b in loader
            ],
            dim=0,
        )
        zk = kg_enc(
            kg_edge_index,
            kg_edge_type,
            drug_chem_feat=chem_feats_dev,
            id_dropout=0.0,
            cold_mask=all_cold_mask,
        )[:n_drugs]

        if mode == "gat_only":
            zk = torch.zeros_like(zk)
        elif mode == "rgcn_only":
            zg = torch.zeros_like(zg)
        elif mode != "hybrid_fusion":
            raise ValueError(f"Unknown ablation mode: {mode}")

        return torch.cat([zg, zk], dim=-1)


def predict_pairs(
    emb: torch.Tensor,
    decoder: PairDecoder,
    pair_tensor: torch.Tensor,
    tanimoto_dev: torch.Tensor,
    max_warm_dev: torch.Tensor,
    top5_warm_dev: torch.Tensor,
    device: torch.device,
    chunk: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    probs, sev_logits = [], []
    with torch.no_grad():
        for start in range(0, len(pair_tensor), chunk):
            p = pair_tensor[start : start + chunk].to(device)
            a, b = p[:, 0], p[:, 1]
            sim_ab = tanimoto_dev[a, b]
            mw_a, mw_b = max_warm_dev[a], max_warm_dev[b]
            t5_a, t5_b = top5_warm_dev[a], top5_warm_dev[b]
            extra = torch.stack(
                [
                    sim_ab,
                    torch.minimum(mw_a, mw_b),
                    torch.maximum(mw_a, mw_b),
                    torch.minimum(t5_a, t5_b),
                    torch.maximum(t5_a, t5_b),
                ],
                dim=-1,
            )
            out = decoder(emb[a], emb[b], extra_feat=extra)
            probs.append(out["prob"].cpu().numpy())
            sev_logits.append(out["severity_logits"].cpu().numpy())
    return np.concatenate(probs, axis=0), np.concatenate(sev_logits, axis=0)


def build_warm_val_test(pos_warm: list[tuple[int, int]], neg_warm: list[tuple[int, int]], seed: int = 42):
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
    te_pairs, te_y, p_te_t = make_xy(p_te, n_te)
    return va_pairs, va_y.numpy(), te_pairs, te_y.numpy(), p_te


def main():
    parser = argparse.ArgumentParser(description="Evaluate NexusDDI checkpoint and ablations.")
    parser.add_argument("--checkpoint", type=Path, default=CKPT_DIR / "model.pt")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "ablation.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graphs = torch.load(PROC / "drug_graphs.pt", weights_only=False)
    kg = torch.load(PROC / "kg.pt", weights_only=False)
    pairs = torch.load(PROC / "pairs.pt", weights_only=False)

    n_drugs = kg["num_drugs"]
    graph_list = [graphs[i] for i in range(n_drugs)]

    cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])
    rng = random.Random(args.seed)
    cold_shuffled = cold_sorted.copy()
    rng.shuffle(cold_shuffled)
    n_val_cold = max(1, int(round(len(cold_shuffled) * VAL_COLD_FRAC)))
    val_cold = set(cold_shuffled[:n_val_cold])
    test_cold = set(cold_shuffled[n_val_cold:])
    all_cold = val_cold | test_cold
    warm_set = set(range(n_drugs)) - all_cold
    all_cold_mask = torch.tensor([i in all_cold for i in range(n_drugs)], dtype=torch.bool, device=device)

    chem_feats_cpu, tanimoto_cpu, max_warm_cpu, top5_warm_cpu, chem_dim = build_chem_and_sim(
        graph_list, warm_set
    )
    chem_feats_dev = chem_feats_cpu.to(device)
    tanimoto_dev = tanimoto_cpu.to(device)
    max_warm_dev = max_warm_cpu.to(device)
    top5_warm_dev = top5_warm_cpu.to(device)

    for i, g in enumerate(graph_list):
        g.chem = chem_feats_cpu[i].unsqueeze(0)

    pos_warm, pos_va_cold, pos_te_cold = split_3way(pairs["pos"])
    neg_warm, neg_va_cold, neg_te_cold = split_3way(pairs["neg"])

    _, _, val_cold_pairs, val_cold_y = make_xy(pos_va_cold, neg_va_cold), None, None
    val_cold_pairs, val_cold_y, _ = make_xy(pos_va_cold, neg_va_cold)
    test_cold_pairs, test_cold_y, p_te_cold = make_xy(pos_te_cold, neg_te_cold)
    val_cold_y_np = val_cold_y.numpy()
    test_cold_y_np = test_cold_y.numpy()

    warm_val_pairs, warm_val_y_np, warm_test_pairs, warm_test_y_np, p_te_warm = build_warm_val_test(
        pos_warm, neg_warm, seed=42
    )

    c1, c2 = SEV_BINS
    sev_of = {
        (min(int(k[0]), int(k[1])), max(int(k[0]), int(k[1]))): (
            0 if c <= c1 else 1 if c <= c2 else 2
        )
        for k, c in pairs["effect_count"].items()
    }
    sev_cold_te_np = np.array(
        [sev_of.get((min(a, b), max(a, b)), 0) for a, b in pos_te_cold], dtype=np.int64
    )
    sev_warm_te_np = np.array(
        [sev_of.get((min(a, b), max(a, b)), 0) for a, b in p_te_warm], dtype=np.int64
    )

    mol_enc, kg_enc, decoder, ckpt = load_models_from_checkpoint(
        args.checkpoint, kg, n_drugs, chem_dim, device
    )
    kg_edge_index = kg["edge_index"].to(device)
    kg_edge_type = kg["edge_type"].to(device)

    ckpt_threshold = ckpt.get("config", {}).get("threshold", None)
    cold_counts = np.array(
        [int(int(a) in all_cold) + int(int(b) in all_cold) for a, b in test_cold_pairs.tolist()]
    )

    ablations = {}
    for mode in ["gat_only", "rgcn_only", "hybrid_fusion"]:
        emb = build_embeddings(
            mode,
            mol_enc,
            kg_enc,
            graph_list,
            kg_edge_index,
            kg_edge_type,
            chem_feats_dev,
            all_cold_mask,
            n_drugs,
            device,
        )

        val_cold_prob, _ = predict_pairs(
            emb, decoder, val_cold_pairs, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )
        test_cold_prob, _ = predict_pairs(
            emb, decoder, test_cold_pairs, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )
        _, pos_cold_sev_logits = predict_pairs(
            emb, decoder, p_te_cold, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )

        warm_val_prob, _ = predict_pairs(
            emb, decoder, warm_val_pairs, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )
        warm_test_prob, _ = predict_pairs(
            emb, decoder, warm_test_pairs, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )
        _, pos_warm_sev_logits = predict_pairs(
            emb, decoder, p_te_warm, tanimoto_dev, max_warm_dev, top5_warm_dev, device
        )

        slices = {}
        for k in [1, 2]:
            mask = cold_counts == k
            if mask.any():
                slices[f"{k}_cold"] = binary_metrics_dict(
                    test_cold_y_np[mask],
                    test_cold_prob[mask],
                    preset_threshold=ckpt_threshold,
                )

        ablations[mode] = {
            "cold_start": {
                "overall": binary_metrics_dict(
                    test_cold_y_np,
                    test_cold_prob,
                    val_y=val_cold_y_np,
                    val_prob=val_cold_prob,
                    preset_threshold=ckpt_threshold,
                ),
                "slices": slices,
                "severity": severity_metrics_dict(sev_cold_te_np, pos_cold_sev_logits),
            },
            "warm_start": {
                "overall": binary_metrics_dict(
                    warm_test_y_np,
                    warm_test_prob,
                    val_y=warm_val_y_np,
                    val_prob=warm_val_prob,
                    preset_threshold=ckpt_threshold,
                ),
                "severity": severity_metrics_dict(sev_warm_te_np, pos_warm_sev_logits),
            },
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "checkpoint": str(args.checkpoint),
        "checkpoint_metrics": ckpt.get("metrics"),
        "ensemble_5seed_report": (
            json.loads((CKPT_DIR / "ensemble_5seed_report.json").read_text(encoding="utf-8"))
            if (CKPT_DIR / "ensemble_5seed_report.json").exists()
            else None
        ),
        "ablations": ablations,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")
    for mode, data in ablations.items():
        c_ov = data["cold_start"]["overall"]
        w_ov = data["warm_start"]["overall"]
        sev = data["cold_start"]["severity"]
        print(
            f"[{mode}] cold_auc={c_ov['auc']:.4f} cold_auprc={c_ov['auprc']:.4f} "
            f"cold_acc@0.5={c_ov['acc_0.5']:.4f} warm_auc={w_ov['auc']:.4f} "
            f"sev_acc={sev['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()