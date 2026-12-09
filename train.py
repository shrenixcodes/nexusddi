r"""Train NexusDDI with multi-FP chemistry, warm-similarity priors, and symmetric decoder."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SEED = 0
EPOCHS = int(os.environ.get("NEXUS_EPOCHS", "80"))
LR = float(os.environ.get("NEXUS_LR", "7e-4"))
WEIGHT_DECAY = float(os.environ.get("NEXUS_WD", "1.5e-3"))
SEV_WEIGHT = float(os.environ.get("SEV_WEIGHT", "0.05"))
EMB_DROPOUT = float(os.environ.get("EMB_DROPOUT", "0.35"))
ID_DROPOUT = float(os.environ.get("ID_DROPOUT", "0.7"))
PATIENCE = int(os.environ.get("NEXUS_PATIENCE", "20"))
VAL_COLD_FRAC = 0.25
GRAPH_BATCH = 128
PAIR_BATCH = 2048
DRUG_DIM = 512
FP4_BITS = 1024
FP6_BITS = 1024
MACCS_BITS = 167
N_DESC = 6
EXTRA_PAIR_DIM = 5  # [tanimoto_ab, max_warm_a, max_warm_b, top5_warm_a, top5_warm_b]
SEV_BINS = [33, 80]

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
CKPT = ROOT / "checkpoints"
CKPT.mkdir(exist_ok=True)


def build_chem_and_sim(graph_list, warm_indices):
    """Build per-drug chemical vectors and pairwise Tanimoto similarity matrix."""
    n = len(graph_list)
    base_dim = (FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC) if _HAS_RDKIT else 1030
    feats = np.zeros((n, base_dim), dtype=np.float32)
    tanimoto = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(tanimoto, 1.0)

    if not _HAS_RDKIT:
        return torch.from_numpy(feats), torch.from_numpy(tanimoto), base_dim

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
    top5_warm = np.sort(warm_sim, axis=1)[:, -min(5, warm_sim.shape[1]) :].mean(axis=1, keepdims=True).astype(np.float32)

    full_feats = np.concatenate([feats, max_warm, top5_warm], axis=1).astype(np.float32)
    return torch.from_numpy(full_feats), torch.from_numpy(tanimoto), torch.from_numpy(max_warm[:, 0]), torch.from_numpy(top5_warm[:, 0]), full_feats.shape[1]


# ----------------------------------------------------------------------------
# Data & 3-Way Cold-Start Split
# ----------------------------------------------------------------------------
graphs = torch.load(PROC / "drug_graphs.pt", weights_only=False)
kg = torch.load(PROC / "kg.pt", weights_only=False)
pairs = torch.load(PROC / "pairs.pt", weights_only=False)

n_drugs = kg["num_drugs"]
graph_list = [graphs[i] for i in range(n_drugs)]

cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])
rng = random.Random(SEED)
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


def split_3way(pair_list):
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


pos_tr, pos_va, pos_te = split_3way(pairs["pos"])
neg_tr, neg_va, neg_te = split_3way(pairs["neg"])


def make_xy(pos_lst, neg_lst):
    p_t = torch.tensor(pos_lst, dtype=torch.long).reshape(-1, 2)
    n_t = torch.tensor(neg_lst, dtype=torch.long).reshape(-1, 2)
    x_t = torch.cat([p_t, n_t], dim=0)
    y_t = torch.cat([torch.ones(len(p_t)), torch.zeros(len(n_t))], dim=0)
    return x_t, y_t, p_t


train_pairs, train_y, _ = make_xy(pos_tr, neg_tr)
val_pairs, val_y, _ = make_xy(pos_va, neg_va)
test_pairs, test_y, Pte = make_xy(pos_te, neg_te)

c1, c2 = SEV_BINS
sev_of = {
    (min(int(k[0]), int(k[1])), max(int(k[0]), int(k[1]))): (
        0 if c <= c1 else 1 if c <= c2 else 2
    )
    for k, c in pairs["effect_count"].items()
}


def severity(pair_list):
    return torch.tensor(
        [sev_of.get((min(a, b), max(a, b)), 0) for a, b in pair_list],
        dtype=torch.long,
    )


sev_pos_tr = severity(pos_tr)
train_sev = torch.cat([sev_pos_tr, torch.full((len(neg_tr),), -1, dtype=torch.long)])
sev_te = severity(pos_te)

sev_counts = torch.bincount(sev_pos_tr, minlength=3).float().clamp(min=1.0)
sev_weights = (sev_counts.sum() / (3.0 * sev_counts)).to(device)

kg_edge_index = kg["edge_index"].to(device)
kg_edge_type = kg["edge_type"].to(device)

print(
    f"device: {device} | rdkit: {_HAS_RDKIT} | chem_dim: {chem_dim} | "
    f"train: {len(train_pairs):,} | val_cold: {len(val_pairs):,} | test_cold: {len(test_pairs):,}"
)

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
mol_enc = MolGATEncoder(in_dim=23, edge_dim=6, chem_dim=chem_dim, out_dim=256).to(device)
kg_enc = KGRGCNEncoder(
    num_nodes=kg["num_nodes"],
    num_relations=kg["num_relations"],
    chem_dim=chem_dim,
    n_drugs=n_drugs,
    out_dim=256,
).to(device)
decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(device)

params = list(mol_enc.parameters()) + list(kg_enc.parameters()) + list(decoder.parameters())
optim = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS, eta_min=1e-5)


def encode_drugs(training: bool = False):
    loader = DataLoader(graph_list, batch_size=GRAPH_BATCH, shuffle=False)
    mol_parts = [
        mol_enc(
            b.x.to(device),
            b.edge_index.to(device),
            b.edge_attr.to(device),
            b.batch.to(device),
            chem_feat=b.chem.to(device),
        )
        for b in loader
    ]
    zg = torch.cat(mol_parts, dim=0)
    zk = kg_enc(
        kg_edge_index,
        kg_edge_type,
        drug_chem_feat=chem_feats_dev,
        id_dropout=ID_DROPOUT if training else 0.0,
        cold_mask=all_cold_mask,
    )[:n_drugs]
    emb = torch.cat([zg, zk], dim=-1)
    if training and EMB_DROPOUT > 0:
        emb = F.dropout(emb, p=EMB_DROPOUT, training=True)
    return emb


def decode_pair_batch(emb, p_batch):
    a, b = p_batch[:, 0], p_batch[:, 1]
    sim_ab = tanimoto_dev[a, b]
    mw_a, mw_b = max_warm_dev[a], max_warm_dev[b]
    t5_a, t5_b = top5_warm_dev[a], top5_warm_dev[b]
    # Symmetrize warm-similarity features so (a, b) and (b, a) match cleanly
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
    return decoder(emb[a], emb[b], extra_feat=extra)


def predict(emb, pair_tensor, chunk=8192):
    probs, sevs = [], []
    with torch.no_grad():
        for i in range(0, len(pair_tensor), chunk):
            p = pair_tensor[i : i + chunk].to(device)
            out = decode_pair_batch(emb, p)
            probs.append(out["prob"].cpu())
            sevs.append(out["severity_logits"].cpu())
    return torch.cat(probs), torch.cat(sevs)


def best_threshold(y_true, y_prob):
    thresholds = np.linspace(0.25, 0.75, 51)
    accs = [((y_prob >= t) == y_true).mean() for t in thresholds]
    idx = int(np.argmax(accs))
    return float(thresholds[idx]), float(accs[idx])


def slice_metrics(pair_tensor, y_tensor, prob_np, cold_set):
    y_np = y_tensor.numpy()
    cold_cnt = np.array([int(int(a) in cold_set) + int(int(b) in cold_set) for a, b in pair_tensor.tolist()])
    out = {}
    for k in [1, 2]:
        m = cold_cnt == k
        if m.any():
            yk, pk = y_np[m], prob_np[m]
            out[f"{k}_cold"] = {
                "n": int(m.sum()),
                "auc": float(roc_auc_score(yk, pk)),
                "auprc": float(average_precision_score(yk, pk)),
                "acc_0.5": float(((pk >= 0.5) == yk).mean()),
            }
    return out


# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
best_val_auc = -1.0
best_epoch = 0
epochs_without_improve = 0
best_state = None
best_metrics = None
history = []

for epoch in range(1, EPOCHS + 1):
    mol_enc.train()
    kg_enc.train()
    decoder.train()

    perm = torch.randperm(len(train_pairs))
    total_loss = total_bce = total_sev = 0.0
    n_batches = 0

    for start in range(0, len(perm), PAIR_BATCH):
        b_idx = perm[start : start + PAIR_BATCH]
        p = train_pairs[b_idx].to(device)
        swap = torch.rand(p.size(0), device=device) < 0.5
        p = torch.where(swap[:, None], p.flip(1), p)
        y = train_y[b_idx].to(device)
        s = train_sev[b_idx].to(device)

        emb = encode_drugs(training=True)
        out = decode_pair_batch(emb, p)

        bce = F.binary_cross_entropy_with_logits(out["logit"], y)
        pos_mask = s >= 0
        if SEV_WEIGHT > 0 and pos_mask.any():
            sev_loss = F.cross_entropy(
                out["severity_logits"][pos_mask], s[pos_mask], weight=sev_weights
            )
        else:
            sev_loss = torch.tensor(0.0, device=device)

        loss = bce + SEV_WEIGHT * sev_loss
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        optim.step()

        total_loss += loss.item()
        total_bce += bce.item()
        total_sev += sev_loss.item()
        n_batches += 1

    scheduler.step()

    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()
    with torch.no_grad():
        eval_emb = encode_drugs(training=False)
        val_probs_np = predict(eval_emb, val_pairs)[0].numpy()
        test_probs_np, test_sev_logits = predict(eval_emb, test_pairs)
        test_probs_np = test_probs_np.numpy()

    val_auc = float(roc_auc_score(val_y.numpy(), val_probs_np))
    val_t, _ = best_threshold(val_y.numpy(), val_probs_np)

    test_y_np = test_y.numpy()
    test_auc = float(roc_auc_score(test_y_np, test_probs_np))
    test_ap = float(average_precision_score(test_y_np, test_probs_np))
    test_acc_05 = float(((test_probs_np >= 0.5) == test_y_np).mean())
    test_acc_val_t = float(((test_probs_np >= val_t) == test_y_np).mean())

    sev_acc = sev_macro_f1 = None
    if len(pos_te):
        with torch.no_grad():
            _, pos_sev_logits = predict(eval_emb, Pte)
        sev_pred = pos_sev_logits.argmax(-1).numpy()
        sev_true = sev_te.numpy()
        sev_acc = float((sev_pred == sev_true).mean())
        sev_macro_f1 = float(f1_score(sev_true, sev_pred, average="macro", zero_division=0))

    history.append(
        {
            "epoch": epoch,
            "loss": round(total_loss / max(n_batches, 1), 4),
            "bce": round(total_bce / max(n_batches, 1), 4),
            "val_auc": round(val_auc, 4),
            "test_auc": round(test_auc, 4),
        }
    )

    if val_auc > best_val_auc + 1e-4:
        best_val_auc = val_auc
        best_epoch = epoch
        epochs_without_improve = 0
        slices = slice_metrics(test_pairs, test_y, test_probs_np, all_cold)
        best_state = {
            "mol_encoder": {k: v.cpu() for k, v in mol_enc.state_dict().items()},
            "kg_encoder": {k: v.cpu() for k, v in kg_enc.state_dict().items()},
            "decoder": {k: v.cpu() for k, v in decoder.state_dict().items()},
        }
        best_metrics = {
            "best_epoch": epoch,
            "epochs_run": epoch,
            "val_cold_auc": val_auc,
            "val_selected_threshold": val_t,
            "test_cold_auc": test_auc,
            "test_cold_auprc": test_ap,
            "test_cold_acc_0.5": test_acc_05,
            "test_cold_acc_at_val_t": test_acc_val_t,
            "test_slices": slices,
        }
        if sev_acc is not None:
            best_metrics["test_severity_accuracy"] = sev_acc
            best_metrics["test_severity_macro_f1"] = sev_macro_f1
    else:
        epochs_without_improve += 1

    print(
        f"epoch {epoch:3d}/{EPOCHS}  loss={total_loss/max(n_batches,1):.4f}  "
        f"bce={total_bce/max(n_batches,1):.4f}  val_auc={val_auc:.4f}  "
        f"test_auc={test_auc:.4f}  acc@0.5={test_acc_05:.4f}"
    )

    if epochs_without_improve >= PATIENCE:
        print(f"Early stopping at epoch {epoch} (best val_auc {best_val_auc:.4f} at epoch {best_epoch}).")
        break

torch.save(
    {
        **(best_state or {}),
        "config": {
            "drug_dim": DRUG_DIM,
            "chem_dim": chem_dim,
            "extra_pair_dim": EXTRA_PAIR_DIM,
            "n_drugs": n_drugs,
            "n_relations": kg["num_relations"],
            "sev_bins": SEV_BINS,
            "threshold": best_metrics["val_selected_threshold"] if best_metrics else 0.5,
        },
        "metrics": best_metrics,
        "history": history,
    },
    CKPT / "model.pt",
)
(CKPT / "metrics.json").write_text(json.dumps(best_metrics, indent=2))
print("\nBest Metrics:", json.dumps(best_metrics, indent=2))
