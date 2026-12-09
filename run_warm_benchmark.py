"""Separate standard random/warm pair split benchmark (drugs seen in training)."""

import json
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

ROOT = Path("/content/nexus")
PROC = ROOT / "data" / "processed"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FP4_BITS, FP6_BITS, MACCS_BITS, N_DESC = 1024, 1024, 167, 6
EXTRA_PAIR_DIM, DRUG_DIM = 5, 512

SEED = 42
EPOCHS = 35
LR = 8e-4
WEIGHT_DECAY = 5e-4
PAIR_BATCH = 2048
GRAPH_BATCH = 128

torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)

graphs = torch.load(PROC / "drug_graphs.pt", map_location="cpu", weights_only=False)
kg = torch.load(PROC / "kg.pt", map_location="cpu", weights_only=False)
pairs = torch.load(PROC / "pairs.pt", map_location="cpu", weights_only=False)

n_drugs = kg["num_drugs"]
graph_list = [graphs[i] for i in range(n_drugs)]

def build_chem_and_sim(graph_list):
    n = len(graph_list)
    base_dim = (FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC) if _HAS_RDKIT else 1030
    feats = np.zeros((n, base_dim), dtype=np.float32)
    tanimoto = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(tanimoto, 1.0)
    if _HAS_RDKIT:
        gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
        gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)
        raw_desc = np.zeros((n, N_DESC), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        rd_fps = [None] * n
        for i, g in enumerate(graph_list):
            mol = Chem.MolFromSmiles(getattr(g, "smiles", "") or "")
            if mol is None:
                continue
            fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
            fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
            maccs_arr = np.zeros((MACCS_BITS,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs_arr)
            off = 0
            feats[i, off : off + FP4_BITS] = fp4; off += FP4_BITS
            feats[i, off : off + FP6_BITS] = fp6; off += FP6_BITS
            feats[i, off : off + MACCS_BITS] = maccs_arr[:MACCS_BITS]
            raw_desc[i] = [
                Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
                float(Descriptors.NumHDonors(mol)), float(Descriptors.NumHAcceptors(mol)),
                float(Descriptors.NumRotatableBonds(mol)),
            ]
            valid[i] = True
            rd_fps[i] = gen4.GetFingerprint(mol)
        if valid.any():
            mean = raw_desc[valid].mean(axis=0)
            std = np.where(raw_desc[valid].std(axis=0) < 1e-6, 1.0, raw_desc[valid].std(axis=0))
            feats[:, -N_DESC:] = np.clip(np.where(valid[:, None], (raw_desc - mean) / std, 0.0), -5.0, 5.0)
        valid_idx = np.where(valid)[0]
        for idx_a, a in enumerate(valid_idx):
            fa = rd_fps[a]
            for b in valid_idx[idx_a + 1 :]:
                sim = float(DataStructs.TanimotoSimilarity(fa, rd_fps[b]))
                tanimoto[a, b] = tanimoto[b, a] = sim
    max_w = tanimoto.max(axis=1).astype(np.float32)
    top5_w = np.sort(tanimoto, axis=1)[:, -min(5, n) :].mean(axis=1).astype(np.float32)
    full = np.concatenate([feats, max_w[:, None], top5_w[:, None]], axis=1).astype(np.float32)
    return (
        torch.from_numpy(full).to(device),
        torch.from_numpy(tanimoto).to(device),
        torch.from_numpy(max_w).to(device),
        torch.from_numpy(top5_w).to(device),
        full.shape[1],
    )

chem_dev, tan_dev, mw_dev, t5_dev, chem_dim = build_chem_and_sim(graph_list)
for i, g in enumerate(graph_list):
    g.chem = chem_dev[i].unsqueeze(0).cpu()

pos_all = [(int(a), int(b)) for a, b in pairs["pos"]]
neg_all = [(int(a), int(b)) for a, b in pairs["neg"]]
rng = random.Random(SEED)
rng.shuffle(pos_all); rng.shuffle(neg_all)

def split_80_10_10(lst):
    n = len(lst)
    n_tr = int(0.8 * n)
    n_va = int(0.1 * n)
    return lst[:n_tr], lst[n_tr : n_tr + n_va], lst[n_tr + n_va :]

ptr, pva, pte = split_80_10_10(pos_all)
ntr, nva, nte = split_80_10_10(neg_all)

def xy(pl, nl):
    pt = torch.tensor(pl, dtype=torch.long).reshape(-1, 2)
    nt = torch.tensor(nl, dtype=torch.long).reshape(-1, 2)
    return torch.cat([pt, nt], 0), np.r_[np.ones(len(pt)), np.zeros(len(nt))]

tr_p, tr_y_np = xy(ptr, ntr); tr_y = torch.from_numpy(tr_y_np).float()
va_p, va_y = xy(pva, nva)
te_p, te_y = xy(pte, nte)

kg_edge_index = kg["edge_index"].to(device)
kg_edge_type = kg["edge_type"].to(device)
no_cold_mask = torch.zeros(n_drugs, dtype=torch.bool, device=device)

mol_enc = MolGATEncoder(in_dim=23, edge_dim=6, out_dim=256).to(device)
kg_enc = KGRGCNEncoder(
    num_nodes=kg["num_nodes"], num_relations=kg["num_relations"],
    chem_dim=chem_dim, n_drugs=n_drugs, out_dim=256,
).to(device)
decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(device)
params = list(mol_enc.parameters()) + list(kg_enc.parameters()) + list(decoder.parameters())
optim = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS, eta_min=1e-5)

def encode_drugs(training=False):
    loader = DataLoader(graph_list, batch_size=GRAPH_BATCH, shuffle=False)
    zg = torch.cat([mol_enc(b.x.to(device), b.edge_index.to(device), b.edge_attr.to(device), b.batch.to(device)) for b in loader], 0)
    zk = kg_enc(kg_edge_index, kg_edge_type, drug_chem_feat=chem_dev, id_dropout=0.2 if training else 0.0, cold_mask=no_cold_mask)[:n_drugs]
    return torch.cat([zg, zk], -1)

def pred(emb, pt):
    out = []
    with torch.no_grad():
        for i in range(0, len(pt), 8192):
            pb = pt[i : i + 8192].to(device)
            a, b = pb[:, 0], pb[:, 1]
            extra = torch.stack([
                tan_dev[a, b],
                torch.minimum(mw_dev[a], mw_dev[b]),
                torch.maximum(mw_dev[a], mw_dev[b]),
                torch.minimum(t5_dev[a], t5_dev[b]),
                torch.maximum(t5_dev[a], t5_dev[b]),
            ], dim=-1)
            out.append(decoder(emb[a], emb[b], extra_feat=extra)["prob"].cpu())
    return torch.cat(out).numpy()

best_va, best_te_pr = -1.0, None
for ep in range(1, EPOCHS + 1):
    mol_enc.train(); kg_enc.train(); decoder.train()
    perm = torch.randperm(len(tr_p))
    for st in range(0, len(perm), PAIR_BATCH):
        idx = perm[st : st + PAIR_BATCH]
        pb = tr_p[idx].to(device)
        swap = torch.rand(pb.size(0), device=device) < 0.5
        pb = torch.where(swap[:, None], pb.flip(1), pb)
        yb = tr_y[idx].to(device)
        emb = encode_drugs(True)
        a, b = pb[:, 0], pb[:, 1]
        extra = torch.stack([
            tan_dev[a, b],
            torch.minimum(mw_dev[a], mw_dev[b]),
            torch.maximum(mw_dev[a], mw_dev[b]),
            torch.minimum(t5_dev[a], t5_dev[b]),
            torch.maximum(t5_dev[a], t5_dev[b]),
        ], dim=-1)
        out = decoder(emb[a], emb[b], extra_feat=extra)
        loss = F.binary_cross_entropy_with_logits(out["logit"], yb)
        optim.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        optim.step()
    sched.step()

    mol_enc.eval(); kg_enc.eval(); decoder.eval()
    with torch.no_grad():
        e = encode_drugs(False)
        va_pr = pred(e, va_p)
        te_pr = pred(e, te_p)
    va_auc = float(roc_auc_score(va_y, va_pr))
    if va_auc > best_va:
        best_va = va_auc
        best_te_pr = te_pr

res = {
    "split_type": "warm_random_80_10_10 (drugs seen in training)",
    "val_auc": best_va,
    "test_auc": float(roc_auc_score(te_y, best_te_pr)),
    "test_auprc": float(average_precision_score(te_y, best_te_pr)),
    "test_acc_0.5": float(((best_te_pr >= 0.5) == te_y).mean()),
    "test_f1_0.5": float(f1_score(te_y, (best_te_pr >= 0.5).astype(int))),
}
print("\nWarm/Random Split Benchmark:\n", json.dumps(res, indent=2))
