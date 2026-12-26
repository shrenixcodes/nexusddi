"""5-seed ensemble evaluation on strict cold-start split with validation-tuned threshold."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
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
except ImportError:
    _HAS_RDKIT = False

ROOT = Path("/content/nexus")
PROC = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(exist_ok=True)

EPOCHS = int(os.environ.get("NEXUS_EPOCHS", "60"))
PATIENCE = int(os.environ.get("NEXUS_PATIENCE", "18"))
LR = float(os.environ.get("NEXUS_LR", "8e-4"))
WEIGHT_DECAY = float(os.environ.get("NEXUS_WD", "5e-4"))
SEV_WEIGHT = float(os.environ.get("SEV_WEIGHT", "0.05"))
EMB_DROPOUT = float(os.environ.get("EMB_DROPOUT", "0.25"))
ID_DROPOUT = float(os.environ.get("ID_DROPOUT", "0.5"))
VAL_COLD_FRAC = 0.25
GRAPH_BATCH = 128
PAIR_BATCH = 2048
DRUG_DIM = 512
FP4_BITS, FP6_BITS, MACCS_BITS, N_DESC = 1024, 1024, 167, 6
EXTRA_PAIR_DIM = 5
SEV_BINS = [33, 80]
SEEDS = [0, 1, 2, 3, 4]
EVAL_SPLIT_SEED = 0  # Fixed cold-start test split across all ensemble members

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_chem_and_sim(graph_list, warm_indices):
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

    warm_arr = np.array(sorted(warm_indices), dtype=np.int64)
    warm_sim = tanimoto[:, warm_arr] if len(warm_arr) > 0 else np.zeros((n, 1), dtype=np.float32)
    max_warm = warm_sim.max(axis=1).astype(np.float32)
    top5_warm = np.sort(warm_sim, axis=1)[:, -min(5, warm_sim.shape[1]) :].mean(axis=1).astype(np.float32)

    full_feats = np.concatenate([feats, max_warm[:, None], top5_warm[:, None]], axis=1).astype(np.float32)
    return (
        torch.from_numpy(full_feats).to(device),
        torch.from_numpy(tanimoto).to(device),
        torch.from_numpy(max_warm).to(device),
        torch.from_numpy(top5_warm).to(device),
        full_feats.shape[1],
    )


def tune_threshold(y_true, y_prob):
    grid = np.linspace(0.20, 0.80, 61)
    best_f1_t, best_f1 = 0.5, -1.0
    best_acc_t, best_acc = 0.5, -1.0
    for t in grid:
        pred = (y_prob >= t).astype(np.int32)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        acc = float((pred == y_true).mean())
        if f1 > best_f1:
            best_f1, best_f1_t = f1, float(t)
        if acc > best_acc:
            best_acc, best_acc_t = acc, float(t)
    return best_f1_t, best_f1, best_acc_t, best_acc


graphs = torch.load(PROC / "drug_graphs.pt", map_location="cpu", weights_only=False)
kg = torch.load(PROC / "kg.pt", map_location="cpu", weights_only=False)
pairs = torch.load(PROC / "pairs.pt", map_location="cpu", weights_only=False)

n_drugs = kg["num_drugs"]
graph_list = [graphs[i] for i in range(n_drugs)]
cold_sorted = sorted(int(d) for d in pairs["cold_drugs"])

c1, c2 = SEV_BINS
sev_of = {
    (min(int(k[0]), int(k[1])), max(int(k[0]), int(k[1]))): (0 if c <= c1 else 1 if c <= c2 else 2)
    for k, c in pairs["effect_count"].items()
}

# Fixed benchmark split so every seed is evaluated on the exact same test set
rng_eval = random.Random(EVAL_SPLIT_SEED)
cold_eval_shuf = cold_sorted.copy()
rng_eval.shuffle(cold_eval_shuf)
n_val_eval = max(1, int(round(len(cold_eval_shuf) * VAL_COLD_FRAC)))
val_cold_eval = set(cold_eval_shuf[:n_val_eval])
test_cold_eval = set(cold_eval_shuf[n_val_eval:])
all_cold_eval = val_cold_eval | test_cold_eval
warm_eval = set(range(n_drugs)) - all_cold_eval
all_cold_eval_mask = torch.tensor([i in all_cold_eval for i in range(n_drugs)], dtype=torch.bool, device=device)

chem_eval, tan_eval, mw_eval, t5_eval, chem_dim = build_chem_and_sim(graph_list, warm_eval)
for i, g in enumerate(graph_list):
    g.chem = chem_eval[i].unsqueeze(0).cpu()


def make_pairs_y(pos_lst, neg_lst):
    p_t = torch.tensor(pos_lst, dtype=torch.long).reshape(-1, 2)
    n_t = torch.tensor(neg_lst, dtype=torch.long).reshape(-1, 2)
    x_t = torch.cat([p_t, n_t], 0)
    y_t = torch.cat([torch.ones(len(p_t)), torch.zeros(len(n_t))], 0).numpy()
    return x_t, y_t


va_p_eval, va_y_eval = make_pairs_y(
    [(int(a), int(b)) for a, b in pairs["pos"] if (int(a) in val_cold_eval or int(b) in val_cold_eval) and int(a) not in test_cold_eval and int(b) not in test_cold_eval],
    [(int(a), int(b)) for a, b in pairs["neg"] if (int(a) in val_cold_eval or int(b) in val_cold_eval) and int(a) not in test_cold_eval and int(b) not in test_cold_eval],
)
te_p_eval, te_y_eval = make_pairs_y(
    [(int(a), int(b)) for a, b in pairs["pos"] if int(a) in test_cold_eval or int(b) in test_cold_eval],
    [(int(a), int(b)) for a, b in pairs["neg"] if int(a) in test_cold_eval or int(b) in test_cold_eval],
)

kg_edge_index = kg["edge_index"].to(device)
kg_edge_type = kg["edge_type"].to(device)

val_prob_members = []
test_prob_members = []

for seed in SEEDS:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    rng_tr = random.Random(seed)
    cold_tr_shuf = cold_sorted.copy()
    rng_tr.shuffle(cold_tr_shuf)
    n_val_tr = max(1, int(round(len(cold_tr_shuf) * VAL_COLD_FRAC)))
    val_cold_tr = set(cold_tr_shuf[:n_val_tr])
    test_cold_tr = set(cold_tr_shuf[n_val_tr:])
    all_cold_tr = val_cold_tr | test_cold_tr
    warm_tr = set(range(n_drugs)) - all_cold_tr
    all_cold_tr_mask = torch.tensor([i in all_cold_tr for i in range(n_drugs)], dtype=torch.bool, device=device)

    chem_tr, tan_tr, mw_tr, t5_tr, _ = build_chem_and_sim(graph_list, warm_tr)
    for i, g in enumerate(graph_list):
        g.chem = chem_tr[i].unsqueeze(0).cpu()

    ptr = [(int(a), int(b)) for a, b in pairs["pos"] if int(a) not in all_cold_tr and int(b) not in all_cold_tr]
    ntr = [(int(a), int(b)) for a, b in pairs["neg"] if int(a) not in all_cold_tr and int(b) not in all_cold_tr]
    pva = [(int(a), int(b)) for a, b in pairs["pos"] if (int(a) in val_cold_tr or int(b) in val_cold_tr) and int(a) not in test_cold_tr and int(b) not in test_cold_tr]
    nva = [(int(a), int(b)) for a, b in pairs["neg"] if (int(a) in val_cold_tr or int(b) in val_cold_tr) and int(a) not in test_cold_tr and int(b) not in test_cold_tr]

    tr_p, tr_y_np = make_pairs_y(ptr, ntr)
    tr_y = torch.from_numpy(tr_y_np)
    va_p_tr, va_y_tr = make_pairs_y(pva, nva)
    tr_s = torch.cat([
        torch.tensor([sev_of.get((min(a, b), max(a, b)), 0) for a, b in ptr], dtype=torch.long),
        torch.full((len(ntr),), -1, dtype=torch.long),
    ])
    sev_pos_tr = tr_s[tr_s >= 0]
    sev_cnt = torch.bincount(sev_pos_tr, minlength=3).float().clamp(min=1.0)
    sev_w = (sev_cnt.sum() / (3.0 * sev_cnt)).to(device)

    mol_enc = MolGATEncoder(in_dim=23, edge_dim=6, out_dim=256).to(device)
    kg_enc = KGRGCNEncoder(
        num_nodes=kg["num_nodes"], num_relations=kg["num_relations"],
        chem_dim=chem_dim, n_drugs=n_drugs, out_dim=256,
    ).to(device)
    decoder = PairDecoder(drug_dim=DRUG_DIM, extra_dim=EXTRA_PAIR_DIM).to(device)
    params = list(mol_enc.parameters()) + list(kg_enc.parameters()) + list(decoder.parameters())
    optim = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS, eta_min=1e-5)

    def encode_drugs(training, chem_t, cold_mask_t):
        for i, g in enumerate(graph_list):
            g.chem = chem_t[i].unsqueeze(0).cpu()
        loader = DataLoader(graph_list, batch_size=GRAPH_BATCH, shuffle=False)
        zg = torch.cat([
            mol_enc(b.x.to(device), b.edge_index.to(device), b.edge_attr.to(device), b.batch.to(device))
            for b in loader
        ], 0)
        zk = kg_enc(
            kg_edge_index, kg_edge_type,
            drug_chem_feat=chem_t, id_dropout=ID_DROPOUT if training else 0.0, cold_mask=cold_mask_t,
        )[:n_drugs]
        emb = torch.cat([zg, zk], -1)
        if training and EMB_DROPOUT > 0:
            emb = F.dropout(emb, p=EMB_DROPOUT, training=True)
        return emb

    def decode_batch(emb, pb, tan_t, mw_t, t5_t):
        a, b = pb[:, 0], pb[:, 1]
        extra = torch.stack([
            tan_t[a, b],
            torch.minimum(mw_t[a], mw_t[b]),
            torch.maximum(mw_t[a], mw_t[b]),
            torch.minimum(t5_t[a], t5_t[b]),
            torch.maximum(t5_t[a], t5_t[b]),
        ], dim=-1)
        return decoder(emb[a], emb[b], extra_feat=extra)

    def pred_pairs(emb, pt, tan_t, mw_t, t5_t):
        out_p = []
        with torch.no_grad():
            for i in range(0, len(pt), 8192):
                pb = pt[i : i + 8192].to(device)
                out_p.append(decode_batch(emb, pb, tan_t, mw_t, t5_t)["prob"].cpu())
        return torch.cat(out_p).numpy()

    best_va = -1.0
    no_imp = 0
    best_state = None

    for ep in range(1, EPOCHS + 1):
        mol_enc.train(); kg_enc.train(); decoder.train()
        perm = torch.randperm(len(tr_p))
        for st in range(0, len(perm), PAIR_BATCH):
            idx = perm[st : st + PAIR_BATCH]
            pb = tr_p[idx].to(device)
            swap = torch.rand(pb.size(0), device=device) < 0.5
            pb = torch.where(swap[:, None], pb.flip(1), pb)
            yb = tr_y[idx].to(device)
            sb = tr_s[idx].to(device)

            emb = encode_drugs(True, chem_tr, all_cold_tr_mask)
            out = decode_batch(emb, pb, tan_tr, mw_tr, t5_tr)
            bce = F.binary_cross_entropy_with_logits(out["logit"], yb)
            pm = sb >= 0
            sev_loss = F.cross_entropy(out["severity_logits"][pm], sb[pm], weight=sev_w) if pm.any() else 0.0
            loss = bce + SEV_WEIGHT * sev_loss
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            optim.step()
        sched.step()

        mol_enc.eval(); kg_enc.eval(); decoder.eval()
        with torch.no_grad():
            e_tr = encode_drugs(False, chem_tr, all_cold_tr_mask)
            va_pr = pred_pairs(e_tr, va_p_tr, tan_tr, mw_tr, t5_tr)
        va_auc = float(roc_auc_score(va_y_tr, va_pr))
        if va_auc > best_va + 1e-4:
            best_va = va_auc
            no_imp = 0
            best_state = {
                "mol_encoder": {k: v.cpu() for k, v in mol_enc.state_dict().items()},
                "kg_encoder": {k: v.cpu() for k, v in kg_enc.state_dict().items()},
                "decoder": {k: v.cpu() for k, v in decoder.state_dict().items()},
            }
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    torch.save(best_state, CKPT_DIR / f"model_seed{seed}.pt")
    mol_enc.load_state_dict({k: v.to(device) for k, v in best_state["mol_encoder"].items()}, strict=False)
    kg_enc.load_state_dict({k: v.to(device) for k, v in best_state["kg_encoder"].items()}, strict=False)
    decoder.load_state_dict({k: v.to(device) for k, v in best_state["decoder"].items()}, strict=False)
    mol_enc.eval(); kg_enc.eval(); decoder.eval()

    with torch.no_grad():
        e_eval = encode_drugs(False, chem_eval, all_cold_eval_mask)
        va_eval_pr = pred_pairs(e_eval, va_p_eval, tan_eval, mw_eval, t5_eval)
        te_eval_pr = pred_pairs(e_eval, te_p_eval, tan_eval, mw_eval, t5_eval)

    val_prob_members.append(va_eval_pr)
    test_prob_members.append(te_eval_pr)
    print(f"Seed {seed}: val_cold_auc(own)={best_va:.4f} | fixed-split test_cold_auc={roc_auc_score(te_y_eval, te_eval_pr):.4f}")

ens_va_prob = np.mean(val_prob_members, axis=0)
ens_te_prob = np.mean(test_prob_members, axis=0)

f1_t, _, acc_t, _ = tune_threshold(va_y_eval, ens_va_prob)

def eval_block(y_true, prob, t_f1, t_acc):
    p_05 = (prob >= 0.5).astype(np.int32)
    p_f1 = (prob >= t_f1).astype(np.int32)
    p_ac = (prob >= t_acc).astype(np.int32)
    return {
        "n": int(len(y_true)),
        "auc": float(roc_auc_score(y_true, prob)),
        "auprc": float(average_precision_score(y_true, prob)),
        "acc_0.5": float((p_05 == y_true).mean()),
        "f1_0.5": float(f1_score(y_true, p_05, zero_division=0)),
        "tuned_acc_threshold": t_acc,
        "acc_at_tuned_t": float((p_ac == y_true).mean()),
        "tuned_f1_threshold": t_f1,
        "f1_at_tuned_t": float(f1_score(y_true, p_f1, zero_division=0)),
        "precision_at_f1_t": float(precision_score(y_true, p_f1, zero_division=0)),
        "recall_at_f1_t": float(recall_score(y_true, p_f1, zero_division=0)),
    }

report = {"overall_test_cold": eval_block(te_y_eval, ens_te_prob, f1_t, acc_t), "slices": {}}
cold_cnt = np.array([int(int(a) in all_cold_eval) + int(int(b) in all_cold_eval) for a, b in te_p_eval.tolist()])
for k in [1, 2]:
    m = cold_cnt == k
    if m.any():
        report["slices"][f"{k}_cold"] = eval_block(te_y_eval[m], ens_te_prob[m], f1_t, acc_t)

(CKPT_DIR / "ensemble_5seed_report.json").write_text(json.dumps(report, indent=2))
print("\n5-Seed Cold-Start Ensemble Report:\n", json.dumps(report, indent=2))
