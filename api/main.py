"""FastAPI inference server for NEXUSDDI multi-drug regimen screening."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from models.gat_encoder import MolGATEncoder
from models.pair_decoder import PairDecoder
from models.rgcn_encoder import KGRGCNEncoder
from utils.rdkit_parser import smiles_to_graph

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CKPT_PATH = ROOT / "checkpoints" / "model.pt"
NAMES_PATH = PROC / "drug_names.json"

DEFAULT_THRESHOLD = 0.36
DRUG_DIM = 512
EXTRA_PAIR_DIM = 5
FP4_BITS = 1024
FP6_BITS = 1024
MACCS_BITS = 167
N_DESC = 6
SEV_LABELS = {0: "Low / Mild (Exploratory)", 1: "Moderate (Exploratory)", 2: "Severe (Exploratory)"}


class RegimenItem(BaseModel):
    drug_id: str | int | None = Field(default=None, description="BioSNAP drug index or STITCH ID")
    smiles: str | None = Field(default=None, description="SMILES string for catalogued or unseen molecule")
    label: str | None = Field(default=None, description="Optional display name")

    @model_validator(mode="after")
    def check_identifier(self) -> "RegimenItem":
        if self.drug_id is None and not (self.smiles and self.smiles.strip()):
            raise ValueError("Provide either 'drug_id' or 'smiles'.")
        return self


class PredictRegimenRequest(BaseModel):
    drugs: list[RegimenItem] = Field(..., min_length=2, description="At least 2 drugs in regimen")
    threshold: float = Field(default=DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    top_k_explain: int = Field(default=5, ge=1, le=32)


class InferenceState:
    def __init__(self) -> None:
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold: float = DEFAULT_THRESHOLD
        self.drug_dim: int = DRUG_DIM
        self.chem_dim: int = 2223
        self.n_drugs: int = 0
        self.drug_ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.smiles_list: list[str] = []
        self.cold_set: set[int] = set()
        self.warm_indices: list[int] = []

        # What the loaded checkpoint reports about itself, so the API never
        # quotes evaluation numbers that belong to a different set of weights.
        self.config: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}

        # Catalogue labels and the recorded interaction graph, both read straight
        # from the processed artifacts rather than predicted by the model.
        self.names: dict[str, dict[str, str]] = {}
        self.recorded: list[tuple[int, int]] = []
        self.partners: list[set[int]] = []
        self.effect_count: dict[tuple[int, int], int] = {}

        self.mol_enc: MolGATEncoder | None = None
        self.kg_enc: KGRGCNEncoder | None = None
        self.decoder: PairDecoder | None = None

        self.base_feats_np: np.ndarray | None = None
        self.desc_mean: np.ndarray | None = None
        self.desc_std: np.ndarray | None = None
        self.rd_fps: list[Any] = []
        self.gen4: Any = None
        self.gen6: Any = None

        self.embeddings: torch.Tensor | None = None
        self.tanimoto: torch.Tensor | None = None
        self.max_warm: torch.Tensor | None = None
        self.top5_warm: torch.Tensor | None = None


STATE = InferenceState()


def _extract_raw_chem_and_fp(smiles: str | None, gen4: Any, gen6: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Return (fp_plus_maccs [2215], raw_desc [6], morgan_r2_fp_or_None)."""
    fp_maccs = np.zeros(FP4_BITS + FP6_BITS + MACCS_BITS, dtype=np.float32)
    raw_desc = np.zeros(N_DESC, dtype=np.float32)
    if not _HAS_RDKIT or not smiles:
        return fp_maccs, raw_desc, None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return fp_maccs, raw_desc, None

    fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
    fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
    maccs = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros((MACCS_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(maccs, maccs_arr)

    fp_maccs[:FP4_BITS] = fp4
    fp_maccs[FP4_BITS : FP4_BITS + FP6_BITS] = fp6
    fp_maccs[FP4_BITS + FP6_BITS :] = maccs_arr[:MACCS_BITS]

    raw_desc[:] = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        float(Descriptors.NumHDonors(mol)),
        float(Descriptors.NumHAcceptors(mol)),
        float(Descriptors.NumRotatableBonds(mol)),
    ]
    return fp_maccs, raw_desc, gen4.GetFingerprint(mol)


def load_drug_names() -> dict[str, dict[str, str]]:
    """Read the cached PubChem labels, if utils.resolve_names has been run."""
    if not NAMES_PATH.exists():
        return {}
    try:
        return json.loads(NAMES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _compute_warm_stats(sim_row: np.ndarray, warm_arr: np.ndarray) -> tuple[float, float]:
    if len(warm_arr) == 0:
        return 0.0, 0.0
    w_sims = sim_row[warm_arr]
    max_w = float(np.max(w_sims))
    k = min(5, len(w_sims))
    top5_w = float(np.mean(np.sort(w_sims)[-k:]))
    return max_w, top5_w


@asynccontextmanager
async def lifespan(app: FastAPI):
    graphs = torch.load(PROC / "drug_graphs.pt", weights_only=False)
    kg = torch.load(PROC / "kg.pt", weights_only=False)
    pairs = torch.load(PROC / "pairs.pt", weights_only=False)
    ckpt = torch.load(CKPT_PATH, map_location=STATE.device, weights_only=False)

    cfg = ckpt.get("config") or {}
    STATE.config = dict(cfg)
    STATE.metrics = dict(ckpt.get("metrics") or {})
    STATE.drug_dim = int(cfg.get("drug_dim", DRUG_DIM))
    extra_dim = int(cfg.get("extra_pair_dim", EXTRA_PAIR_DIM))
    enc_dim = STATE.drug_dim // 2

    ckpt_thresh = cfg.get("threshold", None)
    STATE.threshold = float(ckpt_thresh) if ckpt_thresh is not None else DEFAULT_THRESHOLD

    n_drugs = int(kg["num_drugs"])
    STATE.n_drugs = n_drugs
    raw_ids = pairs.get("drug_ids") or [str(i) for i in range(n_drugs)]
    STATE.drug_ids = [str(x) for x in raw_ids[:n_drugs]]
    STATE.id_to_idx = {str(i): i for i in range(n_drugs)}
    for idx, did in enumerate(STATE.drug_ids):
        STATE.id_to_idx.setdefault(did.strip().lower(), idx)

    cold_drugs = {int(d) for d in pairs.get("cold_drugs", [])}
    STATE.cold_set = cold_drugs
    STATE.warm_indices = [i for i in range(n_drugs) if i not in cold_drugs]

    STATE.names = load_drug_names()
    STATE.recorded = [
        (int(a), int(b))
        for a, b in (sorted(pair[:2]) for pair in pairs.get("pos", []))
        if int(a) != int(b) and int(b) < n_drugs
    ]
    STATE.partners = [set() for _ in range(n_drugs)]
    for a, b in STATE.recorded:
        STATE.partners[a].add(b)
        STATE.partners[b].add(a)
    STATE.effect_count = {
        (int(min(pair)), int(max(pair))): int(count)
        for pair, count in pairs.get("effect_count", {}).items()
        if len(pair) == 2
    }

    graph_list: list[Data] = [graphs[i] for i in range(n_drugs)]
    STATE.smiles_list = [getattr(g, "smiles", "") or "" for g in graph_list]

    STATE.gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS) if _HAS_RDKIT else None
    STATE.gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS) if _HAS_RDKIT else None

    fp_maccs_all = np.zeros((n_drugs, FP4_BITS + FP6_BITS + MACCS_BITS), dtype=np.float32)
    raw_desc_all = np.zeros((n_drugs, N_DESC), dtype=np.float32)
    valid_mask = np.zeros(n_drugs, dtype=bool)
    STATE.rd_fps = [None] * n_drugs

    for i, smi in enumerate(STATE.smiles_list):
        fpm, rdesc, rfp = _extract_raw_chem_and_fp(smi, STATE.gen4, STATE.gen6)
        fp_maccs_all[i] = fpm
        raw_desc_all[i] = rdesc
        if rfp is not None:
            valid_mask[i] = True
            STATE.rd_fps[i] = rfp

    if valid_mask.any():
        STATE.desc_mean = raw_desc_all[valid_mask].mean(axis=0)
        raw_std = raw_desc_all[valid_mask].std(axis=0)
        STATE.desc_std = np.where(raw_std < 1e-6, 1.0, raw_std)
    else:
        STATE.desc_mean = np.zeros(N_DESC, dtype=np.float32)
        STATE.desc_std = np.ones(N_DESC, dtype=np.float32)

    norm_desc = np.where(
        valid_mask[:, None],
        (raw_desc_all - STATE.desc_mean) / STATE.desc_std,
        0.0,
    )
    norm_desc = np.clip(norm_desc, -5.0, 5.0).astype(np.float32)
    STATE.base_feats_np = np.concatenate([fp_maccs_all, norm_desc], axis=1).astype(np.float32)

    tanimoto_np = np.zeros((n_drugs, n_drugs), dtype=np.float32)
    np.fill_diagonal(tanimoto_np, 1.0)
    valid_idx = np.where(valid_mask)[0]
    for pos_a, a in enumerate(valid_idx):
        fa = STATE.rd_fps[a]
        for b in valid_idx[pos_a + 1 :]:
            sim = float(DataStructs.TanimotoSimilarity(fa, STATE.rd_fps[b]))
            tanimoto_np[a, b] = sim
            tanimoto_np[b, a] = sim

    warm_arr = np.array(STATE.warm_indices, dtype=np.int64)
    max_warm_np = np.zeros(n_drugs, dtype=np.float32)
    top5_warm_np = np.zeros(n_drugs, dtype=np.float32)
    for i in range(n_drugs):
        mw, t5 = _compute_warm_stats(tanimoto_np[i], warm_arr)
        max_warm_np[i] = mw
        top5_warm_np[i] = t5

    full_chem_np = np.concatenate(
        [STATE.base_feats_np, max_warm_np[:, None], top5_warm_np[:, None]],
        axis=1,
    ).astype(np.float32)
    STATE.chem_dim = int(full_chem_np.shape[1])

    for i, g in enumerate(graph_list):
        g.chem = torch.from_numpy(full_chem_np[i]).unsqueeze(0)

    in_dim = int(graph_list[0].x.shape[1]) if graph_list else 23
    edge_dim = int(graph_list[0].edge_attr.shape[1]) if graph_list else 6

    mol_enc = MolGATEncoder(
        in_dim=in_dim,
        edge_dim=edge_dim,
        chem_dim=STATE.chem_dim,
        out_dim=enc_dim,
    ).to(STATE.device)
    kg_enc = KGRGCNEncoder(
        num_nodes=int(kg["num_nodes"]),
        num_relations=int(kg["num_relations"]),
        chem_dim=STATE.chem_dim,
        n_drugs=n_drugs,
        out_dim=enc_dim,
    ).to(STATE.device)
    decoder = PairDecoder(drug_dim=STATE.drug_dim, extra_dim=extra_dim).to(STATE.device)

    mol_enc.load_state_dict(ckpt["mol_encoder"])
    kg_enc.load_state_dict(ckpt["kg_encoder"])
    decoder.load_state_dict(ckpt["decoder"])

    mol_enc.eval()
    kg_enc.eval()
    decoder.eval()

    STATE.mol_enc = mol_enc
    STATE.kg_enc = kg_enc
    STATE.decoder = decoder

    kg_edge_index = kg["edge_index"].to(STATE.device)
    kg_edge_type = kg["edge_type"].to(STATE.device)
    chem_dev = torch.from_numpy(full_chem_np).to(STATE.device)
    all_cold_mask = torch.tensor(
        [i in STATE.cold_set for i in range(n_drugs)],
        dtype=torch.bool,
        device=STATE.device,
    )

    with torch.no_grad():
        loader = DataLoader(graph_list, batch_size=128, shuffle=False)
        zg = torch.cat(
            [
                mol_enc(
                    b.x.to(STATE.device),
                    b.edge_index.to(STATE.device),
                    b.edge_attr.to(STATE.device),
                    b.batch.to(STATE.device),
                    chem_feat=b.chem.to(STATE.device),
                )
                for b in loader
            ],
            dim=0,
        )
        zk = kg_enc(
            kg_edge_index,
            kg_edge_type,
            drug_chem_feat=chem_dev,
            id_dropout=0.0,
            cold_mask=all_cold_mask,
        )[:n_drugs]
        STATE.embeddings = torch.cat([zg, zk], dim=-1)

    STATE.tanimoto = torch.from_numpy(tanimoto_np).to(STATE.device)
    STATE.max_warm = torch.from_numpy(max_warm_np).to(STATE.device)
    STATE.top5_warm = torch.from_numpy(top5_warm_np).to(STATE.device)

    yield


app = FastAPI(title="NEXUSDDI API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _featurize_unseen_smiles(smiles: str) -> tuple[torch.Tensor, float, float, str]:
    """Featurize an unseen SMILES string and compute its fused embedding + warm priors."""
    if not _HAS_RDKIT or STATE.mol_enc is None or STATE.embeddings is None:
        raise HTTPException(status_code=500, detail="RDKit or model state not initialized.")

    try:
        g = smiles_to_graph(smiles)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    fpm, rdesc, rfp = _extract_raw_chem_and_fp(smiles, STATE.gen4, STATE.gen6)
    if rfp is None:
        raise HTTPException(status_code=400, detail=f"Invalid SMILES for fingerprint generation: {smiles!r}")

    norm_desc = np.clip((rdesc - STATE.desc_mean) / STATE.desc_std, -5.0, 5.0).astype(np.float32)
    base_vec = np.concatenate([fpm, norm_desc], axis=0).astype(np.float32)

    sims_to_known = np.zeros(STATE.n_drugs, dtype=np.float32)
    for i, ref_fp in enumerate(STATE.rd_fps):
        if ref_fp is not None:
            sims_to_known[i] = float(DataStructs.TanimotoSimilarity(rfp, ref_fp))

    warm_arr = np.array(STATE.warm_indices, dtype=np.int64)
    max_w, top5_w = _compute_warm_stats(sims_to_known, warm_arr)
    full_vec = np.concatenate([base_vec, np.array([max_w, top5_w], dtype=np.float32)], axis=0)

    batch_vec = torch.zeros(1, dtype=torch.long, device=STATE.device)
    chem_t = torch.from_numpy(full_vec).unsqueeze(0).to(STATE.device)

    with torch.no_grad():
        zg = STATE.mol_enc(
            g.x.to(STATE.device),
            g.edge_index.to(STATE.device),
            g.edge_attr.to(STATE.device),
            batch_vec,
            chem_feat=chem_t,
        )
        # Unseen molecule has no KG node; zero-pad KG half to match [zg, zk] contract.
        zk = torch.zeros_like(zg)
        emb = torch.cat([zg, zk], dim=-1).squeeze(0)

    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    return emb, max_w, top5_w, canon


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(STATE.device),
        "default_threshold": STATE.threshold,
        "drug_dim": STATE.drug_dim,
        "chem_dim": STATE.chem_dim,
        "cached_drugs": STATE.n_drugs,
        "rdkit_available": _HAS_RDKIT,
        "severity_note": "Exploratory (~0.32 accuracy); treat as non-clinical research signal.",
    }


@app.get("/drugs")
def list_drugs(
    q: str | None = Query(default=None, description="Search by drug ID or SMILES substring"),
    limit: int = Query(default=100, ge=1, le=2000),
) -> dict[str, Any]:
    query = (q or "").strip().lower()
    items = []
    for idx in range(STATE.n_drugs):
        did = STATE.drug_ids[idx]
        smi = STATE.smiles_list[idx]
        if query and query not in did.lower() and query not in smi.lower() and query != str(idx):
            continue
        items.append(
            {
                "index": idx,
                "drug_id": did,
                "smiles": smi,
                "is_cold_drug": idx in STATE.cold_set,
            }
        )
        if len(items) >= limit:
            break
    return {"total_cached": STATE.n_drugs, "returned": len(items), "drugs": items}


@app.post("/predict-regimen")
def predict_regimen(req: PredictRegimenRequest) -> dict[str, Any]:
    if STATE.decoder is None or STATE.embeddings is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    resolved_nodes: list[dict[str, Any]] = []
    node_embs: list[torch.Tensor] = []
    node_max_warm: list[float] = []
    node_top5_warm: list[float] = []
    known_indices: list[int | None] = []
    tanimoto_lookup: dict[tuple[int, int], float] = {}

    for pos_i, item in enumerate(req.drugs):
        matched_idx: int | None = None
        if item.drug_id is not None:
            key = str(item.drug_id).strip().lower()
            matched_idx = STATE.id_to_idx.get(key)
            if matched_idx is None and not item.smiles:
                raise HTTPException(status_code=404, detail=f"Unknown drug_id: {item.drug_id!r}")

        if matched_idx is not None:
            emb = STATE.embeddings[matched_idx]
            mw = float(STATE.max_warm[matched_idx].item())
            t5 = float(STATE.top5_warm[matched_idx].item())
            resolved_nodes.append(
                {
                    "slot": pos_i,
                    "name": item.label or STATE.drug_ids[matched_idx],
                    "drug_id": STATE.drug_ids[matched_idx],
                    "drug_index": matched_idx,
                    "smiles": STATE.smiles_list[matched_idx],
                    "source": "catalog",
                    "is_cold_drug": matched_idx in STATE.cold_set,
                }
            )
            node_embs.append(emb)
            node_max_warm.append(mw)
            node_top5_warm.append(t5)
            known_indices.append(matched_idx)
        else:
            assert item.smiles is not None
            emb, mw, t5, canon_smi = _featurize_unseen_smiles(item.smiles.strip())
            resolved_nodes.append(
                {
                    "slot": pos_i,
                    "name": item.label or f"Unseen_SMILES_{pos_i + 1}",
                    "drug_id": None,
                    "drug_index": None,
                    "smiles": canon_smi,
                    "source": "unseen_smiles_rdkit",
                    "is_cold_drug": True,
                }
            )
            node_embs.append(emb)
            node_max_warm.append(mw)
            node_top5_warm.append(t5)
            known_indices.append(None)

    # Pairwise Tanimoto similarity across resolved regimen slots
    for i in range(len(resolved_nodes)):
        tanimoto_lookup[(i, i)] = 1.0
        for j in range(i + 1, len(resolved_nodes)):
            ki, kj = known_indices[i], known_indices[j]
            if ki is not None and kj is not None and STATE.tanimoto is not None:
                sim = float(STATE.tanimoto[ki, kj].item())
            elif _HAS_RDKIT:
                fp_i = (
                    STATE.rd_fps[ki]
                    if ki is not None
                    else STATE.gen4.GetFingerprint(Chem.MolFromSmiles(resolved_nodes[i]["smiles"]))
                )
                fp_j = (
                    STATE.rd_fps[kj]
                    if kj is not None
                    else STATE.gen4.GetFingerprint(Chem.MolFromSmiles(resolved_nodes[j]["smiles"]))
                )
                sim = float(DataStructs.TanimotoSimilarity(fp_i, fp_j)) if (fp_i and fp_j) else 0.0
            else:
                sim = 0.0
            tanimoto_lookup[(i, j)] = sim
            tanimoto_lookup[(j, i)] = sim

    pair_list = list(combinations(range(len(resolved_nodes)), 2))
    za = torch.stack([node_embs[i] for i, _ in pair_list], dim=0)
    zb = torch.stack([node_embs[j] for _, j in pair_list], dim=0)

    extra_rows = []
    for i, j in pair_list:
        sim_ab = tanimoto_lookup[(i, j)]
        mw_a, mw_b = node_max_warm[i], node_max_warm[j]
        t5_a, t5_b = node_top5_warm[i], node_top5_warm[j]
        extra_rows.append(
            [
                sim_ab,
                min(mw_a, mw_b),
                max(mw_a, mw_b),
                min(t5_a, t5_b),
                max(t5_a, t5_b),
            ]
        )
    extra_t = torch.tensor(extra_rows, dtype=torch.float32, device=STATE.device)

    with torch.no_grad():
        out = STATE.decoder(za, zb, extra_feat=extra_t)
        probs = out["prob"].cpu().numpy()
        sev_logits = out["severity_logits"].cpu().numpy()
        sev_probs = torch.softmax(out["severity_logits"], dim=-1).cpu().numpy()
        gates = out["explain_gate"].cpu().numpy()

    interactions = []
    for idx_p, (i, j) in enumerate(pair_list):
        prob = float(probs[idx_p])
        sev_idx = int(sev_logits[idx_p].argmax())
        gate_vec = gates[idx_p]
        top_dims = np.argsort(gate_vec)[::-1][: req.top_k_explain]
        interactions.append(
            {
                "drug_a": resolved_nodes[i],
                "drug_b": resolved_nodes[j],
                "probability": round(prob, 4),
                "alert": bool(prob >= req.threshold),
                "threshold_used": req.threshold,
                "tanimoto_similarity": round(tanimoto_lookup[(i, j)], 4),
                "severity": {
                    "predicted_class": sev_idx,
                    "label": SEV_LABELS[sev_idx],
                    "probabilities": [round(float(x), 4) for x in sev_probs[idx_p]],
                    "exploratory": True,
                },
                "explanation": {
                    "method": "decoder_explain_gate_and_tanimoto",
                    "mean_gate_activation": round(float(gate_vec.mean()), 4),
                    "top_embedding_dims": [
                        {"dim": int(d), "gate_weight": round(float(gate_vec[d]), 4)}
                        for d in top_dims
                    ],
                },
            }
        )

    interactions.sort(key=lambda r: r["probability"], reverse=True)
    return {
        "threshold": req.threshold,
        "regimen_size": len(resolved_nodes),
        "total_pairs_evaluated": len(interactions),
        "alerts_triggered": sum(1 for r in interactions if r["alert"]),
        "drugs": resolved_nodes,
        "interactions": interactions,
        "disclaimer": "Experimental research decision-support output (TRL 3-4); severity estimates are exploratory.",
    }

# The workspace router is registered last so it can reuse the screening path above.
from api.v1 import build_router  # noqa: E402

app.include_router(build_router(), prefix="/api/v1")
