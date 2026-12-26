#!/usr/bin/env python3
"""Scaffold the NexusDDI workspace INTO the current folder.

    cd NEXUSDDI            # your existing empty project folder
    python setup_nexusddi.py
"""
from pathlib import Path

ROOT = Path(".")

FILES = {
    "data/raw/.gitkeep": "",
    "data/processed/.gitkeep": "",
    "models/__init__.py": "",
    "utils/__init__.py": "",
    ".gitignore": """__pycache__/
*.pyc
.venv/
.env
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep
*.pt
*.ckpt
.ipynb_checkpoints/
""",
    "requirements.txt": """# Install PyTorch FIRST (pick the right build at https://pytorch.org/get-started/locally/),
# then PyG, then the rest:  pip install -r requirements.txt
torch>=2.2
torch-geometric>=2.5
rdkit>=2023.9
pubchempy>=1.0.4
chembl-webresource-client>=0.10.9
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
tqdm
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.5
streamlit>=1.33
plotly>=5.20
matplotlib>=3.8
requests
""",
    "README.md": """# NexusDDI

Multi-modal Clinical Decision Support System for polypharmacy risk forecasting.

## Architecture
- `models/gat_encoder.py`  - 3-layer GAT over molecular graphs (G_mol)
- `models/rgcn_encoder.py` - 2-layer RGCN (basis decomposition) over the knowledge graph (G_kg)
- `models/pair_decoder.py` - tri-head decoder: probability / severity / explainability
- `utils/rdkit_parser.py`  - SMILES -> PyG `Data`
- `utils/data_loader.py`   - datasets, negative sampling, cold-start splits
- `api/main.py`            - FastAPI inference service
- `app/dashboard.py`       - Streamlit clinician UI

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install torch                # choose build for your CUDA/CPU
pip install -r requirements.txt
```

## Run
```bash
uvicorn api.main:app --reload --port 8000
streamlit run app/dashboard.py
```
""",
    "utils/rdkit_parser.py": '''"""SMILES -> PyG molecular graph."""
from __future__ import annotations

import torch
from rdkit import Chem
from torch_geometric.data import Data

# Minimal featurization; extend in Phase 2 (hybridization, aromaticity, chirality, etc.)
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C N O F P S Cl Br I
BOND_TYPES = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}


def _one_hot(value, choices):
    vec = [0] * (len(choices) + 1)  # last slot = "other"
    vec[choices.index(value) if value in choices else -1] = 1
    return vec


def atom_features(atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_LIST)
        + _one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
        + _one_hot(atom.GetFormalCharge(), [-1, 0, 1])
        + [int(atom.GetIsAromatic()), int(atom.IsInRing())]
    )


def bond_features(bond) -> list[float]:
    onehot = [0] * 4
    onehot[BOND_TYPES.get(bond.GetBondType(), 0)] = 1
    return onehot + [int(bond.GetIsConjugated()), int(bond.IsInRing())]


def smiles_to_graph(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    src, dst, attrs = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        attrs += [f, f]

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(attrs, dtype=torch.float)
    else:  # single-atom molecules
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 6), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


if __name__ == "__main__":
    g = smiles_to_graph("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    print(g)
''',
    "models/gat_encoder.py": '''"""3-layer GAT encoder for molecular graphs (G_mol)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class MolGATEncoder(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden: int = 128,
                 heads: int = 4, out_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=edge_dim)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=heads, edge_dim=edge_dim)
        self.conv3 = GATv2Conv(hidden * heads, hidden, heads=1, edge_dim=edge_dim)
        self.proj = nn.Linear(hidden * 2, out_dim)  # mean || max pooling

    def forward(self, x, edge_index, edge_attr, batch, return_attention=False):
        attn = None
        x = F.elu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, self.training)
        x = F.elu(self.conv2(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, self.training)
        if return_attention:
            x, attn = self.conv3(x, edge_index, edge_attr, return_attention_weights=True)
        else:
            x = self.conv3(x, edge_index, edge_attr)
        x = F.elu(x)
        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
        out = self.proj(g)
        return (out, attn) if return_attention else out
''',
    "models/rgcn_encoder.py": '''"""2-layer RGCN with basis decomposition over the biomedical KG (G_kg)."""
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class KGRGCNEncoder(nn.Module):
    def __init__(self, num_nodes: int, num_relations: int, hidden: int = 128,
                 out_dim: int = 256, num_bases: int = 30, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, hidden)
        self.conv1 = RGCNConv(hidden, hidden, num_relations, num_bases=num_bases)
        self.conv2 = RGCNConv(hidden, out_dim, num_relations, num_bases=num_bases)
        self.dropout = dropout

    def forward(self, edge_index, edge_type):
        x = self.emb.weight
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, self.training)
        return self.conv2(x, edge_index, edge_type)  # [num_nodes, out_dim]
''',
    "models/pair_decoder.py": '''"""Tri-head pair decoder: probability, severity, explainability."""
import torch
import torch.nn as nn


class PairDecoder(nn.Module):
    def __init__(self, drug_dim: int = 512, hidden: int = 256, num_severity: int = 3):
        super().__init__()
        # Symmetric pair representation: (a+b, a*b, |a-b|) so f(a,b) == f(b,a)
        pair_dim = drug_dim * 3
        self.trunk = nn.Sequential(
            nn.Linear(pair_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.prob_head = nn.Linear(hidden, 1)              # P(interaction)
        self.severity_head = nn.Linear(hidden, num_severity)
        self.explain_head = nn.Linear(hidden, drug_dim)    # feature-gate for attribution

    def forward(self, za: torch.Tensor, zb: torch.Tensor):
        h = self.trunk(torch.cat([za + zb, za * zb, (za - zb).abs()], dim=-1))
        return {
            "prob": torch.sigmoid(self.prob_head(h)).squeeze(-1),
            "severity_logits": self.severity_head(h),
            "explain_gate": torch.sigmoid(self.explain_head(h)),
        }
''',
    "utils/data_loader.py": '''"""Datasets, negative sampling, cold-start splits. (Phase 2 - stubs)"""
import random
from typing import Iterable


def sample_negatives(pos_pairs: set, drug_ids: list, ratio: int = 1, seed: int = 0):
    """Uniform negative sampling over unseen drug pairs."""
    rng = random.Random(seed)
    negs = set()
    target = len(pos_pairs) * ratio
    while len(negs) < target:
        a, b = rng.sample(drug_ids, 2)
        pair = (min(a, b), max(a, b))
        if pair not in pos_pairs:
            negs.add(pair)
    return list(negs)


def cold_start_split(drug_ids: Iterable, holdout_frac: float = 0.15, seed: int = 0):
    """Hold out whole drugs: test pairs contain >=1 drug never seen in training."""
    drugs = sorted(drug_ids)
    random.Random(seed).shuffle(drugs)
    k = int(len(drugs) * holdout_frac)
    return set(drugs[k:]), set(drugs[:k])  # (train_drugs, cold_drugs)
''',
    "api/main.py": '''"""FastAPI inference service."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="NexusDDI API", version="0.1.0")


class PredictRequest(BaseModel):
    smiles: list[str] = Field(..., min_length=2, description="N >= 2 drug SMILES")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(req: PredictRequest):
    # TODO: load checkpoint, build graphs, run all pairwise inference
    return {"n_drugs": len(req.smiles), "pairs": [], "note": "model not wired yet"}
''',
    "app/dashboard.py": '''"""Streamlit clinician dashboard."""
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="NexusDDI", layout="wide")
st.title("NexusDDI - Polypharmacy Risk Forecasting")

raw = st.text_area("Enter one SMILES per line (at least 2 drugs)", height=150)
if st.button("Assess risk"):
    smiles = [s.strip() for s in raw.splitlines() if s.strip()]
    if len(smiles) < 2:
        st.warning("Provide at least two drugs.")
    else:
        try:
            r = requests.post(f"{API_URL}/predict", json={"smiles": smiles}, timeout=30)
            st.json(r.json())
        except requests.RequestException as e:
            st.error(f"API unreachable: {e}")
''',
}


def main():
    for rel, content in FILES.items():
        path = ROOT / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            print(f"skip   {path} (exists)")
            continue
        path.write_text(content, encoding="utf-8")
        print(f"create {path}")
    print("\nDone. Next: python -m venv .venv, activate it, install torch, then pip install -r requirements.txt")


if __name__ == "__main__":
    main()