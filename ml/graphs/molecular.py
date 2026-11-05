"""RDKit atom/bond graphs with an optional PyTorch Geometric representation."""
from __future__ import annotations

import numpy as np
import torch

try:  # PyG is deliberately optional for preprocessing and baseline users.
    from torch_geometric.data import Data
except ImportError:  # pragma: no cover - depends on environment
    Data = None

from rdkit import Chem
from rdkit.Chem import AllChem


def _atom_features(atom: Chem.Atom) -> list[float]:
    return [
        float(atom.GetAtomicNum()), float(atom.GetDegree()), float(atom.GetFormalCharge()),
        float(atom.GetTotalNumHs()), float(atom.GetIsAromatic()), float(atom.GetMass()),
    ]


def mol_to_graph(smiles: str, *, as_pyg: bool = True):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    x = torch.tensor([_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    edges: list[tuple[int, int]] = []
    edge_attr: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = [float(bond.GetBondTypeAsDouble()), float(bond.GetIsAromatic())]
        edges.extend(((i, j), (j, i)))
        edge_attr.extend((features, features))
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    bond_attr = torch.tensor(edge_attr, dtype=torch.float32) if edge_attr else torch.empty((0, 2), dtype=torch.float32)
    if as_pyg:
        if Data is None:
            raise ImportError("PyTorch Geometric is required for as_pyg=True")
        return Data(x=x, edge_index=edge_index, edge_attr=bond_attr, smiles=smiles)
    return {"x": x, "edge_index": edge_index, "edge_attr": bond_attr, "smiles": smiles}


def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    return np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits), dtype=np.float32)
