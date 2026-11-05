"""SMILES -> PyG molecular graph."""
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
