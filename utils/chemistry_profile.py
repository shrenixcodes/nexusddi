"""Pure RDKit chemistry profiling, 2D motif SVGs, and 3D conformer utilities.

Provides Streamlit-free helpers shared by the workspace API routes to inspect
functional groups, Brenk/PAINS structural alerts, physicochemical descriptors,
shared Morgan radius-2 substructure motifs, 2D SVG depictions, and 3D ETKDG/MMFF
conformer SDF blocks.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors, rdDepictor, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

    _HAS_RDKIT = True
except ImportError:
    _HAS_RDKIT = False

FUNCTIONAL_GROUP_PATTERNS: list[tuple[str, str]] = [
    ("Carboxylic acid (-COOH)", "[CX3](=O)[OX2H1]"),
    ("Ester (C(=O)O)", "[CX3](=O)[OX2H0][#6]"),
    ("Amide (C(=O)N)", "[CX3](=O)[NX3]"),
    ("Phenol (-OH)", "[OX2H1][c]"),
    ("Alcohol (-OH)", "[OX2H1][CX4]"),
    ("Primary/sec. amine", "[NX3;H2,H1;!$(NC=O)]"),
    ("Tertiary amine", "[NX3;H0;!$(NC=O);!$([N+])]"),
    ("Quaternary ammonium (N+)", "[NX4+]"),
    ("Sulfonamide (-SO2N-)", "[SX4](=O)(=O)[NX3]"),
    ("Aromatic ring", "a"),
    ("Halogen (F/Cl/Br/I)", "[F,Cl,Br,I]"),
]

HIGHLIGHT_COLOR = (0.89, 0.35, 0.45, 0.35)


@lru_cache(maxsize=1)
def _compiled_fg_patterns() -> list[tuple[str, Any]]:
    if not _HAS_RDKIT:
        return []
    compiled: list[tuple[str, Any]] = []
    for label, smarts in FUNCTIONAL_GROUP_PATTERNS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None:
            compiled.append((label, patt))
    return compiled


@lru_cache(maxsize=1)
def _brenk_pains_catalog() -> Any:
    if not _HAS_RDKIT:
        return None
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog(params)


def canonicalize_smiles(smiles: str | None) -> str | None:
    if not _HAS_RDKIT or not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _draw_svg(mol: Any, highlight_atoms: tuple[int, ...] = (), width: int = 340, height: int = 230) -> str:
    depict = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(depict)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    if highlight_atoms:
        colors = {idx: HIGHLIGHT_COLOR for idx in highlight_atoms}
        drawer.DrawMolecule(depict, highlightAtoms=list(highlight_atoms), highlightAtomColors=colors)
    else:
        drawer.DrawMolecule(depict)
    drawer.FinishDrawing()
    raw = drawer.GetDrawingText()
    idx = raw.find("<svg")
    return raw[idx:] if idx != -1 else raw


@lru_cache(maxsize=256)
def mol_to_svg_2d(
    smiles: str, highlight_atoms: tuple[int, ...] = (), width: int = 340, height: int = 230
) -> str | None:
    if not _HAS_RDKIT or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _draw_svg(mol, highlight_atoms=highlight_atoms, width=width, height=height)


@lru_cache(maxsize=256)
def mol_to_3d_molblock(smiles: str) -> str | None:
    if not _HAS_RDKIT or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol_3d = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol_3d, randomSeed=42)
    if status != 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol_3d, params) != 0:
            return None

    try:
        AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=200)
    except Exception:
        pass

    mol_heavy = Chem.RemoveHs(mol_3d)
    return Chem.MolToMolBlock(mol_heavy)


@lru_cache(maxsize=256)
def profile_smiles(smiles: str) -> dict[str, Any]:
    """Extract formula, descriptors, functional groups, Brenk/PAINS alerts, 2D SVG, and 3D SDF."""
    if not _HAS_RDKIT or not smiles:
        return {"valid": False}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False}

    canon = Chem.MolToSmiles(mol, canonical=True)
    single_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE)
    double_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE)
    triple_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE)
    arom_b = sum(1 for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.AROMATIC)

    groups = [label for label, patt in _compiled_fg_patterns() if mol.HasSubstructMatch(patt)]

    alerts: list[str] = []
    catalog = _brenk_pains_catalog()
    if catalog is not None:
        for entry in catalog.GetMatches(mol):
            desc = entry.GetDescription()
            if desc and desc not in alerts:
                alerts.append(desc)

    descriptors = {
        "MolWt": round(float(Descriptors.MolWt(mol)), 2),
        "MolLogP": round(float(Descriptors.MolLogP(mol)), 2),
        "TPSA": round(float(Descriptors.TPSA(mol)), 2),
        "HDonors": int(Descriptors.NumHDonors(mol)),
        "HAcceptors": int(Descriptors.NumHAcceptors(mol)),
        "RotatableBonds": int(Descriptors.NumRotatableBonds(mol)),
    }

    return {
        "valid": True,
        "canonical_smiles": canon,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "bonds": {
            "total": int(mol.GetNumBonds()),
            "single": single_b,
            "double": double_b,
            "triple": triple_b,
            "aromatic": arom_b,
        },
        "bond_summary": (
            f"{mol.GetNumHeavyAtoms()} heavy atoms, {mol.GetNumBonds()} bonds "
            f"(single:{single_b}, double:{double_b}, triple:{triple_b}, aromatic:{arom_b})"
        ),
        "functional_groups": groups,
        "brenk_pains_alerts": alerts,
        "descriptors": descriptors,
        "svg_2d": mol_to_svg_2d(canon),
        "molblock_3d": mol_to_3d_molblock(canon),
    }


def _collect_atoms_for_bits(mol: Any, bit_map: dict[Any, Any], shared_bits: set[Any]) -> list[int]:
    idxs: set[int] = set()
    for b_id in shared_bits:
        for center_atom, radius in bit_map.get(b_id, []):
            env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center_atom)
            idxs.add(int(center_atom))
            for b_idx in env:
                bond = mol.GetBondWithIdx(b_idx)
                idxs.add(int(bond.GetBeginAtomIdx()))
                idxs.add(int(bond.GetEndAtomIdx()))
    return sorted(idxs)


def compare_pair_structures(smiles_a: str | None, smiles_b: str | None) -> dict[str, Any]:
    """Compare two molecules via Morgan r=2 shared substructures, 2D SVGs, and Tanimoto."""
    mol_a = Chem.MolFromSmiles(smiles_a) if (_HAS_RDKIT and smiles_a) else None
    mol_b = Chem.MolFromSmiles(smiles_b) if (_HAS_RDKIT and smiles_b) else None
    if mol_a is None or mol_b is None:
        return {
            "shared_r2_bits": 0,
            "tanimoto_similarity": None,
            "highlight_atoms_a": [],
            "highlight_atoms_b": [],
            "svg_2d_a": mol_to_svg_2d(smiles_a) if mol_a is not None and smiles_a else None,
            "svg_2d_b": mol_to_svg_2d(smiles_b) if mol_b is not None and smiles_b else None,
        }

    gen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ao_a = rdFingerprintGenerator.AdditionalOutput()
    ao_b = rdFingerprintGenerator.AdditionalOutput()
    ao_a.CollectBitInfoMap()
    ao_b.CollectBitInfoMap()
    fp_a = gen2.GetFingerprint(mol_a, additionalOutput=ao_a)
    fp_b = gen2.GetFingerprint(mol_b, additionalOutput=ao_b)

    map_a = ao_a.GetBitInfoMap()
    map_b = ao_b.GetBitInfoMap()
    shared_bits = set(map_a.keys()) & set(map_b.keys())
    atoms_a = tuple(_collect_atoms_for_bits(mol_a, map_a, shared_bits))
    atoms_b = tuple(_collect_atoms_for_bits(mol_b, map_b, shared_bits))
    canon_a = Chem.MolToSmiles(mol_a, canonical=True)
    canon_b = Chem.MolToSmiles(mol_b, canonical=True)

    return {
        "shared_r2_bits": len(shared_bits),
        "tanimoto_similarity": round(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)), 4),
        "highlight_atoms_a": list(atoms_a),
        "highlight_atoms_b": list(atoms_b),
        "svg_2d_a": mol_to_svg_2d(canon_a, highlight_atoms=atoms_a),
        "svg_2d_b": mol_to_svg_2d(canon_b, highlight_atoms=atoms_b),
    }
