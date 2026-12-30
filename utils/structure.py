"""RDKit validation and the exact 2,223-d NEXUSDDI chemical feature layer."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

log = logging.getLogger(__name__)

FP4_BITS = 1024
FP6_BITS = 1024
MACCS_BITS = 167
N_DESC = 6
BASE_FEATURE_DIM = FP4_BITS + FP6_BITS + MACCS_BITS + N_DESC  # 2221
FULL_FEATURE_DIM = BASE_FEATURE_DIM + 2  # + max_warm, top5_warm = 2223
DESC_NAMES = ["MolWt", "MolLogP", "TPSA", "HDonors", "HAcceptors", "RotatableBonds"]


def canonicalize_smiles(smiles: Any) -> tuple[str | None, str | None, str | None]:
    """Validate with RDKit sanitization; return (canonical_smiles, inchikey, error)."""
    if smiles is None or (isinstance(smiles, float) and np.isnan(smiles)):
        return None, None, "missing"
    text = str(smiles).strip()
    if not text:
        return None, None, "empty"
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, None, "rdkit_parse_failed"
    try:
        canon = Chem.MolToSmiles(mol, canonical=True)
    except Exception as exc:  # pragma: no cover
        return None, None, f"canonicalize_failed:{exc}"
    try:
        inchikey = Chem.MolToInchiKey(mol)
    except Exception:
        inchikey = None
    return canon, inchikey, None


def _extract_base(
    smiles: str | None,
    gen4: Any,
    gen6: Any,
) -> tuple[np.ndarray, np.ndarray, Any, bool]:
    """Return (fp_maccs[2215], raw_desc[6], morgan_r2_fp, valid)."""
    fp_maccs = np.zeros(FP4_BITS + FP6_BITS + MACCS_BITS, dtype=np.float32)
    raw_desc = np.zeros(N_DESC, dtype=np.float32)
    if not smiles:
        return fp_maccs, raw_desc, None, False
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return fp_maccs, raw_desc, None, False
    try:
        fp4 = gen4.GetFingerprintAsNumPy(mol).astype(np.float32)
        fp6 = gen6.GetFingerprintAsNumPy(mol).astype(np.float32)
        maccs = MACCSkeys.GenMACCSKeys(mol)
        maccs_arr = np.zeros(MACCS_BITS, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs, maccs_arr)
        maccs_arr = maccs_arr[:MACCS_BITS]
        offset = 0
        fp_maccs[offset : offset + FP4_BITS] = fp4
        offset += FP4_BITS
        fp_maccs[offset : offset + FP6_BITS] = fp6
        offset += FP6_BITS
        fp_maccs[offset : offset + MACCS_BITS] = maccs_arr
        raw_desc[:] = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
        ]
        return fp_maccs, raw_desc, gen4.GetFingerprint(mol), True
    except Exception as exc:  # pragma: no cover
        log.warning("feature_extract_failed smiles=%r err=%s", str(smiles)[:80], exc)
        return fp_maccs, raw_desc, None, False


def compute_feature_bundle(
    smiles_list: Sequence[str | None],
    *,
    warm_reference_smiles: Sequence[str] | None = None,
    warm_indices: Sequence[int] | None = None,
    desc_stats: tuple[np.ndarray, np.ndarray] | None = None,
    compute_tanimoto: bool = True,
) -> dict[str, Any]:
    """Compute the 2,223-d feature layer with explicit missing-modality flags.

    Base 2,221 dims = Morgan r=2 (1024) + Morgan r=3 (1024) + MACCS (167) + 6
    standardized RDKit descriptors.  The final two dims are max/top-5 Tanimoto
    similarity to warm reference fingerprints.  Invalid/missing SMILES are
    *not* fabricated: their rows stay zero and ``has_smiles`` is False; the
    caller routes them through the learned missing-modality token instead.
    """
    n = len(smiles_list)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP4_BITS)
    gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP6_BITS)

    fp_maccs_all = np.zeros((n, FP4_BITS + FP6_BITS + MACCS_BITS), dtype=np.float32)
    raw_desc_all = np.zeros((n, N_DESC), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)
    rd_fps: list[Any] = [None] * n

    for i, smi in enumerate(smiles_list):
        fpm, rd, rfp, ok = _extract_base(smi, gen4, gen6)
        fp_maccs_all[i] = fpm
        raw_desc_all[i] = rd
        valid_mask[i] = ok
        if ok:
            rd_fps[i] = rfp

    if desc_stats is not None:
        mean, std = desc_stats
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
    elif valid_mask.any():
        mean = raw_desc_all[valid_mask].mean(axis=0).astype(np.float32)
        std_raw = raw_desc_all[valid_mask].std(axis=0).astype(np.float32)
        std = np.where(std_raw < 1e-6, 1.0, std_raw).astype(np.float32)
    else:
        mean = np.zeros(N_DESC, dtype=np.float32)
        std = np.ones(N_DESC, dtype=np.float32)

    norm_desc = np.where(
        valid_mask[:, None],
        (raw_desc_all - mean[None, :]) / std[None, :],
        0.0,
    )
    norm_desc = np.clip(norm_desc, -5.0, 5.0).astype(np.float32)
    base_features = np.concatenate([fp_maccs_all, norm_desc], axis=1).astype(np.float32)

    # Tanimoto matrix (pairwise Morgan-r2).  Missing molecules have zero similarity.
    tanimoto = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(tanimoto, 1.0)
    valid_idx = np.where(valid_mask)[0]
    valid_fp_list = [rd_fps[i] for i in valid_idx]
    if compute_tanimoto and len(valid_idx) > 0:
        for pos, i in enumerate(valid_idx):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(rd_fps[i], valid_fp_list), dtype=np.float32)
            tanimoto[i, valid_idx] = sims

    # Warm-reference similarity statistics (final 2 dims)
    max_warm = np.zeros(n, dtype=np.float32)
    top5_warm = np.zeros(n, dtype=np.float32)
    warm_ref_fps: list[Any] = []
    if warm_indices is not None:
        for idx in warm_indices:
            idx = int(idx)
            if 0 <= idx < n and valid_mask[idx]:
                warm_ref_fps.append(rd_fps[idx])
    elif warm_reference_smiles:
        for smi in warm_reference_smiles:
            _, _, rfp, ok = _extract_base(smi, gen4, gen6)
            if ok:
                warm_ref_fps.append(rfp)

    if warm_ref_fps and len(valid_idx) > 0:
        for i in valid_idx:
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(rd_fps[i], warm_ref_fps), dtype=np.float32)
            if len(sims) > 0:
                max_warm[i] = float(sims.max())
                k = min(5, len(sims))
                top5_warm[i] = float(np.sort(sims)[-k:].mean())
    elif len(valid_idx) > 0 and warm_indices is None and warm_reference_smiles is None:
        # Default reference = every valid structure in this batch
        for i in valid_idx:
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(rd_fps[i], valid_fp_list), dtype=np.float32)
            max_warm[i] = float(sims.max())
            k = min(5, len(sims))
            top5_warm[i] = float(np.sort(sims)[-k:].mean())

    full_features = np.concatenate(
        [base_features, max_warm[:, None], top5_warm[:, None]], axis=1
    ).astype(np.float32)

    return {
        "base_features": base_features,
        "features": full_features,
        "has_smiles": valid_mask,
        "tanimoto": tanimoto,
        "max_warm": max_warm,
        "top5_warm": top5_warm,
        "desc_mean": mean,
        "desc_std": std,
        "n_valid": int(valid_mask.sum()),
        "n_missing": int((~valid_mask).sum()),
        "feature_dim": int(full_features.shape[1]),
    }


def dummy_missing_graph():
    """A valid tiny graph used as a placeholder when routing missing modalities.

    Its representation is *discarded* by ``MolGATEncoder`` once the
    ``has_structure`` mask is False and replaced by the learned missing token.
    """
    from torch_geometric.data import Data
    import torch

    x = torch.zeros((1, 23), dtype=torch.float32)
    x[0, 0] = 1.0  # one-hot atomic number placeholder
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.zeros((0, 6), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
