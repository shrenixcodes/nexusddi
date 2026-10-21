"""Compute RDKit molecular fingerprints for resolved drug structures.

Each drug's InChI (from UniChem) is parsed into an RDKit Mol and encoded as
a Morgan (ECFP-like) fingerprint. This is a defensible, well-established
molecular feature; it is not a biological activity measurement, and carries
no information about pharmacodynamics or metabolism on its own.
"""

from __future__ import annotations

import json

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from preprocessing.config import DataConfig

RDLogger.DisableLog("rdApp.*")

FINGERPRINT_BITS = 256
FINGERPRINT_RADIUS = 2


def _fingerprint(inchi: str) -> np.ndarray | None:
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS
    )
    bits = generator.GetFingerprint(mol)
    arr = np.zeros((FINGERPRINT_BITS,), dtype=np.float32)
    for bit in bits.GetOnBits():
        arr[bit] = 1.0
    return arr


def featurize(cfg: DataConfig, structures_path, force: bool = False):
    cfg.ensure_dirs()
    out_path = cfg.processed_dir / "drug_features.npz"
    id_map_path = cfg.processed_dir / "drug_id_index.json"

    if out_path.exists() and id_map_path.exists() and not force:
        print(f"[featurize] already present at {out_path}, skipping (use force=True to redo)")
        return out_path

    structures = json.loads(structures_path.read_text(encoding="utf-8"))

    drug_ids: list[str] = []
    features: list[np.ndarray] = []
    failed = 0
    for drugbank_id, record in structures.items():
        fp = _fingerprint(record["inchi"])
        if fp is None:
            failed += 1
            continue
        drug_ids.append(drugbank_id)
        features.append(fp)

    feature_matrix = np.stack(features, axis=0) if features else np.zeros((0, FINGERPRINT_BITS))
    np.savez_compressed(out_path, features=feature_matrix)

    id_index = {drugbank_id: idx for idx, drugbank_id in enumerate(drug_ids)}
    id_map_path.write_text(json.dumps(id_index, indent=2), encoding="utf-8")

    print(f"[featurize] featurized {len(drug_ids)} drugs "
          f"({failed} failed RDKit parsing) -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    cfg = DataConfig.load()
    structures_path = cfg.raw_dir / "structures.json"
    if not structures_path.exists():
        raise SystemExit("Run preprocessing/resolve_structures.py first.")
    featurize(cfg, structures_path, force=force)
