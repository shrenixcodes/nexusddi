"""Convert the external DrugBank DDI tables into the cross-DB CSV schema.

Inputs (supplied by the user):
  * drug_smiles.csv : columns drug_id, smiles
  * ddis.csv        : columns d1, d2, type, Neg samples

Output:
  * data/external_ddi.csv : columns smiles_a, smiles_b, label

Construction rules (no labels invented):
  * Every row of ddis.csv is a known positive DDI (including type == 0).
    Duplicate unordered pairs across interaction types are collapsed to label 1.
  * The "Neg samples" column stores a pre-generated negative sample encoded as
    "<drug_id>$h" (head corrupted -> (neg_id, d2)) or "<drug_id>$t"
    (tail corrupted -> (d1, neg_id)).  Self-pairs and any negative candidate
    whose unordered pair is also a known positive are dropped.
  * SMILES are RDKit-canonicalized and pairs are stored in canonical
    lexicographic order so (a, b) and (b, a) are one row.

Usage:
  .venv-1\\Scripts\\python.exe scripts\\build_external_ddi_csv.py \
      --drug-smiles ".venv-2\\Lib\\site-packages\\numpy\\random\\tests\\data\\drug_smiles.csv" \
      --ddis ".venv-2\\Lib\\site-packages\\numpy\\random\\tests\\data\\ddis.csv" \
      --output data\\external_ddi.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRUG_SMILES = (
    ROOT / ".venv-2" / "Lib" / "site-packages" / "numpy" / "random" / "tests"
    / "data" / "drug_smiles.csv"
)
DEFAULT_DDIS = (
    ROOT / ".venv-2" / "Lib" / "site-packages" / "numpy" / "random" / "tests"
    / "data" / "ddis.csv"
)
DEFAULT_OUTPUT = ROOT / "data" / "external_ddi.csv"
DEFAULT_SUMMARY = ROOT / "results" / "sir_review_suite" / "external_dataset_summary.json"


def canonicalize_map(drug_smiles_path: Path):
    df = pd.read_csv(drug_smiles_path)
    for col in ("drug_id", "smiles"):
        if col not in df.columns:
            raise ValueError(f"{drug_smiles_path} missing column {col}")
    df = df.dropna(subset=["drug_id", "smiles"])
    canon = {}
    invalid = []
    for did, smi in zip(df["drug_id"].astype(str), df["smiles"].astype(str)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid.append(did)
            continue
        canon[did] = Chem.MolToSmiles(mol)
    if invalid:
        raise ValueError(f"Invalid SMILES for drug ids: {invalid[:10]}")
    return canon


def pair_key(a_id: str, b_id: str):
    return (a_id, b_id) if a_id <= b_id else (b_id, a_id)


def build_external_csv(drug_smiles_path: Path, ddis_path: Path, output_path: Path):
    canon = canonicalize_map(drug_smiles_path)
    dd = pd.read_csv(ddis_path)
    required = ["d1", "d2", "type", "Neg samples"]
    missing = [c for c in required if c not in dd.columns]
    if missing:
        raise ValueError(f"{ddis_path} missing columns {missing}")

    positives = {}
    unknown_ids = set()
    duplicate_positive_rows = 0
    for d1, d2 in zip(dd["d1"].astype(str), dd["d2"].astype(str)):
        if d1 not in canon or d2 not in canon:
            unknown_ids.update(x for x in (d1, d2) if x not in canon)
            continue
        if d1 == d2:
            continue
        k = pair_key(d1, d2)
        if k in positives:
            duplicate_positive_rows += 1
        positives[k] = 1

    neg_raw = dd["Neg samples"].dropna().astype(str)
    # iterate with aligned d1/d2 for rows that have a negative sample
    negatives = {}
    skipped_self = 0
    skipped_positive_conflict = 0
    skipped_malformed = 0
    for d1, d2, neg in zip(
        dd["d1"].astype(str), dd["d2"].astype(str),
        dd["Neg samples"].fillna("").astype(str),
    ):
        if not neg or "$" not in neg:
            skipped_malformed += 1
            continue
        neg_id, tag = neg.rsplit("$", 1)
        if neg_id not in canon or d1 not in canon or d2 not in canon:
            unknown_ids.update(x for x in (neg_id, d1, d2) if x not in canon)
            skipped_malformed += 1
            continue
        if tag == "h":
            a_id, b_id = neg_id, d2
        elif tag == "t":
            a_id, b_id = d1, neg_id
        else:
            skipped_malformed += 1
            continue
        if a_id == b_id:
            skipped_self += 1
            continue
        k = pair_key(a_id, b_id)
        if k in positives:
            skipped_positive_conflict += 1
            continue
        negatives[k] = 0

    if not negatives:
        raise RuntimeError("No negative samples built from the external dataset.")
    overlap = set(positives) & set(negatives)
    if overlap:
        raise RuntimeError(f"Internal error: {len(overlap)} conflicting labels remain")

    rows = []
    for (a_id, b_id), label in positives.items():
        rows.append((canon[a_id], canon[b_id], 1))
    for (a_id, b_id), label in negatives.items():
        rows.append((canon[a_id], canon[b_id], 0))
    df_out = pd.DataFrame(rows, columns=["smiles_a", "smiles_b", "label"])
    # deterministic order independent of set/dict insertion; canonicalize pair order by SMILES
    a = df_out[["smiles_a", "smiles_b"]].min(axis=1)
    b = df_out[["smiles_a", "smiles_b"]].max(axis=1)
    df_out["smiles_a"] = a
    df_out["smiles_b"] = b
    df_out = df_out[["smiles_a", "smiles_b", "label"]]
    if df_out.duplicated(subset=["smiles_a", "smiles_b"]).any():
        raise RuntimeError("Duplicate smiles pairs after canonical ordering")
    df_out = df_out.sort_values(["label", "smiles_a", "smiles_b"], ascending=[False, True, True]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)

    summary = {
        "source_drug_smiles": str(drug_smiles_path),
        "source_ddis": str(ddis_path),
        "output_csv": str(output_path),
        "n_source_ddi_rows": int(len(dd)),
        "n_drugs_mapped": int(len(canon)),
        "unknown_drug_ids": sorted(unknown_ids),
        "n_positive_rows_source": int(len(dd)),
        "n_positive_unique_pairs": int(len(positives)),
        "n_duplicate_positive_rows_collapsed": int(duplicate_positive_rows),
        "n_negative_source_rows": int(dd["Neg samples"].notna().sum()),
        "n_negative_unique_pairs": int(len(negatives)),
        "skipped_negative_self_pairs": int(skipped_self),
        "skipped_negative_positive_conflicts": int(skipped_positive_conflict),
        "skipped_malformed_negative_rows": int(skipped_malformed),
        "total_pairs_written": int(len(df_out)),
        "positive_ratio": float(df_out["label"].mean()),
        "conversion": (
            "Positives = every ddis.csv row (label=1), collapsed to unique unordered pairs. "
            "Negatives = provided 'Neg samples' rows parsed with $h/$t corruption semantics "
            "(head -> (neg, d2), tail -> (d1, neg)), excluding self-pairs and candidates "
            "colliding with any known positive pair. No synthetic pairs were added."
        ),
    }
    DEFAULT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build data/external_ddi.csv from DrugBank ddis.csv + drug_smiles.csv")
    parser.add_argument("--drug-smiles", type=Path, default=DEFAULT_DRUG_SMILES)
    parser.add_argument("--ddis", type=Path, default=DEFAULT_DDIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build_external_csv(args.drug_smiles, args.ddis, args.output)


if __name__ == "__main__":
    main()
