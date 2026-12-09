"""Build processed tensors from data/raw.

Run:
    python -m utils.build_dataset

Outputs (data/processed/):
    smiles_map.json  STITCH id -> SMILES (cached PubChem lookups)
    drug_graphs.pt   {drug_idx: PyG Data}
    kg.pt            edge_index, edge_type, node counts, relation names
    pairs.pt         positive/negative pairs, effect counts, cold-start split
"""

import json
import time
from pathlib import Path

import pandas as pd
import pubchempy as pcp
import torch

from utils.data_loader import cold_start_split, sample_negatives
from utils.rdkit_parser import smiles_to_graph


RAW = Path("data/raw")
OUT = Path("data/processed")

COMBO = RAW / "ChChSe-Decagon_polypharmacy.csv.gz"
TARGETS = RAW / "ChG-TargetDecagon_targets.csv.gz"
PPI = RAW / "ppi.csv.gz"  # optional


def stitch_to_cid(s: str) -> int:
    return int(s.strip().upper().replace("CID", "")) % 100_000_000


def fetch_smiles(stitch_ids, cache_path: Path) -> dict:
    cache = (
        json.loads(cache_path.read_text())
        if cache_path.exists()
        else {}
    )

    # Normalize cached drug IDs, not the SMILES values.
    cache = {
        str(key).strip().lower(): value
        for key, value in cache.items()
    }

    todo = [s for s in stitch_ids if s not in cache]
    print(f"SMILES: {len(cache)} cached, {len(todo)} to fetch")

    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        cids = [stitch_to_cid(s) for s in chunk]

        try:
            props = pcp.get_properties(
                ["IsomericSMILES", "CanonicalSMILES"],
                cids,
                "cid",
            )
        except Exception as e:
            # Preserve progress so a later run can resume.
            print("PubChem error:", e)
            break

        by_cid = {p["CID"]: p for p in props}

        for s, cid in zip(chunk, cids):
            prop = by_cid.get(cid, {})
            smi = (
                prop.get("IsomericSMILES")
                or prop.get("SMILES")
                or prop.get("CanonicalSMILES")
                or prop.get("ConnectivitySMILES")
            )

            if smi:
                cache[s] = smi

        cache_path.write_text(json.dumps(cache))
        time.sleep(0.3)

    # Persist normalized keys even if no lookups were needed.
    cache_path.write_text(json.dumps(cache))
    return cache


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # Load combination data.
    combo = pd.read_csv(COMBO, dtype=str)
    combo = combo.rename(
        columns=dict(
            zip(combo.columns[:3], ["d1", "d2", "effect"])
        )
    )[["d1", "d2", "effect"]].copy()

    combo = combo.dropna(subset=["d1", "d2"]).copy()

    # Normalize drug IDs before building drug_idx.
    combo["d1"] = combo["d1"].str.strip().str.lower()
    combo["d2"] = combo["d2"].str.strip().str.lower()

    drugs = sorted(set(combo["d1"]) | set(combo["d2"]))

    print(f"{len(drugs)} drugs, {len(combo):,} pair-effect rows")

    # 1) SMILES -> molecular graphs.
    smiles = fetch_smiles(drugs, OUT / "smiles_map.json")

    graphs, keep = {}, []

    for s in drugs:
        if s in smiles:
            try:
                graphs[s] = smiles_to_graph(smiles[s])
                keep.append(s)
            except ValueError:
                pass

    print(
        f"{len(keep)}/{len(drugs)} drugs have valid molecular graphs"
    )

    drug_idx = {s: i for i, s in enumerate(keep)}

    torch.save(
        {
            drug_idx[s]: graph
            for s, graph in graphs.items()
        },
        OUT / "drug_graphs.pt",
    )

    # 2) Positive pairs (undirected, deduped), effect counts,
    #    negative samples, and cold-start split.
    combo = combo[
        combo["d1"].isin(drug_idx)
        & combo["d2"].isin(drug_idx)
    ].copy()

    combo["a"] = combo["d1"].map(drug_idx)
    combo["b"] = combo["d2"].map(drug_idx)

    combo[["a", "b"]] = combo[["a", "b"]].apply(
        sorted,
        axis=1,
        result_type="expand",
    )

    counts = combo.groupby(["a", "b"])["effect"].nunique()

    pos = set(counts.index.tolist())
    neg = sample_negatives(
        pos,
        list(drug_idx.values()),
        ratio=1,
    )

    train_drugs, cold_drugs = cold_start_split(drug_idx.values())

    torch.save(
        {
            "pos": sorted(pos),
            "neg": neg,
            "effect_count": {
                key: int(value)
                for key, value in counts.items()
            },
            "train_drugs": sorted(train_drugs),
            "cold_drugs": sorted(cold_drugs),
            "drug_ids": keep,
        },
        OUT / "pairs.pt",
    )

    print(
        f"{len(pos):,} positive pairs, "
        f"{len(neg):,} negatives, "
        f"{len(cold_drugs)} cold-start drugs"
    )

    # 3) Knowledge graph: drug-target (+ optional PPI).
    # The targets file is comma-separated.
    # Skip the '# Drug...' header/comment lines.
    tg = pd.read_csv(
        TARGETS,
        compression="gzip",
        sep=",",
        comment="#",
        header=None,
        usecols=[0, 1],
        names=["drug", "gene"],
        dtype=str,
    )

    tg = tg.dropna(subset=["drug", "gene"]).copy()

    tg["drug"] = tg["drug"].str.strip().str.lower()
    tg["gene"] = tg["gene"].str.strip()

    matched = tg["drug"].isin(drug_idx)

    print(
        f"Drug-target matching: "
        f"{int(matched.sum()):,}/{len(tg):,} rows; "
        f"{tg.loc[matched, 'drug'].nunique()}/{len(drug_idx)} drugs"
    )

    if not matched.any():
        raise ValueError(
            "No target-table drug IDs match drug_idx after normalization. "
            f"Combination examples: {list(drug_idx)[:5]}; "
            f"Target examples: {tg['drug'].head(5).tolist()}."
        )

    # Only drugs with retained molecular graphs get target edges.
    tg = tg.loc[matched].copy()

    genes = set(tg["gene"])

    # Optional protein-protein interaction layer.
    ppi = None

    if PPI.exists():
        ppi = pd.read_csv(PPI, dtype=str)

        ppi = ppi.rename(
            columns=dict(zip(ppi.columns[:2], ["g1", "g2"]))
        )[["g1", "g2"]].copy()

        ppi = ppi.dropna(subset=["g1", "g2"]).copy()
        ppi["g1"] = ppi["g1"].str.strip()
        ppi["g2"] = ppi["g2"].str.strip()

        genes |= set(ppi["g1"]) | set(ppi["g2"])

    # Gene node indices follow the drug node indices.
    gene_idx = {
        gene: len(drug_idx) + i
        for i, gene in enumerate(sorted(genes))
    }

    src, dst, rel = [], [], []

    # Direct dictionary lookups produce integer node indices.
    for drug, gene in tg[["drug", "gene"]].itertuples(
        index=False,
        name=None,
    ):
        d = drug_idx[drug]
        g = gene_idx[gene]

        src.extend([d, g])
        dst.extend([g, d])
        rel.extend([0, 1])  # 0: targets, 1: targeted_by

    if ppi is not None:
        for gene_a, gene_b in ppi[["g1", "g2"]].itertuples(
            index=False,
            name=None,
        ):
            a = gene_idx[gene_a]
            b = gene_idx[gene_b]

            src.extend([a, b])
            dst.extend([b, a])
            rel.extend([2, 2])  # 2: ppi (symmetric)

    torch.save(
        {
            "edge_index": torch.tensor(
                [src, dst],
                dtype=torch.long,
            ),
            "edge_type": torch.tensor(
                rel,
                dtype=torch.long,
            ),
            "num_nodes": len(drug_idx) + len(gene_idx),
            "num_drugs": len(drug_idx),
            "num_relations": 3,
            "relations": ["targets", "targeted_by", "ppi"],
        },
        OUT / "kg.pt",
    )

    print(
        f"KG: {len(drug_idx)} drugs + {len(gene_idx)} genes, "
        f"{len(src):,} directed edges"
    )


if __name__ == "__main__":
    main()