r"""Verify the NexusDDI data pipeline end to end.

Run from the repository root with the project venv:

    .\.venv\Scripts\python.exe scripts\verify_pipeline.py

Exit code 0 = every check passed, 1 = at least one check failed.
This script is read-only: it never overwrites data/processed/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

# Make the repository root importable so `models` / `utils` resolve no matter
# where this script is launched from.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# Raw inputs produced by `python -m utils.download_data`
RAW_FILES = [
    "ChChSe-Decagon_polypharmacy.csv.gz",
    "ChG-TargetDecagon_targets.csv.gz",
]
# Processed artifacts produced by `python -m utils.build_dataset`
PROC_FILES = ["smiles_map.json", "drug_graphs.pt", "kg.pt", "pairs.pt"]

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"  ({detail})" if detail else ""))


def main() -> int:
    print("=" * 70)
    print("NexusDDI pipeline verification")
    print("=" * 70)

    # --- Stage 1: raw data -------------------------------------------------
    print("\nStage 1 - raw inputs (python -m utils.download_data)")
    for name in RAW_FILES:
        path = RAW / name
        ok = path.exists() and path.stat().st_size > 0
        size = f"{path.stat().st_size / 1e6:.1f} MB" if path.exists() else "missing"
        check(ok, f"raw/{name}", size)
    # PPI is optional: report it without failing the run.
    ppi = RAW / "ppi.csv.gz"
    if ppi.exists():
        print(f"[INFO] raw/ppi.csv.gz present ({ppi.stat().st_size / 1e6:.1f} MB) - PPI edges included")
    else:
        print("[INFO] raw/ppi.csv.gz absent - KG runs without PPI edges (optional)")

    # --- Stage 2: processed artifacts -------------------------------------
    print("\nStage 2 - processed artifacts (python -m utils.build_dataset)")
    for name in PROC_FILES:
        path = PROC / name
        check(path.exists(), f"processed/{name}", "missing" if not path.exists() else "")

    if not all((PROC / n).exists() for n in PROC_FILES):
        return report()

    smiles = json.loads((PROC / "smiles_map.json").read_text(encoding="utf-8"))
    check(len(smiles) > 0, "smiles_map.json parses", f"{len(smiles)} entries")

    graphs = torch.load(PROC / "drug_graphs.pt", weights_only=False)
    check(len(graphs) > 0, "drug_graphs.pt loads", f"{len(graphs)} molecular graphs")

    kg = torch.load(PROC / "kg.pt", weights_only=False)
    kg_keys = {"edge_index", "edge_type", "num_nodes", "num_drugs", "num_relations"}
    check(kg_keys <= set(kg), "kg.pt has expected keys", ", ".join(sorted(kg_keys & set(kg))))
    edges = kg["edge_index"].shape[1]
    check(edges == int(kg["edge_type"].numel()), "kg.pt edge_index/edge_type aligned",
          f"{edges} edges")

    pairs = torch.load(PROC / "pairs.pt", weights_only=False)
    pair_keys = {"pos", "neg", "effect_count", "train_drugs", "cold_drugs", "drug_ids"}
    check(pair_keys <= set(pairs), "pairs.pt has expected keys",
          ", ".join(sorted(pair_keys & set(pairs))))
    check(len(pairs["pos"]) > 0 and len(pairs["neg"]) > 0, "splits non-empty",
          f"{len(pairs['pos'])} pos / {len(pairs['neg'])} neg")
    check(len(pairs["cold_drugs"]) > 0, "cold-start split present",
          f"{len(pairs['cold_drugs'])} cold drugs")

    # Cross-artifact consistency: every drug index has a graph.
    n_drugs = kg["num_drugs"]
    check(len(graphs) == n_drugs, "drug_graphs count matches KG drug count",
          f"graphs={len(graphs)} kg_drugs={n_drugs}")
    max_idx = max(max(p) for p in pairs["pos"]) if pairs["pos"] else -1
    check(max_idx < n_drugs, "pair indices within drug range",
          f"max_pair_idx={max_idx}")
    check(len(pairs["train_drugs"]) + len(pairs["cold_drugs"]) == n_drugs,
          "train+cold drugs cover every drug",
          f"{len(pairs['train_drugs'])}+{len(pairs['cold_drugs'])}")

    # --- Stage 3: models forward-pass on real data ------------------------
    print("\nStage 3 - model forward pass (models/*.py)")
    try:
        from torch_geometric.loader import DataLoader

        from models.gat_encoder import MolGATEncoder
        from models.pair_decoder import PairDecoder
        from models.rgcn_encoder import KGRGCNEncoder

        sample = [graphs[i] for i in range(min(4, len(graphs)))]
        batch = next(iter(DataLoader(sample, batch_size=len(sample))))

        gat = MolGATEncoder(
            in_dim=batch.x.shape[1],
            edge_dim=batch.edge_attr.shape[1],
            out_dim=256,
        ).eval()
        with torch.no_grad():
            zg = gat(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        check(tuple(zg.shape) == (len(sample), 256), "GAT encoder", f"out {tuple(zg.shape)}")

        rgcn = KGRGCNEncoder(
            num_nodes=kg["num_nodes"],
            num_relations=kg["num_relations"],
            out_dim=256,
        ).eval()
        with torch.no_grad():
            zk = rgcn(kg["edge_index"], kg["edge_type"])
        check(tuple(zk.shape) == (kg["num_nodes"], 256), "RGCN encoder", f"out {tuple(zk.shape)}")

        dec = PairDecoder(drug_dim=512).eval()
        a = torch.cat([zg, zk[: len(sample)]], dim=-1)
        b = torch.cat([zg, zk[1 : len(sample) + 1]], dim=-1)
        with torch.no_grad():
            out = dec(a, b)
            symmetric = torch.allclose(out["prob"], dec(b, a)["prob"], atol=1e-6)
        check(out["prob"].shape == (len(sample),), "PairDecoder probability head",
              f"out {tuple(out['prob'].shape)}")
        check(out["severity_logits"].shape[1] == 3, "PairDecoder severity head", "3 classes")
        check(symmetric, "PairDecoder is order-invariant (a,b == b,a)")
    except Exception as exc:  # noqa: BLE001 - surface any model failure
        check(False, "model forward pass", f"{type(exc).__name__}: {exc}")

    return report()


def report() -> int:
    failed = [name for ok, name, _ in results if not ok]
    print("\n" + "=" * 70)
    if failed:
        print(f"RESULT: {len(failed)} check(s) FAILED -> {', '.join(failed)}")
        print("=" * 70)
        return 1
    print(f"RESULT: all {len(results)} checks passed")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
