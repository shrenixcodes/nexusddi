"""Resolve DrugBank IDs to molecular structures (InChI) via the UniChem REST API.

UniChem (EBI) is used instead of scraping DrugBank directly: DrugBank's bulk
structure data requires a separate license agreement, while UniChem's
cross-reference API is open and free, and returns the InChI needed for
RDKit featurization. Not every DrugBank ID resolves (withdrawn/merged
entries, or entries UniChem hasn't indexed); unresolved IDs are dropped
and the drop count is recorded in provenance, not hidden.
"""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

from preprocessing.config import DataConfig

UNICHEM_URL = "https://www.ebi.ac.uk/unichem/api/v1/compounds"


def _read_drugbank_ids(ddi_tsv: Path) -> list[str]:
    ids: set[str] = set()
    with open(ddi_tsv, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            ids.update(parts)
    return sorted(ids)


def _sample_ids(all_ids: list[str], max_drugs: int, seed: int) -> list[str]:
    if max_drugs is None or max_drugs >= len(all_ids):
        return all_ids
    rng = random.Random(seed)
    return sorted(rng.sample(all_ids, max_drugs))


def _fetch_one(drugbank_id: str, source_id: int, max_retries: int) -> dict | None:
    payload = {"type": "sourceID", "compound": drugbank_id, "sourceID": source_id}
    for attempt in range(max_retries):
        try:
            resp = requests.post(UNICHEM_URL, json=payload, timeout=20)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            compounds = data.get("compounds") or []
            if not compounds:
                return None
            inchi_block = compounds[0].get("inchi") or {}
            inchi = inchi_block.get("inchi")
            if not inchi:
                return None
            return {
                "drugbank_id": drugbank_id,
                "inchi": inchi,
                "formula": inchi_block.get("formula", ""),
            }
        except requests.RequestException:
            time.sleep(0.5 * (attempt + 1))
    return None


def resolve_structures(cfg: DataConfig, ddi_tsv: Path, force: bool = False) -> Path:
    cfg.ensure_dirs()
    out_path = cfg.raw_dir / "structures.json"
    if out_path.exists() and not force:
        print(f"[resolve_structures] already present at {out_path}, skipping (use force=True to redo)")
        return out_path

    src = cfg.raw["structure_source"]
    sampling = cfg.raw["sampling"]

    all_ids = _read_drugbank_ids(ddi_tsv)
    candidate_ids = _sample_ids(all_ids, sampling["max_drugs"], sampling["seed"])
    print(f"[resolve_structures] {len(all_ids)} distinct drugs in DDI graph, "
          f"resolving a reproducible sample of {len(candidate_ids)}")

    resolved: dict[str, dict] = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=src["max_workers"]) as pool:
        futures = {
            pool.submit(_fetch_one, dbid, src["drugbank_source_id"], src["max_retries"]): dbid
            for dbid in candidate_ids
        }
        done = 0
        for fut in as_completed(futures):
            dbid = futures[fut]
            result = fut.result()
            done += 1
            if result is None:
                failures += 1
            else:
                resolved[dbid] = result
            if done % 50 == 0 or done == len(candidate_ids):
                print(f"[resolve_structures] {done}/{len(candidate_ids)} processed, "
                      f"{len(resolved)} resolved, {failures} unresolved")

    provenance = {
        "source_name": src["name"],
        "api_base": src["api_base"],
        "license": src["license"],
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidates_attempted": len(candidate_ids),
        "resolved_count": len(resolved),
        "unresolved_count": failures,
        "sampling_seed": sampling["seed"],
        "max_drugs": sampling["max_drugs"],
    }

    out_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    (cfg.raw_dir / "structures.provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(f"[resolve_structures] resolved {len(resolved)}/{len(candidate_ids)} -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    cfg = DataConfig.load()
    ddi_tsv = cfg.raw_dir / "chch_miner.tsv"
    if not ddi_tsv.exists():
        raise SystemExit("Run preprocessing/download_ddi.py first to fetch the DDI edge list.")
    resolve_structures(cfg, ddi_tsv, force=force)
