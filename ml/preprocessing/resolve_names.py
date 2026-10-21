"""Resolve human-readable drug names via PubChem PUG REST, keyed by InChIKey.

PubChem's usage policy asks for modest concurrency and request pacing, so
this stays single-digit concurrent requests with a short delay. Names are
best-effort display metadata only; the InChI from UniChem remains the
source of truth for molecular structure and featurization.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from rdkit import Chem, RDLogger

from preprocessing.config import DataConfig

RDLogger.DisableLog("rdApp.*")

PUBCHEM_URL_TEMPLATE = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{key}/property/Title/JSON"
)


def _inchikey(inchi: str) -> str | None:
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    return Chem.MolToInchiKey(mol)


def _fetch_name(inchikey: str, max_retries: int, delay: float) -> str | None:
    for attempt in range(max_retries):
        try:
            resp = requests.get(PUBCHEM_URL_TEMPLATE.format(key=inchikey), timeout=20)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                return props[0].get("Title")
            return None
        except requests.RequestException:
            time.sleep(delay * (attempt + 1))
    return None


def resolve_names(cfg: DataConfig, structures_path, force: bool = False):
    cfg.ensure_dirs()
    out_path = cfg.raw_dir / "names.json"
    if out_path.exists() and not force:
        print(f"[resolve_names] already present at {out_path}, skipping (use force=True to redo)")
        return out_path

    structures = json.loads(structures_path.read_text(encoding="utf-8"))
    keys: dict[str, str] = {}
    for drugbank_id, record in structures.items():
        key = _inchikey(record["inchi"])
        if key:
            keys[drugbank_id] = key

    names: dict[str, str] = {}
    delay = cfg.raw["structure_source"]["request_delay_seconds"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_fetch_name, key, 3, delay): drugbank_id
            for drugbank_id, key in keys.items()
        }
        done = 0
        for fut in as_completed(futures):
            drugbank_id = futures[fut]
            name = fut.result()
            done += 1
            if name:
                names[drugbank_id] = name
            if done % 50 == 0 or done == len(keys):
                print(f"[resolve_names] {done}/{len(keys)} processed, {len(names)} named")

    out_path.write_text(json.dumps(names, indent=2), encoding="utf-8")
    print(f"[resolve_names] resolved {len(names)}/{len(keys)} names -> {out_path}")
    return out_path


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    cfg = DataConfig.load()
    structures_path = cfg.raw_dir / "structures.json"
    if not structures_path.exists():
        raise SystemExit("Run preprocessing/resolve_structures.py first.")
    resolve_names(cfg, structures_path, force=force)
