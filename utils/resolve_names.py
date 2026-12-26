"""Resolve catalogued STITCH CIDs to drug names.   Run:  python -m utils.resolve_names

The processed catalogue identifies drugs the way BioSNAP does, as padded PubChem
compound IDs such as cid000000085. Those are stable but unreadable, so the API and
the web interface need a display name for each one.

PubChem's property table answers the reverse lookup that the name search in the
interface already relies on: given a CID, it returns the preferred title and the
molecular formula. Names are cached in data/processed/drug_names.json; the API
falls back to the raw CID for anything this script could not resolve, so a missing
or partial cache degrades the labels rather than breaking the catalogue.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PROCESSED = Path("data/processed")
SMILES_MAP = PROCESSED / "smiles_map.json"
NAMES = PROCESSED / "drug_names.json"

PROPERTY_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cids}"
    "/property/Title,MolecularFormula/JSON"
)
# PubChem asks for no more than five requests a second; one batch per second with
# 100 CIDs each resolves the whole catalogue in about seven requests.
BATCH_SIZE = 100
SECONDS_BETWEEN_BATCHES = 1.0
TIMEOUT_SECONDS = 30


def cid_number(drug_id: str) -> int | None:
    """cid000000085 -> 85. Returns None for an identifier in another format."""
    digits = drug_id.lower().removeprefix("cid")
    return int(digits) if digits.isdigit() else None


def fetch_batch(cids: list[int]) -> dict[int, dict[str, str]]:
    url = PROPERTY_URL.format(cids=",".join(str(c) for c in cids))
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        payload = json.load(response)

    resolved = {}
    for entry in payload.get("PropertyTable", {}).get("Properties", []):
        cid = entry.get("CID")
        if cid is None:
            continue
        record = {}
        if entry.get("Title"):
            record["name"] = entry["Title"]
        if entry.get("MolecularFormula"):
            record["formula"] = entry["MolecularFormula"]
        if record:
            resolved[int(cid)] = record
    return resolved


def resolve(drug_ids: list[str]) -> dict[str, dict[str, str]]:
    numbered = {drug_id: cid_number(drug_id) for drug_id in drug_ids}
    unresolvable = [drug_id for drug_id, cid in numbered.items() if cid is None]
    if unresolvable:
        print(f"skipping {len(unresolvable)} identifiers that are not PubChem CIDs")

    by_cid = {cid: drug_id for drug_id, cid in numbered.items() if cid is not None}
    cids = sorted(by_cid)
    names: dict[str, dict[str, str]] = {}

    for start in range(0, len(cids), BATCH_SIZE):
        batch = cids[start : start + BATCH_SIZE]
        try:
            resolved = fetch_batch(batch)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"  batch {start // BATCH_SIZE + 1}: lookup failed ({exc}); leaving these unnamed")
            continue
        for cid, record in resolved.items():
            names[by_cid[cid]] = record
        print(f"  batch {start // BATCH_SIZE + 1}: resolved {len(resolved)}/{len(batch)}")
        if start + BATCH_SIZE < len(cids):
            time.sleep(SECONDS_BETWEEN_BATCHES)

    return names


def main():
    if not SMILES_MAP.exists():
        raise SystemExit(f"{SMILES_MAP} not found; run python -m utils.build_dataset first")

    drug_ids = sorted(json.loads(SMILES_MAP.read_text(encoding="utf-8")))
    print(f"resolving names for {len(drug_ids)} catalogued drugs")
    names = resolve(drug_ids)

    NAMES.write_text(json.dumps(names, indent=2, sort_keys=True), encoding="utf-8")
    named = sum(1 for record in names.values() if record.get("name"))
    print(f"wrote {NAMES}: {named}/{len(drug_ids)} named")


if __name__ == "__main__":
    main()
