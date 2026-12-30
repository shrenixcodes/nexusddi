"""Phase 2 stretch: enrich unseen external drugs' KG neighborhood from
ChEMBL/PubChem target, enzyme, and transporter annotations.

Reads the Phase 2 cleaned snapshot read-only (``data/processed/multisource_v2``),
identifies the 1,380 unseen external drugs in ``data/external_ddi.csv`` (BioSNAP
KG degree 0), and fetches drug -> protein edges from:

  * ChEMBL molecule (InChIKey / canonical SMILES lookup) -> mechanism ->
    target -> target_components (UniProt accession + gene symbol)
  * PubChem PUG REST (InChIKey -> CID -> GeneID xrefs) + NCBI Gene esummary,
    used as a fallback when ChEMBL mechanisms yield no edges.

Every HTTP response is cached on disk under ``data/kg_enrichment_cache/``.
No drug-drug interaction (DDI) pairs are fetched or created; only drug ->
protein edges are added to the KG schema, so test-pair DDI leakage is exactly
zero by construction and is audited explicitly.

Outputs:
    data/kg_enrichment_cache/                     disk HTTP cache
    data/processed/kg_enrichment/enrichment_edges.parquet
    data/processed/kg_enrichment/kg_unified_enriched.pt
    data/processed/kg_enrichment/kg_biosnap_extended_enriched.pt
    results/phase2/kg_enrichment_coverage.json
    results/phase2/kg_enrichment_drugs.csv
    results/phase2/kg_enrichment_edges.csv

Usage:
    python scripts/enrich_unseen_kg.py
    python scripts/enrich_unseen_kg.py --workers 8 --max-drugs 20 \
        --output-dir results/phase2/smoke_enrich \
        --kg-output-dir data/processed/kg_enrichment_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import inchi

from utils.logging_utils import add_logging_args, log_event, setup_logging

USER_AGENT = "NEXUSDDI-phase2/1.0 (non-commercial research; disk-cached)"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
PUBCHEM_PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

DEFAULTS = {
    "external_csv": str(ROOT / "data" / "external_ddi.csv"),
    "drugs_parquet": str(ROOT / "data" / "processed" / "multisource_v2" / "drugs.parquet"),
    "biosnap_kg": str(ROOT / "data" / "processed" / "kg.pt"),
    "unified_kg": str(ROOT / "data" / "processed" / "multisource_v2" / "kg_unified.pt"),
    "cache_dir": str(ROOT / "data" / "kg_enrichment_cache"),
    "kg_output_dir": str(ROOT / "data" / "processed" / "kg_enrichment"),
    "output_dir": str(ROOT / "results" / "phase2"),
    "workers": 8,
    "timeout": 25.0,
    "retries": 3,
    "sleep": 0.05,
    "max_drugs": 0,
    "refresh": False,
    "force_build_kg": False,
}

# ---------------------------------------------------------------------------
# Edge kind classification
# ---------------------------------------------------------------------------
TRANSPORTER_PATTERNS = [
    r"\btransporter\b",
    r"p-glycoprotein",
    r"multidrug resistance protein",
    r"breast cancer resistance protein",
    r"bile salt export",
    r"multidrug and toxin extrusion",
    r"organic anion transporting",
    r"organic cation transporter",
    r"organic anion transporter",
    r"equilibrative nucleoside",
    r"vesicular monoamine",
    r"dopamine transporter",
    r"serotonin transporter",
    r"norepinephrine transporter",
    r"gaba transporter",
    r"glycine transporter",
    r"glutamate transporter",
    r"monocarboxylate transporter",
    r"abc transporter",
    r"atp-binding cassette",
    r"\babcb\d*\b",
    r"\babcc\d*\b",
    r"\rabcg\d*\b",
    r"\babcg\d*\b",
    r"\bslc\d+[a-z]?\d*\b",
    r"\bslco\d+[a-z]?\d*\b",
    r"\bsoat\d*\b",
    r"\boatp\d*\b",
    r"\boat\d*\b",
    r"\boct\d*\b",
    r"\bmate\d*\b",
]
ENZYME_PATTERNS = [
    r"cytochrome p450",
    r"\bcyp\s?\d+",
    r"\bcyp\b",
    r"monoamine oxidase",
    r"dehydrogenase",
    r"reductase",
    r"oxidase",
    r"oxygenase",
    r"hydroxylase",
    r"transferase",
    r"kinase",
    r"phosphatase",
    r"protease",
    r"peptidase",
    r"esterase",
    r"cholinesterase",
    r"carboxylesterase",
    r"amidase",
    r"deaminase",
    r"decarboxylase",
    r"isomerase",
    r"\blyase\b",
    r"\bligase\b",
    r"synthase",
    r"synthetase",
    r"hydrolase",
    r"glucuronosyltransferase",
    r"glutathione",
    r"catechol-o-methyltransferase",
    r"\bcomt\b",
    r"\baromatase\b",
    r"dihydrofolate reductase",
    r"thymidylate synthase",
    r"topoisomerase",
    r"polymerase",
    r"reverse transcriptase",
    r"proteasome",
    r"lipoxygenase",
    r"lipooxygenase",
    r"phosphodiesterase",
    r"nucleotidase",
    r"\bmao[ab]?\b",
    r"\bcox-?[12]?\b",
    r"\bugt\b",
    r"\bdpyd\b",
    r"\btpmt\b",
    r"\bnat[12]\b",
    r"\bgst[a-z]?\b",
    r"\benzyme\b",
]
_TRANSPORTER_RE = re.compile("|".join(TRANSPORTER_PATTERNS), re.IGNORECASE)
_ENZYME_RE = re.compile("|".join(ENZYME_PATTERNS), re.IGNORECASE)


def classify_edge_kind(text: str) -> str:
    """Classify a drug-protein edge as target / enzyme / transporter."""
    t = str(text or "")
    if _TRANSPORTER_RE.search(t):
        return "transporter"
    if _ENZYME_RE.search(t):
        return "enzyme"
    return "target"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _safe_key(key: str) -> str:
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Disk-cached JSON HTTP fetcher (thread-safe, retries, 404 negative caching)
# ---------------------------------------------------------------------------
class JsonFetcher:
    def __init__(self, cache_dir: Path, timeout: float = 25.0, retries: int = 3, sleep: float = 0.05):
        self.cache_dir = Path(cache_dir)
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))
        self.sleep = max(0.0, float(sleep))
        self._key_locks: dict[str, threading.Lock] = {}
        self._key_locks_guard = threading.Lock()
        self._stats_guard = threading.Lock()
        self.stats = {
            "http_requests": 0,
            "cache_hits": 0,
            "not_found_cached": 0,
            "http_errors": 0,
            "retries": 0,
        }
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _stat(self, key: str, delta: int = 1) -> None:
        with self._stats_guard:
            self.stats[key] = int(self.stats.get(key, 0)) + int(delta)

    def _lock_for(self, path: Path) -> threading.Lock:
        k = str(path)
        with self._key_locks_guard:
            lock = self._key_locks.get(k)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[k] = lock
            return lock

    def path_for(self, kind: str, key: str) -> Path:
        return self.cache_dir / kind / f"{_safe_key(key)}.json"

    def peek(self, kind: str, key: str):
        """Return cached object, or the sentinel ``__MISS__`` if absent."""
        path = self.path_for(kind, key)
        if not path.exists():
            return ___MISS___
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return ___MISS___
        if isinstance(data, dict) and data.get("__phase2_cache_status__") == 404:
            return None
        return data

    def set_cached(self, kind: str, key: str, data: Any) -> None:
        path = self.path_for(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, data)

    def get_json(self, kind: str, key: str, url: str) -> Any:
        path = self.path_for(kind, key)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("__phase2_cache_status__") == 404:
                    self._stat("cache_hits")
                    return None
                self._stat("cache_hits")
                return data
            except Exception:
                pass
        lock = self._lock_for(path)
        with lock:
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("__phase2_cache_status__") == 404:
                        self._stat("cache_hits")
                        return None
                    self._stat("cache_hits")
                    return data
                except Exception:
                    pass
            last_err: Exception | None = None
            for attempt in range(1, self.retries + 1):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": USER_AGENT,
                            "Accept": "application/json, */*;q=0.1",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        raw = resp.read()
                        status = int(getattr(resp, "status", 200))
                    data = json.loads(raw.decode("utf-8"))
                    self._stat("http_requests")
                    if self.sleep > 0:
                        time.sleep(self.sleep)
                    save_json(path, data)
                    return data
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        self._stat("http_requests")
                        self._stat("not_found_cached")
                        save_json(path, {"__phase2_cache_status__": 404, "url": url})
                        return None
                    last_err = e
                    retryable = int(e.code) in (408, 425, 429, 500, 502, 503, 504)
                    if not retryable or attempt >= self.retries:
                        self._stat("http_errors")
                        raise RuntimeError(f"HTTP {e.code} for {url}: {e}") from e
                except (urllib.error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError, OSError) as e:
                    last_err = e
                    if attempt >= self.retries:
                        self._stat("http_errors")
                        raise RuntimeError(f"Request failed for {url}: {type(e).__name__}: {e}") from e
                self._stat("retries")
                time.sleep(min(8.0, 0.75 * attempt))
            self._stat("http_errors")
            raise RuntimeError(f"Request failed for {url}: {last_err}")

    def count_cache_files(self) -> int:
        if not self.cache_dir.exists():
            return 0
        return sum(1 for p in self.cache_dir.rglob("*.json") if p.is_file())


class _Missing:
    pass


___MISS___ = _Missing()


# ---------------------------------------------------------------------------
# Source API adapters
# ---------------------------------------------------------------------------
def fetch_chembl_molecule(fetcher: JsonFetcher, smiles: str, ik: str):
    mols = []
    if ik:
        url = f"{CHEMBL_API}/molecule.json?molecule_structures__standard_inchi_key={urllib.parse.quote(ik, safe='')}&limit=1"
        data = fetcher.get_json("chembl_molecule_ik", ik, url)
        mols = (data or {}).get("molecules", []) or []
    if not mols and smiles:
        url2 = (
            f"{CHEMBL_API}/molecule.json?molecule_structures__canonical_smiles="
            f"{urllib.parse.quote(smiles, safe='')}&limit=1"
        )
        data2 = fetcher.get_json("chembl_molecule_smiles", smiles, url2)
        mols = (data2 or {}).get("molecules", []) or []
    return mols[0] if mols else None


def fetch_chembl_mechanisms(fetcher: JsonFetcher, chembl_id: str) -> list[dict[str, Any]]:
    url = f"{CHEMBL_API}/mechanism.json?molecule_chembl_id={urllib.parse.quote(chembl_id)}&limit=1000"
    data = fetcher.get_json("chembl_mechanism", chembl_id, url)
    return list((data or {}).get("mechanisms", []) or [])


def fetch_chembl_target(fetcher: JsonFetcher, target_chembl_id: str):
    url = f"{CHEMBL_API}/target/{urllib.parse.quote(target_chembl_id)}.json"
    return fetcher.get_json("chembl_target", target_chembl_id, url)


def _target_component_edges(target: dict[str, Any], mech: dict[str, Any]) -> list[dict[str, Any]]:
    tid = str(target.get("target_chembl_id") or mech.get("target_chembl_id") or "")
    pref = str(target.get("pref_name") or "")
    ttype = str(target.get("target_type") or "")
    organism = str(target.get("organism") or "")
    mech_text = str(mech.get("mechanism_of_action") or "")
    action_type = str(mech.get("action_type") or "")
    comps = target.get("target_components") or []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    if comps:
        for idx, comp in enumerate(comps):
            if not isinstance(comp, dict):
                continue
            acc = str(comp.get("accession") or "").strip()
            desc = str(comp.get("component_description") or "").strip()
            genes: list[str] = []
            for syn in comp.get("target_component_synonyms") or []:
                if not isinstance(syn, dict):
                    continue
                stype = str(syn.get("syn_type") or "").upper()
                val = syn.get("component_synonym")
                if val and ("GENE" in stype):
                    genes.append(str(val).strip())
            genes = sorted(set(g for g in genes if g))
            gene_symbol = genes[0] if genes else ""
            if acc:
                pkey = f"UNIPROT:{acc}"
            else:
                pkey = f"CHEMBLTARGET:{tid}:{idx}"
            if pkey in seen:
                continue
            seen.add(pkey)
            kind_text = " ".join([pref, desc, mech_text, action_type, ttype])
            kind = classify_edge_kind(kind_text)
            out.append(
                {
                    "protein_key": pkey,
                    "protein_name": desc or pref or pkey,
                    "gene_symbol": gene_symbol,
                    "all_gene_symbols": "|".join(genes),
                    "edge_kind": kind,
                    "source": "chembl",
                    "chembl_id": str(mech.get("molecule_chembl_id") or ""),
                    "target_chembl_id": tid,
                    "target_pref_name": pref,
                    "target_type": ttype,
                    "target_organism": organism,
                    "mechanism_of_action": mech_text,
                    "action_type": action_type,
                    "evidence": (
                        f"chembl target={tid} type={ttype} "
                        f"mechanism={mech_text or 'NA'} action={action_type or 'NA'}"
                    ),
                }
            )
    if not out:
        # Fallback to a target-level node when no component accessions exist.
        pkey = f"CHEMBLTARGET:{tid}"
        kind = classify_edge_kind(" ".join([pref, mech_text, action_type, ttype]))
        out.append(
            {
                "protein_key": pkey,
                "protein_name": pref or pkey,
                "gene_symbol": "",
                "all_gene_symbols": "",
                "edge_kind": kind,
                "source": "chembl",
                "chembl_id": str(mech.get("molecule_chembl_id") or ""),
                "target_chembl_id": tid,
                "target_pref_name": pref,
                "target_type": ttype,
                "target_organism": organism,
                "mechanism_of_action": mech_text,
                "action_type": action_type,
                "evidence": f"chembl target={tid} mechanism={mech_text or 'NA'}",
            }
        )
    return out


def fetch_pubchem(fetcher: JsonFetcher, ik: str) -> dict[str, Any] | None:
    if not ik:
        return None
    url = f"{PUBCHEM_PUG}/compound/inchikey/{urllib.parse.quote(ik, safe='')}/property/CanonicalSMILES,Title/JSON"
    data = fetcher.get_json("pubchem_property", ik, url)
    props = (data or {}).get("PropertyTable", {}).get("Properties", []) or []
    if not props:
        return None
    prop = props[0]
    cid = int(prop.get("CID"))
    title = str(prop.get("Title") or "")
    xurl = f"{PUBCHEM_PUG}/compound/cid/{cid}/xrefs/GeneID/JSON"
    xdata = fetcher.get_json("pubchem_geneid", str(cid), xurl)
    gids: list[int] = []
    for info in (xdata or {}).get("InformationList", {}).get("Information", []) or []:
        g = info.get("GeneID")
        if isinstance(g, list):
            gids.extend(int(x) for x in g)
        elif g is not None:
            gids.append(int(g))
    return {"cid": cid, "title": title, "gene_ids": sorted(set(gids))}


def _parse_gene_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": str(rec.get("name") or ""),
        "description": str(rec.get("description") or ""),
        "otheraliases": str(rec.get("otheraliases") or ""),
        "otherdesignations": str(rec.get("otherdesignations") or ""),
        "nomenclaturename": str(rec.get("nomenclaturename") or ""),
        "summary": str(rec.get("summary") or ""),
    }


def fetch_gene_infos(fetcher: JsonFetcher, gene_ids: list[int]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for gid in sorted(set(int(g) for g in gene_ids)):
        cached = fetcher.peek("ncbi_gene", str(gid))
        if cached is ___MISS___:
            missing.append(gid)
        elif isinstance(cached, dict):
            out[gid] = cached
    # Fetch missing in one batched esummary call (max 100 ids per call).
    for st in range(0, len(missing), 100):
        batch = missing[st:st + 100]
        if not batch:
            continue
        ids_txt = ",".join(str(x) for x in batch)
        url = f"{NCBI_EUTILS}/esummary.fcgi?db=gene&id={ids_txt}&retmode=json"
        data = fetcher.get_json("ncbi_gene_batch", ids_txt, url)
        result = (data or {}).get("result", {}) if isinstance(data, dict) else {}
        for gid in batch:
            rec = result.get(str(gid))
            if isinstance(rec, dict):
                parsed = _parse_gene_record(rec)
                fetcher.set_cached("ncbi_gene", str(gid), parsed)
                out[gid] = parsed
    return out


def pubchem_edges_for_drug(
    fetcher: JsonFetcher, smiles: str, ik: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    pc = fetch_pubchem(fetcher, ik)
    if not pc:
        return None, []
    gids = pc.get("gene_ids", [])
    if not gids:
        return pc, []
    infos = fetch_gene_infos(fetcher, gids)
    edges: list[dict[str, Any]] = []
    for gid in gids:
        info = infos.get(gid, {})
        symbol = str(info.get("name") or "")
        desc = str(info.get("description") or info.get("nomenclaturename") or "")
        aliases = str(info.get("otheraliases") or "")
        ident_text = " ".join([symbol, desc, aliases, str(info.get("otherdesignations") or "")])
        kind = classify_edge_kind(ident_text)
        pkey = f"NCBIGENE:{gid}"
        edges.append(
            {
                "protein_key": pkey,
                "protein_name": desc or symbol or pkey,
                "gene_symbol": symbol,
                "all_gene_symbols": symbol,
                "edge_kind": kind,
                "source": "pubchem",
                "chembl_id": "",
                "target_chembl_id": "",
                "target_pref_name": "",
                "target_type": "",
                "target_organism": "Homo sapiens" if symbol else "",
                "mechanism_of_action": "",
                "action_type": "",
                "pubchem_cid": int(pc["cid"]),
                "pubchem_title": str(pc.get("title") or ""),
                "pubchem_gene_id": int(gid),
                "evidence": (
                    f"pubchem cid={pc['cid']} gene={gid} symbol={symbol or 'NA'} "
                    f"desc={desc or 'NA'}"
                ),
            }
        )
    return pc, edges


# ---------------------------------------------------------------------------
# Per-drug enrichment & cache
# ---------------------------------------------------------------------------
def _dedupe_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    join_fields = {
        "source": "|",
        "chembl_id": "|",
        "target_chembl_id": "|",
        "target_pref_name": "|",
        "target_type": "|",
        "target_organism": "|",
        "mechanism_of_action": "|",
        "action_type": "|",
        "evidence": "|",
        "gene_symbol": "|",
        "all_gene_symbols": "|",
        "pubchem_title": "|",
    }
    for e in edges:
        key = (str(e.get("protein_key")), str(e.get("edge_kind")))
        if key not in agg:
            rec = dict(e)
            rec["_sources"] = {str(e.get("source") or "")}
            rec["_chembl_ids"] = {str(e.get("chembl_id") or "")} - {""}
            rec["_target_ids"] = {str(e.get("target_chembl_id") or "")} - {""}
            rec["_mechs"] = {str(e.get("mechanism_of_action") or "")} - {""}
            rec["_actions"] = {str(e.get("action_type") or "")} - {""}
            rec["_evid"] = {str(e.get("evidence") or "")} - {""}
            rec["_genes"] = {str(e.get("gene_symbol") or "")} - {""}
            rec["_pcs"] = {str(e.get("pubchem_cid") or "")} - {""}
            rec["_pctitles"] = {str(e.get("pubchem_title") or "")} - {""}
            rec["_pcgenes"] = {str(e.get("pubchem_gene_id") or "")} - {""}
            agg[key] = rec
        else:
            rec = agg[key]
            rec["_sources"].add(str(e.get("source") or ""))
            for field, bucket in [
                ("chembl_id", "_chembl_ids"),
                ("target_chembl_id", "_target_ids"),
                ("mechanism_of_action", "_mechs"),
                ("action_type", "_actions"),
                ("evidence", "_evid"),
                ("gene_symbol", "_genes"),
                ("pubchem_cid", "_pcs"),
                ("pubchem_title", "_pctitles"),
                ("pubchem_gene_id", "_pcgenes"),
            ]:
                val = str(e.get(field) or "")
                if val:
                    rec[bucket].add(val)
            if not rec.get("target_pref_name") and e.get("target_pref_name"):
                rec["target_pref_name"] = e["target_pref_name"]
            if not rec.get("target_type") and e.get("target_type"):
                rec["target_type"] = e["target_type"]
            if not rec.get("protein_name") and e.get("protein_name"):
                rec["protein_name"] = e["protein_name"]
    out: list[dict[str, Any]] = []
    for key in sorted(agg):
        rec = agg[key]
        rec["source"] = "|".join(sorted(s for s in rec["_sources"] if s))
        rec["chembl_id"] = "|".join(sorted(rec["_chembl_ids"]))
        rec["target_chembl_id"] = "|".join(sorted(rec["_target_ids"]))
        rec["mechanism_of_action"] = " ; ".join(sorted(rec["_mechs"]))
        rec["action_type"] = "|".join(sorted(rec["_actions"]))
        rec["evidence"] = " ; ".join(sorted(rec["_evid"]))
        rec["gene_symbol"] = rec.get("gene_symbol") or ("|".join(sorted(rec["_genes"])) if rec["_genes"] else "")
        rec["pubchem_cid"] = sorted(rec["_pcs"])[0] if rec["_pcs"] else ""
        rec["pubchem_title"] = "|".join(sorted(rec["_pctitles"]))
        rec["pubchem_gene_id"] = "|".join(sorted(rec["_pcgenes"]))
        for k in list(rec.keys()):
            if k.startswith("_"):
                del rec[k]
        out.append(rec)
    return out


def enrich_one_drug(
    drug: dict[str, Any],
    fetcher: JsonFetcher,
    aggregate_cache_dir: Path,
    refresh: bool = False,
) -> dict[str, Any]:
    smiles = str(drug["canonical_smiles"])
    ik = str(drug.get("inchikey") or "")
    cache_key = ik or smiles
    agg_path = aggregate_cache_dir / "drugs" / f"{_safe_key(cache_key)}.json"
    if (not refresh) and agg_path.exists():
        try:
            cached = json.loads(agg_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("canonical_smiles") == smiles
                and cached.get("status") == "ok"
            ):
                cached["_from_aggregate_cache"] = True
                return cached
        except Exception:
            pass

    t0 = time.time()
    errors: list[str] = []
    chembl_mol = None
    chembl_id = ""
    chembl_pref_name = ""
    mechanisms: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    pubchem_meta: dict[str, Any] | None = None
    chembl_targets: set[str] = set()

    if not ik and not smiles:
        errors.append("missing_structure")
    if ik or smiles:
        try:
            chembl_mol = fetch_chembl_molecule(fetcher, smiles, ik)
        except Exception as e:
            errors.append(f"chembl_molecule:{type(e).__name__}:{e}")
        if chembl_mol:
            chembl_id = str(chembl_mol.get("molecule_chembl_id") or "")
            chembl_pref_name = str(chembl_mol.get("pref_name") or "")
            try:
                mechanisms = fetch_chembl_mechanisms(fetcher, chembl_id)
            except Exception as e:
                errors.append(f"chembl_mechanism:{type(e).__name__}:{e}")
            for mech in mechanisms:
                tid = str(mech.get("target_chembl_id") or "")
                if not tid:
                    continue
                if tid in chembl_targets:
                    continue
                chembl_targets.add(tid)
                try:
                    target = fetch_chembl_target(fetcher, tid)
                except Exception as e:
                    errors.append(f"chembl_target:{tid}:{type(e).__name__}:{e}")
                    continue
                if not isinstance(target, dict):
                    continue
                edges.extend(_target_component_edges(target, mech))

    # PubChem fallback whenever ChEMBL yields no target/enzyme/transporter edges.
    if not edges:
        try:
            pubchem_meta, pc_edges = pubchem_edges_for_drug(fetcher, smiles, ik)
            edges.extend(pc_edges)
        except Exception as e:
            errors.append(f"pubchem:{type(e).__name__}:{e}")

    edges_dedup = _dedupe_edges(edges)

    # Attach stable drug identifiers to every edge row.
    for e in edges_dedup:
        e["canonical_smiles"] = smiles
        e["inchikey"] = ik
        e["unified_index"] = drug.get("unified_index")
        e["unified_drug_id"] = drug.get("unified_drug_id")
        e["drugbank_ids"] = drug.get("drugbank_ids") or ""
        e["biosnap_ext_drug_node"] = int(drug.get("biosnap_ext_drug_node", -1))
        e["in_biosnap_unified"] = bool(drug.get("in_biosnap_unified", False))

    status = "ok" if not errors else "partial"
    result = {
        "canonical_smiles": smiles,
        "inchikey": ik,
        "unified_index": drug.get("unified_index"),
        "unified_drug_id": drug.get("unified_drug_id"),
        "drugbank_ids": drug.get("drugbank_ids") or "",
        "in_biosnap_unified": bool(drug.get("in_biosnap_unified", False)),
        "chembl_id": chembl_id,
        "chembl_pref_name": chembl_pref_name,
        "chembl_mechanism_count": int(len(mechanisms)),
        "chembl_targets_fetched": int(len(chembl_targets)),
        "pubchem_cid": int(pubchem_meta["cid"]) if pubchem_meta else None,
        "pubchem_title": str(pubchem_meta.get("title") or "") if pubchem_meta else "",
        "pubchem_gene_ids": [int(x) for x in pubchem_meta.get("gene_ids", [])] if pubchem_meta else [],
        "status": status,
        "errors": errors,
        "n_edges": int(len(edges_dedup)),
        "edges": edges_dedup,
        "elapsed_seconds": round(time.time() - t0, 3),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    if status == "ok":
        agg_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(agg_path, result)
    return result


# ---------------------------------------------------------------------------
# Dataset loading & artifact construction
# ---------------------------------------------------------------------------
def load_unseen_drugs(
    external_csv: Path, drugs_parquet: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ext = pd.read_csv(external_csv, dtype=str)
    if not {"smiles_a", "smiles_b", "label"}.issubset(ext.columns):
        raise ValueError(f"{external_csv} must contain smiles_a, smiles_b, label")
    drugs = pd.read_parquet(drugs_parquet)
    n_bio = 645
    bio_canon = set(drugs.iloc[:n_bio]["canonical_smiles"].dropna().astype(str))
    raw_smiles = sorted(set(ext["smiles_a"].dropna().astype(str)) | set(ext["smiles_b"].dropna().astype(str)))

    def _canon(s: str) -> str | None:
        mol = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(mol) if mol is not None else None

    canon_set = sorted({c for c in (_canon(s) for s in raw_smiles) if c})
    unseen = [c for c in canon_set if c not in bio_canon]
    seen = [c for c in canon_set if c in bio_canon]

    # unified mapping from canonical SMILES -> unified_index / drug_id
    canon_to_unified: dict[str, tuple[int, str, str]] = {}
    for row in drugs.itertuples(index=False):
        smi = str(getattr(row, "canonical_smiles", "") or "")
        if not smi or smi in canon_to_unified:
            continue
        uid = int(getattr(row, "unified_index"))
        did = str(getattr(row, "drug_id", "") or "")
        dbids = str(getattr(row, "db_ids", "") or "")
        canon_to_unified[smi] = (uid, did, dbids)

    out: list[dict[str, Any]] = []
    # New BioSNAP-extended drug nodes start at 645 in sorted canonical SMILES order.
    for j, smi in enumerate(unseen):
        mol = Chem.MolFromSmiles(smi)
        ik = inchi.MolToInchiKey(mol) if mol is not None else ""
        mapped = canon_to_unified.get(smi)
        out.append(
            {
                "unseen_rank": j,
                "canonical_smiles": smi,
                "inchikey": ik,
                "unified_index": int(mapped[0]) if mapped else None,
                "unified_drug_id": mapped[1] if mapped else None,
                "drugbank_ids": mapped[2] if mapped else "",
                "in_biosnap_unified": bool(mapped and int(mapped[0]) < n_bio),
                "biosnap_ext_drug_node": int(n_bio + j),
            }
        )
    stats = {
        "n_external_csv_rows": int(len(ext)),
        "n_external_unique_raw_smiles": int(len(raw_smiles)),
        "n_external_unique_canonical_smiles": int(len(canon_set)),
        "n_biosnap_unified_drugs": int(n_bio),
        "n_external_smiles_seen_in_biosnap": int(len(seen)),
        "n_external_smiles_unseen_in_biosnap": int(len(unseen)),
        "n_unseen_mapped_to_unified_drugs": int(sum(1 for r in out if r["unified_index"] is not None)),
        "n_unseen_unmapped_to_unified_drugs": int(sum(1 for r in out if r["unified_index"] is None)),
    }
    return out, stats


def _edges_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for res in results:
        for e in res.get("edges", []):
            row = {
                "canonical_smiles": e.get("canonical_smiles", res["canonical_smiles"]),
                "inchikey": e.get("inchikey", res["inchikey"]),
                "unified_index": e.get("unified_index"),
                "unified_drug_id": e.get("unified_drug_id"),
                "drugbank_ids": e.get("drugbank_ids", ""),
                "in_biosnap_unified": bool(e.get("in_biosnap_unified", False)),
                "biosnap_ext_drug_node": int(e.get("biosnap_ext_drug_node", -1)),
                "protein_key": e.get("protein_key", ""),
                "protein_name": e.get("protein_name", ""),
                "gene_symbol": e.get("gene_symbol", ""),
                "all_gene_symbols": e.get("all_gene_symbols", ""),
                "edge_kind": e.get("edge_kind", "target"),
                "source": e.get("source", ""),
                "chembl_id": e.get("chembl_id", ""),
                "target_chembl_id": e.get("target_chembl_id", ""),
                "target_pref_name": e.get("target_pref_name", ""),
                "target_type": e.get("target_type", ""),
                "target_organism": e.get("target_organism", ""),
                "mechanism_of_action": e.get("mechanism_of_action", ""),
                "action_type": e.get("action_type", ""),
                "pubchem_cid": str(e.get("pubchem_cid", "") or ""),
                "pubchem_title": e.get("pubchem_title", ""),
                "pubchem_gene_id": str(e.get("pubchem_gene_id", "") or ""),
                "evidence": e.get("evidence", ""),
                "unified_kg_relation": 3 if e.get("edge_kind") == "target" else 4,
                "unified_kg_relation_name": "drugbank_target" if e.get("edge_kind") == "target" else "drugbank_enzyme",
            }
            rows.append(row)
    if not rows:
        return pd.DataFrame(
            columns=[
                "canonical_smiles", "inchikey", "unified_index", "unified_drug_id", "drugbank_ids",
                "in_biosnap_unified", "biosnap_ext_drug_node", "protein_key", "protein_name",
                "gene_symbol", "all_gene_symbols", "edge_kind", "source", "chembl_id",
                "target_chembl_id", "target_pref_name", "target_type", "target_organism",
                "mechanism_of_action", "action_type", "pubchem_cid", "pubchem_title",
                "pubchem_gene_id", "evidence", "unified_kg_relation", "unified_kg_relation_name",
            ]
        )
    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["unified_index", "canonical_smiles", "protein_key", "edge_kind"],
        na_position="last",
    ).reset_index(drop=True)
    return df


def _drugs_summary_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        edges = r.get("edges", [])
        kinds = [str(e.get("edge_kind", "")) for e in edges]
        sources = sorted({str(e.get("source", "")) for e in edges if e.get("source")})
        rows.append(
            {
                "unseen_rank": r.get("unseen_rank"),
                "canonical_smiles": r.get("canonical_smiles"),
                "inchikey": r.get("inchikey"),
                "unified_index": r.get("unified_index"),
                "unified_drug_id": r.get("unified_drug_id"),
                "in_biosnap_unified": bool(r.get("in_biosnap_unified", False)),
                "status": r.get("status"),
                "errors": " | ".join(r.get("errors", [])),
                "chembl_id": r.get("chembl_id", ""),
                "chembl_pref_name": r.get("chembl_pref_name", ""),
                "chembl_mechanism_count": r.get("chembl_mechanism_count", 0),
                "chembl_targets_fetched": r.get("chembl_targets_fetched", 0),
                "pubchem_cid": r.get("pubchem_cid"),
                "pubchem_title": r.get("pubchem_title", ""),
                "n_edges": int(len(edges)),
                "n_proteins": int(len({e.get("protein_key") for e in edges})),
                "n_target_edges": int(sum(1 for k in kinds if k == "target")),
                "n_enzyme_edges": int(sum(1 for k in kinds if k == "enzyme")),
                "n_transporter_edges": int(sum(1 for k in kinds if k == "transporter")),
                "sources": "|".join(sources),
                "edge_kinds": "|".join(sorted(set(kinds))),
                "elapsed_seconds": r.get("elapsed_seconds"),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["unseen_rank", "canonical_smiles"]).reset_index(drop=True)


def build_enriched_kgs(
    edges_df: pd.DataFrame,
    unseen_drugs: list[dict[str, Any]],
    biosnap_kg_path: Path,
    unified_kg_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_bio_sha_before = sha256_file(biosnap_kg_path)
    base_uni_sha_before = sha256_file(unified_kg_path)
    base_bio = torch.load(biosnap_kg_path, map_location="cpu", weights_only=False)
    base_uni = torch.load(unified_kg_path, map_location="cpu", weights_only=False)
    now = datetime.now(timezone.utc).isoformat()

    # ---- BioSNAP extended KG (3 relations) for frozen blind evaluation ----
    n_bio_drugs = int(base_bio["num_drugs"])  # 645
    base_bio_nodes = int(base_bio["num_nodes"])  # 4293
    base_bio_genes = base_bio_nodes - n_bio_drugs  # 3648
    unseen_smiles = sorted(set(str(r["canonical_smiles"]) for r in unseen_drugs))
    n_ext = len(unseen_smiles)
    smile_to_ext_idx = {s: i for i, s in enumerate(unseen_smiles)}

    protein_keys_bio = sorted(set(str(x) for x in edges_df["protein_key"].dropna().tolist())) if len(edges_df) else []
    bio_prot_index = {pk: base_bio_nodes + n_ext + i for i, pk in enumerate(protein_keys_bio)}

    # Shift original BioSNAP gene nodes by n_ext; drug nodes 0..644 unchanged.
    ei_bio = base_bio["edge_index"].clone().long()
    et_bio = base_bio["edge_type"].clone().long()
    is_gene = ei_bio >= n_bio_drugs
    ei_bio[is_gene] = ei_bio[is_gene] + n_ext

    # New external drug nodes 645..645+n_ext-1; add bidirectional drug->protein
    # edges (relation 0 targets / relation 1 targeted_by).
    src_add: list[int] = []
    dst_add: list[int] = []
    et_add: list[int] = []
    seen_pair_drugprot: set[tuple[int, int]] = set()
    for row in edges_df.itertuples(index=False):
        smi = str(getattr(row, "canonical_smiles"))
        ext_i = smile_to_ext_idx.get(smi)
        if ext_i is None:
            continue
        dn = n_bio_drugs + ext_i
        pn = bio_prot_index.get(str(getattr(row, "protein_key")))
        if pn is None:
            continue
        if (dn, pn) in seen_pair_drugprot:
            continue
        seen_pair_drugprot.add((dn, pn))
        src_add.extend([dn, pn])
        dst_add.extend([pn, dn])
        et_add.extend([0, 1])
    if src_add:
        bio_ei_ext = torch.cat(
            [ei_bio, torch.tensor([src_add, dst_add], dtype=torch.long)], dim=1
        )
        bio_et_ext = torch.cat(
            [et_bio, torch.tensor(et_add, dtype=torch.long)], dim=0
        )
    else:
        bio_ei_ext, bio_et_ext = ei_bio, et_bio
    bio_num_nodes = base_bio_nodes + n_ext + len(protein_keys_bio)
    bio_num_drugs = n_bio_drugs + n_ext
    bio_kg_ext = {
        "edge_index": bio_ei_ext,
        "edge_type": bio_et_ext,
        "num_nodes": int(bio_num_nodes),
        "num_drugs": int(bio_num_drugs),
        "num_relations": int(base_bio.get("num_relations", 3)),
        "relations": list(base_bio.get("relations", ["targets", "targeted_by", "ppi"])),
        "n_biosnap_drugs": int(n_bio_drugs),
        "n_biosnap_genes": int(base_bio_genes),
        "n_external_drug_nodes": int(n_ext),
        "n_new_protein_nodes": int(len(protein_keys_bio)),
        "unseen_smiles": unseen_smiles,
        "unseen_smiles_to_drug_node": {s: int(n_bio_drugs + smile_to_ext_idx[s]) for s in unseen_smiles},
        "protein_keys": protein_keys_bio,
        "protein_key_to_node": bio_prot_index,
        "enriched_drug_nodes": sorted(
            {n_bio_drugs + smile_to_ext_idx[str(r.canonical_smiles)] for r in edges_df.itertuples(index=False) if str(r.canonical_smiles) in smile_to_ext_idx}
        ),
        "n_enrichment_drug_protein_pairs": int(len(seen_pair_drugprot)),
        "n_enrichment_edges": int(len(et_add)),
        "base_kg_path": str(biosnap_kg_path),
        "base_kg_sha256": base_bio_sha_before,
        "created_at": now,
        "provenance": "Phase 2 unseen-drug KG enrichment; drug-protein target/enzyme/transporter edges only (no DDI edges).",
    }
    bio_kg_path = out_dir / "kg_biosnap_extended_enriched.pt"
    torch.save(bio_kg_ext, bio_kg_path)

    # ---- Unified 5-relation KG schema artifact ----
    n_uni_base_nodes = int(base_uni["num_nodes"])  # 10995
    n_uni_base_drugs = int(base_uni["num_drugs"])  # 4800
    uni_relations = list(base_uni.get("relations", []))
    base_uni_ei = base_uni["edge_index"].clone().long()
    base_uni_et = base_uni["edge_type"].clone().long()

    # 7 unseen external drugs absent from unified drugs are appended as new drug nodes.
    mapped_to_uni: dict[str, int] = {}
    for r in unseen_drugs:
        if r.get("unified_index") is not None:
            mapped_to_uni[str(r["canonical_smiles"])] = int(r["unified_index"])
    unmapped_smiles = sorted(
        str(r["canonical_smiles"]) for r in unseen_drugs if r.get("unified_index") is None
    )
    n_unmapped = len(unmapped_smiles)
    appended_drug_node = {s: n_uni_base_drugs + i for i, s in enumerate(unmapped_smiles)}

    # Shift all original non-drug (protein/gene) endpoints by +n_unmapped so the
    # first num_drugs nodes remain drugs.
    ei_uni = base_uni_ei.clone()
    is_non_drug = ei_uni >= n_uni_base_drugs
    ei_uni[is_non_drug] = ei_uni[is_non_drug] + n_unmapped
    protein_keys_uni = protein_keys_bio
    uni_prot_offset = n_uni_base_nodes + n_unmapped
    uni_prot_index = {pk: uni_prot_offset + i for i, pk in enumerate(protein_keys_uni)}

    u_src: list[int] = []
    u_dst: list[int] = []
    u_rel: list[int] = []
    seen_uni_edges: set[tuple[int, int, int]] = set()
    rel_kind_map = {"target": 3, "enzyme": 4, "transporter": 4}
    for row in edges_df.itertuples(index=False):
        smi = str(row.canonical_smiles)
        dn = mapped_to_uni.get(smi)
        if dn is None:
            dn = appended_drug_node.get(smi)
        pn = uni_prot_index.get(str(row.protein_key))
        if dn is None or pn is None:
            continue
        rel = int(rel_kind_map.get(str(row.edge_kind), 3))
        key = (int(dn), int(pn), rel)
        if key in seen_uni_edges:
            continue
        seen_uni_edges.add(key)
        u_src.append(int(dn))
        u_dst.append(int(pn))
        u_rel.append(rel)
    if u_src:
        uni_ei_new = torch.cat(
            [ei_uni, torch.tensor([u_src, u_dst], dtype=torch.long)], dim=1
        )
        uni_et_new = torch.cat(
            [base_uni_et, torch.tensor(u_rel, dtype=torch.long)], dim=0
        )
    else:
        uni_ei_new, uni_et_new = ei_uni, base_uni_et
    uni_num_nodes = n_uni_base_nodes + n_unmapped + len(protein_keys_uni)
    uni_num_drugs = n_uni_base_drugs + n_unmapped
    uni_kg_enriched = {
        "edge_index": uni_ei_new,
        "edge_type": uni_et_new,
        "num_nodes": int(uni_num_nodes),
        "num_drugs": int(uni_num_drugs),
        "num_relations": int(base_uni.get("num_relations", len(uni_relations))),
        "relations": uni_relations,
        "n_base_nodes": int(n_uni_base_nodes),
        "n_base_drugs": int(n_uni_base_drugs),
        "n_appended_unmapped_drugs": int(n_unmapped),
        "appended_drug_smiles": unmapped_smiles,
        "appended_drug_smiles_to_node": appended_drug_node,
        "protein_keys": protein_keys_uni,
        "protein_key_to_node": uni_prot_index,
        "enrichment_relation_map": {
            "target": 3,
            "enzyme": 4,
            "transporter": 4,
            "note": "target -> rel 3 drugbank_target; enzyme/transporter -> rel 4 drugbank_enzyme (existing 5-relation unified KG schema)",
        },
        "n_enrichment_edges": int(len(u_rel)),
        "base_kg_path": str(unified_kg_path),
        "base_kg_sha256": base_uni_sha_before,
        "created_at": now,
    }
    uni_kg_path = out_dir / "kg_unified_enriched.pt"
    torch.save(uni_kg_enriched, uni_kg_path)

    # ---- Leakage & integrity audit ----
    base_bio_sha_after = sha256_file(biosnap_kg_path)
    base_uni_sha_after = sha256_file(unified_kg_path)
    added_bio_ei = bio_ei_ext[:, ei_bio.shape[1]:] if src_add else bio_ei_ext[:, :0]
    added_uni_ei = uni_ei_new[:, ei_uni.shape[1]:] if u_src else uni_ei_new[:, :0]
    bio_added_drug_to_drug = int(
        ((added_bio_ei[0] < bio_num_drugs) & (added_bio_ei[1] < bio_num_drugs)).sum().item()
    ) if added_bio_ei.numel() else 0
    uni_added_drug_to_drug = int(
        ((added_uni_ei[0] < uni_num_drugs) & (added_uni_ei[1] < uni_num_drugs)).sum().item()
    ) if added_uni_ei.numel() else 0
    bio_selfloops = int((bio_ei_ext[0] == bio_ei_ext[1]).sum().item())
    uni_selfloops = int((uni_ei_new[0] == uni_ei_new[1]).sum().item())
    audit = {
        "n_ddi_edges_added_biosnap_extended": bio_added_drug_to_drug,
        "n_ddi_edges_added_unified": uni_added_drug_to_drug,
        "zero_test_pair_ddi_leakage": bool(bio_added_drug_to_drug == 0 and uni_added_drug_to_drug == 0),
        "bio_self_loops": bio_selfloops,
        "unified_self_loops": uni_selfloops,
        "base_biosnap_kg_sha256_before": base_bio_sha_before,
        "base_biosnap_kg_sha256_after": base_bio_sha_after,
        "base_biosnap_kg_unchanged": bool(base_bio_sha_before == base_bio_sha_after),
        "base_unified_kg_sha256_before": base_uni_sha_before,
        "base_unified_kg_sha256_after": base_uni_sha_after,
        "base_unified_kg_unchanged": bool(base_uni_sha_before == base_uni_sha_after),
        "new_edges_are_drug_protein_only": bool(bio_added_drug_to_drug == 0 and uni_added_drug_to_drug == 0),
        "note": "No DDI pair labels or drug-drug edges were fetched or created; enrichment adds only drug->protein edges.",
    }
    kg_info = {
        "biosnap_extended": {
            "path": str(bio_kg_path),
            "sha256": sha256_file(bio_kg_path),
            "size_bytes": int(bio_kg_path.stat().st_size),
            "num_nodes": int(bio_num_nodes),
            "num_drugs": int(bio_num_drugs),
            "num_relations": int(bio_kg_ext["num_relations"]),
            "relations": bio_kg_ext["relations"],
            "n_biosnap_drugs": int(n_bio_drugs),
            "n_external_drug_nodes": int(n_ext),
            "n_new_protein_nodes": int(len(protein_keys_bio)),
            "n_enrichment_drug_protein_pairs": int(len(seen_pair_drugprot)),
            "n_enrichment_edges": int(len(et_add)),
        },
        "unified_enriched": {
            "path": str(uni_kg_path),
            "sha256": sha256_file(uni_kg_path),
            "size_bytes": int(uni_kg_path.stat().st_size),
            "num_nodes": int(uni_num_nodes),
            "num_drugs": int(uni_num_drugs),
            "num_relations": int(uni_kg_enriched["num_relations"]),
            "relations": uni_relations,
            "n_base_nodes": int(n_uni_base_nodes),
            "n_base_drugs": int(n_uni_base_drugs),
            "n_appended_unmapped_drugs": int(n_unmapped),
            "n_new_protein_nodes": int(len(protein_keys_uni)),
            "n_enrichment_edges": int(len(u_rel)),
            "enrichment_relation_map": uni_kg_enriched["enrichment_relation_map"],
        },
        "leakage_audit": audit,
    }
    return kg_info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Enrich unseen external drugs' KG neighborhood (Phase 2 stretch).")
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            p.add_argument(flag, action="store_true", default=None)
        elif isinstance(v, int):
            p.add_argument(flag, type=int, default=None)
        elif isinstance(v, float):
            p.add_argument(flag, type=float, default=None)
        else:
            p.add_argument(flag, type=str, default=None)
    add_logging_args(p)
    args = p.parse_args(argv)
    cfg = dict(DEFAULTS)
    for k in DEFAULTS:
        val = getattr(args, k, None)
        if val is not None:
            cfg[k] = val
    return args, cfg


def main(argv=None) -> int:
    args, cfg = parse_args(argv)
    t0 = time.time()
    out_dir = Path(cfg["output_dir"])
    kg_out_dir = Path(cfg["kg_output_dir"])
    cache_dir = Path(cfg["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    kg_out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(
        "enrich_unseen_kg",
        level=args.log_level,
        log_file=args.log_file or str(out_dir / "kg_enrichment.log"),
    )
    log_event(logger, "start", config={k: v for k, v in cfg.items() if k != "log_file"})

    drugs, data_stats = load_unseen_drugs(Path(cfg["external_csv"]), Path(cfg["drugs_parquet"]))
    events = [{"event": "unseen_drugs_loaded", **data_stats}]
    log_event(logger, "unseen_drugs_loaded", **data_stats)

    max_drugs = int(cfg.get("max_drugs", 0) or 0)
    target_drugs = drugs[:max_drugs] if max_drugs > 0 else drugs
    fetcher = JsonFetcher(
        cache_dir,
        timeout=float(cfg["timeout"]),
        retries=int(cfg["retries"]),
        sleep=float(cfg["sleep"]),
    )
    agg_cache_dir = cache_dir / "aggregate"
    agg_cache_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    n_total = len(target_drugs)
    t_fetch = time.time()
    with ThreadPoolExecutor(max_workers=max(1, int(cfg["workers"]))) as ex:
        futs = {
            ex.submit(enrich_one_drug, d, fetcher, agg_cache_dir, bool(cfg["refresh"])): d
            for d in target_drugs
        }
        for i, fut in enumerate(as_completed(futs), 1):
            d = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # pragma: no cover - defensive
                res = {
                    "canonical_smiles": d["canonical_smiles"],
                    "inchikey": d.get("inchikey", ""),
                    "unified_index": d.get("unified_index"),
                    "unified_drug_id": d.get("unified_drug_id"),
                    "in_biosnap_unified": bool(d.get("in_biosnap_unified", False)),
                    "status": "error",
                    "errors": [f"worker:{type(e).__name__}:{e}"],
                    "edges": [],
                    "n_edges": 0,
                    "elapsed_seconds": 0.0,
                }
            res["unseen_rank"] = int(d["unseen_rank"])
            res["biosnap_ext_drug_node"] = int(d["biosnap_ext_drug_node"])
            for e in res.get("edges", []):
                e["unseen_rank"] = int(d["unseen_rank"])
                e["biosnap_ext_drug_node"] = int(d["biosnap_ext_drug_node"])
            results.append(res)
            if res.get("status") != "ok":
                errors.append({"canonical_smiles": d["canonical_smiles"], "errors": res.get("errors", [])})
            if i % 25 == 0 or i == n_total:
                n_enriched = sum(1 for r in results if r.get("n_edges", 0) > 0)
                log_event(
                    logger,
                    "enrich_progress",
                    done=i,
                    total=n_total,
                    enriched_so_far=n_enriched,
                    errors_so_far=len(errors),
                    elapsed_seconds=round(time.time() - t_fetch, 1),
                )
    results.sort(key=lambda r: int(r["unseen_rank"]))
    fetch_elapsed = round(time.time() - t_fetch, 2)

    edges_df = _edges_to_dataframe(results)
    drugs_df = _drugs_summary_dataframe(results)
    edges_parquet = kg_out_dir / "enrichment_edges.parquet"
    edges_csv = out_dir / "kg_enrichment_edges.csv"
    drugs_csv = out_dir / "kg_enrichment_drugs.csv"
    edges_parquet.parent.mkdir(parents=True, exist_ok=True)
    edges_df.to_parquet(edges_parquet, index=False)
    edges_df.to_csv(edges_csv, index=False)
    drugs_df.to_csv(drugs_csv, index=False)
    log_event(
        logger,
        "enrichment_table_saved",
        n_edge_rows=int(len(edges_df)),
        n_drugs=int(len(drugs_df)),
        edges_parquet=str(edges_parquet),
        edges_csv=str(edges_csv),
        drugs_csv=str(drugs_csv),
    )

    # Build enriched KG artifacts only for a complete run (or if forced).
    complete_unseen = len(target_drugs) == len(drugs) and max_drugs == 0
    build_ok = False
    kg_info: dict[str, Any] = {"status": "skipped_partial_or_failed"}
    if complete_unseen or bool(cfg.get("force_build_kg", False)):
        try:
            kg_info = build_enriched_kgs(
                edges_df,
                drugs,
                Path(cfg["biosnap_kg"]),
                Path(cfg["unified_kg"]),
                kg_out_dir,
            )
            build_ok = True
            log_event(
                logger,
                "enriched_kgs_built",
                biosnap_ext_num_nodes=kg_info["biosnap_extended"]["num_nodes"],
                biosnap_ext_edges=kg_info["biosnap_extended"]["n_enrichment_edges"],
                unified_num_nodes=kg_info["unified_enriched"]["num_nodes"],
                unified_edges=kg_info["unified_enriched"]["n_enrichment_edges"],
                leakage_audit=kg_info["leakage_audit"],
            )
        except Exception as e:
            logger.exception("KG build failed")
            kg_info = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    else:
        log_event(logger, "kg_build_skipped", reason="partial_run (max_drugs or incomplete unseen set)")

    # Coverage / summary
    n_processed = len(results)
    n_enriched_drugs = int(sum(1 for r in results if r.get("n_edges", 0) > 0))
    n_zero_edge_drugs = int(n_processed - n_enriched_drugs)
    n_error_drugs = int(sum(1 for r in results if r.get("status") != "ok"))
    kind_counts = {k: int((edges_df["edge_kind"] == k).sum()) if len(edges_df) else 0 for k in ["target", "enzyme", "transporter"]}
    source_counts = {
        str(k): int(v)
        for k, v in (edges_df["source"].value_counts().to_dict().items() if len(edges_df) else [])
    }
    n_unique_pairs = int(
        len(set(zip(edges_df["canonical_smiles"].astype(str), edges_df["protein_key"].astype(str))))
    ) if len(edges_df) else 0
    n_unique_proteins = int(edges_df["protein_key"].nunique()) if len(edges_df) else 0
    chembl_hit_drugs = int(sum(1 for r in results if r.get("chembl_id")))
    chembl_mech_drugs = int(sum(1 for r in results if int(r.get("chembl_mechanism_count", 0)) > 0))
    pubchem_hit_drugs = int(sum(1 for r in results if r.get("pubchem_cid") is not None))
    pubchem_gene_drugs = int(sum(1 for r in results if len(r.get("pubchem_gene_ids", []) or []) > 0))
    zero_edge_smiles = sorted(
        r["canonical_smiles"] for r in results if int(r.get("n_edges", 0)) == 0
    )
    warnings: list[str] = []
    if not complete_unseen:
        warnings.append(
            f"Partial run: processed {n_processed}/{len(drugs)} unseen drugs; KG artifacts may be skipped."
        )
    if n_error_drugs > 0:
        warnings.append(f"{n_error_drugs} drugs had fetch errors (partial/error status); rerun to retry uncached failures.")
    if build_ok:
        if not kg_info["leakage_audit"]["zero_test_pair_ddi_leakage"]:
            warnings.append("DDI edge leakage audit failed")
        if not kg_info["leakage_audit"]["base_biosnap_kg_unchanged"]:
            warnings.append("Base BioSNAP kg.pt changed unexpectedly")
        if not kg_info["leakage_audit"]["base_unified_kg_unchanged"]:
            warnings.append("Base unified kg_unified.pt changed unexpectedly")
    cache_stats = dict(fetcher.stats)
    cache_stats["cache_dir"] = str(cache_dir)
    cache_stats["n_cache_files"] = int(fetcher.count_cache_files())
    coverage = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "phase2_unseen_kg_enrichment",
        "elapsed_seconds": round(time.time() - t0, 3),
        "fetch_elapsed_seconds": fetch_elapsed,
        "config": {k: v for k, v in cfg.items() if k != "log_file"},
        "device": "cpu",
        "unseen_external_drugs": int(len(drugs)),
        "unseen_drugs_processed": int(n_processed),
        "unseen_drugs_enriched": int(n_enriched_drugs),
        "unseen_drugs_with_zero_edges": int(n_zero_edge_drugs),
        "unseen_drugs_error_status": int(n_error_drugs),
        "drug_coverage_rate": float(n_enriched_drugs / max(n_processed, 1)),
        "data_stats": data_stats,
        "chembl_molecule_hits": int(chembl_hit_drugs),
        "chembl_drugs_with_mechanisms": int(chembl_mech_drugs),
        "pubchem_fallback_cid_hits": int(pubchem_hit_drugs),
        "pubchem_fallback_gene_hits": int(pubchem_gene_drugs),
        "n_edge_rows": int(len(edges_df)),
        "n_unique_drug_protein_pairs": int(n_unique_pairs),
        "n_unique_proteins": int(n_unique_proteins),
        "edges_by_kind": kind_counts,
        "edges_by_source": source_counts,
        "drugs_with_edges_by_source": {
            "chembl": int(sum(1 for r in results if any(e.get("source") == "chembl" for e in r.get("edges", [])))),
            "pubchem": int(sum(1 for r in results if any(e.get("source") == "pubchem" for e in r.get("edges", [])))),
        },
        "cache_stats": cache_stats,
        "outputs": {
            "edges_parquet": str(edges_parquet),
            "edges_parquet_sha256": sha256_file(edges_parquet),
            "edges_csv": str(edges_csv),
            "edges_csv_sha256": sha256_file(edges_csv),
            "drugs_csv": str(drugs_csv),
            "drugs_csv_sha256": sha256_file(drugs_csv),
            "kg_enrichment_dir": str(kg_out_dir),
            "kg_info": kg_info,
        },
        "zero_edge_smiles": zero_edge_smiles,
        "errors": errors,
        "warnings": warnings,
    }
    coverage_path = out_dir / "kg_enrichment_coverage.json"
    save_json(coverage_path, coverage)
    log_event(
        logger,
        "completed",
        coverage=str(coverage_path),
        unseen_drugs=int(len(drugs)),
        processed=n_processed,
        enriched=n_enriched_drugs,
        zero_edge=n_zero_edge_drugs,
        edge_rows=int(len(edges_df)),
        unique_proteins=n_unique_proteins,
        edges_by_kind=kind_counts,
        edges_by_source=source_counts,
        kg_build_ok=build_ok,
        warnings=warnings,
    )
    print(
        json.dumps(
            {
                "coverage_json": str(coverage_path),
                "unseen_drugs": int(len(drugs)),
                "processed": n_processed,
                "enriched_drugs": n_enriched_drugs,
                "zero_edge_drugs": n_zero_edge_drugs,
                "drug_coverage_rate": round(n_enriched_drugs / max(n_processed, 1), 4),
                "n_edge_rows": int(len(edges_df)),
                "n_unique_proteins": n_unique_proteins,
                "edges_by_kind": kind_counts,
                "edges_by_source": source_counts,
                "kg_build_ok": build_ok,
                "warnings": warnings,
            },
            indent=2,
        )
    )
    return 0 if not warnings else 1


if __name__ == "__main__":
    raise SystemExit(main())
