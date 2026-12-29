"""Resolve SMILES/InChIKey for DrugBank edge drugs and build the 2,223-d features.

Deterministic resolution cascade per DrugBank ID:
    drugbank-id -> cas-number -> name  ->  cached PubChem -> ChEMBL lookup

All query responses (hits and misses) are cached in a JSONL query cache so the
script is resumable and reproducible offline.  Validated RDKit structures are
written to Parquet together with provenance columns and a separate NPZ feature
layer (2,223 dims = Morgan r2/r3 + MACCS + 6 descriptors + 2 warm-similarity
dims) plus an explicit ``has_smiles`` / ``structure_source`` modality flag.

Usage:
    python scripts/build_structure_cache.py --output-dir data/structure_cache
"""

from __future__ import annotations

import argparse
import json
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

from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.structure import (
    BASE_FEATURE_DIM,
    FULL_FEATURE_DIM,
    canonicalize_smiles,
    compute_feature_bundle,
)

DEFAULT_LOCAL_SMILES = (
    ROOT / ".venv-2" / "Lib" / "site-packages" / "numpy" / "random" / "tests" / "data" / "drug_smiles.csv"
)


class RateLimiter:
    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.min_interval
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.min_interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class QueryCache:
    """Thread-safe append-only JSONL cache keyed by (provider, key_type, query_key)."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[tuple[str, str, str], dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (str(rec.get("provider")), str(rec.get("key_type")), str(rec.get("query_key")))
                self._data[key] = rec
        path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(provider: str, key_type: str, query_key: str) -> tuple[str, str, str]:
        return (provider, key_type, query_key)

    def get(self, provider: str, key_type: str, query_key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._data.get(self.key(provider, key_type, query_key))

    def put(self, record: dict[str, Any]) -> None:
        key = self.key(record["provider"], record["key_type"], record["query_key"])
        with self._lock:
            self._data[key] = record
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _http_json(url: str, timeout: float = 15.0) -> tuple[int, dict[str, Any] | None, str | None]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "NEXUSDDI-structure-cache/1.0 (research; contact: local)",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), json.loads(data), None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return 404, None, None
        return int(exc.code), None, f"http_{exc.code}"
    except Exception as exc:  # network/timeout/json errors
        return 0, None, f"{type(exc).__name__}:{exc}"


def query_pubchem(value: str, limiter: RateLimiter) -> dict[str, Any]:
    limiter.wait()
    encoded = urllib.parse.quote(str(value), safe="")
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{encoded}/property/InChIKey,CanonicalSMILES/JSON"
    )
    status, payload, err = _http_json(url)
    if status == 404:
        return {"status": "miss", "raw_smiles": None, "inchikey": None, "error": None}
    if err or payload is None:
        return {"status": "error", "raw_smiles": None, "inchikey": None, "error": err or f"http_{status}"}
    try:
        props = payload["PropertyTable"]["Properties"]
        if not props:
            return {"status": "miss", "raw_smiles": None, "inchikey": None, "error": None}
        p = props[0]
        raw = (
            p.get("CanonicalSMILES")
            or p.get("ConnectivitySMILES")
            or p.get("SMILES")
            or p.get("IsomericSMILES")
        )
        return {
            "status": "hit" if raw else "miss",
            "raw_smiles": raw,
            "inchikey": p.get("InChIKey"),
            "error": None,
            "provider_id": p.get("CID"),
        }
    except Exception as exc:
        return {"status": "error", "raw_smiles": None, "inchikey": None, "error": f"parse_error:{exc}"}


def query_chembl(value: str, limiter: RateLimiter) -> dict[str, Any]:
    limiter.wait()
    encoded = urllib.parse.quote(str(value), safe="")
    urls = [
        "https://www.ebi.ac.uk/chembl/api/data/molecule.json?"
        f"molecule_synonyms__molecule_synonym__iexact={encoded}&limit=1",
        "https://www.ebi.ac.uk/chembl/api/data/molecule.json?"
        f"pref_name__iexact={encoded}&limit=1",
    ]
    last_err = None
    for url in urls:
        status, payload, err = _http_json(url)
        if err:
            last_err = err
            continue
        try:
            mols = (payload or {}).get("molecules") or []
            if not mols:
                continue
            struct = mols[0].get("molecule_structures") or {}
            raw = struct.get("canonical_smiles")
            if raw:
                return {
                    "status": "hit",
                    "raw_smiles": raw,
                    "inchikey": struct.get("standard_inchi_key"),
                    "error": None,
                    "provider_id": mols[0].get("molecule_chembl_id"),
                }
        except Exception as exc:
            last_err = f"parse_error:{exc}"
    return {"status": "miss" if last_err is None else "error", "raw_smiles": None, "inchikey": None, "error": last_err}


def load_local_smiles(path: Path) -> dict[str, dict[str, Any]]:
    """Validated local cached SMILES map keyed by DrugBank ID (no network)."""
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    try:
        df = pd.read_csv(path)
    except Exception:
        return out
    if "drug_id" not in df.columns or "smiles" not in df.columns:
        return out
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    for did, smi in zip(df["drug_id"].astype(str), df["smiles"].astype(str)):
        canon, ik, err = canonicalize_smiles(smi)
        if canon is None:
            continue
        out[did.strip()] = {
            "status": "hit",
            "raw_smiles": smi,
            "canonical_smiles": canon,
            "inchikey": ik,
            "error": None,
            "fetch_timestamp": mtime,
        }
    return out


def _resolve_one(
    drug: dict[str, Any],
    *,
    cache: QueryCache,
    providers: list[str],
    rate_limiters: dict[str, RateLimiter],
    local_smiles: dict[str, dict[str, Any]],
    offline: bool,
    network_call_counter: dict[str, int],
    counter_lock: threading.Lock,
) -> dict[str, Any]:
    did = drug["drugbank_id"]
    keys: list[tuple[str, str]] = [("drugbank_id", did)]
    if drug.get("cas_number"):
        keys.append(("cas_number", str(drug["cas_number"]).strip()))
    if drug.get("name"):
        keys.append(("name", str(drug["name"]).strip()))

    attempts: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for key_type, query_key in keys:
        if not query_key or query_key.lower() == "nan":
            continue
        for provider in providers:
            if provider == "local_drug_smiles":
                if key_type != "drugbank_id":
                    continue
                local_hit = local_smiles.get(query_key)
                if local_hit:
                    return {
                        "drugbank_id": did,
                        "source": "local_drug_smiles_cache",
                        "key_type": "drugbank_id",
                        "query_key": query_key,
                        "raw_smiles": local_hit["raw_smiles"],
                        "inchikey": local_hit["inchikey"],
                        "canonical_smiles": local_hit["canonical_smiles"],
                        "fetch_timestamp": local_hit["fetch_timestamp"],
                        "rdkit_valid": True,
                        "error": None,
                        "attempts": attempts,
                    }
                attempts.append({"provider": provider, "key_type": key_type, "query_key": query_key, "status": "miss"})
                continue

            cached = cache.get(provider, key_type, query_key)
            if cached is not None and cached.get("status") in ("hit", "miss"):
                res = cached
            else:
                if offline:
                    attempts.append({"provider": provider, "key_type": key_type, "query_key": query_key, "status": "offline"})
                    continue
                with counter_lock:
                    network_call_counter["calls"] += 1
                if provider == "pubchem":
                    res = query_pubchem(query_key, rate_limiters["pubchem"])
                elif provider == "chembl":
                    res = query_chembl(query_key, rate_limiters["chembl"])
                else:
                    res = {"status": "error", "error": f"unknown_provider:{provider}", "raw_smiles": None, "inchikey": None}
                record = {
                    "provider": provider,
                    "key_type": key_type,
                    "query_key": query_key,
                    "fetch_timestamp": datetime.now(timezone.utc).isoformat(),
                    **res,
                }
                cache.put(record)
                res = record
            attempts.append(
                {
                    "provider": provider,
                    "key_type": key_type,
                    "query_key": query_key,
                    "status": res.get("status"),
                    "error": res.get("error"),
                }
            )
            if res.get("status") != "hit":
                continue
            raw = res.get("raw_smiles")
            canon, ik, err = canonicalize_smiles(raw)
            if canon is None:
                attempts[-1]["rdkit_error"] = err
                continue
            return {
                "drugbank_id": did,
                "source": f"{provider}:{key_type}",
                "key_type": key_type,
                "query_key": query_key,
                "raw_smiles": raw,
                "inchikey": res.get("inchikey") or ik,
                "canonical_smiles": canon,
                "fetch_timestamp": res.get("fetch_timestamp") or now_iso,
                "rdkit_valid": True,
                "error": None,
                "attempts": attempts,
            }

    return {
        "drugbank_id": did,
        "source": "unresolved",
        "key_type": None,
        "query_key": None,
        "raw_smiles": None,
        "inchikey": None,
        "canonical_smiles": None,
        "fetch_timestamp": now_iso,
        "rdkit_valid": False,
        "error": "no_provider_hit" if not offline else "offline_no_hit",
        "attempts": attempts,
    }


def load_biosnap_warm_smiles() -> tuple[list[str], str]:
    processed = ROOT / "data" / "processed"
    smiles_map_path = processed / "smiles_map.json"
    pairs_path = processed / "pairs.pt"
    if not smiles_map_path.exists():
        return [], "unavailable"
    smiles_map = json.loads(smiles_map_path.read_text(encoding="utf-8"))
    warm_smiles: list[str] = []
    if pairs_path.exists():
        try:
            pairs = torch.load(pairs_path, map_location="cpu", weights_only=False)
            drug_ids = list(pairs.get("drug_ids", []))
            cold = {str(x) for x in pairs.get("cold_drugs", [])}
            if drug_ids:
                for idx, did in enumerate(drug_ids):
                    if str(idx) in cold:
                        continue
                    smi = smiles_map.get(str(did))
                    if smi:
                        warm_smiles.append(smi)
                return warm_smiles, f"biosnap_warm_drugs:{len(warm_smiles)}"
        except Exception:
            pass
    warm_smiles = [str(v) for v in smiles_map.values() if v]
    return warm_smiles, f"biosnap_all_drugs:{len(warm_smiles)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, default=ROOT / "data" / "drugbank_edges_from_clean.csv")
    parser.add_argument("--drugs", type=Path, default=ROOT / "data" / "drugbank_drugs_dedup.csv")
    parser.add_argument("--local-smiles", type=Path, default=DEFAULT_LOCAL_SMILES)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "structure_cache")
    parser.add_argument("--cache-file", type=Path, default=None)
    parser.add_argument("--providers", default="local_drug_smiles,pubchem,chembl")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--pubchem-min-interval", type=float, default=0.21)
    parser.add_argument("--chembl-min-interval", type=float, default=0.30)
    parser.add_argument("--limit", type=int, default=0, help="Optional debug limit on edge drugs.")
    parser.add_argument("--offline", action="store_true", help="Use cache + local map only; no network.")
    parser.add_argument("--ignore-cache", action="store_true", help="Re-query hits as well (misses still cached unless --ignore-cache-misses).")
    parser.add_argument("--refresh-cache", action="store_true", help="Ignore existing query cache completely.")
    parser.add_argument("--no-tanimoto", action="store_true", help="Skip saving the full pairwise Tanimoto matrix.")
    parser.add_argument("--warm-reference", choices=["biosnap", "all"], default="biosnap")
    add_logging_args(parser)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging("build_structure_cache", level=args.log_level, log_file=args.log_file)
    cache_file = args.cache_file or (out_dir / "query_cache.jsonl")
    if args.refresh_cache and cache_file.exists():
        backup = cache_file.with_suffix(".jsonl.bak")
        cache_file.replace(backup)
        log_event(log, "query_cache_backed_up", path=str(cache_file), backup=str(backup))
    cache = QueryCache(cache_file)

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    allowed = {"local_drug_smiles", "pubchem", "chembl"}
    unknown = [p for p in providers if p not in allowed]
    if unknown:
        raise ValueError(f"Unknown providers: {unknown}")
    if args.offline:
        providers = [p for p in providers if p == "local_drug_smiles"]
    log_event(
        log,
        "start",
        edges=str(args.edges),
        drugs=str(args.drugs),
        output_dir=str(out_dir),
        providers=providers,
        offline=bool(args.offline),
        cache_file=str(cache_file),
    )

    # ---- drug universe from edge file -------------------------------------
    edges = pd.read_csv(args.edges, usecols=["drugbank_id1", "drugbank_id2"], dtype=str)
    edge_drugs = sorted(
        set(edges["drugbank_id1"].astype(str).str.strip())
        | set(edges["drugbank_id2"].astype(str).str.strip())
    )
    if args.limit and args.limit > 0:
        edge_drugs = edge_drugs[: args.limit]

    meta_cols = [
        "drugbank-id", "name", "cas-number", "type", "groups", "description",
        "targets", "enzymes", "average-mass", "monoisotopic-mass", "created", "updated",
    ]
    drugs_df = pd.read_csv(args.drugs, usecols=meta_cols, dtype=str, low_memory=False)
    drugs_df = drugs_df.drop_duplicates(subset=["drugbank-id"]).set_index("drugbank-id")
    drug_rows: list[dict[str, Any]] = []
    for did in edge_drugs:
        if did in drugs_df.index:
            rec = drugs_df.loc[did].to_dict()
        else:
            rec = {c: None for c in meta_cols if c != "drugbank-id"}
        rec["drugbank_id"] = did
        drug_rows.append(rec)
    log_event(log, "drug_universe_loaded", n_edge_drugs=len(edge_drugs), n_meta_matched=int(sum(d in drugs_df.index for d in edge_drugs)))

    local_smiles = load_local_smiles(args.local_smiles)
    log_event(log, "local_smiles_loaded", path=str(args.local_smiles), n_valid=int(len(local_smiles)))
    rate_limiters = {
        "pubchem": RateLimiter(args.pubchem_min_interval),
        "chembl": RateLimiter(args.chembl_min_interval),
    }
    counter = {"calls": 0}
    counter_lock = threading.Lock()

    # If ignore_cache, remove hits from in-memory cache view (still allows miss reuse unless refresh)
    if args.ignore_cache:
        cache._data = {k: v for k, v in cache._data.items() if v.get("status") != "hit"}

    results: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    done = 0
    if args.max_workers <= 1:
        for row in drug_rows:
            res = _resolve_one(
                row, cache=cache, providers=providers, rate_limiters=rate_limiters,
                local_smiles=local_smiles, offline=args.offline,
                network_call_counter=counter, counter_lock=counter_lock,
            )
            results[row["drugbank_id"]] = res
            done += 1
            if done % 100 == 0:
                log_event(log, "progress", resolved=sum(1 for r in results.values() if r["rdkit_valid"]), done=done, total=len(drug_rows), network_calls=counter["calls"], elapsed_s=round(time.time() - t0, 1))
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            futures = {
                pool.submit(
                    _resolve_one,
                    row,
                    cache=cache,
                    providers=providers,
                    rate_limiters=rate_limiters,
                    local_smiles=local_smiles,
                    offline=args.offline,
                    network_call_counter=counter,
                    counter_lock=counter_lock,
                ): row["drugbank_id"]
                for row in drug_rows
            }
            for fut in as_completed(futures):
                did = futures[fut]
                res = fut.result()
                results[did] = res
                done += 1
                if done % 100 == 0:
                    log_event(
                        log,
                        "progress",
                        resolved=sum(1 for r in results.values() if r["rdkit_valid"]),
                        done=done,
                        total=len(drug_rows),
                        network_calls=counter["calls"],
                        elapsed_s=round(time.time() - t0, 1),
                    )

    # ---- assemble metadata table in deterministic order --------------------
    records: list[dict[str, Any]] = []
    for row in drug_rows:
        did = row["drugbank_id"]
        res = results[did]
        source = res["source"]
        has_smiles = bool(res["rdkit_valid"])
        records.append(
            {
                "drugbank_id": did,
                "source": source,
                "structure_source": source,
                "query_key": res.get("query_key"),
                "key_type": res.get("key_type"),
                "inchikey": res.get("inchikey"),
                "canonical_smiles": res.get("canonical_smiles"),
                "fetch_timestamp": res.get("fetch_timestamp"),
                "raw_smiles": res.get("raw_smiles"),
                "rdkit_valid": bool(res.get("rdkit_valid")),
                "has_smiles": has_smiles,
                "error": res.get("error"),
                "name": row.get("name"),
                "cas_number": row.get("cas-number"),
                "type": row.get("type"),
                "groups": row.get("groups"),
                "description_present": bool(row.get("description") not in (None, "", "nan")) if pd.notna(row.get("description")) else bool(row.get("description")),
                "targets_present": bool(pd.notna(row.get("targets")) and str(row.get("targets")).strip() not in ("", "nan")),
                "enzymes_present": bool(pd.notna(row.get("enzymes")) and str(row.get("enzymes")).strip() not in ("", "nan")),
                "average_mass": row.get("average-mass"),
                "monoisotopic_mass": row.get("monoisotopic-mass"),
                "lookup_attempts": json.dumps(res.get("attempts", []), ensure_ascii=False),
            }
        )
    meta_df = pd.DataFrame(records)
    # enforce required column order first
    required_cols = ["drugbank_id", "source", "query_key", "inchikey", "canonical_smiles", "fetch_timestamp"]
    other_cols = [c for c in meta_df.columns if c not in required_cols]
    meta_df = meta_df[required_cols + other_cols]
    meta_path = out_dir / "structure_cache.parquet"
    meta_df.to_parquet(meta_path, index=False)

    # ---- RDKit feature layer (2,223-d) -------------------------------------
    smiles_list = [
        (str(s) if (pd.notna(s) and str(s).strip()) else None)
        for s in meta_df["canonical_smiles"].tolist()
    ]
    warm_smiles: list[str] = []
    warm_ref_name = "none"
    if args.warm_reference == "biosnap":
        warm_smiles, warm_ref_name = load_biosnap_warm_smiles()
    feature_bundle = compute_feature_bundle(
        smiles_list,
        warm_reference_smiles=warm_smiles if warm_smiles else None,
        compute_tanimoto=True,
    )
    features_path = out_dir / "structure_features.npz"
    np.savez_compressed(
        features_path,
        drugbank_ids=meta_df["drugbank_id"].to_numpy(dtype=str),
        features=feature_bundle["features"].astype(np.float32),
        base_features=feature_bundle["base_features"].astype(np.float32),
        has_smiles=feature_bundle["has_smiles"].astype(bool),
        structure_source=meta_df["structure_source"].astype(str).to_numpy(),
        canonical_smiles=meta_df["canonical_smiles"].fillna("").astype(str).to_numpy(),
        inchikey=meta_df["inchikey"].fillna("").astype(str).to_numpy(),
        max_warm=feature_bundle["max_warm"].astype(np.float32),
        top5_warm=feature_bundle["top5_warm"].astype(np.float32),
        desc_mean=feature_bundle["desc_mean"].astype(np.float32),
        desc_std=feature_bundle["desc_std"].astype(np.float32),
        feature_dim=np.array([FULL_FEATURE_DIM], dtype=np.int64),
        base_feature_dim=np.array([BASE_FEATURE_DIM], dtype=np.int64),
    )
    if not args.no_tanimoto:
        np.save(out_dir / "tanimoto_matrix.npy", feature_bundle["tanimoto"].astype(np.float32))

    # ---- coverage summary ---------------------------------------------------
    source_counts = meta_df["structure_source"].value_counts().to_dict()
    provider_counts: dict[str, int] = {}
    for src, cnt in source_counts.items():
        prov = str(src).split(":", 1)[0]
        provider_counts[prov] = provider_counts.get(prov, 0) + int(cnt)
    type_counts = meta_df["type"].fillna("unknown").value_counts().to_dict()
    resolved_by_type = (
        meta_df.groupby(meta_df["type"].fillna("unknown"))["has_smiles"].agg(["sum", "count"]).to_dict("index")
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "edges_file": str(args.edges),
        "drugs_file": str(args.drugs),
        "local_smiles_file": str(args.local_smiles),
        "cache_file": str(cache_file),
        "providers": providers,
        "offline": bool(args.offline),
        "n_edge_drugs": int(len(meta_df)),
        "n_resolved_has_smiles": int(meta_df["has_smiles"].sum()),
        "n_unresolved_missing_structure": int((~meta_df["has_smiles"].astype(bool)).sum()),
        "coverage_fraction": float(meta_df["has_smiles"].mean()) if len(meta_df) else 0.0,
        "structure_source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "provider_counts": provider_counts,
        "drug_type_counts": {str(k): int(v) for k, v in type_counts.items()},
        "resolved_by_drug_type": {
            str(k): {"resolved": int(v.get("sum", 0)), "total": int(v.get("count", 0))}
            for k, v in resolved_by_type.items()
        },
        "rdkit_invalid_provider_hits": int(
            sum(
                1
                for r in results.values()
                for a in r.get("attempts", [])
                if a.get("rdkit_error")
            )
        ),
        "feature_dim": int(feature_bundle["feature_dim"]),
        "base_feature_dim": int(feature_bundle["base_features"].shape[1]),
        "warm_reference": warm_ref_name,
        "warm_reference_smiles": int(len(warm_smiles)),
        "n_valid_features": int(feature_bundle["n_valid"]),
        "n_missing_features": int(feature_bundle["n_missing"]),
        "network_calls": int(counter["calls"]),
        "elapsed_seconds": round(time.time() - t0, 2),
        "outputs": {
            "structure_cache_parquet": str(meta_path),
            "structure_features_npz": str(features_path),
            "tanimoto_matrix_npy": None if args.no_tanimoto else str(out_dir / "tanimoto_matrix.npy"),
        },
    }
    summary_path = out_dir / "coverage_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_event(
        log,
        "completed",
        n_edge_drugs=summary["n_edge_drugs"],
        n_resolved=summary["n_resolved_has_smiles"],
        coverage=round(summary["coverage_fraction"], 4),
        feature_dim=summary["feature_dim"],
        elapsed_s=summary["elapsed_seconds"],
        output=str(out_dir),
    )


if __name__ == "__main__":
    main()
