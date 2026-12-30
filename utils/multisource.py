"""Multi-source dataset assembly for NEXUSDDI.

Loads BioSNAP (processed tensors), Mendeley DDI, DrugBank DDI, and the external
blind table; canonicalizes every source to undirected pairs *before* any split;
filters edges with invalid endpoints; resolves drug identity through canonical
SMILES; aggregates real-label-only severity supervision; builds a unified KG
with DrugBank target/enzyme relations; and records exact overlap / dedup stats.

Public entry point:
    build_multisource(...) -> dict of DataFrames + artifacts + summary
    save_multisource_bundle(...) -> writes parquet/torch/json artifacts
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from utils.ddi_types import load_ddi_type_mapping
from utils.logging_utils import log_event
from utils.pair_utils import canonical_pair, canonicalize_edge_table
from utils.structure import canonicalize_smiles

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SEV_BINS = (33, 80)  # BioSNAP effect-count bins -> 0/1/2 (same as train.py)
DEFAULT_LOCAL_SMILES = (
    ROOT / ".venv-2" / "Lib" / "site-packages" / "numpy" / "random" / "tests" / "data" / "drug_smiles.csv"
)


def _event(logger: logging.Logger | None, event: str, **fields: Any) -> None:
    log_event(logger or log, event, **fields)


def _canonical_biosnap_severity(effect_count: int) -> int:
    c1, c2 = SEV_BINS
    return 0 if effect_count <= c1 else (1 if effect_count <= c2 else 2)


def _pair_overlap(a: set, b: set) -> dict[str, Any]:
    inter = a & b
    union = a | b
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "n_overlap": int(len(inter)),
        "fraction_of_a": float(len(inter) / len(a)) if a else 0.0,
        "fraction_of_b": float(len(inter) / len(b)) if b else 0.0,
        "jaccard": float(len(inter) / len(union)) if union else 0.0,
    }


def _set_overlap(a: set, b: set) -> dict[str, Any]:
    return _pair_overlap(a, b)


def _read_structure_cache(structure_cache_dir: Path) -> dict[str, dict[str, Any]]:
    pq = structure_cache_dir / "structure_cache.parquet"
    if not pq.exists():
        return {}
    df = pd.read_parquet(pq)
    out: dict[str, dict[str, Any]] = {}
    for row in df.itertuples(index=False):
        did = str(getattr(row, "drugbank_id")).strip()
        out[did] = {
            "has_smiles": bool(getattr(row, "has_smiles")),
            "canonical_smiles": "" if pd.isna(getattr(row, "canonical_smiles")) else str(getattr(row, "canonical_smiles")),
            "inchikey": "" if pd.isna(getattr(row, "inchikey")) else str(getattr(row, "inchikey")),
            "structure_source": str(getattr(row, "structure_source", "unresolved_missing_structure")),
        }
    return out


def _read_local_smiles(local_smiles_path: Path) -> dict[str, str]:
    if not local_smiles_path.exists():
        return {}
    try:
        df = pd.read_csv(local_smiles_path, dtype=str)
    except Exception:
        return {}
    if "drug_id" not in df.columns or "smiles" not in df.columns:
        return {}
    out: dict[str, str] = {}
    for did, smi in zip(df["drug_id"].dropna().astype(str), df["smiles"].dropna().astype(str)):
        out[did.strip()] = smi.strip()
    return out


def load_biosnap(processed_dir: Path) -> dict[str, Any]:
    graphs = torch.load(processed_dir / "drug_graphs.pt", map_location="cpu", weights_only=False)
    kg = torch.load(processed_dir / "kg.pt", map_location="cpu", weights_only=False)
    pairs = torch.load(processed_dir / "pairs.pt", map_location="cpu", weights_only=False)
    n_drugs = int(kg["num_drugs"])
    drug_ids = [str(x) for x in pairs.get("drug_ids", [])][:n_drugs]
    if len(drug_ids) != n_drugs:
        drug_ids = [str(i) for i in range(n_drugs)]
    smiles_list: list[str] = []
    canon_smiles: list[str] = []
    has_smiles: list[bool] = []
    for i in range(n_drugs):
        g = graphs[i]
        smi = getattr(g, "smiles", None) or ""
        smiles_list.append(str(smi))
        canon, _ik, err = canonicalize_smiles(smi) if smi else (None, None, "missing")
        if canon:
            canon_smiles.append(canon)
            has_smiles.append(True)
        else:
            canon_smiles.append("")
            has_smiles.append(False)
    drugs = pd.DataFrame(
        {
            "unified_index": np.arange(n_drugs, dtype=np.int64),
            "biosnap_index": np.arange(n_drugs, dtype=np.int64),
            "biosnap_drug_id": drug_ids,
            "biosnap_smiles": smiles_list,
            "canonical_smiles": canon_smiles,
            "has_smiles": has_smiles,
            "structure_source": ["biosnap_rdkit" if x else "missing" for x in has_smiles],
        }
    )

    effect_count = pairs.get("effect_count", {})
    sev_of: dict[tuple[int, int], int] = {}
    for k, v in effect_count.items():
        a, b = int(k[0]), int(k[1])
        sev_of[canonical_pair(a, b)] = _canonical_biosnap_severity(int(v))

    pos_rows = [canonical_pair(int(a), int(b)) for a, b in pairs.get("pos", [])]
    neg_rows = [canonical_pair(int(a), int(b)) for a, b in pairs.get("neg", [])]
    # Record canonicalization accounting without reordering the already-canonical
    # integer pair list.
    pos_df = pd.DataFrame(
        {
            "id1": [p[0] for p in pos_rows],
            "id2": [p[1] for p in pos_rows],
            "label": np.ones(len(pos_rows), dtype=np.int64),
            "severity_label": [sev_of.get(p, -100) for p in pos_rows],
            "severity_loss_mask": [1 if p in sev_of else 0 for p in pos_rows],
        }
    )
    neg_df = pd.DataFrame(
        {
            "id1": [p[0] for p in neg_rows],
            "id2": [p[1] for p in neg_rows],
            "label": np.zeros(len(neg_rows), dtype=np.int64),
            "severity_label": [-100] * len(neg_rows),
            "severity_loss_mask": [0] * len(neg_rows),
        }
    )
    edges = pd.concat([pos_df, neg_df], ignore_index=True)
    edges["source"] = "biosnap"
    self_loops = int((edges["id1"] == edges["id2"]).sum()) if len(edges) else 0
    if self_loops:
        edges = edges[edges["id1"] != edges["id2"]].reset_index(drop=True)
    dup = int(edges.duplicated(subset=["id1", "id2"]).sum())
    if dup:
        # Positive wins on duplicate; preserve any real severity label.
        edges = (
            edges.sort_values(["label", "severity_loss_mask"], ascending=False)
            .drop_duplicates(subset=["id1", "id2"], keep="first")
            .reset_index(drop=True)
        )
    stats = {
        "input_rows": int(len(pos_rows) + len(neg_rows)),
        "self_loops_dropped": self_loops,
        "invalid_endpoint_rows_dropped": 0,
        "unique_invalid_endpoints": 0,
        "rows_after_endpoint_filter": int(len(pos_rows) + len(neg_rows) - self_loops),
        "unique_undirected_pairs": int(len(edges)),
        "duplicate_rows_collapsed": dup,
        "positive_pairs": int((edges["label"] == 1).sum()),
        "negative_pairs": int((edges["label"] == 0).sum()),
    }
    return {
        "drugs": drugs,
        "edges": edges,
        "kg": kg,
        "n_drugs": n_drugs,
        "stats": stats,
        "pairs_meta": {
            "cold_drugs": list(pairs.get("cold_drugs", [])),
            "train_drugs": list(pairs.get("train_drugs", [])),
        },
    }


def _canonical_severity_for_type(mapping: dict[str, Any], interaction_type: str) -> int:
    return int(mapping["mapping"].get(str(interaction_type), 0))


def load_mendeley(
    mendeley_csv: Path,
    *,
    db_id_to_unified: dict[str, int],
    n_unified_drugs: int,
    ddi_types_path: Path,
    ddi_types_merged_path: Path,
    raw_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    df = raw_df if raw_df is not None else pd.read_csv(mendeley_csv, dtype=str)
    work = df.copy()
    work["drug1_id"] = work["drug1_id"].astype(str).str.strip()
    work["drug2_id"] = work["drug2_id"].astype(str).str.strip()
    work = work.dropna(subset=["drug1_id", "drug2_id"])
    observed_types = sorted(work["interaction_type"].dropna().astype(str).unique().tolist()) if "interaction_type" in work else []
    type_info = load_ddi_type_mapping(
        ddi_types_path, ddi_types_merged_path, observed_types=observed_types
    )
    valid_ids = set(db_id_to_unified.keys())
    canon_df, canon_stats = canonicalize_edge_table(
        work, "drug1_id", "drug2_id", valid_ids=valid_ids
    )
    # Severity is aggregated from *all* raw rows for the same canonical pair, not
    # just the retained first duplicate row.
    raw_a = work["drug1_id"].to_numpy()
    raw_b = work["drug2_id"].to_numpy()
    swap = raw_a > raw_b
    ca = np.where(swap, raw_b, raw_a)
    cb = np.where(swap, raw_a, raw_b)
    sev_vals = np.array(
        [
            _canonical_severity_for_type(type_info, t) if str(t) not in ("", "nan") else 0
            for t in work.get("interaction_type", pd.Series([""] * len(work))).astype(str)
        ],
        dtype=np.int64,
    )
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for a, b, sev, typ in zip(ca, cb, sev_vals, work.get("interaction_type", pd.Series([""] * len(work))).astype(str)):
        if a == b:
            continue
        if a not in valid_ids or b not in valid_ids:
            continue
        key = (str(a), str(b))
        rec = agg.get(key)
        if rec is None:
            agg[key] = {"max_sev": int(sev), "n_types": 1, "first_type": str(typ)}
        else:
            rec["max_sev"] = max(rec["max_sev"], int(sev))
            rec["n_types"] += 1

    if len(canon_df) == 0:
        edges = pd.DataFrame(
            columns=["id1", "id2", "label", "severity_label", "severity_loss_mask", "source", "mendeley_interaction_type", "mendeley_type_count"]
        )
    else:
        u1 = canon_df["drug1_id"].map(db_id_to_unified).astype(np.int64).to_numpy()
        u2 = canon_df["drug2_id"].map(db_id_to_unified).astype(np.int64).to_numpy()
        swap_i = u1 > u2
        id1 = np.where(swap_i, u2, u1)
        id2 = np.where(swap_i, u1, u2)
        # After mapping to unified ints re-sort and aggregate (mapping is injective
        # across DB ids, but two DB ids may bridge to the same unified node).
        rows: dict[tuple[int, int], dict[str, Any]] = {}
        for a, b, row in zip(id1, id2, canon_df.itertuples(index=False)):
            key = (int(a), int(b)) if int(a) <= int(b) else (int(b), int(a))
            rec = rows.get(key)
            # find original string pair for agg
            sa, sb = str(row.drug1_id), str(row.drug2_id)
            skey = (sa, sb) if sa <= sb else (sb, sa)
            ainfo = agg.get(skey, {"max_sev": 0, "n_types": 1, "first_type": ""})
            if rec is None:
                rows[key] = {
                    "id1": key[0],
                    "id2": key[1],
                    "max_sev": int(ainfo["max_sev"]),
                    "n_types": int(ainfo["n_types"]),
                    "first_type": ainfo["first_type"],
                }
            else:
                rec["max_sev"] = max(rec["max_sev"], int(ainfo["max_sev"]))
                rec["n_types"] += int(ainfo["n_types"])
        edges = pd.DataFrame(list(rows.values()))
        if len(edges):
            edges["label"] = 1
            edges["severity_label"] = edges["max_sev"].astype(np.int64)
            edges["severity_loss_mask"] = 1
            edges["source"] = "mendeley"
            edges["mendeley_interaction_type"] = edges["first_type"].astype(str)
            edges["mendeley_type_count"] = edges["n_types"].astype(np.int64)
            edges = edges.drop(columns=["max_sev", "n_types", "first_type"])
    stats = dict(canon_stats)
    stats.update(
        {
            "n_rows": int(len(df)),
            "positive_pairs": int(len(edges)),
            "type_mapping_source": type_info["source"],
            "n_observed_types": len(observed_types),
            "type_mapping_diagnostics": type_info["diagnostics"],
            "severity_label_counts": {
                str(int(k)): int(v) for k, v in edges["severity_label"].value_counts().sort_index().items()
            } if len(edges) else {},
        }
    )
    return {"edges": edges, "stats": stats, "type_info": type_info}


def load_drugbank(
    edges_csv: Path,
    *,
    valid_drug_ids: set[str],
    db_id_to_unified: dict[str, int],
) -> dict[str, Any]:
    df = pd.read_csv(edges_csv, dtype=str)
    canon_df, canon_stats = canonicalize_edge_table(
        df, "drugbank_id1", "drugbank_id2", valid_ids=valid_drug_ids
    )
    if len(canon_df) == 0:
        edges = pd.DataFrame(columns=["id1", "id2", "label", "severity_label", "severity_loss_mask", "source"])
    else:
        u1 = canon_df["drugbank_id1"].map(db_id_to_unified).astype(np.int64).to_numpy()
        u2 = canon_df["drugbank_id2"].map(db_id_to_unified).astype(np.int64).to_numpy()
        swap_i = u1 > u2
        id1 = np.where(swap_i, u2, u1)
        id2 = np.where(swap_i, u1, u2)
        edges = pd.DataFrame({"id1": id1, "id2": id2})
        edges["label"] = 1
        edges["severity_label"] = -100
        edges["severity_loss_mask"] = 0
        edges["source"] = "drugbank"
        # Two DB ids can bridge to the same BioSNAP node on rare occasions.
        if edges.duplicated(subset=["id1", "id2"]).any():
            before = len(edges)
            edges = edges.drop_duplicates(subset=["id1", "id2"]).reset_index(drop=True)
            canon_stats["post_bridge_duplicates_collapsed"] = int(before - len(edges))
    stats = dict(canon_stats)
    stats.update({"n_rows": int(len(df)), "positive_pairs": int(len(edges))})
    return {"edges": edges, "stats": stats}


def load_blind(
    blind_csv: Path,
    *,
    smiles_to_unified: dict[str, int],
    unified_canonical_smiles: dict[int, str],
) -> dict[str, Any]:
    """Load external blind CSV and map canonical SMILES to unified drugs/pairs."""
    df = pd.read_csv(blind_csv)
    if "smiles_a" not in df.columns or "smiles_b" not in df.columns:
        raise ValueError(f"blind CSV missing smiles_a/smiles_b columns: {list(df.columns)}")
    unique_smiles = sorted(set(df["smiles_a"].dropna().astype(str)) | set(df["smiles_b"].dropna().astype(str)))
    smi_canon: dict[str, str] = {}
    smi_invalid: dict[str, str] = {}
    for smi in unique_smiles:
        canon, _ik, err = canonicalize_smiles(smi)
        if canon:
            smi_canon[smi] = canon
        else:
            smi_canon[smi] = ""
            smi_invalid[smi] = str(err)
    canon_a = df["smiles_a"].astype(str).map(smi_canon)
    canon_b = df["smiles_b"].astype(str).map(smi_canon)
    valid_row = (canon_a.astype(str).str.len() > 0) & (canon_b.astype(str).str.len() > 0)
    id_a = canon_a.map(smiles_to_unified)
    id_b = canon_b.map(smiles_to_unified)
    both_mapped = id_a.notna() & id_b.notna()
    out = pd.DataFrame(
        {
            "smiles_a_canonical": canon_a,
            "smiles_b_canonical": canon_b,
            "label": df["label"].astype(int) if "label" in df.columns else np.ones(len(df), dtype=int),
            "valid_smiles": valid_row.to_numpy(),
            "id1_unified": np.where(both_mapped, np.minimum(id_a.fillna(-1).astype(np.int64), id_b.fillna(-1).astype(np.int64)), -1),
            "id2_unified": np.where(both_mapped, np.maximum(id_a.fillna(-1).astype(np.int64), id_b.fillna(-1).astype(np.int64)), -1),
            "both_mapped": both_mapped.to_numpy(),
        }
    )
    out["pair_key"] = [
        (a, b) if a <= b else (b, a)
        for a, b in zip(out["smiles_a_canonical"].astype(str), out["smiles_b_canonical"].astype(str))
    ]
    self_loops = int((out["smiles_a_canonical"] == out["smiles_b_canonical"]).sum())
    dup = int(out.duplicated(subset=["pair_key"]).sum())
    blind_pos_pairs = set(out.loc[(out["label"] == 1) & out["valid_smiles"], "pair_key"])
    blind_all_pairs = set(out.loc[out["valid_smiles"], "pair_key"])
    stats = {
        "n_rows": int(len(df)),
        "n_positive": int((out["label"] == 1).sum()),
        "n_negative": int((out["label"] == 0).sum()),
        "n_unique_drug_smiles_raw": len(unique_smiles),
        "n_unique_drug_smiles_valid": int(sum(1 for k in unique_smiles if smi_canon.get(k))),
        "invalid_smiles_count": len(smi_invalid),
        "n_unique_canonical_pairs": int(out.loc[out["valid_smiles"], "pair_key"].nunique()),
        "n_unique_positive_pairs": int(len(blind_pos_pairs)),
        "duplicate_pair_rows": dup,
        "self_loop_rows": self_loops,
        "rows_both_unified_mapped": int(both_mapped.sum()),
        "n_unique_valid_drug_canonical_smiles": len(
            {
                str(x)
                for x in pd.concat(
                    [
                        out.loc[out["valid_smiles"], "smiles_a_canonical"],
                        out.loc[out["valid_smiles"], "smiles_b_canonical"],
                    ]
                ).unique()
                if str(x)
            }
        ),
    }
    return {
        "pairs": out.drop(columns=["pair_key"]),
        "pair_keys_all": blind_all_pairs,
        "pair_keys_pos": blind_pos_pairs,
        "stats": stats,
    }


def _parse_be_ids(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return [tok.strip() for tok in text.replace(",", " ").split() if tok.strip()]


def build_unified_kg(
    biosnap_kg: dict[str, Any],
    drugs_df: pd.DataFrame,
    drugbank_meta: pd.DataFrame,
    *,
    db_aliases_by_unified: dict[int, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    base_n_drugs = int(biosnap_kg["num_drugs"])
    base_num_nodes = int(biosnap_kg["num_nodes"])
    n_base_genes = base_num_nodes - base_n_drugs
    n_drugs = int(len(drugs_df))
    base_edge_index = biosnap_kg["edge_index"].long()
    base_edge_type = biosnap_kg["edge_type"].long()
    base_relations = list(biosnap_kg.get("relations", ["targets", "targeted_by", "ppi"]))

    # Shift BioSNAP non-drug nodes so unified drugs keep 0..n_drugs-1.
    ei = base_edge_index.clone()
    drug_mask_src = ei[0] < base_n_drugs
    drug_mask_dst = ei[1] < base_n_drugs
    ei[0] = torch.where(drug_mask_src, ei[0], ei[0] - base_n_drugs + n_drugs)
    ei[1] = torch.where(drug_mask_dst, ei[1], ei[1] - base_n_drugs + n_drugs)

    meta_by_id = {}
    for row in drugbank_meta.itertuples(index=False):
        meta_by_id[str(getattr(row, "drugbank_id")).strip()] = row

    prot_ids: set[str] = set()
    target_edges: set[tuple[int, int]] = set()
    enzyme_edges: set[tuple[int, int]] = set()
    n_drugs_with_targets = 0
    n_drugs_with_enzymes = 0
    for uidx, aliases in db_aliases_by_unified.items():
        has_t = False
        has_e = False
        for did in aliases:
            row = meta_by_id.get(did)
            if row is None:
                continue
            tids = _parse_be_ids(getattr(row, "targets", None))
            eids = _parse_be_ids(getattr(row, "enzymes", None))
            if tids:
                has_t = True
                for pid in tids:
                    prot_ids.add(pid)
                    target_edges.add((int(uidx), pid))
            if eids:
                has_e = True
                for pid in eids:
                    prot_ids.add(pid)
                    enzyme_edges.add((int(uidx), pid))
        n_drugs_with_targets += int(has_t)
        n_drugs_with_enzymes += int(has_e)

    sorted_prots = sorted(prot_ids)
    prot_offset = n_drugs + n_base_genes
    prot_index = {pid: prot_offset + i for i, pid in enumerate(sorted_prots)}

    new_ei_src: list[int] = []
    new_ei_dst: list[int] = []
    new_rel: list[int] = []
    rel_target = len(base_relations)
    rel_enzyme = len(base_relations) + 1
    relations = base_relations + ["drugbank_target", "drugbank_enzyme"]
    for d, pid in sorted(target_edges):
        new_ei_src.append(d)
        new_ei_dst.append(prot_index[pid])
        new_rel.append(rel_target)
    for d, pid in sorted(enzyme_edges):
        new_ei_src.append(d)
        new_ei_dst.append(prot_index[pid])
        new_rel.append(rel_enzyme)

    if new_ei_src:
        full_ei = torch.cat(
            [ei, torch.tensor([new_ei_src, new_ei_dst], dtype=torch.long)], dim=1
        )
        full_et = torch.cat(
            [base_edge_type, torch.tensor(new_rel, dtype=torch.long)], dim=0
        )
    else:
        full_ei, full_et = ei, base_edge_type
    num_nodes = n_drugs + n_base_genes + len(sorted_prots)
    kg = {
        "edge_index": full_ei,
        "edge_type": full_et,
        "num_nodes": int(num_nodes),
        "num_drugs": int(n_drugs),
        "num_relations": int(len(relations)),
        "relations": relations,
        "n_biosnap_drugs": base_n_drugs,
        "n_biosnap_genes": n_base_genes,
        "n_drugbank_proteins": len(sorted_prots),
        "n_biosnap_edges": int(base_edge_type.numel()),
        "n_drugbank_target_edges": len(target_edges),
        "n_drugbank_enzyme_edges": len(enzyme_edges),
        "n_drugs_with_targets": int(n_drugs_with_targets),
        "n_drugs_with_enzymes": int(n_drugs_with_enzymes),
    }
    stats = {
        "num_nodes": int(num_nodes),
        "num_drugs": int(n_drugs),
        "num_relations": int(len(relations)),
        "relations": relations,
        "n_biosnap_drugs": base_n_drugs,
        "n_biosnap_genes": int(n_base_genes),
        "n_drugbank_proteins": len(sorted_prots),
        "n_biosnap_edges": int(base_edge_type.numel()),
        "n_drugbank_target_edges": len(target_edges),
        "n_drugbank_enzyme_edges": len(enzyme_edges),
        "n_drugs_with_targets": int(n_drugs_with_targets),
        "n_drugs_with_enzymes": int(n_drugs_with_enzymes),
        "total_edges": int(full_et.numel()),
    }
    return kg, stats


def build_multisource(
    *,
    processed_dir: Path | str = ROOT / "data" / "processed",
    mendeley_csv: Path | str = ROOT / "data" / "DDI_data (1).csv",
    drugbank_edges_csv: Path | str = ROOT / "data" / "drugbank_edges_from_clean.csv",
    drugbank_drugs_csv: Path | str = ROOT / "data" / "drugbank_drugs_dedup.csv",
    blind_csv: Path | str = ROOT / "data" / "external_ddi.csv",
    structure_cache_dir: Path | str = ROOT / "data" / "structure_cache",
    local_smiles_path: Path | str = DEFAULT_LOCAL_SMILES,
    ddi_types_path: Path | str = ROOT / "data" / "DDI_types.xlsx",
    ddi_types_merged_path: Path | str = ROOT / "data" / "DDI_types_merged.xlsx",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    processed_dir = Path(processed_dir)
    mendeley_csv = Path(mendeley_csv)
    drugbank_edges_csv = Path(drugbank_edges_csv)
    drugbank_drugs_csv = Path(drugbank_drugs_csv)
    blind_csv = Path(blind_csv)
    structure_cache_dir = Path(structure_cache_dir)
    _event(logger, "load_biosnap_start", processed_dir=str(processed_dir))
    biosnap = load_biosnap(processed_dir)
    _event(logger, "load_biosnap_done", **biosnap["stats"], n_drugs=biosnap["n_drugs"])

    biosnap_drugs = biosnap["drugs"]
    biosnap_id_to_idx = {int(r.biosnap_index): int(r.unified_index) for r in biosnap_drugs.itertuples(index=False)}
    biosnap_dr_id_to_idx = {str(r.biosnap_drug_id): int(r.unified_index) for r in biosnap_drugs.itertuples(index=False)}
    biosnap_canon_to_idx: dict[str, int] = {}
    for r in biosnap_drugs.itertuples(index=False):
        smi = str(r.canonical_smiles)
        if smi and smi not in biosnap_canon_to_idx:
            biosnap_canon_to_idx[smi] = int(r.unified_index)

    # ---- metadata / structures for DrugBank IDs -----------------------------
    db_meta = pd.read_csv(
        drugbank_drugs_csv,
        usecols=[
            "drugbank-id", "name", "type", "created", "updated", "cas-number",
            "targets", "enzymes", "average-mass", "monoisotopic-mass", "description",
        ],
        dtype=str,
    )
    db_meta["drugbank_id"] = db_meta["drugbank-id"].astype(str).str.strip()
    db_meta = db_meta.drop_duplicates(subset=["drugbank_id"], keep="first").reset_index(drop=True)
    valid_drug_ids = set(db_meta["drugbank_id"])

    struct_cache = _read_structure_cache(structure_cache_dir)
    local_smiles = _read_local_smiles(Path(local_smiles_path))

    # Canonicalize local-map fallback SMILES once for IDs not already in cache.
    local_canon_cache: dict[str, tuple[str, str]] = {}
    def _local_canon(did: str) -> tuple[str, str]:
        if did in local_canon_cache:
            return local_canon_cache[did]
        smi = local_smiles.get(did)
        if not smi:
            local_canon_cache[did] = ("", "")
            return local_canon_cache[did]
        canon, ik, err = canonicalize_smiles(smi)
        val = (canon or "", ik or "")
        local_canon_cache[did] = val
        return val

    def _db_structure(did: str) -> tuple[str, str, str, bool]:
        rec = struct_cache.get(did)
        if rec and rec.get("canonical_smiles"):
            return rec["canonical_smiles"], rec.get("inchikey", ""), rec.get("structure_source", "structure_cache"), True
        if rec and rec.get("has_smiles") is False:
            # Cache says unresolved; fall back to the local map only if present.
            pass
        canon, ik = _local_canon(did)
        if canon:
            return canon, ik, "local_drug_smiles", True
        if rec:
            return "", rec.get("inchikey", ""), rec.get("structure_source", "unresolved_missing_structure"), False
        return "", "", "unresolved_missing_structure", False

    # Determine DrugBank edge drug endpoints (valid metadata IDs) and Mendeley IDs.
    _event(logger, "load_drugbank_edges_start", path=str(drugbank_edges_csv))
    db_raw = pd.read_csv(drugbank_edges_csv, dtype=str)
    db_raw["drugbank_id1"] = db_raw["drugbank_id1"].astype(str).str.strip()
    db_raw["drugbank_id2"] = db_raw["drugbank_id2"].astype(str).str.strip()
    # apply validity filter early only to determine universe; detailed stats later
    valid_mask = db_raw["drugbank_id1"].isin(valid_drug_ids) & db_raw["drugbank_id2"].isin(valid_drug_ids)
    edge_db_ids = set(db_raw.loc[valid_mask, "drugbank_id1"]) | set(db_raw.loc[valid_mask, "drugbank_id2"])
    del db_raw

    _event(logger, "load_mendeley_raw_start", path=str(mendeley_csv))
    men_raw = pd.read_csv(mendeley_csv, dtype=str)
    men_raw["drug1_id"] = men_raw["drug1_id"].astype(str).str.strip()
    men_raw["drug2_id"] = men_raw["drug2_id"].astype(str).str.strip()
    men_raw = men_raw.dropna(subset=["drug1_id", "drug2_id"])
    men_valid_mask = men_raw["drug1_id"].isin(valid_drug_ids) & men_raw["drug2_id"].isin(valid_drug_ids)
    mendeley_db_ids = set(men_raw.loc[men_valid_mask, "drug1_id"]) | set(men_raw.loc[men_valid_mask, "drug2_id"])

    all_db_ids = sorted(edge_db_ids | mendeley_db_ids)
    # Identity bridge via canonical SMILES: DB ID -> BioSNAP node if same molecule.
    db_to_unified: dict[str, int] = {}
    db_canon_smiles: dict[str, str] = {}
    db_struct_source: dict[str, str] = {}
    db_struct_has: dict[str, bool] = {}
    db_inchikey: dict[str, str] = {}
    n_bridged_to_biosnap = 0
    next_idx = int(biosnap["n_drugs"])
    new_db_nodes: list[str] = []
    for did in all_db_ids:
        canon, ik, src, has = _db_structure(did)
        db_canon_smiles[did] = canon
        db_struct_source[did] = src
        db_struct_has[did] = bool(has)
        db_inchikey[did] = ik
        if canon and canon in biosnap_canon_to_idx:
            db_to_unified[did] = int(biosnap_canon_to_idx[canon])
            n_bridged_to_biosnap += 1
        else:
            db_to_unified[did] = next_idx
            new_db_nodes.append(did)
            next_idx += 1

    # Map BioSNAP drug IDs too (for consistency in lookups).
    db_to_unified.update(biosnap_dr_id_to_idx)

    _event(
        logger,
        "identity_bridge_done",
        n_all_db_ids=len(all_db_ids),
        n_bridged_to_biosnap=n_bridged_to_biosnap,
        n_new_db_nodes=len(new_db_nodes),
        n_unified_drugs=next_idx,
        n_db_with_canonical_smiles=sum(1 for v in db_canon_smiles.values() if v),
    )

    # ---- unified drugs table ------------------------------------------------
    unified_rows: list[dict[str, Any]] = []
    # aliases per unified index: DB IDs that mapped here
    db_aliases_by_unified: dict[int, list[str]] = defaultdict(list)
    for did in all_db_ids:
        db_aliases_by_unified[int(db_to_unified[did])].append(did)

    meta_by_id = {str(r.drugbank_id): r for r in db_meta.itertuples(index=False)}
    men_count_by_unified: Counter = Counter()
    for did in mendeley_db_ids:
        men_count_by_unified[int(db_to_unified[did])] += 1

    # Build unified drug table preserving BioSNAP indices first.
    uniq_indices = sorted(set(int(x) for x in db_to_unified.values()) | set(range(int(biosnap["n_drugs"]))))
    # ensure contiguous 0..n-1
    assert uniq_indices == list(range(len(uniq_indices))), "unified indices must be contiguous"

    biosnap_by_idx = {int(r.unified_index): r for r in biosnap_drugs.itertuples(index=False)}
    for uid in range(len(uniq_indices)):
        aliases = sorted(db_aliases_by_unified.get(uid, []))
        b_row = biosnap_by_idx.get(uid)
        in_biosnap = b_row is not None
        in_mendeley = any(did in mendeley_db_ids for did in aliases)
        in_drugbank = any(did in edge_db_ids for did in aliases)
        if in_biosnap:
            canonical_smiles = str(b_row.canonical_smiles)
            has_smiles = bool(b_row.has_smiles)
            structure_source = str(b_row.structure_source)
            drug_id = str(b_row.biosnap_drug_id)
            ik = ""
            for did in aliases:
                if db_inchikey.get(did):
                    ik = db_inchikey[did]
                    break
        else:
            # choose alias with canonical smiles if any
            chosen = None
            for did in aliases:
                if db_canon_smiles.get(did):
                    chosen = did
                    break
            if chosen is None and aliases:
                chosen = aliases[0]
            canonical_smiles = db_canon_smiles.get(chosen, "") if chosen else ""
            has_smiles = bool(canonical_smiles)
            structure_source = db_struct_source.get(chosen, "unresolved_missing_structure") if chosen else "unresolved_missing_structure"
            ik = db_inchikey.get(chosen, "") if chosen else ""
            drug_id = aliases[0] if aliases else f"unknown_{uid}"
        # drugbank metadata (first alias with row)
        row_meta = None
        for did in aliases:
            if did in meta_by_id:
                row_meta = meta_by_id[did]
                break
        targets = _parse_be_ids(getattr(row_meta, "targets", None)) if row_meta is not None else []
        enzymes = _parse_be_ids(getattr(row_meta, "enzymes", None)) if row_meta is not None else []
        unified_rows.append(
            {
                "unified_index": int(uid),
                "drug_id": drug_id,
                "source_ids": "|".join(aliases),
                "db_ids": "|".join(aliases),
                "biosnap_drug_id": str(b_row.biosnap_drug_id) if b_row is not None else None,
                "in_biosnap": bool(in_biosnap),
                "in_mendeley": bool(in_mendeley),
                "in_drugbank": bool(in_drugbank),
                "canonical_smiles": canonical_smiles,
                "inchikey": ik,
                "has_smiles": bool(has_smiles),
                "structure_source": structure_source,
                "drugbank_name": str(getattr(row_meta, "name", "") or "") if row_meta is not None else "",
                "drugbank_type": str(getattr(row_meta, "type", "") or "") if row_meta is not None else "",
                "created": str(getattr(row_meta, "created", "") or "") if row_meta is not None else "",
                "updated": str(getattr(row_meta, "updated", "") or "") if row_meta is not None else "",
                "cas_number": str(getattr(row_meta, "cas-number", "") or "") if row_meta is not None else "",
                "average_mass": pd.to_numeric(getattr(row_meta, "average-mass", None), errors="coerce") if row_meta is not None else np.nan,
                "monoisotopic_mass": pd.to_numeric(getattr(row_meta, "monoisotopic-mass", None), errors="coerce") if row_meta is not None else np.nan,
                "has_targets": bool(len(targets) > 0),
                "has_enzymes": bool(len(enzymes) > 0),
                "n_targets": int(len(targets)),
                "n_enzymes": int(len(enzymes)),
                "has_description": bool(
                    row_meta is not None
                    and getattr(row_meta, "description", None) is not None
                    and str(getattr(row_meta, "description")).strip() not in ("", "nan")
                ),
                "n_db_aliases": int(len([d for d in aliases if d in edge_db_ids or d in mendeley_db_ids])),
            }
        )
    drugs_df = pd.DataFrame(unified_rows)

    # canonical SMILES -> unified index lookup
    smiles_to_unified: dict[str, int] = {}
    for r in drugs_df.itertuples(index=False):
        smi = str(r.canonical_smiles)
        if smi and smi not in smiles_to_unified:
            smiles_to_unified[smi] = int(r.unified_index)
    unified_canonical_smiles = {
        int(r.unified_index): str(r.canonical_smiles)
        for r in drugs_df.itertuples(index=False)
        if str(r.canonical_smiles)
    }

    # ---- source edges -------------------------------------------------------
    mendeley = load_mendeley(
        mendeley_csv,
        db_id_to_unified=db_to_unified,
        n_unified_drugs=len(drugs_df),
        ddi_types_path=Path(ddi_types_path),
        ddi_types_merged_path=Path(ddi_types_merged_path),
        raw_df=men_raw,
    )
    del men_raw
    _event(logger, "mendeley_done", **{k: v for k, v in mendeley["stats"].items() if isinstance(v, (int, float, str, bool))})

    drugbank = load_drugbank(
        drugbank_edges_csv,
        valid_drug_ids=valid_drug_ids,
        db_id_to_unified=db_to_unified,
    )
    _event(logger, "drugbank_done", **{k: v for k, v in drugbank["stats"].items() if isinstance(v, (int, float, str, bool))})

    biosnap_edges = biosnap["edges"].copy()
    biosnap_edges["mendeley_interaction_type"] = ""
    biosnap_edges["mendeley_type_count"] = 0
    biosnap_label_map = {
        (int(a), int(b)): int(lab)
        for a, b, lab in zip(biosnap_edges["id1"], biosnap_edges["id2"], biosnap_edges["label"])
    }
    men_edges = mendeley["edges"].copy()
    if len(men_edges):
        men_edges["mendeley_type_count"] = men_edges["mendeley_type_count"].astype(np.int64)
    else:
        men_edges["mendeley_interaction_type"] = pd.Series(dtype=str)
        men_edges["mendeley_type_count"] = pd.Series(dtype=np.int64)
    db_edges = drugbank["edges"].copy()
    db_edges["mendeley_interaction_type"] = ""
    db_edges["mendeley_type_count"] = 0

    long_edges = pd.concat(
        [biosnap_edges, men_edges, db_edges],
        ignore_index=True,
        sort=False,
    )
    long_edges["source"] = long_edges["source"].astype(str)
    long_edges["severity_label"] = long_edges["severity_label"].fillna(-100).astype(np.int64)
    long_edges["severity_loss_mask"] = long_edges["severity_loss_mask"].fillna(0).astype(np.int64)
    long_edges["mendeley_type_count"] = long_edges["mendeley_type_count"].fillna(0).astype(np.int64)

    # ---- unified edge aggregation (positive wins; real-severity mask only) --
    _event(logger, "aggregate_unified_edges_start", n_long_rows=len(long_edges))
    group_cols = ["id1", "id2"]
    # Sort so positives and real severity come first, then groupby first/max.
    long_edges_sorted = long_edges.sort_values(
        ["id1", "id2", "label", "severity_loss_mask", "severity_label"],
        ascending=[True, True, False, False, False],
        kind="mergesort",
    )
    # Fast aggregation using groupby indices on sorted frame.
    keys = list(
        zip(
            long_edges_sorted["id1"].to_numpy(dtype=np.int64),
            long_edges_sorted["id2"].to_numpy(dtype=np.int64),
        )
    )
    n = len(keys)
    u_idx: list[int] = []
    first_start: list[int] = []
    prev = None
    for i, k in enumerate(keys):
        if k != prev:
            u_idx.append(i)
            prev = k
    bounds = u_idx + [n]

    src_arr = long_edges_sorted["source"].to_numpy()
    lab_arr = long_edges_sorted["label"].to_numpy(dtype=np.int64)
    sevm_arr = long_edges_sorted["severity_loss_mask"].to_numpy(dtype=np.int64)
    sevl_arr = long_edges_sorted["severity_label"].to_numpy(dtype=np.int64)
    men_type_arr = long_edges_sorted["mendeley_interaction_type"].astype(str).to_numpy()
    men_cnt_arr = long_edges_sorted["mendeley_type_count"].to_numpy(dtype=np.int64)

    unified_rows_edges: list[dict[str, Any]] = []
    n_conflict_pairs = 0
    for j in range(len(bounds) - 1):
        s, e = bounds[j], bounds[j + 1]
        k = keys[s]
        src_slice = src_arr[s:e]
        lab_slice = lab_arr[s:e]
        source_set = sorted(set(src_slice.tolist()))
        label = int(lab_slice.max())
        if len(set(lab_slice.tolist())) > 1:
            n_conflict_pairs += 1
        real_mask_pos = np.where((sevm_arr[s:e] == 1) & (lab_slice == 1))[0]
        if len(real_mask_pos) > 0:
            sev_mask = 1
            sev_label = int(sevl_arr[s:e][real_mask_pos].max())
        else:
            sev_mask = 0
            sev_label = -100
        men_types = [t for t in men_type_arr[s:e] if t]
        unified_rows_edges.append(
            {
                "id1": int(k[0]),
                "id2": int(k[1]),
                "label": label,
                "sources": "|".join(source_set),
                "source_biosnap": int("biosnap" in source_set),
                "source_mendeley": int("mendeley" in source_set),
                "source_drugbank": int("drugbank" in source_set),
                "n_sources": int(len(source_set)),
                "severity_label": int(sev_label),
                "severity_loss_mask": int(sev_mask),
                "biosnap_label": int(biosnap_label_map.get(k, -1)),
                "mendeley_interaction_type": men_types[0] if men_types else "",
                "mendeley_type_count": int(men_cnt_arr[s:e][source_slice_mask(src_slice, "mendeley")].sum()) if "mendeley" in source_set else 0,
            }
        )
    edges_unified = pd.DataFrame(unified_rows_edges)
    _event(
        logger,
        "aggregate_unified_edges_done",
        n_unified_pairs=len(edges_unified),
        n_conflict_pairs=n_conflict_pairs,
        n_positive=int((edges_unified["label"] == 1).sum()),
        n_negative=int((edges_unified["label"] == 0).sum()),
        n_severity_masked=int((edges_unified["severity_loss_mask"] == 1).sum()),
    )

    # ---- blind --------------------------------------------------------------
    _event(logger, "load_blind_start", path=str(blind_csv))
    blind = load_blind(
        blind_csv,
        smiles_to_unified=smiles_to_unified,
        unified_canonical_smiles=unified_canonical_smiles,
    )
    _event(logger, "load_blind_done", **{k: v for k, v in blind["stats"].items() if isinstance(v, (int, float, bool))})

    # ---- overlap stats ------------------------------------------------------
    biosnap_mask = edges_unified["source_biosnap"] == 1
    biosnap_pos_mask = biosnap_mask & (edges_unified["biosnap_label"] == 1)
    biosnap_neg_mask = biosnap_mask & (edges_unified["biosnap_label"] == 0)
    biosnap_pos_pairs = set(
        zip(
            edges_unified.loc[biosnap_pos_mask, "id1"].astype(int),
            edges_unified.loc[biosnap_pos_mask, "id2"].astype(int),
        )
    )
    biosnap_neg_pairs = set(
        zip(
            edges_unified.loc[biosnap_neg_mask, "id1"].astype(int),
            edges_unified.loc[biosnap_neg_mask, "id2"].astype(int),
        )
    )
    biosnap_all_pairs = set(
        zip(
            edges_unified.loc[biosnap_mask, "id1"].astype(int),
            edges_unified.loc[biosnap_mask, "id2"].astype(int),
        )
    )
    mendeley_pairs = set(zip(edges_unified.loc[edges_unified["source_mendeley"] == 1, "id1"].astype(int), edges_unified.loc[edges_unified["source_mendeley"] == 1, "id2"].astype(int)))
    drugbank_pairs = set(zip(edges_unified.loc[edges_unified["source_drugbank"] == 1, "id1"].astype(int), edges_unified.loc[edges_unified["source_drugbank"] == 1, "id2"].astype(int)))
    conflict_detail = {
        "n_pairs_with_source_label_conflict": int(n_conflict_pairs),
        "n_biosnap_negative_flipped_positive_by_other_source": int(((biosnap_mask) & (edges_unified["biosnap_label"] == 0) & (edges_unified["label"] == 1)).sum()),
        "n_pairs_positive_in_multiple_sources": int(((edges_unified[["source_biosnap", "source_mendeley", "source_drugbank"]].sum(axis=1) > 1) & (edges_unified["label"] == 1)).sum()),
        "n_biosnap_negatives_unchanged": int(len(biosnap_neg_pairs)),
        "n_biosnap_positives_original": int(len(biosnap_pos_pairs)),
    }

    # Blind pair keys on mapped unified ids (subset) and canonical smiles (exact).
    blind_mapped_mask = blind["pairs"]["both_mapped"].to_numpy()
    blind_mapped_pairs = set(
        zip(
            blind["pairs"].loc[blind_mapped_mask, "id1_unified"].astype(int),
            blind["pairs"].loc[blind_mapped_mask, "id2_unified"].astype(int),
        )
    )
    blind_pos_mapped_pairs = set(
        zip(
            blind["pairs"].loc[blind_mapped_mask & (blind["pairs"]["label"] == 1), "id1_unified"].astype(int),
            blind["pairs"].loc[blind_mapped_mask & (blind["pairs"]["label"] == 1), "id2_unified"].astype(int),
        )
    )
    # Source canonical smiles pair sets for exact smiles-based overlap with blind.
    unify_smiles_pair = lambda a, b: (a, b) if a <= b else (b, a)  # noqa: E731
    biosnap_smiles_set = {
        unify_smiles_pair(str(a), str(b))
        for a, b in zip(edges_unified.loc[biosnap_pos_mask, "id1"].map(unified_canonical_smiles), edges_unified.loc[biosnap_pos_mask, "id2"].map(unified_canonical_smiles))
        if a and b
    }
    mendeley_smiles_set = {
        unify_smiles_pair(str(a), str(b))
        for a, b in zip(edges_unified.loc[edges_unified["source_mendeley"] == 1, "id1"].map(unified_canonical_smiles), edges_unified.loc[edges_unified["source_mendeley"] == 1, "id2"].map(unified_canonical_smiles))
        if a and b
    }
    drugbank_smiles_set = {
        unify_smiles_pair(str(a), str(b))
        for a, b in zip(edges_unified.loc[edges_unified["source_drugbank"] == 1, "id1"].map(unified_canonical_smiles), edges_unified.loc[edges_unified["source_drugbank"] == 1, "id2"].map(unified_canonical_smiles))
        if a and b
    }
    blind_smiles_all = blind["pair_keys_all"]
    blind_smiles_pos = blind["pair_keys_pos"]
    pair_sets = {
        "biosnap_positive": biosnap_pos_pairs,
        "biosnap_all": biosnap_all_pairs,
        "mendeley": mendeley_pairs,
        "drugbank": drugbank_pairs,
        "blind_positive_mapped": blind_pos_mapped_pairs,
        "blind_all_mapped": blind_mapped_pairs,
    }
    pair_overlap: dict[str, Any] = {}
    names = list(pair_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pair_overlap[f"{a}__vs__{b}"] = _pair_overlap(pair_sets[a], pair_sets[b])
    smiles_overlap = {
        "blind_positive_vs_biosnap_positive": _pair_overlap(blind_smiles_pos, biosnap_smiles_set),
        "blind_positive_vs_mendeley": _pair_overlap(blind_smiles_pos, mendeley_smiles_set),
        "blind_positive_vs_drugbank": _pair_overlap(blind_smiles_pos, drugbank_smiles_set),
        "blind_all_vs_biosnap_positive": _pair_overlap(blind_smiles_all, biosnap_smiles_set),
        "blind_all_vs_drugbank": _pair_overlap(blind_smiles_all, drugbank_smiles_set),
        "biosnap_positive_vs_mendeley": _pair_overlap(biosnap_smiles_set, mendeley_smiles_set),
        "biosnap_positive_vs_drugbank": _pair_overlap(biosnap_smiles_set, drugbank_smiles_set),
        "mendeley_vs_drugbank": _pair_overlap(mendeley_smiles_set, drugbank_smiles_set),
    }
    # Drug overlap (unified indices and canonical smiles)
    biosnap_drug_set = set(drugs_df.loc[drugs_df["in_biosnap"], "unified_index"].astype(int))
    mendeley_drug_set = set(drugs_df.loc[drugs_df["in_mendeley"], "unified_index"].astype(int))
    drugbank_drug_set = set(drugs_df.loc[drugs_df["in_drugbank"], "unified_index"].astype(int))
    blind_unified_drugs = set(
        blind["pairs"].loc[blind["pairs"]["both_mapped"], ["id1_unified", "id2_unified"]].to_numpy().ravel().astype(int).tolist()
    )
    # blind drugs canonical smiles (independent of mapping)
    all_blind_canon_drugs: set[str] = set()
    for col in ("smiles_a_canonical", "smiles_b_canonical"):
        vals = blind["pairs"].loc[blind["pairs"]["valid_smiles"], col].astype(str)
        all_blind_canon_drugs |= set(v for v in vals if v)
    biosnap_smiles_drugs = set(drugs_df.loc[drugs_df["in_biosnap"] & (drugs_df["canonical_smiles"].astype(str).str.len() > 0), "canonical_smiles"].astype(str))
    mendeley_smiles_drugs = set(drugs_df.loc[drugs_df["in_mendeley"] & (drugs_df["canonical_smiles"].astype(str).str.len() > 0), "canonical_smiles"].astype(str))
    drugbank_smiles_drugs = set(drugs_df.loc[drugs_df["in_drugbank"] & (drugs_df["canonical_smiles"].astype(str).str.len() > 0), "canonical_smiles"].astype(str))
    drug_overlap = {
        "biosnap_vs_mendeley": _set_overlap(biosnap_drug_set, mendeley_drug_set),
        "biosnap_vs_drugbank": _set_overlap(biosnap_drug_set, drugbank_drug_set),
        "mendeley_vs_drugbank": _set_overlap(mendeley_drug_set, drugbank_drug_set),
        "blind_unified_vs_biosnap": _set_overlap(blind_unified_drugs, biosnap_drug_set),
        "blind_unified_vs_drugbank": _set_overlap(blind_unified_drugs, drugbank_drug_set),
        "blind_unified_vs_mendeley": _set_overlap(blind_unified_drugs, mendeley_drug_set),
        "blind_smiles_vs_biosnap_smiles": _set_overlap(all_blind_canon_drugs, biosnap_smiles_drugs),
        "blind_smiles_vs_mendeley_smiles": _set_overlap(all_blind_canon_drugs, mendeley_smiles_drugs),
        "blind_smiles_vs_drugbank_smiles": _set_overlap(all_blind_canon_drugs, drugbank_smiles_drugs),
        "n_blind_smiles_valid": len(all_blind_canon_drugs),
    }
    drug_membership_counts = {
        "biosnap": len(biosnap_drug_set),
        "mendeley": len(mendeley_drug_set),
        "drugbank": len(drugbank_drug_set),
        "unified_total": int(len(drugs_df)),
        "biosnap_only": int(((drugs_df["in_biosnap"]) & (~drugs_df["in_mendeley"]) & (~drugs_df["in_drugbank"])).sum()),
        "drugbank_only": int(((~drugs_df["in_biosnap"]) & (~drugs_df["in_mendeley"]) & (drugs_df["in_drugbank"])).sum()),
        "mendeley_only": int(((~drugs_df["in_biosnap"]) & (drugs_df["in_mendeley"]) & (~drugs_df["in_drugbank"])).sum()),
        "multi_source": int(((drugs_df[["in_biosnap", "in_mendeley", "in_drugbank"]].sum(axis=1)) > 1).sum()),
    }

    # ---- unified KG ---------------------------------------------------------
    _event(logger, "build_unified_kg_start", n_drugs=len(drugs_df), n_db_aliases=len(db_aliases_by_unified))
    kg_unified, kg_stats = build_unified_kg(
        biosnap["kg"], drugs_df, db_meta, db_aliases_by_unified=db_aliases_by_unified
    )
    _event(logger, "build_unified_kg_done", **kg_stats)

    # ---- summary ------------------------------------------------------------
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "processed_dir": str(processed_dir),
            "structure_cache_dir": str(structure_cache_dir),
            "mendeley_csv": str(mendeley_csv),
            "drugbank_edges_csv": str(drugbank_edges_csv),
            "drugbank_drugs_csv": str(drugbank_drugs_csv),
            "blind_csv": str(blind_csv),
            "local_smiles_path": str(local_smiles_path),
            "ddi_types_path": str(ddi_types_path),
            "ddi_types_merged_path": str(ddi_types_merged_path),
        },
        "canonicalization_policy": {
            "edges_canonicalized_before_splits": True,
            "canonical_pair": "(min(id1,id2), max(id1,id2))",
            "positive_label_policy": "positive wins on cross-source conflict",
            "severity_policy": "max real label where severity_loss_mask=1; DrugBank rows mask=0",
            "reverse_edges_policy": "added inside KGRGCNEncoder.forward only; never stored in split tables",
        },
        "identity_bridge": {
            "method": "BioSNAP RDKit canonical SMILES == DrugBank canonical SMILES",
            "n_biosnap_drugs": int(biosnap["n_drugs"]),
            "n_all_db_ids_considered": int(len(all_db_ids)),
            "n_db_ids_bridged_to_biosnap": int(n_bridged_to_biosnap),
            "n_new_drugbank_or_mendeley_nodes": int(len(new_db_nodes)),
            "n_unified_drugs": int(len(drugs_df)),
            "notes": (
                "BioSNAP indices 0..644 preserved as unified indices. DrugBank and Mendeley "
                "IDs are assigned to existing BioSNAP nodes when canonical SMILES match, "
                "otherwise appended deterministically sorted by DrugBank ID."
            ),
        },
        "dedup_and_filter_stats": {
            "biosnap": biosnap["stats"],
            "mendeley": mendeley["stats"],
            "drugbank": drugbank["stats"],
            "unified_edge_conflicts": {
                **conflict_detail,
            },
        },
        "counts": {
            "n_unified_drugs": int(len(drugs_df)),
            "n_unified_edges": int(len(edges_unified)),
            "unified_positive_edges": int((edges_unified["label"] == 1).sum()),
            "unified_negative_edges": int((edges_unified["label"] == 0).sum()),
            "unified_severity_masked_edges": int((edges_unified["severity_loss_mask"] == 1).sum()),
            "unified_severity_class_counts": {
                str(int(k)): int(v)
                for k, v in edges_unified.loc[edges_unified["severity_loss_mask"] == 1, "severity_label"].value_counts().sort_index().items()
            },
            "unified_drugs_with_smiles": int(drugs_df["has_smiles"].sum()),
            "unified_drugs_missing_smiles": int((~drugs_df["has_smiles"]).sum()),
            "unified_structure_source_counts": {
                str(k): int(v) for k, v in drugs_df["structure_source"].value_counts().items()
            },
            "long_edge_rows": int(len(long_edges)),
            "long_edge_source_counts": {str(k): int(v) for k, v in long_edges["source"].value_counts().items()},
            "blind_rows": int(blind["stats"]["n_rows"]),
            "blind_both_unified_mapped_rows": int(blind["stats"]["rows_both_unified_mapped"]),
        },
        "drug_membership_counts": drug_membership_counts,
        "overlap": {
            "pairs_unified_index": pair_overlap,
            "pairs_canonical_smiles": smiles_overlap,
            "drugs": drug_overlap,
        },
        "blind_stats": blind["stats"],
        "kg": kg_stats,
        "outputs": {},
    }
    return {
        "drugs": drugs_df,
        "edges_unified": edges_unified,
        "edges_long": long_edges,
        "blind_pairs": blind["pairs"],
        "blind_stats": blind["stats"],
        "kg": kg_unified,
        "kg_stats": kg_stats,
        "summary": summary,
        "db_to_unified": db_to_unified,
        "biosnap": biosnap,
        "mendeley_type_info": mendeley["type_info"],
    }


def source_slice_mask(src_slice: np.ndarray, source: str) -> np.ndarray:
    return src_slice == source


def save_multisource_bundle(bundle: dict[str, Any], out_dir: Path | str) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drugs_path = out_dir / "drugs.parquet"
    edges_path = out_dir / "edges_unified.parquet"
    long_path = out_dir / "edges_long.parquet"
    blind_path = out_dir / "blind_pairs.parquet"
    kg_path = out_dir / "kg_unified.pt"
    summary_path = out_dir / "summary.json"
    aliases_path = out_dir / "drug_id_aliases.parquet"

    drugs = bundle["drugs"]
    edges = bundle["edges_unified"]
    long_edges = bundle["edges_long"]
    blind = bundle["blind_pairs"]
    drugs.to_parquet(drugs_path, index=False)
    edges.to_parquet(edges_path, index=False)
    long_edges.to_parquet(long_path, index=False)
    blind.to_parquet(blind_path, index=False)
    torch.save(bundle["kg"], kg_path)

    alias_rows = []
    for k, v in bundle.get("db_to_unified", {}).items():
        alias_rows.append({"source_drug_id": str(k), "unified_index": int(v)})
    pd.DataFrame(alias_rows).to_parquet(aliases_path, index=False)

    summary = bundle["summary"]
    summary["outputs"] = {
        "drugs": str(drugs_path),
        "edges_unified": str(edges_path),
        "edges_long": str(long_path),
        "blind_pairs": str(blind_path),
        "kg_unified": str(kg_path),
        "drug_id_aliases": str(aliases_path),
        "summary": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
