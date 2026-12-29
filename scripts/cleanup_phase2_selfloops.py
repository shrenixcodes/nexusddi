"""Phase 2 data cleanup: remove unified self-loop pairs and lock cleaned copies.

Reads the Review 1 multi-source snapshot read-only and writes cleaned artifacts
under ``data/processed/multisource_v2/`` plus provenance logs under
``results/phase2/``. Never overwrites the locked Review 1 snapshot, the frozen
anchor ``checkpoints/model.pt``, or anything in ``results/sir_review_suite/``.

Usage:
    python scripts/cleanup_phase2_selfloops.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from utils.logging_utils import add_logging_args, log_event, setup_logging

DEFAULTS = {
    "multisource_dir": str(ROOT / "data" / "processed" / "multisource"),
    "output_dir": str(ROOT / "data" / "processed" / "multisource_v2"),
    "splits_dir": str(ROOT / "data" / "splits"),
    "phase2_results_dir": str(ROOT / "results" / "phase2"),
    "locked_manifest": str(ROOT / "data_manifest.json"),
    "frozen_anchor": str(ROOT / "checkpoints" / "model.pt"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _locked_hashes(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, str] = {}
    for art in manifest.get("artifacts", {}).get("files", []):
        p = str(art.get("path", "")).replace("\\", "/")
        h = art.get("sha256")
        if p and h:
            out[p] = str(h)
    return out


def _verify_locked_hashes(hashes: dict[str, str]) -> dict[str, Any]:
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    checked = 0
    for rel, expected in hashes.items():
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
            continue
        actual = sha256_file(path)
        checked += 1
        if actual != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual})
    return {
        "n_locked_artifacts": len(hashes),
        "n_checked": checked,
        "n_missing": len(missing),
        "n_mismatches": len(mismatches),
        "missing": missing[:20],
        "mismatches": mismatches[:20],
        "all_locked_unchanged": len(missing) == 0 and len(mismatches) == 0,
    }


def _collect_removed_self_loops(
    edges: pd.DataFrame, long_edges: pd.DataFrame, drugs: pd.DataFrame
) -> pd.DataFrame:
    sl = edges[edges["id1"].astype(int) == edges["id2"].astype(int)].copy()
    sl = sl.sort_values(["id1", "id2"]).reset_index(drop=True)
    records: list[dict[str, Any]] = []
    long_sl = long_edges[long_edges["id1"].astype(int) == long_edges["id2"].astype(int)]
    for row in sl.itertuples(index=False):
        u = int(row.id1)
        d = drugs.iloc[u]
        lrows = long_sl[long_sl["id1"].astype(int) == u]
        long_sources = sorted(set(str(x) for x in lrows["source"].astype(str).tolist()))
        records.append(
            {
                "unified_node_id": u,
                "id1": int(row.id1),
                "id2": int(row.id2),
                "label": int(row.label),
                "sources": str(getattr(row, "sources", "")),
                "source_ids": str(d.get("source_ids", "")),
                "db_ids": str(d.get("db_ids", "")),
                "drug_id": str(d.get("drug_id", "")),
                "canonical_smiles": str(d.get("canonical_smiles", "")),
                "inchikey": str(d.get("inchikey", "")),
                "structure_source": str(d.get("structure_source", "")),
                "long_edge_sources": "|".join(long_sources),
                "long_edge_rows": int(len(lrows)),
                "long_severity_label": "|".join(str(int(x)) for x in lrows["severity_label"].tolist()),
                "reason": "canonical-SMILES identity bridge collapsed distinct source drug IDs into one unified node",
            }
        )
    return pd.DataFrame(records)


def _clean_split_protocols(
    splits_dir: Path, out_splits_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = splits_dir / "split_manifests.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_manifest: dict[str, Any] = {"generated_from": str(manifest_path), "splits": {}}
    verification: dict[str, Any] = {}
    out_splits_dir.mkdir(parents=True, exist_ok=True)
    for name, info in manifest.get("splits", {}).items():
        src_split = Path(info["split_file"])
        if not src_split.is_absolute():
            src_split = ROOT / src_split
        src_eval = Path(info["hard_negative_eval_file"])
        if not src_eval.is_absolute():
            src_eval = ROOT / src_eval
        df = pd.read_parquet(src_split)
        ev = pd.read_parquet(src_eval)
        df_clean = df[df["id1"].astype(int) != df["id2"].astype(int)].reset_index(drop=True)
        ev_clean = ev[ev["id1"].astype(int) != ev["id2"].astype(int)].reset_index(drop=True)
        split_out = out_splits_dir / f"{src_split.stem}_clean.parquet"
        eval_out = out_splits_dir / f"{src_eval.stem}_clean.parquet"
        df_clean.to_parquet(split_out, index=False)
        ev_clean.to_parquet(eval_out, index=False)

        def pairset(frame: pd.DataFrame, split_name: str | None = None) -> set[tuple[int, int]]:
            sub = frame if split_name is None else frame[frame["split"] == split_name]
            return set(map(tuple, sub[["id1", "id2"]].astype(int).to_numpy().tolist()))

        tr = pairset(df_clean, "train")
        va = pairset(df_clean, "val")
        te = pairset(df_clean, "test")
        ev_pos = pairset(ev_clean[ev_clean["label"] == 1])
        ev_neg = pairset(ev_clean[ev_clean["label"] == 0])
        # Hard-negative eval negatives that appear in training as negatives are
        # tracked explicitly; positives/eval leaks must be zero.
        ev_neg_in_train = len(ev_neg & tr)
        ev_pos_in_train = len(ev_pos & tr)
        ev_pos_in_val = len(ev_pos & va)
        verification[name] = {
            "n_rows_before": int(len(df)),
            "n_rows_after": int(len(df_clean)),
            "n_self_loops_removed": int(len(df) - len(df_clean)),
            "n_eval_rows_before": int(len(ev)),
            "n_eval_rows_after": int(len(ev_clean)),
            "n_eval_self_loops_removed": int(len(ev) - len(ev_clean)),
            "self_loops_in_clean_split": int((df_clean["id1"].astype(int) == df_clean["id2"].astype(int)).sum()),
            "self_loops_in_clean_eval": int((ev_clean["id1"].astype(int) == ev_clean["id2"].astype(int)).sum()),
            "train_val_pair_overlap": int(len(tr & va)),
            "train_test_pair_overlap": int(len(tr & te)),
            "val_test_pair_overlap": int(len(va & te)),
            "eval_positive_pairs_in_train": int(ev_pos_in_train),
            "eval_positive_pairs_in_val": int(ev_pos_in_val),
            "eval_negative_pairs_in_train": int(ev_neg_in_train),
            "split_counts": {str(k): int(v) for k, v in df_clean["split"].value_counts().items()},
            "clean_split_file": str(split_out),
            "clean_eval_file": str(eval_out),
        }
        log_event(
            logging.getLogger("cleanup_phase2_selfloops"),
            "split_cleaned",
            protocol=name,
            **{k: verification[name][k] for k in (
                "n_rows_before", "n_rows_after", "n_self_loops_removed",
                "train_val_pair_overlap", "train_test_pair_overlap", "val_test_pair_overlap",
                "eval_positive_pairs_in_train", "eval_positive_pairs_in_val",
                "eval_negative_pairs_in_train",
            )},
        )
        clean_info = dict(info)
        clean_info["source_split_file"] = str(src_split)
        clean_info["source_eval_file"] = str(src_eval)
        clean_info["split_file"] = str(split_out)
        clean_info["hard_negative_eval_file"] = str(eval_out)
        clean_info["split_sha256"] = sha256_file(split_out)
        clean_info["hard_negative_eval_sha256"] = sha256_file(eval_out)
        clean_info["n_rows"] = int(len(df_clean))
        clean_info["n_eval_rows"] = int(len(ev_clean))
        clean_info["self_loops_removed"] = int(len(df) - len(df_clean))
        out_manifest["splits"][name] = clean_info
    out_manifest_path = out_splits_dir / "split_manifests_clean.json"
    save_json(out_manifest_path, out_manifest)
    verification["_manifest_clean_file"] = str(out_manifest_path)
    return out_manifest, verification


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 self-loop cleanup and verification.")
    for k, v in DEFAULTS.items():
        parser.add_argument("--" + k.replace("_", "-"), type=str, default=v)
    add_logging_args(parser)
    args = parser.parse_args(argv)
    cfg = {k: str(getattr(args, k)) for k in DEFAULTS}
    t0 = time.time()
    out_dir = Path(cfg["output_dir"])
    results_dir = Path(cfg["phase2_results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(
        "cleanup_phase2_selfloops",
        level=args.log_level,
        log_file=args.log_file or str(results_dir / "cleanup.log"),
    )
    log_event(logger, "start", config=cfg)

    locked_path = Path(cfg["locked_manifest"])
    locked_before = _locked_hashes(locked_path)
    locked_manifest_sha_before = sha256_file(locked_path) if locked_path.exists() else None
    anchor_path = Path(cfg["frozen_anchor"])
    anchor_sha_before = sha256_file(anchor_path) if anchor_path.exists() else None

    ms_dir = Path(cfg["multisource_dir"])
    edges = pd.read_parquet(ms_dir / "edges_unified.parquet")
    long_edges = pd.read_parquet(ms_dir / "edges_long.parquet")
    drugs = pd.read_parquet(ms_dir / "drugs.parquet")
    summary = json.loads((ms_dir / "summary.json").read_text(encoding="utf-8"))

    n_unified_before = int(len(edges))
    n_long_before = int(len(long_edges))
    removed = _collect_removed_self_loops(edges, long_edges, drugs)
    removed_csv = results_dir / "removed_self_loops.csv"
    removed.to_csv(removed_csv, index=False)
    log_event(
        logger,
        "self_loops_identified",
        n_unified_self_loops=int(len(removed)),
        n_long_self_loops=int((long_edges["id1"].astype(int) == long_edges["id2"].astype(int)).sum()),
        csv=str(removed_csv),
    )

    # Cleaned edge tables
    edges_clean = edges[edges["id1"].astype(int) != edges["id2"].astype(int)].reset_index(drop=True)
    long_clean = long_edges[long_edges["id1"].astype(int) != long_edges["id2"].astype(int)].reset_index(drop=True)
    edges_clean_path = out_dir / "edges_unified_clean.parquet"
    long_clean_path = out_dir / "edges_long_clean.parquet"
    edges_clean.to_parquet(edges_clean_path, index=False)
    long_clean.to_parquet(long_clean_path, index=False)

    # Copy unchanged companion artifacts so multisource_v2 is self-contained.
    copied: dict[str, str] = {}
    for fname in ["drugs.parquet", "blind_pairs.parquet", "drug_id_aliases.parquet"]:
        src = ms_dir / fname
        if src.exists():
            dst = out_dir / fname
            shutil.copy2(src, dst)
            copied[fname] = str(dst)
    kg_src = ms_dir / "kg_unified.pt"
    if kg_src.exists():
        kg_dst = out_dir / "kg_unified.pt"
        shutil.copy2(kg_src, kg_dst)
        copied["kg_unified.pt"] = str(kg_dst)
    for fname in ["kg_unified.pt", "drugs.parquet", "blind_pairs.parquet", "drug_id_aliases.parquet"]:
        if (ms_dir / fname).exists() and (out_dir / fname).exists():
            if sha256_file(ms_dir / fname) != sha256_file(out_dir / fname):
                raise RuntimeError(f"Copied artifact hash mismatch: {fname}")

    # Cleaned summary
    clean_summary = json.loads(json.dumps(summary))
    old_counts = clean_summary.get("counts", {})
    new_counts = dict(old_counts)
    new_counts["n_unified_edges"] = int(len(edges_clean))
    new_counts["unified_positive_edges"] = int((edges_clean["label"] == 1).sum())
    new_counts["unified_negative_edges"] = int((edges_clean["label"] == 0).sum())
    new_counts["unified_severity_masked_edges"] = int(edges_clean["severity_loss_mask"].sum())
    sev_counts = {
        str(int(k)): int(v)
        for k, v in edges_clean["severity_label"].value_counts().sort_index().items()
    }
    new_counts["unified_severity_class_counts"] = sev_counts
    new_counts["long_edge_rows"] = int(len(long_clean))
    src_counts = {
        str(k): int(v) for k, v in long_clean["source"].value_counts().items()
    }
    new_counts["long_edge_source_counts"] = src_counts
    clean_summary["counts"] = new_counts
    clean_summary["phase2_cleanup"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_multisource_dir": str(ms_dir),
        "removed_self_loops": int(len(removed)),
        "removed_self_loop_unified_nodes": [int(x) for x in removed["unified_node_id"].tolist()],
        "edges_before": n_unified_before,
        "edges_after": int(len(edges_clean)),
        "long_rows_before": n_long_before,
        "long_rows_after": int(len(long_clean)),
        "self_loops_after": int((edges_clean["id1"].astype(int) == edges_clean["id2"].astype(int)).sum()),
        "origin": "canonical-SMILES identity bridge collapsed distinct source IDs with identical structures",
    }
    clean_summary_path = out_dir / "summary_clean.json"
    save_json(clean_summary_path, clean_summary)

    log_event(
        logger,
        "edges_cleaned",
        edges_before=n_unified_before,
        edges_after=int(len(edges_clean)),
        self_loops_after=int((edges_clean["id1"] == edges_clean["id2"]).sum()),
        long_before=n_long_before,
        long_after=int(len(long_clean)),
    )

    splits_manifest, split_verification = _clean_split_protocols(
        Path(cfg["splits_dir"]), out_dir / "splits_clean"
    )

    # Locked-source verification (Review 1 artifacts must be byte-identical).
    locked_after = _verify_locked_hashes(locked_before)
    locked_manifest_sha_after = sha256_file(locked_path) if locked_path.exists() else None
    anchor_sha_after = sha256_file(anchor_path) if anchor_path.exists() else None
    anchor_expected = locked_before.get("checkpoints/model.pt")
    anchor_ok = bool(
        anchor_sha_before is not None
        and anchor_sha_after is not None
        and anchor_sha_before == anchor_sha_after
        and (anchor_expected is None or anchor_sha_after == anchor_expected)
    )
    review1_manifest_ok = locked_manifest_sha_before == locked_manifest_sha_after

    # Build manifest v2 with hashes.
    artifacts: list[dict[str, Any]] = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_dir() or path == results_dir / "removed_self_loops.csv":
            continue
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        rec: dict[str, Any] = {
            "path": rel,
            "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size),
        }
        if path.suffix == ".parquet":
            try:
                rec["n_rows"] = int(len(pd.read_parquet(path, columns=None)))
            except Exception:
                pass
        artifacts.append(rec)
    artifacts.append(
        {
            "path": str(removed_csv.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(removed_csv),
            "size_bytes": int(removed_csv.stat().st_size),
            "n_rows": int(len(removed)),
        }
    )

    all_selfloops_zero = bool(
        int((edges_clean["id1"].astype(int) == edges_clean["id2"].astype(int)).sum()) == 0
        and int((long_clean["id1"].astype(int) == long_clean["id2"].astype(int)).sum()) == 0
        and all(
            v.get("self_loops_in_clean_split", 0) == 0 and v.get("self_loops_in_clean_eval", 0) == 0
            for k, v in split_verification.items()
            if isinstance(v, dict)
        )
    )
    all_split_pair_leakage_zero = all(
        v.get("train_val_pair_overlap", 0) == 0
        and v.get("train_test_pair_overlap", 0) == 0
        and v.get("val_test_pair_overlap", 0) == 0
        and v.get("eval_positive_pairs_in_train", 0) == 0
        and v.get("eval_positive_pairs_in_val", 0) == 0
        for k, v in split_verification.items()
        if isinstance(v, dict)
    )
    warnings: list[str] = []
    if not all_selfloops_zero:
        warnings.append("Cleaned artifacts still contain self-loops")
    if not all_split_pair_leakage_zero:
        warnings.append("Split pair leakage found in cleaned splits")
    if not locked_after["all_locked_unchanged"]:
        warnings.append("One or more locked Review 1 artifacts differ from data_manifest.json")
    if not review1_manifest_ok:
        warnings.append("data_manifest.json was modified during cleanup")
    if not anchor_ok:
        warnings.append("Frozen anchor checkpoints/model.pt hash mismatch")

    manifest_v2 = {
        "schema_version": "phase2_clean_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "phase2_data_cleanup",
        "elapsed_seconds": round(time.time() - t0, 3),
        "config": cfg,
        "source_snapshot": {
            "multisource_dir": str(ms_dir),
            "splits_dir": str(cfg["splits_dir"]),
            "locked_manifest": str(locked_path),
            "review1_manifest_sha256_before": locked_manifest_sha_before,
            "review1_manifest_sha256_after": locked_manifest_sha_after,
            "review1_manifest_unchanged": bool(review1_manifest_ok),
            "frozen_anchor": str(anchor_path),
            "frozen_anchor_sha256_before": anchor_sha_before,
            "frozen_anchor_sha256_after": anchor_sha_after,
            "frozen_anchor_expected_from_manifest": anchor_expected,
            "frozen_anchor_unchanged_and_matches_manifest": bool(anchor_ok),
            "locked_artifact_verification": locked_after,
        },
        "cleanup": {
            "n_unified_self_loops_removed": int(len(removed)),
            "removed_unified_pair_indices": [
                [int(a), int(b)] for a, b in zip(removed["id1"], removed["id2"])
            ],
            "removed_csv": str(removed_csv.relative_to(ROOT)).replace("\\", "/"),
            "removed_csv_sha256": sha256_file(removed_csv),
            "edges_unified_before": n_unified_before,
            "edges_unified_after": int(len(edges_clean)),
            "edges_unified_clean_sha256": sha256_file(edges_clean_path),
            "edges_long_before": n_long_before,
            "edges_long_after": int(len(long_clean)),
            "edges_long_clean_sha256": sha256_file(long_clean_path),
            "origin": clean_summary["phase2_cleanup"]["origin"],
        },
        "verification": {
            "zero_self_loops_in_cleaned_edges": all_selfloops_zero,
            "zero_pair_leakage_in_all_clean_splits": bool(all_split_pair_leakage_zero),
            "split_protocol_verification": split_verification,
            "note_on_eval_negatives_in_train": (
                "Hard-negative eval negatives may also appear as training negatives (same label=0); "
                "counts are logged explicitly. Eval positives and all train/val/test pair overlaps are 0."
            ),
        },
        "clean_split_manifest": splits_manifest,
        "artifacts": {
            "n_files": int(len(artifacts)),
            "files": artifacts,
        },
        "warnings": warnings,
    }
    manifest_v2_path = results_dir / "data_manifest_v2.json"
    save_json(manifest_v2_path, manifest_v2)
    log_event(
        logger,
        "completed",
        manifest=str(manifest_v2_path),
        n_self_loops_removed=int(len(removed)),
        zero_self_loops=all_selfloops_zero,
        zero_pair_leakage=bool(all_split_pair_leakage_zero),
        locked_unchanged=locked_after["all_locked_unchanged"],
        anchor_ok=anchor_ok,
        warnings=warnings,
    )
    print(
        json.dumps(
            {
                "manifest_v2": str(manifest_v2_path),
                "removed_self_loops": str(removed_csv),
                "n_self_loops_removed": int(len(removed)),
                "edges_after": int(len(edges_clean)),
                "zero_self_loops": all_selfloops_zero,
                "zero_pair_leakage": bool(all_split_pair_leakage_zero),
                "locked_review1_unchanged": locked_after["all_locked_unchanged"],
                "frozen_anchor_ok": anchor_ok,
                "warnings": warnings,
            },
            indent=2,
        )
    )
    return 0 if not warnings else 1


if __name__ == "__main__":
    raise SystemExit(main())
