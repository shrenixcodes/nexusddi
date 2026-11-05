"""End-to-end data preparation entrypoint.

Run from ml/ with the ml virtualenv active:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.config import DataConfig
from preprocessing.sources.chch_miner import load_chch_miner_interactions
from preprocessing.sources.chembl import load_chembl_drug_targets, load_chembl_drugs
from preprocessing.sources.drugbank import (
    load_drugbank_drugs,
    load_drugbank_pathways,
    load_drugbank_targets,
)
from preprocessing.sources.open_targets import load_open_targets_pathways, load_open_targets_targets
from preprocessing.sources.pubchem import load_pubchem_drugs
from preprocessing.sources.sider import load_sider_side_effects
from preprocessing.sources.twosides import load_twosides_interactions, load_twosides_side_effects


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare NexusDDI source data.")
    parser.add_argument(
        "--source",
        choices=("chch_miner", "pubchem", "chembl", "open_targets", "twosides", "sider", "drugbank"),
        default="chch_miner",
        help="Source adapter to run. The default preserves the original ChCh-Miner pipeline.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Local source file for adapters other than the default ChCh-Miner download.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Allowed root for local private data, required by the DrugBank adapter.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild existing outputs.")
    return parser


def _write_source_records(cfg: DataConfig, source: str, records: list, provenance, force: bool) -> None:
    cfg.ensure_dirs()
    output_dir = cfg.processed_dir / "sources" / source
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.json"
    provenance_path = output_dir / "provenance.json"
    if records_path.exists() and provenance_path.exists() and not force:
        print(f"[prepare_data] {source} already prepared at {output_dir}; use --force to redo")
        return
    records_path.write_text(
        json.dumps([asdict(record) for record in records], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    provenance_path.write_text(
        json.dumps(asdict(provenance), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[prepare_data] wrote {len(records)} {source} records -> {output_dir}")


def _require_input(args: argparse.Namespace) -> Path:
    if args.input is None:
        raise SystemExit("--input is required for the selected local source adapter")
    return args.input


def _prepare_local_source(cfg: DataConfig, args: argparse.Namespace) -> None:
    source = args.source
    input_path = _require_input(args)
    if source == "pubchem":
        records, provenance = load_pubchem_drugs(input_path)
    elif source == "chembl":
        if input_path.is_dir():
            records, provenance = load_chembl_drugs(input_path / "drugs.csv")
            targets, target_records, target_provenance = load_chembl_drug_targets(
                input_path / "drug_targets.csv"
            )
            _write_source_records(cfg, "chembl_targets", targets + target_records, target_provenance, args.force)
        else:
            records, provenance = load_chembl_drugs(input_path)
    elif source == "open_targets":
        if input_path.is_dir():
            records, provenance = load_open_targets_pathways(input_path / "drug_pathways.csv")
            targets, target_provenance = load_open_targets_targets(input_path / "targets.csv")
            _write_source_records(cfg, "open_targets_targets", targets, target_provenance, args.force)
        else:
            records, provenance = load_open_targets_pathways(input_path)
    elif source == "twosides":
        if input_path.is_dir():
            records, provenance = load_twosides_interactions(input_path / "interactions.csv")
            side_effects, side_effect_provenance = load_twosides_side_effects(
                input_path / "side_effects.csv"
            )
            _write_source_records(
                cfg, "twosides_side_effects", side_effects, side_effect_provenance, args.force
            )
        else:
            records, provenance = load_twosides_interactions(input_path)
    elif source == "sider":
        records, provenance = load_sider_side_effects(input_path)
    elif source == "drugbank":
        if args.data_root is None:
            raise SystemExit("--data-root is required for authorized DrugBank local files")
        if input_path.is_dir():
            records, provenance = load_drugbank_drugs(
                input_path / "drugs.csv", data_root=args.data_root
            )
            targets, target_provenance = load_drugbank_targets(
                input_path / "drug_targets.csv", data_root=args.data_root
            )
            pathways, pathway_provenance = load_drugbank_pathways(
                input_path / "drug_pathways.csv", data_root=args.data_root
            )
            _write_source_records(cfg, "drugbank_targets", targets, target_provenance, args.force)
            _write_source_records(cfg, "drugbank_pathways", pathways, pathway_provenance, args.force)
        else:
            records, provenance = load_drugbank_drugs(input_path, data_root=args.data_root)
    else:  # pragma: no cover - argparse restricts values
        raise SystemExit(f"unsupported source: {source}")
    _write_source_records(cfg, source, records, provenance, args.force)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    cfg = DataConfig.load()

    if args.source == "chch_miner" and args.input is not None:
        records, provenance = load_chch_miner_interactions(args.input)
        _write_source_records(cfg, args.source, records, provenance, args.force)
        print("[prepare_data] source ingestion done.")
        return

    if args.source != "chch_miner":
        _prepare_local_source(cfg, args)
        print("[prepare_data] source ingestion done.")
        return

    from preprocessing.build_dataset import build_dataset
    from preprocessing.download_ddi import download_ddi_edges
    from preprocessing.featurize import featurize
    from preprocessing.resolve_names import resolve_names
    from preprocessing.resolve_structures import resolve_structures

    ddi_tsv = download_ddi_edges(cfg, force=args.force)
    structures_path = resolve_structures(cfg, ddi_tsv, force=args.force)
    resolve_names(cfg, structures_path, force=args.force)
    featurize(cfg, structures_path, force=args.force)
    build_dataset(cfg, ddi_tsv, force=args.force)

    print("[prepare_data] done.")


if __name__ == "__main__":
    main()
