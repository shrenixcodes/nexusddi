"""Build the unified multi-source NEXUSDDI dataset artifacts.

Usage:
    python scripts/build_multisource_dataset.py --output-dir data/processed/multisource
    python scripts/build_multisource_dataset.py --config configs/multisource.json

Outputs:
    drugs.parquet           unified drugs (BioSNAP indices preserved 0..644)
    edges_unified.parquet   unique canonical undirected multi-source edge view
    edges_long.parquet      long per-source canonicalized edge view
    blind_pairs.parquet     canonical blind pairs + unified mapping where possible
    kg_unified.pt           BioSNAP KG + DrugBank target/enzyme relations
    drug_id_aliases.parquet source DrugBank ID -> unified index
    summary.json            exact overlap / dedup / shift statistics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.logging_utils import add_logging_args, log_event, setup_logging
from utils.multisource import DEFAULT_LOCAL_SMILES, build_multisource, save_multisource_bundle

DEFAULTS = {
    "processed_dir": str(ROOT / "data" / "processed"),
    "mendeley_csv": str(ROOT / "data" / "DDI_data (1).csv"),
    "drugbank_edges_csv": str(ROOT / "data" / "drugbank_edges_from_clean.csv"),
    "drugbank_drugs_csv": str(ROOT / "data" / "drugbank_drugs_dedup.csv"),
    "blind_csv": str(ROOT / "data" / "external_ddi.csv"),
    "structure_cache_dir": str(ROOT / "data" / "structure_cache"),
    "local_smiles_path": str(DEFAULT_LOCAL_SMILES),
    "ddi_types_path": str(ROOT / "data" / "DDI_types.xlsx"),
    "ddi_types_merged_path": str(ROOT / "data" / "DDI_types_merged.xlsx"),
    "output_dir": str(ROOT / "data" / "processed" / "multisource"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build unified multi-source NEXUSDDI dataset.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config overriding defaults.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--mendeley-csv", type=Path, default=None)
    parser.add_argument("--drugbank-edges-csv", type=Path, default=None)
    parser.add_argument("--drugbank-drugs-csv", type=Path, default=None)
    parser.add_argument("--blind-csv", type=Path, default=None)
    parser.add_argument("--structure-cache-dir", type=Path, default=None)
    parser.add_argument("--local-smiles-path", type=Path, default=None)
    parser.add_argument("--ddi-types-path", type=Path, default=None)
    parser.add_argument("--ddi-types-merged-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    add_logging_args(parser)
    args = parser.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config is not None:
        loaded = json.loads(Path(args.config).read_text(encoding="utf-8"))
        cfg.update({k: str(v) for k, v in loaded.items() if k in DEFAULTS})
    cli_map = {
        "processed_dir": args.processed_dir,
        "mendeley_csv": args.mendeley_csv,
        "drugbank_edges_csv": args.drugbank_edges_csv,
        "drugbank_drugs_csv": args.drugbank_drugs_csv,
        "blind_csv": args.blind_csv,
        "structure_cache_dir": args.structure_cache_dir,
        "local_smiles_path": args.local_smiles_path,
        "ddi_types_path": args.ddi_types_path,
        "ddi_types_merged_path": args.ddi_types_merged_path,
        "output_dir": args.output_dir,
    }
    for k, v in cli_map.items():
        if v is not None:
            cfg[k] = str(v)
    return args, cfg


def main(argv=None) -> None:
    args, cfg = parse_args(argv)
    logger = setup_logging("build_multisource_dataset", level=args.log_level, log_file=args.log_file)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_event(logger, "start", config=cfg)
    bundle = build_multisource(
        processed_dir=Path(cfg["processed_dir"]),
        mendeley_csv=Path(cfg["mendeley_csv"]),
        drugbank_edges_csv=Path(cfg["drugbank_edges_csv"]),
        drugbank_drugs_csv=Path(cfg["drugbank_drugs_csv"]),
        blind_csv=Path(cfg["blind_csv"]),
        structure_cache_dir=Path(cfg["structure_cache_dir"]),
        local_smiles_path=Path(cfg["local_smiles_path"]),
        ddi_types_path=Path(cfg["ddi_types_path"]),
        ddi_types_merged_path=Path(cfg["ddi_types_merged_path"]),
        logger=logger,
    )
    summary = save_multisource_bundle(bundle, out_dir)
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_event(
        logger,
        "completed",
        output_dir=str(out_dir),
        n_unified_drugs=summary["counts"]["n_unified_drugs"],
        n_unified_edges=summary["counts"]["n_unified_edges"],
        n_positive=summary["counts"]["unified_positive_edges"],
        n_severity_masked=summary["counts"]["unified_severity_masked_edges"],
        kg_nodes=summary["kg"]["num_nodes"],
        kg_edges=summary["kg"]["total_edges"],
    )


if __name__ == "__main__":
    main()
