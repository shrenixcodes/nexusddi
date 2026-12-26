# NexusDDI — Pipeline Verification

Status as of the last run: **data pipeline verified, training and evaluation
implemented, cold-start results recorded in the checkpoint.**

This document describes the pipeline that *actually exists* in this repository,
what was run to verify it, and the gaps between it and the intended full workflow.

> **Note on formats:** the pipeline emits `.pt` tensors, not `.npz`. The stages are
> `utils/download_data.py` → `utils/build_dataset.py` → `train.py` → `evaluate.py`.

## Stages

| # | Stage | Command | Input | Output |
|---|-------|---------|-------|--------|
| 1 | Download raw data | `python -m utils.download_data` | Stanford BioSNAP URLs | `data/raw/*.csv.gz` |
| 2 | Build datasets | `python -m utils.build_dataset` | `data/raw/*` | `data/processed/*.pt`, `smiles_map.json` |
| 3 | Verify | `python scripts/verify_pipeline.py` | `data/processed/*` | PASS/FAIL report |
| 4 | Train | `python train.py` | `data/processed/*` | `checkpoints/model.pt` |
| 5 | Evaluate | `python evaluate.py` | checkpoint + processed data | cold-start slice report |

## Verified artifacts (`data/processed/`)

| File | Type | Contents |
|------|------|----------|
| `smiles_map.json` | JSON | 645 STITCH drug IDs → SMILES |
| `drug_graphs.pt` | PyTorch | 645 PyG molecular graphs (`x`=23-dim, `edge_attr`=6-dim) |
| `kg.pt` | PyTorch | Knowledge graph: 4,293 nodes (645 drugs + 3,648 genes), 37,380 directed edges, 3 relations |
| `pairs.pt` | PyTorch | 63,473 positive pairs, 63,473 negatives, effect counts, cold-start split (549 train / 96 cold drugs) |

All four load successfully with `torch.load(..., weights_only=False)`.

## Models

All three modules run forward passes on the real processed data without error:

- `models/gat_encoder.py` — `MolGATEncoder` → `[n_graphs, 256]`
- `models/rgcn_encoder.py` — `KGRGCNEncoder` → `[num_nodes, 256]`
- `models/pair_decoder.py` — `PairDecoder` → `prob [n]`, `severity_logits [n,3]`, `explain_gate [n,512]`; verified order-invariant (`f(a,b) == f(b,a)`) in eval mode.

## Gaps and limits

The pipeline, training and evaluation all run. What is still open:

1. **PPI layer optional/absent.** `data/raw/ppi.csv.gz` is not present, so the
   knowledge graph has drug→gene edges only (no protein–protein edges).
2. **Severity is exploratory.** The severity head sits near 0.45 accuracy over
   three bands and is reported as a hint, not a grading.
3. **Report files drift from the weights.** `checkpoints/metrics.json`,
   `results/ablation.json` and `checkpoints/ensemble_5seed_report.json` were
   written by an earlier run. The checkpoint carries its own metrics, which is
   what the API reports; rerun `evaluate.py` and `run_5seed_cold.py` to refresh
   the files on disk.
4. **Weights and data are not committed.** Everything under `data/` and every
   `.pt` checkpoint is rebuilt locally, so a fresh clone has no model until the
   stages above have been run.

## How to run in VS Code

Open the **Terminal → New Terminal** in VS Code (it starts in the repo root) and
use the project virtual environment:

```powershell
# 1. Activate the venv (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# If activation is blocked, run once:
# Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

# 2. Rebuild data (safe to re-run; SMILES are cached)
python -m utils.download_data
python -m utils.build_dataset

# 3. Verify everything loaded
python scripts\verify_pipeline.py
```

Without activating, call the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe scripts\verify_pipeline.py
```

In VS Code you can also press **Ctrl+Shift+P → "Python: Select Interpreter"** and
choose `.\venv\Scripts\python.exe` so the integrated `Run` button uses it.

### Interpreting the warnings

`torch.jit.script is deprecated` is a harmless upstream deprecation warning from
PyTorch library internals. PowerShell may render it as a red `NativeCommandError`
even when the script succeeds — check `LASTEXITCODE` (0 = success) rather than the
color. Suppress it with `-W ignore` if it is distracting.
