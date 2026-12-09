# NexusDDI — Pipeline Verification

Status as of the last run: **data pipeline verified, training not yet implemented.**

This document describes the pipeline that *actually exists* in this repository,
what was run to verify it, and the gaps between it and the intended full workflow.

> **Note on paths:** There is no `ml/scripts/prepare_data.py` and no
> `ml/training/train.py` in this repo, and the pipeline does not emit `.npz`
> files. The real stages are `utils/download_data.py` → `utils/build_dataset.py`
> → (a training script that does not exist yet). See "Gaps" below.

## Stages

| # | Stage | Command | Input | Output |
|---|-------|---------|-------|--------|
| 1 | Download raw data | `python -m utils.download_data` | Stanford BioSNAP URLs | `data/raw/*.csv.gz` |
| 2 | Build datasets | `python -m utils.build_dataset` | `data/raw/*` | `data/processed/*.pt`, `smiles_map.json` |
| 3 | Verify | `python scripts/verify_pipeline.py` | `data/processed/*` | PASS/FAIL report |
| 4 | Train | **not implemented** (`train.py` is empty) | — | — |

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

## Gaps — not yet implemented

These are the "failures" relative to the full intended workflow. None of them
block the data pipeline; they are missing code, not broken code.

1. **No training loop.** `train.py` at the repo root is empty (0 bytes). There is
   no `ml/training/train.py`. Nothing currently trains the models or writes
   checkpoints.
2. **No model weights.** No `.pt`/`.ckpt` checkpoints exist anywhere.
3. **No metrics file.** No `metrics.json` (or similar) is produced.
4. **No `.npz` artifacts.** The pipeline uses `.pt` tensors; `.npz` is not part of
   this design.
5. **PPI layer optional/absent.** `data/raw/ppi.csv.gz` is not present, so the
   knowledge graph has drug→gene edges only (no protein–protein edges).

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
