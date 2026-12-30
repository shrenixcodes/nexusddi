# NexusDDI

Multi-modal clinical decision support for polypharmacy risk forecasting. NexusDDI scores
whether two drugs interact, estimates how severe that interaction might be, and shows what
in the recorded data stands behind the score — evaluated on drugs the model has never seen.

> Research prototype (TRL 3-4). Not a clinical decision, not a medical device, and an
> unflagged pair is not evidence that a combination is safe.

## How it works

Each drug is read two ways and the two readings are fused:

- **Molecule** — a GAT over the molecular graph built from SMILES, with Morgan and MACCS
  fingerprints and six physicochemical descriptors alongside it.
- **Biology** — an RGCN over a knowledge graph of 4,293 nodes (645 drugs, 3,648 genes) and
  37,380 drug-target edges across three relation types.

A symmetric pair decoder takes both embeddings and returns three heads: interaction
probability, a three-band severity estimate, and an explanation gate over the fused
embedding. Order does not matter — `f(a, b)` equals `f(b, a)`.

### Repository map

| Path | Role |
|---|---|
| `models/gat_encoder.py` | 3-layer GAT over molecular graphs with optional missing-modality gating |
| `models/rgcn_encoder.py` | 2-layer RGCN (basis decomposition + symmetric reverse edges in `forward`) |
| `models/pair_decoder.py` | Tri-head decoder: probability, severity, explanation gate |
| `utils/download_data.py` | Fetch the raw Decagon/BioSNAP files |
| `utils/build_dataset.py` | Raw CSV to `drug_graphs.pt`, `kg.pt`, `pairs.pt`, `smiles_map.json` |
| `utils/rdkit_parser.py` | SMILES to a PyG molecular graph |
| `utils/resolve_names.py` | Catalogue CIDs to drug names and formulas, via PubChem |
| `utils/chemistry_profile.py` | RDKit 2D shared-motif SVG, 3D ETKDG/MMFF SDF, and Brenk/PAINS profiling |
| `utils/multisource.py` | Unified BioSNAP + Mendeley + DrugBank dataset builder (4,800 drugs) |
| `utils/data_loader.py` | Datasets, negative sampling, cold-start splits |
| `baselines/lr_baseline.py` | 209-feature logistic regression baseline on the same splits |
| `train.py` | Training loop, threshold selection, checkpointing |
| `evaluate.py` | Cold-start evaluation and slice reports |
| `run_5seed_cold.py` | Five-seed cold-start ensemble run |
| `run_warm_benchmark.py` | Warm-split benchmark for comparison |
| `api/main.py` | FastAPI multi-variant screening service (`review1_anchor` + `phase2_a`/`b`/`c`) |
| `api/v1.py` | Workspace routes: recorded graph, pair/SMILES lookup, 2D/3D chemistry, benchmarks |
| `app/dashboard.py` | Streamlit clinician dashboard, with 3D conformers and chemistry profiling |
| `frontend/` | React workspace: 3D drug network, pair/SMILES screening, 2D/3D motifs, Phase 2 metrics |
| `scripts/` | Pipeline verification, shift/calibration audits, XAI, and Phase 2 GPU ablations |
| `tests/` | Contract tests for the workspace routes |

Deeper walkthroughs live in [`REVIEW_GUIDE.md`](REVIEW_GUIDE.md) and
[`STUDY_GUIDE.md`](STUDY_GUIDE.md); the data pipeline and its gaps are described in
[`PIPELINE.md`](PIPELINE.md).

## Setup

PyTorch first, because PyTorch Geometric builds against it:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch                # pick the build for your CUDA/CPU
pip install -r requirements.txt
```

The web workspace needs Node 20 or newer:

```bash
cd frontend && npm ci
```

## Building the data and the model

Nothing under `data/` or `checkpoints/*.pt` is committed; it is all rebuilt locally.

```bash
python -m utils.download_data     # raw BioSNAP files into data/raw
python -m utils.build_dataset     # processed tensors into data/processed
python -m utils.resolve_names     # drug names and formulas, for the interface labels
python scripts/verify_pipeline.py # check every artifact loads
python train.py                   # writes checkpoints/model.pt
python evaluate.py                # cold-start evaluation
```

`utils.resolve_names` is optional: without it the catalogue still works and the interface
falls back to the raw PubChem CID as a drug's label.

## Running it

```bash
uvicorn api.main:app --reload --port 8000     # API
cd frontend && npm run dev                    # workspace on :5173
streamlit run app/dashboard.py                # original clinician dashboard
```

The API serves two surfaces over the same multi-variant model runtime (`review1_anchor` by
default, plus lazy-loaded Phase 2 variants `phase2_a`, `phase2_b`, and `phase2_c` with
automatic fallback when Phase 2 checkpoints are not present locally). The screening endpoints
(`/variants`, `/health`, `/modality-coverage`, `/drugs`, `/predict-regimen`) handle regimens
of two or more drugs by ID or unseen SMILES. The `/api/v1` routes power the React workspace:
the recorded interaction graph, pair/regimen scoring with abstention-band triage, RDKit
2D shared-motif diagrams, 3D ETKDG/MMFF conformers, Brenk/PAINS alerts, loaded checkpoint
metrics, and committed Phase 2 benchmark reports. Both surfaces share the same `predict_regimen`
path so they cannot disagree about a pair.

PubChem drug name search (`utils.resolve_names` or live lookup in Streamlit) and full
multi-source training (`scripts/run_phase2_ablations_gpu.py`) remain available for local
rebuilds.

## Results

On the cold-start split, where whole drugs are held out of training rather than single
pairs:

| Slice | Pairs | AUROC | AUPRC |
|---|---|---|---|
| One drug unseen (`1_cold`) | 24,263 | 0.833 | 0.837 |
| Both drugs unseen (`2_cold`) | 2,717 | 0.669 | 0.669 |
| Overall | 26,980 | 0.818 | 0.823 |

The drop on `2_cold` is the honest limit of the model: with neither drug anchored in the
interaction graph, only the molecules are left to go on. The severity head reaches about
0.45 accuracy over three bands, close enough to guessing that it is published as
exploratory and should be read as a hint, not a grading.

These figures come from the checkpoint that is loaded, which is also what
`/api/v1/model/metrics` reports. The report files committed under `checkpoints/` and
`results/` were produced by an earlier training run and do not describe the current
weights; rerun `evaluate.py` and `run_5seed_cold.py` to refresh them.

## Tests

```bash
pytest -q                               # workspace route contracts, skipped without artifacts
cd frontend && npm test && npx tsc -b   # interface units and types
```

The Python tests run against the real catalogue and checkpoint, so they skip when those
have not been built on the machine. CI checks for undefined names and byte-compiles every
module, and runs the frontend suite in full.

## How this repository came together

Two histories were developed separately and are now joined in one tree. The implementation
— the encoders, decoder, training, evaluation, data pipeline and clinician dashboard — is
Chandrima's, and it is what the project runs on. An earlier exploratory tree by Shreyan Bag
tried a simpler GCN link predictor; that model was dropped when the histories were merged,
and what survived from it is the React workspace, the CI workflow and the packaging around
the project. `git log` carries both roots, so authorship of every file is traceable.

## License

[MIT](LICENSE)
