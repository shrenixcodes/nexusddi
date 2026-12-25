# NexusDDI

**Deep Graph Learning for Polypharmacy Risk Forecasting and Adverse Event Mitigation**

NexusDDI is an academic research prototype that predicts drug-drug interaction (DDI) risk
using a graph convolutional model trained on a public interaction network, and explains each
prediction with evidence drawn from that same network. It is **not a medical device** and must
never be used to make real medication decisions. See [Safety and limitations](#safety-and-clinical-limitations).

## Table of contents

1. [Problem statement and objectives](#problem-statement-and-objectives)
2. [System architecture](#system-architecture)
3. [Technology stack](#technology-stack)
4. [Data sources and licensing](#data-sources-and-licensing)
5. [Installation](#installation)
6. [Dataset preparation](#dataset-preparation)
7. [Model training](#model-training)
8. [Evaluation](#evaluation)
9. [Running the API](#running-the-api)
10. [Running the frontend](#running-the-frontend)
11. [Docker](#docker)
12. [Testing](#testing)
13. [Results](#results)
14. [Known limitations](#known-limitations)
15. [Safety and clinical limitations](#safety-and-clinical-limitations)
16. [Contributing](#contributing)
17. [License and citation](#license-and-citation)

## Problem statement and objectives

Polypharmacy -- taking multiple drugs concurrently -- carries interaction risks that are hard
to track manually as prescriptions accumulate. This project scopes that problem down to
something a single academic project can honestly deliver:

- **Objective 1:** predict, for a pair of drugs, whether an interaction is recorded between
  them in a real interaction network, using a graph neural network that encodes each drug's
  molecular structure and its position in the known interaction graph.
- **Objective 2:** compare that graph model against a non-graph baseline on the same data, so
  any claimed improvement is measured, not assumed.
- **Objective 3:** surface real evidence for every prediction (shared interaction partners,
  structurally similar drugs with a known interaction) instead of a bare score.
- **Objective 4:** extend pairwise predictions to a multi-drug combination view, while being
  explicit about what that view does and does not model.

This is scoped as **binary pairwise link prediction** on an interaction graph, not a
clinical-grade adverse-event forecasting system. See [docs/methodology.md](docs/methodology.md)
for the full task definition, and [Known limitations](#known-limitations) below.

## System architecture

```mermaid
flowchart LR
    subgraph ML["ml/ (offline pipeline)"]
        A[SNAP ChCh-Miner] --> B[preprocessing]
        C[UniChem + PubChem] --> B
        B --> D[graphs: adjacency]
        B --> E[drug features]
        D --> F[baseline + GCN training]
        E --> F
        F --> G[(models/artifacts)]
        F --> H[(metrics.json)]
    end

    subgraph API["backend/ (FastAPI)"]
        G --> I[model_service]
        H --> I
        E --> J[drug_repository]
        I --> K[prediction_service]
        J --> K
        K --> L[REST API]
    end

    subgraph UI["frontend/ (React)"]
        L --> M[Dashboard / Analysis / Graph / Evaluation]
    end
```

See [docs/architecture.md](docs/architecture.md) for the detailed component diagram and
[docs/dataset.md](docs/dataset.md) for the data pipeline diagram.

## Technology stack

- **ML:** Python, PyTorch, scikit-learn, RDKit, pandas/NumPy. No PyTorch Geometric -- its
  compiled extensions have no reliable prebuilt wheels on Windows/Python 3.13, so the GCN is a
  small hand-written PyTorch module instead (see [docs/methodology.md](docs/methodology.md)).
- **Backend:** FastAPI, Pydantic, Uvicorn. No database -- all state is derived from files the
  ml pipeline produces; there was nothing left to persist that justified SQLAlchemy.
- **Frontend:** React, TypeScript, Vite, React Router, Recharts.
- **Tooling:** Ruff (Python), oxlint (frontend), pytest, Vitest, GitHub Actions, Docker Compose.

## Data sources and licensing

| Source | Used for | License |
|---|---|---|
| [SNAP ChCh-Miner](https://snap.stanford.edu/biodata/datasets/10001/10001-ChCh-Miner.html) (Stanford) | Drug-drug interaction edges (DrugBank IDs) | Free for research/educational use |
| [UniChem](https://www.ebi.ac.uk/unichem/) (EBI) | DrugBank ID &rarr; InChI structure resolution | Open, no login required |
| [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) (NCBI) | InChIKey &rarr; display name | Open, no login required |

DrugBank's own bulk structure/name data requires a separate license agreement and was
deliberately **not** used; UniChem's open cross-reference API gets the same InChI without that
dependency. Full provenance, access dates, and exact fields used are in
[docs/dataset.md](docs/dataset.md); every ingestion run also writes a `*.provenance.json` file
next to the data it describes.

The preprocessing layer now includes canonical source adapters in
`ml/preprocessing/sources/` for PubChem, ChEMBL, Open Targets, TWOSIDES, SIDER, ChCh-Miner,
and authorized DrugBank local exports. DrugBank adapters are disabled by default and require
user-provided local files under a private path (for example `private-data/drugbank`), which is
gitignored by default.

## Installation

Requires Python 3.11+ (tested on 3.13), Node.js 20+, and optionally Docker.

```bash
git clone <this-repo>
cd nexusddi
cp .env.example .env
```

### Backend + ml environments

```bash
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Windows
# source .venv/bin/activate && pip install -e ".[dev]"  # macOS/Linux

cd ../ml
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

> **Windows note:** if `numpy` tries to build from source instead of installing a wheel, your
> Python version is newer than the pinned numpy range supports wheels for -- see
> [docs/troubleshooting.md](docs/troubleshooting.md).

### Frontend

```bash
cd frontend
npm install
```

## Dataset preparation

```bash
cd ml
.venv/Scripts/python scripts/prepare_data.py
```

This downloads the SNAP DDI edge list, resolves a reproducible sample of drugs to molecular
structures via UniChem, resolves display names via PubChem, computes Morgan fingerprints with
RDKit, and writes a train/val/test edge split to `ml/data/processed/` (gitignored -- generated,
not committed). Re-running is incremental; pass `--force` to redo a step. Full details,
including exactly what "negative" examples mean here, are in
[docs/dataset.md](docs/dataset.md).

The canonical local-file adapters can be run independently without downloading ChCh-Miner:

```bash
cd ml
.venv/Scripts/python scripts/prepare_data.py --source pubchem --input path/to/pubchem.csv
.venv/Scripts/python scripts/prepare_data.py --source chembl --input path/to/chembl.csv
.venv/Scripts/python scripts/prepare_data.py --source twosides --input path/to/twosides.csv
.venv/Scripts/python scripts/prepare_data.py --source sider --input path/to/sider.csv
.venv/Scripts/python scripts/prepare_data.py --source open_targets --input path/to/open_targets.csv
```

For an authorized DrugBank export, provide both the input path and an allowed private root:

```bash
.venv/Scripts/python scripts/prepare_data.py --source drugbank \
  --input private-data/drugbank/drugs.csv \
  --data-root private-data/drugbank
```

Adapter outputs are written under `ml/data/processed/sources/<source>/` as canonical
`records.json` and `provenance.json` files. DrugBank is never downloaded automatically.

## Model training

```bash
cd ml
.venv/Scripts/python training/train.py
```

Trains a logistic regression baseline and a graph convolutional link predictor on the prepared
data, evaluates both on held-out validation and test splits, and writes
`ml/models/artifacts/{model.pt,model_config.json,metrics.json}` (gitignored -- generated).
Hyperparameters live in `ml/configs/model.yaml`; edit and re-run rather than hand-editing
results. See [docs/methodology.md](docs/methodology.md) for the model architecture and training
protocol.

## Evaluation

Metrics (AUROC, AUPRC, precision/recall, F1, confusion matrix) are computed during training and
saved to `metrics.json`; the API exposes them at `GET /api/v1/model/metrics` and the frontend
renders them on the **Model Evaluation** page. There is no separate evaluation script because
training and evaluation share the same held-out splits by construction -- see
[docs/methodology.md](docs/methodology.md) for the split strategy and why a scaffold split
wasn't applicable to this dataset.

## Running the API

```bash
cd backend
.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`. Usage examples for every endpoint are
in [docs/api-guide.md](docs/api-guide.md).

## Running the frontend

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. Set `VITE_API_BASE_URL` (see `.env.example`) if the API isn't at
`http://localhost:8000`.

## Docker

```bash
docker compose up --build
```

Builds and runs the backend (port 8000) and frontend (port 5173). The ml pipeline and training
step must be run on the host **first** -- the containers mount `ml/data` and
`ml/models/artifacts` read-only and serve whatever is already there; they do not train anything
themselves. Docker images and weights are kept out of the committed repository; see
`.dockerignore` and the root `.gitignore`.

> This configuration was written and syntax-validated (`docker compose config`) but not
> build-verified end-to-end in the environment this project was developed in, because no Docker
> daemon was reachable there. Verify a `docker compose up --build` locally before relying on it.

## Testing

```bash
# Backend
cd backend && .venv/Scripts/python -m pytest -v

# ml
cd ml && .venv/Scripts/python -m pytest -v

# Frontend
cd frontend && npx oxlint && npm test && npx tsc -b && npx vite build
```

Backend tests that need real trained artifacts (a known drug id, a real prediction) skip
automatically with an explicit reason if the ml pipeline hasn't been run yet -- they are not
silently omitted. All of the above also run in CI (`.github/workflows/ci.yml`) on every push
and pull request.

## Results

From the most recent run in this repository's own development (reproducible via the commands
above with the same seed; your exact numbers may vary slightly with library versions):

| Model | Split | AUROC | AUPRC | F1 |
|---|---|---|---|---|
| Baseline (logistic regression) | test | 0.820 | 0.792 | 0.749 |
| Graph model (GCN) | test | 0.893 | 0.872 | 0.813 |

Trained on 529 drugs (a reproducible random sample of the 1,514 in ChCh-Miner, see
[docs/dataset.md](docs/dataset.md) for why), 6,375 recorded interactions, and an equal number of
sampled non-edges. 90.2% of positive test pairs had at least one shared-neighbor evidence item
available. These are real numbers from this codebase, not placeholders -- re-run the pipeline to
reproduce or update them.

## Known limitations

- **Sample size:** only 529 of 1,514 drugs in the source graph were resolved to structures and
  included, for tractable runtime on a single development machine. This is a reproducible,
  seeded random sample, not a cherry-picked one, but it is still a subset.
- **Negative labels are absence of evidence, not confirmed safety.** `label=0` means no
  interaction was recorded in ChCh-Miner for that pair -- it does not mean the combination is
  clinically safe.
- **No higher-order interaction modeling.** The polypharmacy view aggregates independent
  pairwise predictions; it does not model genuine three-or-more-drug pharmacological effects.
- **Risk scores are uncalibrated.** The model outputs a sigmoid-activated relevance score, not
  a calibrated clinical probability.
- **Single relation type.** The graph is homogeneous (one edge type: "known interaction");
  drug-target and protein-protein relationships from richer datasets like Decagon were not
  incorporated, to keep the data-access and licensing surface small. See
  [docs/methodology.md](docs/methodology.md) for the research-extension path.

## Safety and clinical limitations

NexusDDI is a research and educational prototype, **not a validated clinical decision-support
system**. It must never be used to:

- tell anyone to start, stop, increase, or decrease a medication,
- claim a drug combination is safe,
- present a model score as a confirmed clinical diagnosis or fact.

For real medication concerns, consult a qualified healthcare professional or pharmacist. Every
API response and frontend page carries this disclaimer in context.

## Contributing

Issues and pull requests are welcome. Run the lint and test commands above before submitting;
CI runs the same checks. Keep commit messages short and specific about the actual change.

## License and citation

Code is licensed under the [MIT License](LICENSE). If you use this project, please cite the
underlying data sources:

- Zitnik, M., Sosič, R., Leskovec, J. *BioSNAP Datasets: Stanford Biomedical Network Dataset
  Collection*. http://snap.stanford.edu/biodata (ChCh-Miner).
- Chambers, J. et al. *UniChem: a unified chemical structure cross-referencing and
  identifier tracking system*. J Cheminform (2013).
- Kim, S. et al. *PubChem in 2021: new data content and improved web interfaces*. Nucleic
  Acids Research (2021).
