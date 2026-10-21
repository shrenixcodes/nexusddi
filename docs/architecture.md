# Architecture

## Component overview

```mermaid
flowchart TB
    subgraph ML["ml/"]
        direction TB
        P1[preprocessing/] --> P2[graphs/]
        P1 --> P3[models/]
        P2 --> P4[training/]
        P3 --> P4
        P4 --> P5[evaluation/]
        P4 --> P6[explainability/]
        P4 --> ART[(models/artifacts/)]
        P1 --> DATA[(data/raw, data/processed)]
    end

    subgraph BACKEND["backend/app/"]
        direction TB
        R1[repositories/drug_repository.py] --> S1[services/]
        S2[services/model_service.py] --> S1
        S1 --> API1[api/v1/routes/*]
        API1 --> MAIN[main.py]
    end

    subgraph FRONTEND["frontend/src/"]
        direction TB
        SVC[services/api.ts] --> COMP[components/]
        COMP --> PAGES[pages/]
        PAGES --> APP[App.tsx]
    end

    DATA --> R1
    ART --> S2
    MAIN -->|HTTP JSON| SVC
```

- **ml/** is an offline pipeline: it never runs inside the request path. It produces files
  (`data/processed/*.csv,*.npz,*.json`, `models/artifacts/*`) that the backend reads at
  startup. There is no live coupling beyond those files.
- **backend/** is a stateless FastAPI service. `DrugRepository` loads the ml-produced files
  once into memory at process start; `ModelService` likewise loads the trained graph model
  once. Both fail soft (empty repository / `is_available=False`) if their inputs are missing,
  rather than crashing or fabricating data.
- **frontend/** is a single-page React app that talks to the backend exclusively over the
  documented REST API (see [api-guide.md](api-guide.md)); it holds no server-side state of its
  own.

## Why the backend imports from `ml/`

`backend/app/services/model_service.py` imports `ml/graphs/build_graph.py` and
`ml/models/graph_model.py` directly (via a `sys.path` insertion at runtime) instead of
duplicating the GCN architecture and adjacency-construction code in the backend. This keeps the
model definition in exactly one place, so the backend can never silently drift from what was
actually trained. The tradeoff is that the backend's Python environment needs `torch`, `numpy`,
and `pyyaml` -- which it already depends on for its own reasons -- but does **not** need
`rdkit`, `scikit-learn`, or `matplotlib`, since those are only used during offline training and
featurization, never at inference time.

## Request flow: a pairwise prediction

```mermaid
sequenceDiagram
    participant FE as Frontend
    participant API as FastAPI route
    participant PS as prediction_service
    participant Repo as DrugRepository
    participant MS as ModelService
    participant ES as explanation_service

    FE->>API: POST /api/v1/interactions/predict {drug_a, drug_b}
    API->>PS: predict_interaction(a, b)
    PS->>Repo: get(a), get(b)
    alt either unknown
        PS-->>API: status=unknown_drug
    else both known
        PS->>MS: predict_pair(a, b)
        alt model not loaded
            PS-->>API: status=model_unavailable
        else model loaded
            MS-->>PS: risk_score
            PS->>ES: build_evidence(a, b)
            ES-->>PS: evidence[]
            PS-->>API: status=ok, risk_score, evidence, disclaimer
        end
    end
    API-->>FE: InteractionPredictResponse
```

## Deployment topology

See [compose.yaml](../compose.yaml): two containers (backend, frontend/nginx), the backend
mounting the ml-produced data and model artifacts read-only. There is no database container
because there is no database -- see the README's technology stack section for why SQLAlchemy
was scaffolded and then removed.
