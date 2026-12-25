# API usage guide

Base URL in local development: `http://localhost:8000`. Interactive OpenAPI docs (generated
automatically by FastAPI from the schemas in `backend/app/schemas/`) are always available at
`/docs` while the server is running.

Every response below is real output from this codebase against its own trained model and
529-drug sample -- not hand-written placeholder JSON. Exact drug IDs will differ once you
re-run the data pipeline with a different sample.

## `GET /health`

Liveness check. No auth, no body.

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok"}
```

## `GET /api/v1/drugs/search`

Search the loaded drug sample by DrugBank ID or resolved name. `q` is required (1-200 chars);
`limit` is optional, bounded 1-100 (default 20).

```bash
curl "http://localhost:8000/api/v1/drugs/search?q=daptomycin"
```

```json
{
  "query": "daptomycin",
  "total_matches": 1,
  "results": [{"drug_id": "DB00080", "name": "Daptomycin", "formula": "C72H101N17O26"}]
}
```

Missing `q` returns `422` with a field-level validation error.

## `GET /api/v1/drugs/{drug_id}`

```bash
curl http://localhost:8000/api/v1/drugs/DB00080
```

```json
{
  "drug_id": "DB00080",
  "name": "Daptomycin",
  "formula": "C72H101N17O26",
  "has_structure": true,
  "has_features": true,
  "known_interaction_count": 3
}
```

Unknown ID returns `404` with `{"detail": "Unknown drug id: ..."}`.

## `GET /api/v1/drugs/{drug_id}/neighbors`

Known interaction partners for a drug. `limit` is optional, bounded 1-200 (default 50).

```bash
curl http://localhost:8000/api/v1/drugs/DB00080/neighbors
```

```json
{"query": "DB00080", "total_matches": 3, "results": [{"drug_id": "DB00006", "name": "Bivalirudin", ...}, ...]}
```

## `GET /api/v1/network`

Every loaded drug and recorded interaction in one response. The frontend draws its network from
this and never has to request neighbors one drug at a time.

```bash
curl http://localhost:8000/api/v1/network
```

```json
{
  "drugs": [
    {"drug_id": "DB00006", "name": "Bivalirudin", "formula": "C98H138N24O33", "known_interaction_count": 13, "group": 2},
    ...
  ],
  "interactions": [[0, 45], [0, 84], ...],
  "groups": [{"hub_drug_id": "DB00252", "size": 167}, ...]
}
```

- `interactions` holds each recorded pair once, as two positions in `drugs`.
- `groups` come from Louvain community detection on the recorded interactions, with a fixed seed.
  They show which drugs interact mostly with each other in the source data. They are not
  pharmacological classes, so each is identified by its best-connected member (`hub_drug_id`).
- `group` is a position in `groups`, or `null` for drugs with too few interactions to place.

## `POST /api/v1/interactions/predict`

```bash
curl -X POST http://localhost:8000/api/v1/interactions/predict \
  -H "Content-Type: application/json" \
  -d '{"drug_a": "DB00080", "drug_b": "DB00006"}'
```

```json
{
  "drug_a": "DB00080",
  "drug_b": "DB00006",
  "status": "ok",
  "predicted_label": "no_recorded_interaction",
  "risk_score": 0.2848,
  "evidence": [],
  "model_version": "nexusddi-gcn-v1",
  "unresolved_drug_ids": [],
  "disclaimer": "NexusDDI is an academic research and educational prototype. ..."
}
```

`status` is one of:

| status | meaning |
|---|---|
| `ok` | both drugs known, model available, `risk_score`/`predicted_label` populated |
| `unknown_drug` | one or both IDs not in the loaded sample; see `unresolved_drug_ids` |
| `model_unavailable` | both drugs known, but no trained model artifacts are loaded |

An unknown drug:

```bash
curl -X POST http://localhost:8000/api/v1/interactions/predict \
  -H "Content-Type: application/json" \
  -d '{"drug_a": "DB00080", "drug_b": "NOTAREALDRUG"}'
```

```json
{"drug_a": "DB00080", "drug_b": "NOTAREALDRUG", "status": "unknown_drug", "unresolved_drug_ids": ["NOTAREALDRUG"], "risk_score": null, "predicted_label": null, "evidence": [], "model_version": null, "disclaimer": "..."}
```

Missing fields return `422`.

## `POST /api/v1/polypharmacy/analyze`

`drug_ids` must have 2-15 entries.

```bash
curl -X POST http://localhost:8000/api/v1/polypharmacy/analyze \
  -H "Content-Type: application/json" \
  -d '{"drug_ids": ["DB00080", "DB00006", "DB00014"]}'
```

```json
{
  "drug_ids": ["DB00080", "DB00006", "DB00014"],
  "pairwise_results": [ /* one InteractionPredictResponse per pair, C(3,2)=3 of them */ ],
  "n_pairs_evaluated": 3,
  "n_likely_interactions": 2,
  "summary_method": "Every pair among the 3 selected drugs was scored independently; 2 of 3 pairs were predicted as a likely interaction. ...",
  "higher_order_warning": "This result summarizes independent pairwise predictions only. ...",
  "disclaimer": "..."
}
```

A single-drug or 16+-drug request returns `422`.

## `GET /api/v1/model/info`

```bash
curl http://localhost:8000/api/v1/model/info
```

```json
{
  "model_available": true,
  "model_version": "nexusddi-gcn-v1",
  "architecture": "gcn_bilinear_link_predictor",
  "n_drugs_known": 529,
  "feature_dim": 256,
  "trained_at_utc": "2026-10-21T19:21:34...",
  "capabilities": ["pairwise_interaction_prediction", "polypharmacy_pairwise_summary", "shared_neighbor_explanation"]
}
```

If the ml training pipeline has never been run, `model_available` is `false`,
most other fields are `null`, and `capabilities` is empty -- the API never pretends a model is
loaded when it isn't.

## `GET /api/v1/model/metrics`

Returns the real `metrics.json` written by `ml/training/train.py`: baseline and graph-model
metrics per split, the split strategy description, and notes. See the README's
[Results](../README.md#results) section for example numbers, and
[methodology.md](methodology.md) for what they mean.

## Error handling conventions

- Malformed JSON or failing Pydantic validation &rarr; `422` with FastAPI's standard
  `{"detail": [...]}` field-error list.
- Unknown path resource (drug ID in a path parameter) &rarr; `404`.
- A business-logic "can't answer this" (unknown drug in a pair, no model loaded) &rarr; `200`
  with an explicit `status` field, not a `5xx` -- the request itself was valid; the answer is
  "no result available," which the schema models directly.
- CORS origins are configured via `NEXUSDDI_CORS_ORIGINS` (comma-separated), not hardcoded.
