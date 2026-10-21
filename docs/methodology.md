# Methodology

## Task definition

NexusDDI is scoped as **pairwise binary link prediction** on a drug-drug interaction graph.

- **Input:** an ordered pair of drugs `(a, b)`, each identified by DrugBank ID.
- **Output:** a score in `[0, 1]` (sigmoid of a learned bilinear score) and a thresholded label,
  `likely_interaction` if the score is `>= 0.5`, otherwise `no_recorded_interaction`.
- **What the label means:** "this pair resembles pairs with a recorded interaction in the
  training graph more than it resembles pairs without one." It is **not** a clinical
  probability, a mechanism, or a guarantee. See [Calibration](#calibration-and-score-meaning)
  below.
- **Ground truth provenance:** SNAP ChCh-Miner (see [dataset.md](dataset.md)). A missing label
  (no recorded edge) is treated as a sampled negative for training, but is reported to users as
  "no recorded interaction," never as "confirmed safe" -- those are different claims and the
  dataset only supports the first one.
- **Multi-drug (polypharmacy) extension:** for a combination of 2-15 drugs, every pairwise
  prediction is run independently (`services/polypharmacy_service.py`) and summarized as a
  count of flagged pairs. This is explicitly **not** a model of three-or-more-drug interaction
  effects -- see [Higher-order interactions](#higher-order-interactions-explicitly-out-of-scope).

## Graph construction

The training graph is **homogeneous**: one node type (drug), one edge type (known
interaction), built only from **training-split** positive edges
(`ml/graphs/build_graph.py:build_normalized_adjacency`). Validation and test edges are excluded
from the adjacency matrix entirely, not just masked out of the loss -- otherwise the model
could infer a held-out edge's existence from graph structure alone (e.g. via shared-neighbor
density) even without ever seeing its label, which would leak information the evaluation is
supposed to measure the absence of.

The adjacency is symmetrically normalized with self-loops, the standard Kipf & Welling (2017)
GCN construction:

```
A_hat = A + I
D_hat = diag(sum(A_hat, axis=1))
A_norm = D_hat^(-1/2) @ A_hat @ D_hat^(-1/2)
```

## Node features

Each drug is represented by a 256-bit Morgan (ECFP-like) fingerprint, radius 2, computed by
RDKit from the InChI UniChem resolved for it (`ml/preprocessing/featurize.py`). This is a
well-established molecular descriptor; it encodes local atomic environments, not biological
activity, pharmacokinetics, or mechanism.

## Baseline model

A logistic regression classifier (`ml/models/baseline.py`) on engineered pairwise features:
elementwise product and absolute difference of the two drugs' fingerprints, concatenated (512
dimensions total). This is trained and evaluated **before** the graph model, specifically so
the graph model's reported improvement is a measured comparison, not an assumed one.

## Graph model

A two-layer Graph Convolutional Network with a bilinear link-prediction decoder
(`ml/models/graph_model.py`, `GCNLinkPredictor`):

```
H1 = ReLU(A_norm @ X @ W1)
H1 = Dropout(H1)
H2 = A_norm @ H1 @ W2                      # node embeddings
score(a, b) = sigmoid(H2[a]^T @ M @ H2[b])  # bilinear decoder
```

**Why not PyTorch Geometric:** PyG's compiled extensions (`torch-scatter`, `torch-sparse`) have
no reliable prebuilt wheels for this project's environment (Windows, Python 3.13 at
development time), and the graph here is small enough (≤600 nodes) that a dense adjacency
matrix and a hand-written two-layer GCN are both correct and fast, with no native build step at
all. This is a scoping decision appropriate to a single-relation, sub-1000-node graph, not a
substitute for a method the problem actually required -- a heterogeneous graph (drugs +
targets + proteins, as in Decagon) would be a legitimate reason to reach for PyG or DGL instead,
and is noted under [Future research extensions](#future-research-extensions).

Hyperparameters (`ml/configs/model.yaml`): hidden_dim=128, embed_dim=64, dropout=0.3,
Adam(lr=0.01, weight_decay=5e-4), up to 300 epochs with early stopping on validation AUROC
(patience 25 epochs, checked every 5). The checkpoint saved is the **best validation AUROC**
state, not the final-epoch state.

## Training protocol

1. Seed Python's `random`, NumPy, and PyTorch from a single config value (`seed: 42`) for
   reproducibility (`ml/training/seed.py`).
2. Build the train-only adjacency and load the pre-split train/val/test pairs.
3. Fit the baseline on train, evaluate on val and test.
4. Train the GCN with full-graph forward passes per epoch (the graph is small enough that
   mini-batching nodes was unnecessary complexity), evaluating on val every 5 epochs and
   keeping the best-AUROC checkpoint.
5. Evaluate the final GCN checkpoint on val and test.
6. Compute explainability coverage (below) on the test split.
7. Write `model.pt`, `model_config.json`, and `metrics.json` to `ml/models/artifacts/`.

## Evaluation

Metrics: AUROC, AUPRC, precision, recall, F1, and a confusion matrix at threshold 0.5
(`ml/evaluation/metrics.py`), computed identically for the baseline and the graph model so they
are directly comparable. Class balance is 1:1 by construction (equal sampled positives and
negatives), so accuracy alone would be uninformative; AUROC/AUPRC are reported precisely
because they are threshold-independent and appropriate here.

**Split strategy:** random edge-level split, not scaffold-based. A scaffold split groups
molecules by shared core structure so that structurally similar drugs don't appear in both
train and test -- a stronger generalization test. It was not used here because ChCh-Miner
provides interaction labels, not a scaffold annotation, and deriving one (e.g. via RDKit's
Murcko scaffold function) for a 529-drug sample without validating it would have been a bigger
unvalidated assumption than using a random split and saying so plainly.

## Explainability

For every `ok` prediction, the API attaches real evidence, never a fabricated mechanism
(`backend/app/services/explanation_service.py`):

1. **Shared interaction partners:** other drugs that both members of the pair are
   independently recorded as interacting with (set intersection over the full known-edge
   graph).
2. **Nearest structural neighbor:** among drug B's known interaction partners, the one most
   similar to drug A by fingerprint cosine similarity (only surfaced above a 0.5 similarity
   threshold).

`ml/explainability/coverage.py` measures how often evidence type (1) actually exists for a true
positive, using **only train-split** edges as the evidence graph (to match what a model trained
on that graph could support). In this repository's own run: 854 of 947 positive test pairs
(90.2%) had at least one shared-neighbor evidence item. When no evidence is found, the API and
frontend say so explicitly rather than showing nothing silently.

## Calibration and score meaning

The GCN's output is a raw sigmoid activation of a bilinear score, not a calibrated probability
-- no calibration procedure (e.g. isotonic regression or Platt scaling against a held-out
calibration set) was applied. The API field is named `risk_score`, documented as "an
uncalibrated score, not a clinical probability," and the frontend repeats that framing next to
every score it displays.

## Higher-order interactions (explicitly out of scope)

Real polypharmacy risk can involve non-additive effects between three or more drugs that no
pairwise model can represent by construction. `polypharmacy_service.py` aggregates independent
pairwise scores and labels that aggregation as exactly what it is -- a transparent summary of
pairwise evidence -- via `higher_order_warning` on every response. Modeling genuine
higher-order effects would need labeled higher-order interaction data (which ChCh-Miner does
not provide) and a validated evaluation protocol for it; that is future work, not a
corner that was cut here.

## Future research extensions

- **Heterogeneous graph:** incorporate drug-target and protein-protein edges (e.g. from the
  Decagon dataset collection) and move to a relational GNN (R-GCN) over multiple edge types.
  This is the natural next step and the reason the current model is named a plain GCN rather
  than claimed to be an R-GCN it isn't.
- **Calibration:** add a held-out calibration split and report calibrated probabilities with
  reliability diagrams.
- **Scaffold-aware evaluation:** derive Murcko scaffolds for the resolved drug sample and add a
  scaffold-split evaluation alongside the random split, to measure generalization to
  structurally novel drugs specifically.
- **Interaction-type multi-label prediction:** ChCh-Miner is binary; a dataset with interaction
  categories (e.g. Decagon's side-effect-typed edges) would support predicting *what kind* of
  interaction is likely, not just whether one is recorded.
