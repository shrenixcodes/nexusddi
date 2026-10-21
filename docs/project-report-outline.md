# Project report outline

A suggested structure for a B.Tech CSE AI/ML major project report based on this
implementation. Each section below points at the actual artifact in this repository that
backs it, so the report can cite real results rather than restate intentions.

## 1. Abstract

One paragraph: problem (tracking drug-drug interaction risk in polypharmacy), approach (graph
convolutional link prediction over a public interaction network, compared against a baseline),
and headline result (see README's [Results](../README.md#results) table).

## 2. Introduction and motivation

- The polypharmacy problem and why manual interaction tracking doesn't scale.
- Why this is framed as *research-prototype risk flagging*, not clinical decision support --
  state this early and explicitly (see
  [Safety and clinical limitations](../README.md#safety-and-clinical-limitations)).

## 3. Objectives and scope

Lift directly from the README's [Problem statement and objectives](../README.md#problem-statement-and-objectives)
section; it was written to double as this.

## 4. Literature review plan

Topics to survey, with this project's own citations as a starting point
(README's [License and citation](../README.md#license-and-citation)):

- Graph neural networks for link prediction (Kipf & Welling's GCN is this project's base
  method -- cite it and explain the simplification from a general GNN survey).
- Prior polypharmacy/DDI prediction work (Decagon / Zitnik et al. is the closest prior work in
  spirit, since it inspired the dataset choice even though this project uses the smaller
  ChCh-Miner slice rather than the full Decagon heterogeneous graph).
- Molecular fingerprinting methods (Morgan/ECFP) as a feature representation baseline.

## 5. Methodology

Summarize [docs/methodology.md](methodology.md): task definition, graph construction with
leakage prevention, node features, baseline model, GCN architecture, training protocol. Include
the two Mermaid diagrams from [docs/architecture.md](architecture.md) and
[docs/dataset.md](dataset.md) as figures.

## 6. System design and implementation

- Architecture diagram and component responsibilities (`docs/architecture.md`).
- REST API design (`docs/api-guide.md`) and why certain outcomes (unknown drug, model
  unavailable) are modeled as `200` responses with a status field rather than error codes.
- Frontend design: pages, the evidence-first interaction UI, the SVG graph visualization and
  why a hand-rolled layout was chosen over a heavier charting dependency.

## 7. Experimental setup

- Dataset: source, scale, sampling, license (`docs/dataset.md`).
- Train/val/test split strategy and why a random edge split was used instead of a scaffold
  split (`docs/methodology.md#evaluation`).
- Hyperparameters (`ml/configs/model.yaml`), hardware (CPU-only is sufficient at this scale),
  reproducibility (fixed seed, `ml/training/seed.py`).

## 8. Results

Reproduce the README's results table with the actual numbers from your own `metrics.json` run,
plus:
- The confusion matrix (frontend's Model Evaluation page, or `metrics.json` directly).
- The explainability coverage figure (fraction of positive test pairs with shared-neighbor
  evidence).
- A qualitative example: pick a real predicted pair from your own data and show its evidence
  output from `GET /api/v1/interactions/predict`.

## 9. Limitations

Lift directly from the README's [Known limitations](../README.md#known-limitations) -- sample
size, negative-label semantics, no higher-order modeling, uncalibrated scores, single relation
type. A report that states these clearly is stronger evidence of rigor than one that omits
them.

## 10. Ethical and clinical safety considerations

The [Safety and clinical limitations](../README.md#safety-and-clinical-limitations) section,
expanded with: why calibration matters for any future clinical framing, why the project
deliberately avoids DrugBank's licensed bulk data, and why "no recorded interaction" is framed
as absence of evidence rather than a safety guarantee throughout the UI copy.

## 11. Future work

Lift from [methodology.md's Future research extensions](methodology.md#future-research-extensions):
heterogeneous drug-target-protein graphs, calibration, scaffold-split evaluation,
interaction-type multi-label prediction.

## 12. Conclusion

One paragraph tying objectives (Section 3) back to measured results (Section 8) and stated
limitations (Section 9) -- avoid claiming more than the evaluation supports.

## Appendices

- Full API reference: `docs/api-guide.md`.
- Dataset provenance files: `ml/data/raw/*.provenance.json`,
  `ml/data/processed/dataset_provenance.json`.
- Reproduction commands: README's Installation through Testing sections.
