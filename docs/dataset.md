# Dataset

## Canonical schema layer (new)

The preprocessing package now defines a source-independent canonical data contract in
`ml/preprocessing/schemas.py`:

- `DrugRecord`
- `TargetRecord`
- `PathwayRecord`
- `SideEffectRecord`
- `DrugTargetRecord`
- `DrugPathwayRecord`
- `DrugSideEffectRecord`
- `InteractionRecord`
- `ProvenanceRecord`

These schemas are used by source adapters under `ml/preprocessing/sources/` to normalize
heterogeneous inputs into one internal representation before graph/model steps.

Run a local adapter with:

```text
python scripts/prepare_data.py --source <source> --input <local-file>
```

The adapter writes canonical records and a provenance manifest under
`ml/data/processed/sources/<source>/`. The default command without `--source` remains the
existing ChCh-Miner download, structure-resolution, featurization, and split pipeline.

## Identifier normalization policy (new)

Identifier normalization functions live in `ml/preprocessing/identifiers.py`.

For drug canonicalization, the resolver uses deterministic priority:

1. InChIKey
2. PubChem CID
3. ChEMBL ID
4. DrugBank ID

Drug names are never promoted to canonical IDs.

## Source adapters and licensing (new)

Local-file adapters are available for:

- SNAP ChCh-Miner
- PubChem
- ChEMBL
- Open Targets
- TWOSIDES
- SIDER
- DrugBank (authorized local files only)

DrugBank ingestion is intentionally local-path only and must point to user-authorized files.
Private DrugBank exports must never be committed to Git.

## Pipeline

```mermaid
flowchart LR
    A[SNAP ChCh-Miner\ntsv.gz, 48514 edges] -->|download_ddi.py| B[chch_miner.tsv]
    B -->|sample 600 of 1514 ids, seed 42| C[resolve_structures.py]
    C -->|UniChem API| D[structures.json\nInChI per DrugBank ID]
    D -->|resolve_names.py\nPubChem API| E[names.json]
    D -->|featurize.py\nRDKit Morgan fingerprint| F[drug_features.npz\ndrug_id_index.json]
    B -->|build_dataset.py\nfilter to resolved ids| G[ddi_edges.csv\ndrug_a,drug_b,label,split]
    F --> G
```

Every step is idempotent and resumable: each script checks for its own output file and skips
unless `--force` is passed, and each writes a `*.provenance.json` alongside its output
recording the exact source URL, access timestamp, and counts.

## Source 1: SNAP ChCh-Miner (interaction labels)

- **What it is:** a drug-drug interaction network from Stanford's SNAP Biomedical Network
  Dataset Collection, built from DrugBank interaction data.
- **URL:** `https://snap.stanford.edu/biodata/datasets/10001/files/ChCh-Miner_durgbank-chem-chem.tsv.gz`
- **License:** free for research and educational use.
- **Format:** gzipped TSV, two columns, one undirected known-interaction edge per row, no
  header. IDs are DrugBank identifiers (e.g. `DB00862`).
- **Scale:** 48,514 edges over 1,514 distinct drugs (as downloaded; see
  `ml/data/raw/chch_miner.provenance.json` for the exact access timestamp and file hash in this
  repository's own run).
- **Why this dataset:** it is the drug-drug half of the Decagon polypharmacy dataset lineage,
  freely downloadable with no login or license agreement, and uses DrugBank IDs -- which
  UniChem can resolve to structures without touching DrugBank's own licensed bulk data.

## Source 2: UniChem (structure resolution)

- **What it is:** EBI's open compound cross-referencing service.
- **API:** `POST https://www.ebi.ac.uk/unichem/api/v1/compounds` with
  `{"type": "sourceID", "compound": "<drugbank_id>", "sourceID": 2}`.
- **License:** open, no login required.
- **Used for:** resolving each sampled DrugBank ID to an InChI string (the canonical structure
  representation RDKit needs). **Not every ID resolves** -- withdrawn, merged, or
  UniChem-unindexed entries return nothing. That is recorded, not hidden: of 600 sampled IDs in
  this repository's own run, 529 resolved and 71 did not
  (`ml/data/raw/structures.provenance.json`).

## Source 3: PubChem PUG REST (display names)

- **API:** `GET /rest/pug/compound/inchikey/<key>/property/Title/JSON`.
- **License:** open, no login required.
- **Used for:** a human-readable name for the frontend. This is display metadata only -- the
  InChI from UniChem, not the PubChem title, is what gets featurized. Some compounds have no
  friendly PubChem title (the API itself returns a string like `"CID 105124"`); the frontend
  shows that honestly rather than inventing a nicer name, and falls back to the raw DrugBank ID
  when even that is missing.

## Sampling

The full 1,514-drug graph is not resolved to structures -- that would mean 1,514+ external API
calls against two public services with no SLA, for a single-machine development run. Instead,
`ml/configs/data.yaml` caps this at `sampling.max_drugs: 600`, selected as a **seeded random
sample** (`random.Random(42).sample(...)`, not the first N rows, to avoid any ordering bias in
the source file). This is a deliberate, documented scoping decision, not a silent limitation:
see the README's [Known limitations](../README.md#known-limitations) section.

## Identifier hygiene

- All edges are normalized to `(min(a,b), max(a,b))` tuples before deduplication, so `A→B` and
  `B→A` rows in the source file collapse to one edge instead of two.
- Self-loops (`a == b`) are dropped.
- Edges where either endpoint was not resolved to a structure are dropped entirely -- an edge
  is never kept with only one side featurized.
- IDs from different databases are never mixed: every identifier in this pipeline is a
  DrugBank ID end to end; UniChem and PubChem are only consulted by DrugBank ID / derived
  InChIKey, never cross-matched by name.

## Label semantics and splits

- `label=1`: the pair has a recorded interaction in ChCh-Miner.
- `label=0`: the pair was **not** found in that edge list. ChCh-Miner is not an exhaustive
  registry of "no interaction exists" facts, so this is an absence of evidence, not a verified
  negative. Negatives are sampled uniformly at random from non-adjacent pairs among the
  resolved drugs, in equal number to the positives (`negative_sampling_ratio: 1.0`).
- Splits are **edge-level**, random, and seeded (`train=0.7 / val=0.15 / test=0.15`, seed 42).
  Each pair appears in exactly one split, so no pair leaks across train/val/test. A
  scaffold-based split (grouping by molecular scaffold) was considered and rejected: ChCh-Miner
  provides interaction labels, not a scaffold annotation, and introducing one would require a
  separate clustering step whose validity for a 529-drug sample was not established -- using
  it anyway would have been worse than being explicit about using a random split instead.
- In this repository's own run: 6,375 positive edges, 6,375 sampled negative edges, over 529
  drugs (`ml/data/processed/dataset_provenance.json`).

## What the ml package never does

- It never mixes identifiers from incompatible databases.
- It never substitutes a smaller or synthetic dataset silently when the real one is
  unavailable -- `prepare_data.py` raises if the SNAP download fails, rather than falling back
  to fabricated edges.
- It never reports a dataset as larger or more complete than it is -- see the printed and
  recorded resolved/unresolved counts at every stage.
