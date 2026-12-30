# NexusDDI — Code Review / Viva Guide

> Every item below is a piece of code you are likely to be asked to explain:
> **what it does**, **why it was done that way**, the **snippet**, and the **file:line**.

Project in one line: a **multi-modal drug–drug interaction (DDI) risk predictor** that fuses
**molecular structure** (GAT over the molecule graph) with a **biomedical knowledge graph**
(RGCN over drug–target–gene edges), feeds both into a **symmetric pairwise decoder**, and
predicts (a) interaction probability, (b) severity class, (c) an explainability gate —
evaluated specifically on a **cold-start** split.

---

## 0. Repository map

| Path | Role |
|---|---|
| `utils/download_data.py` | Fetch raw Decagon/BioSNAP files |
| `utils/build_dataset.py` | Raw CSV → `drug_graphs.pt`, `kg.pt`, `pairs.pt`, `smiles_map.json` |
| `utils/rdkit_parser.py` | SMILES → PyG molecular graph |
| `utils/data_loader.py` | Negative sampling + cold-start split |
| `models/gat_encoder.py` | 3-layer GATv2 molecular encoder + chemistry fusion |
| `models/rgcn_encoder.py` | 2-layer RGCN knowledge-graph encoder + cold/ID dropout |
| `models/pair_decoder.py` | Symmetric low-rank tri-head decoder |
| `train.py` | Full training loop, chem features, 3-way cold split, checkpoint |
| `evaluate.py` | Warm/cold metrics + GAT-only / RGCN-only / hybrid ablations |
| `run_5seed_cold.py` | 5-seed ensemble on a fixed cold test split |
| `run_warm_benchmark.py` | Standard warm 80/10/10 benchmark |
| `api/main.py` | FastAPI inference service: loads the checkpoint, caches embeddings, screens regimens |
| `api/v1.py` | Workspace routes layered on the same scoring path |
| `app/dashboard.py` | Streamlit clinician dashboard: 3D conformers, chemistry profiling, name search |
| `utils/resolve_names.py` | Catalogue CIDs → drug names and formulas via PubChem |
| `frontend/` | React workspace: drug network, pair checks, regimen screening |
| `tests/` | Contract tests for the workspace routes |
| `scripts/verify_pipeline.py` | End-to-end sanity/consistency checks |

---

## 1. Data pipeline

### 1.1 Download — `utils/download_data.py`
Straight `urllib` download to `data/raw/`, skips files that already exist (idempotent).

```python
FILES = [
    ("10017", "ChChSe-Decagon_polypharmacy.csv.gz"),   # drug pair -> side effect
    ("10015", "ChG-TargetDecagon_targets.csv.gz"),     # drug -> gene targets
]
for ds_id, name in FILES:
    dest = RAW / name
    if dest.exists():
        continue
    urllib.request.urlretrieve(BASE.format(id=ds_id, name=name), dest)
```
**Why:** TWOSIDES/Decagon data is the standard DDI benchmark; download stage is separated
from processing so it can be re-run without re-fetching.

### 1.2 SMILES → graph — `utils/rdkit_parser.py`
Each atom becomes a **featurized node**, each bond becomes **two directed edges** (so the
GNN can pass messages both ways).

```python
def atom_features(atom):
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_LIST)      # 10 (9 elem + other)
        + _one_hot(atom.GetDegree(), [0,1,2,3,4,5])   # 7
        + _one_hot(atom.GetFormalCharge(), [-1,0,1])  # 4
        + [int(atom.GetIsAromatic()), int(atom.IsInRing())]  # 2
    )                                                  # = 23-dim node feature
```
```python
for b in mol.GetBonds():
    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    f = bond_features(b)
    src += [i, j]; dst += [j, i]; attrs += [f, f]      # bidirectional
```
Bond features = 4-dim one-hot bond type (single/double/triple/aromatic) + conjugated + in-ring
= **6-dim edge feature**. These match the model constants `in_dim=23`, `edge_dim=6`.

**Why:** GNNs need numeric tensors; aromaticity/ring/charge and bond order are the
cheapest high-signal chemical descriptors.

### 1.3 Building tensors — `utils/build_dataset.py`

**Drug canonicalisation + positive pairs.** Pairs are made undirected and de-duplicated by
sorting the two indices and grouping:

```python
combo[["a", "b"]] = combo[["a", "b"]].apply(sorted, axis=1, result_type="expand")
counts = combo.groupby(["a", "b"])["effect"].nunique()   # #distinct side-effects = severity proxy
pos = set(counts.index.tolist())
neg = sample_negatives(pos, list(drug_idx.values()), ratio=1)   # 1:1 negatives
```
**Why sort:** guarantees `(a,b)` and `(b,a)` are one row — critical because the decoder is
meant to be symmetric. `effect_count` (number of distinct side effects) is reused later as
the severity label.

**Knowledge graph construction** (drugs + genes, 3 relations):

```python
for drug, gene in tg[["drug", "gene"]].itertuples(index=False, name=None):
    d = drug_idx[drug]; g = gene_idx[gene]
    src.extend([d, g]); dst.extend([g, d])
    rel.extend([0, 1])          # 0: targets, 1: targeted_by  (inverse edges)
if ppi is not None:
    src.extend([a, b]); dst.extend([b, a]); rel.extend([2, 2])   # 2: symmetric ppi
```
Nodes are numbered **drugs first, then genes** (`gene_idx = len(drug_idx) + i`), which is why
the encoders can slice `[:num_drugs]` to get drug embeddings.

Outputs (verified): 645 drugs, 3,648 genes, 37,380 directed edges, 3 relations; 63,473
positive + 63,473 negative pairs; 549 train / 96 cold drugs.

### 1.4 Negative sampling & cold split — `utils/data_loader.py`

```python
def sample_negatives(pos_pairs, drug_ids, ratio=1, seed=0):
    rng = random.Random(seed)
    negs = set()
    while len(negs) < len(pos_pairs) * ratio:
        a, b = rng.sample(drug_ids, 2)
        pair = (min(a, b), max(a, b))
        if pair not in pos_pairs:
            negs.add(pair)
    return list(negs)

def cold_start_split(drug_ids, holdout_frac=0.15, seed=0):
    drugs = sorted(drug_ids); random.Random(seed).shuffle(drugs)
    k = int(len(drugs) * holdout_frac)
    return set(drugs[k:]), set(drugs[:k])   # (train_drugs, cold_drugs)
```
**Why uniform negatives:** no known interaction = proxy negative; balanced 1:1 for stable BCE.
**Why whole-drug holdout:** "cold start" means a drug **never seen during training**, which is
the realistic clinical case (new drug on the market) and much harder than random pair splits.

---

## 2. Models

### 2.1 Molecular encoder — `models/gat_encoder.py` (`MolGATEncoder`)

```python
self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=edge_dim)   # in→128*4
self.conv2 = GATv2Conv(hidden*heads, hidden, heads=heads, edge_dim=edge_dim)
self.conv3 = GATv2Conv(hidden*heads, hidden, heads=1, edge_dim=edge_dim)
```
```python
g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
if self.chem_proj is not None and chem_feat is not None:
    g = torch.cat([g, self.chem_proj(chem_feat)], dim=-1)   # inject ECFP/MACCS/descriptors
out = self.proj(g)                                          # -> [n_graphs, out_dim]
```
**Why GATv2 + edge features:** attention lets the model weight bonds differently and
`edge_dim` lets bond chemistry modulate attention. **Why mean ‖ max pooling:** mean captures
overall composition, max preserves salient substructures (functional groups). **Why a chem
projection branch:** graph topology alone loses global descriptors (MW, logP, TPSA), so
fingerprints/descriptors are concatenated before the output projection.

### 2.2 Knowledge-graph encoder — `models/rgcn_encoder.py` (`KGRGCNEncoder`)

```python
self.emb = nn.Embedding(num_nodes, hidden)
self.conv1 = RGCNConv(hidden, hidden, num_relations, num_bases=num_bases)   # num_bases=30
self.conv2 = RGCNConv(hidden, out_dim, num_relations, num_bases=num_bases)
```
```python
x = self.emb.weight.clone()
if self.n_drugs > 0:
    if self.training and id_dropout > 0.0:                 # regularise drug identity
        keep = (torch.rand(k, 1, device=x.device) >= id_dropout).float()
        x[:k] = x[:k] * keep
    elif (not self.training) and cold_mask is not None:    # zero unseen drugs
        cm = cold_mask[:k].to(device=x.device, dtype=torch.bool).unsqueeze(-1)
        x[:k] = torch.where(cm, torch.zeros_like(x[:k]), x[:k])
if self.drug_chem_proj is not None and drug_chem_feat is not None:
    x[:k] = x[:k] + self.drug_chem_proj(drug_chem_feat[:k])   # add chemistry prior
```
**Why RGCN basis decomposition (`num_bases`):** full per-relation weight matrices explode
with the number of relations; bases share low-rank components → fewer params, less overfit.
**Why ID dropout:** randomly zeroing a drug's learned embedding forces the model to predict
from chemistry + KG context, not from a memorised ID → **generalises to cold drugs**.
**Why zero cold-drug embeddings at eval:** cold drugs were never trained as IDs, so their ID
embedding is meaningless; zeroing it makes the prediction rely on structure/KG only —
the intended cold-start behaviour. **Why `clone()`:** don't write gradients into the shared
`nn.Embedding.weight` in-place.

### 2.3 Pair decoder — `models/pair_decoder.py` (`PairDecoder`)

```python
self.pa = nn.Linear(drug_dim, rank, bias=False)   # low-rank projection, rank=64
self.pb = nn.Linear(drug_dim, rank, bias=False)
pair_dim = drug_dim*3 + rank + 1 + extra_dim      # [a+b, a*b, |a-b|, low_rank, cos, extra]
```
```python
low = self.pa(za) * self.pb(zb) + self.pa(zb) * self.pb(za)   # symmetric bilinear
cos = F.cosine_similarity(za, zb, dim=-1, eps=1e-8).unsqueeze(-1)
parts = [za + zb, za * zb, (za - zb).abs(), low, cos]
if self.extra_dim > 0 and extra_feat is not None:
    parts.append(extra_feat)
feat = self.norm(torch.cat(parts, dim=-1))
h = self.trunk(feat)
return {
    "logit": self.prob_head(h).squeeze(-1),
    "prob": torch.sigmoid(logit),
    "severity_logits": self.severity_head(h),
    "explain_gate": torch.sigmoid(self.explain_head(h)),
}
```
**Why these combinators:** `a+b`, `a*b`, `|a-b|`, cosine and the bilinear term are all
**symmetric**, so `f(a,b) == f(b,a)` *by construction* — the model cannot invent an ordering
artefact. **Why low-rank bilinear:** a full pairwise space would be `drug_dim × drug_dim`
params; rank-64 keeps it cheap while still modelling interactions. **Why tri-head:** one
shared trunk produces probability, 3-class severity, and a 512-d explainability gate for
feature attribution. The verify script asserts `f(a,b)==f(b,a)` (atol 1e-6).

---

## 3. Training — `train.py`

### 3.1 Chemistry features + warm-similarity priors (`build_chem_and_sim`)
```python
gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)   # ECFP4
gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)   # ECFP6
maccs = MACCSkeys.GenMACCSKeys(mol)                                        # 167 bits
raw_desc = [MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors, NumRotatableBonds]
# z-score descriptors across drugs, clip to [-5,5]
feats[:, -N_DESC:] = np.clip(norm_desc, -5.0, 5.0)
```
```python
max_warm  = tanimoto[:, warm_arr].max(axis=1)              # closest warm neighbour
top5_warm = np.sort(warm_sim, axis=1)[:, -5:].mean(axis=1) # mean of 5 nearest warm drugs
```
**Why:** three complementary chemistry views (2 Morgan radii + MACCS) plus global descriptors.
The `max_warm`/`top5_warm` features tell the model "how similar is this (possibly cold) drug
to drugs we *did* see" — an explicit cold-start signal. Tanimoto is computed only against
**warm** drugs so no test-drug leakage.

### 3.2 Three-way cold split (train / val-cold / test-cold)
```python
cold_shuffled = sorted(pairs["cold_drugs"]); rng.shuffle(cold_shuffled)
n_val_cold = max(1, round(len(cold_shuffled) * 0.25))
val_cold  = set(cold_shuffled[:n_val_cold])
test_cold = set(cold_shuffled[n_val_cold:])
all_cold  = val_cold | test_cold
warm_set  = set(range(n_drugs)) - all_cold
```
```python
def split_3way(pair_list):
    for a, b in pair_list:
        if a in test_cold or b in test_cold:        te.append((a, b))
        elif a in val_cold or b in val_cold:        va.append((a, b))
        elif a not in all_cold and b not in all_cold: tr.append((a, b))
```
**Why:** a pair touching a test-cold drug must go to test (can't train on it), a pair touching
a val-cold drug goes to val, everything else (both warm) is train. Keeps the benchmark honest.

### 3.3 Severity labels + class weights
```python
SEV_BINS = [33, 80]
sev = 0 if count <= 33 else 1 if count <= 80 else 2
sev_counts  = torch.bincount(sev_pos_tr, minlength=3).float().clamp(min=1.0)
sev_weights = (sev_counts.sum() / (3.0 * sev_counts)).to(device)
```
**Why bins:** side-effect **count** per pair becomes a 3-level ordinal severity; thresholds
33/80 split the distribution. **Why inverse-frequency weights:** the middle/long-tail classes
are rare, so weighted cross-entropy prevents the head class dominating.

### 3.4 Loss + optimiser
```python
bce = F.binary_cross_entropy_with_logits(out["logit"], y)
pos_mask = s >= 0                                  # negatives carry severity=-1
sev_loss = F.cross_entropy(out["severity_logits"][pos_mask], s[pos_mask], weight=sev_weights)
loss = bce + SEV_WEIGHT * sev_loss                 # SEV_WEIGHT default 0.05
torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
```
`AdamW` + `CosineAnnealingLR(T_max=EPOCHS, eta_min=1e-5)`.
**Why aux-task weighting 0.05:** detection is the main objective; severity is a low-weight
auxiliary head that shares representation without hijacking learning. **Why gradient clipping:**
GNN + embedding training is prone to occasional spikes.

### 3.5 Symmetry augmentation
```python
swap = torch.rand(p.size(0), device=device) < 0.5
p = torch.where(swap[:, None], p.flip(1), p)     # randomly swap (a,b) -> (b,a)
```
**Why:** even though the decoder is symmetric by design, random swapping makes it robust and
removes any residual order bias in the extra pairwise features (which are also symmetrised
with `min`/`max`, see below).

### 3.6 Pair features are symmetrised
```python
extra = torch.stack([
    sim_ab,
    torch.minimum(mw_a, mw_b), torch.maximum(mw_a, mw_b),
    torch.minimum(t5_a, t5_b), torch.maximum(t5_a, t5_b),
], dim=-1)
```
**Why min/max instead of (a,b):** `min`/`max` are order-invariant, preserving the
`f(a,b)==f(b,a)` guarantee for the 5 extra features.

### 3.7 Model selection & checkpoint
```python
if val_auc > best_val_auc + 1e-4:
    best_state  = {k: v.cpu() for k, v in enc.state_dict().items() ...}
    best_metrics = {...}
    epochs_without_improve = 0
else:
    epochs_without_improve += 1
if epochs_without_improve >= PATIENCE:   # PATIENCE=20
    break
```
Saved artifact `checkpoints/model.pt` contains all three `state_dict`s, `config`, `metrics`,
`history`. **Why select on val AUC (not loss):** AUC is threshold-free and matches the
downstream task; the chosen threshold is tuned on **validation only** and stored in config.

---

## 4. Evaluation — `evaluate.py`

### 4.1 Ablations: GAT-only / RGCN-only / hybrid
```python
if mode == "gat_only":     zk = torch.zeros_like(zk)   # kill KG branch
elif mode == "rgcn_only":  zg = torch.zeros_like(zg)   # kill molecule branch
return torch.cat([zg, zk], dim=-1)
```
**Why zero-out:** reuses the *same trained weights* and only masks one modality, isolating each
encoder's contribution without retraining. Result (cold AUC): GAT-only 0.810, RGCN-only 0.771,
hybrid **0.818** — fusion helps but the molecule branch carries most cold-start signal.

### 4.2 Threshold handling
```python
def find_best_acc_threshold(y_true, y_prob):
    for t in np.linspace(0.10, 0.90, 81):
        acc = accuracy_score(y_true, (y_prob >= t).astype(int))
        ...
```
**Why:** AUC is threshold-free, but clinicians need a decision cut-off. Thresholds are tuned
**on validation** and then applied to test; also report plain `@0.5` for reference. Reporting
both `val-tuned` and `@0.5` prevents cherry-picking.

### 4.3 Metrics reported
`auc`, `auprc`, `acc_0.5`, `f1_0.5`, val-tuned threshold accuracy/F1, severity accuracy +
macro/weighted F1 + confusion matrix, plus **cold slices** split by how many cold drugs a pair
touches (`1_cold`, `2_cold`).

---

## 5. Ensembling & benchmarks

### 5.1 `run_5seed_cold.py`
```python
SEEDS = [0, 1, 2, 3, 4]
EVAL_SPLIT_SEED = 0   # every member evaluated on the SAME fixed cold test split
...
ens_va_prob = np.mean(val_prob_members, axis=0)
ens_te_prob = np.mean(test_prob_members, axis=0)
f1_t, _, acc_t, _ = tune_threshold(va_y_eval, ens_va_prob)   # tune threshold on val ensemble
```
**Why a fixed eval split:** each seed may create its own train/val/test cold split for
*training*, but all are scored on one **shared** test set so the ensemble is comparable.
**Why average probabilities:** variance reduction; typical gain is +0.5–1.0 AUC and better F1.
Result: overall cold AUC **0.805**, AUPRC 0.813, F1@tuned 0.749.

### 5.2 `run_warm_benchmark.py`
Standard 80/10/10 **random** split over all pairs (drugs seen in training) to show the model is
not only good at cold start. Report: `split_type`, `val_auc`, `test_auc`, `test_auprc`,
`acc_0.5`, `f1_0.5`.

---

## 6. Serving layer

`api/main.py` loads the Review 1 anchor (`CKPT_PATH = checkpoints/model.pt`, `review1_anchor`)
at startup and supports lazy-loading Phase 2 ablation variants (`phase2_a`, `phase2_b`,
`phase2_c`) with explicit fallback metadata when a Phase 2 checkpoint is absent. It rebuilds
the 2,223-dim chemistry vector per drug, pairwise Tanimoto matrix, and warm-similarity priors,
runs both encoders, and caches fused `[zg, zk]` embeddings per runtime.

| Route | What it does |
|---|---|
| `GET /variants` | Lists `review1_anchor` and Phase 2 variants with availability and thresholds |
| `GET /health` | Device, served variant, threshold, calibration metadata, warnings, coverage |
| `GET /modality-coverage` | Structure-cache, multi-source, and served-catalog coverage summary |
| `GET /drugs` | Catalogue search by ID or SMILES substring, with modality & cold-drug flags |
| `POST /predict-regimen` | Every pair in a 2+ drug regimen: probability, abstention band, severity, explain gate, Tanimoto |

A drug can arrive as a catalogue ID **or** as raw SMILES. `_featurize_unseen_smiles` builds a PyG
graph with `rdkit_parser`, computes its fingerprints and warm-similarity priors, runs the GAT,
and zero-pads the KG half — an unseen molecule has no knowledge-graph node, so the decoder sees
`[zg, 0]`. That is the honest cost of scoring something outside the catalogue.

`api/v1.py` adds the routes the web workspace calls (`/api/v1/network`, `/interactions/predict`,
`/polypharmacy/analyze`, `/model/info`, `/model/metrics`, plus Phase 2 variant/benchmark/molecule
routes). It delegates pair scoring to `predict_regimen` so both surfaces cannot disagree about
a pair, while keeping the recorded graph and the model's verdict in separate fields.

`app/dashboard.py` is the Streamlit clinician dashboard: PubChem name search, 2D Morgan r=2
shared-motif diagrams (structure-only similarity cues), 3D ETKDG/MMFF conformer viewer
(structure-only visualization; the GNN consumes the 2D molecular graph), Brenk/PAINS
chemistry profiling, plain-English summaries, and variant selection.

The separate mixed cross-DB checkpoint `checkpoints/model_mixed_crossdb.pt` is **not** used by
the serving path, 2D/3D panels, or warm/cold benchmark numbers.

**Honest caveat:** CORS is wide open (`allow_origins=["*"]`) and checkpoints load with
`weights_only=False`, both fine for a local research prototype and both wrong for a deployment.

---

## 7. Verification — `scripts/verify_pipeline.py`
Read-only checks: raw files exist, processed artifacts parse, KG `edge_index`/`edge_type`
aligned, pair keys present, train+cold cover all drugs, and **all three models forward-pass on
real data**.

```python
symmetric = torch.allclose(out["prob"], dec(b, a)["prob"], atol=1e-6)
check(symmetric, "PairDecoder is order-invariant (a,b == b,a)")
```
**Why it matters:** the symmetry property is a core design guarantee, so it gets an explicit
assertion in CI-style verification.

---

## 8. Headline numbers (memorise these)

| Setting | AUC | AUPRC | Acc@0.5 |
|---|---|---|---|
| Cold start (single model, best epoch 7) | 0.818 | 0.822 | 0.737 |
| Cold start — 1 cold drug slice | 0.833 | 0.836 | 0.750 |
| Cold start — 2 cold drugs slice | 0.663 | 0.661 | 0.619 |
| Cold start — 5-seed ensemble | 0.805 | 0.813 | 0.727 |
| Warm/random split (hybrid) | **0.955** | 0.959 | 0.877 |
| Warm — GAT-only | 0.939 | 0.943 | 0.852 |
| Warm — RGCN-only | 0.907 | 0.907 | 0.799 |
| Cross-DB blind zero-shot (frozen `model.pt`, raw external) | 0.5337 | 0.6019 | 0.5164 |
| Cross-DB blind zero-shot — GAT-only | 0.5351 | 0.6026 | n/a |
| Cross-DB blind strict unseen-pair (zero canonical overlap) | 0.5303 | 0.5904 | n/a |
| Mixed adapted (separate `model_mixed_crossdb.pt`, test overall) | 0.7287 | 0.7572 | n/a |

Severity (3-class) accuracy is ~0.45 on the checkpoint now being served, against a 0.33 chance
baseline — still a known weak point; the severity head is a low-weight auxiliary task and the
labels (side-effect count bins 33/80) are noisy. Earlier runs sat near 0.32, so quote the figure
the loaded checkpoint reports rather than this table.

---

## 9. Likely questions & crisp answers

1. **Why two encoders?** Molecule graph captures *local chemistry*; KG captures *biological
   context* (drug→target→gene). Fusing them is the "multi-modal" claim.
2. **Why is cold-start the right benchmark?** New drugs arrive with unknown interaction
   history; random pair splits leak drug identity and overstate performance.
3. **How do you prevent leakage?** Pairs touching cold drugs are removed from train; Tanimoto
   warm-similarity features are computed only against warm drugs.
4. **How is symmetry guaranteed?** Decoder combinators are all symmetric; training randomly
   swaps the pair; extra features use min/max; verify script asserts equality.
5. **Why ID dropout / cold masking?** Forces prediction from structure + KG instead of a
   memorised drug ID, which is exactly what cold-start requires.
6. **Why AUPRC as well as AUC?** Ranking metrics; AUPRC is more sensitive under class imbalance
   and reflects clinical precision/recall trade-off.
7. **What is the explainability head for?** `explain_gate` is a 512-d sigmoid gate over drug
   embedding features, intended for feature attribution / flagging which chemical features drive
   the prediction.
8. **Biggest limitation?** Severity prediction is weak, zero-shot cross-database transfer to
   external DrugBank labels is near chance (AUROC 0.534; adapted mixed checkpoint separate),
   PPI layer optional and absent, and the 2-cold-drug slice is much harder (0.66 AUC).

---

## 10. Known issues / gotchas (good to flag before a reviewer does)

- **`evaluate.py` imports from `train.py`** (`from train import ...`). `train.py` executes its
  whole training loop at **module import**, so importing it retrains. This should be refactored
  into a library module; currently `evaluate.py` only works if you tolerate that side effect.
- **Report files vs checkpoint weights:** `checkpoints/metrics.json`, `results/ablation.json`,
  and `checkpoints/ensemble_5seed_report.json` may reflect a different training run than a local
  checkpoint (`checkpoints/model.pt`). `/api/v1/model/metrics` reads evaluation metrics directly
  from the served checkpoint, while Phase 2 benchmark views cite the converged Phase 2 experiment
  artifacts under `results/phase2/` and `results/sir_review_suite/`.
- **`evaluate.py` line ~280** has a mis-unpacked tuple:
  `_, _, val_cold_pairs, val_cold_y = make_xy(...), None, None` (4 targets, 3 values) — it
  would raise `ValueError`; the next line re-does it correctly, so the first line should be
  deleted.
- **`PIPELINE.md`:** updated in `main` to reflect that training, checkpoints, and metrics exist.
- **Cross-DB caveat:** zero-shot blind transfer to external DrugBank labels is near chance
  (hybrid AUROC 0.5337 / AUPRC 0.6019; GAT-only AUROC 0.5351 / AUPRC 0.6026). This is diagnosed
  as unseen-drug cold start plus external label degree/hubness mismatch, **not** a SMILES/RDKit
  or feature-vocabulary mismatch (see `README_RESULTS.md` §8a and `blind_bottleneck_diagnostics.json`).
  The mixed drug-disjoint checkpoint achieves adapted AUROC ~0.729 / AUPRC ~0.757 on its own
  test split and must not be presented as zero-shot transfer from `checkpoints/model.pt`.
- **`mol_enc` / `kg_enc` `out_dim`** — train builds both at 256 then concatenates to 512; eval
  uses `enc_dim = drug_dim // 2 = 256`, keeping the contract `drug_dim = 2 × encoder_out`.

---

## 11. Cross-database evaluation addendum (`README_RESULTS.md` §8; `blind_bottleneck_diagnostics.json`)

### 11.1 Why blind cross-DB AUROC is 0.5337 (root cause, not a bug)

- **SMILES/RDKit:** BioSNAP 645/645 and external 1,706/1,706 unique SMILES parse (0 failures);
  feature width 2,223 matches checkpoint config; 326 external drugs seen in BioSNAP, 1,380 unseen.
- **Pipeline parity:** fresh BioSNAP chemistry max abs diff 0.0, GAT embedding max abs diff
  3.58e-7; fresh cold-test AUROC hybrid 0.8176 equals saved 0.8176 (GAT-only 0.8101 equals saved).
  No MolGAT/RGCN feature or vocabulary mismatch.
- **Blind slices (hybrid AUROC / AUPRC):** both-seen 21,437: 0.5630 / 0.7633; one-seen 127,472:
  0.5406 / 0.6421; both-unseen 188,424: 0.5330 / 0.5523; strict unseen-pair 323,151:
  0.5303 / 0.5904. All near chance.
- **Canonical overlap audit:** 14,182 overlapping pairs = 4.20% of external, 11.17% of BioSNAP;
  8,348 same-label, 5,834 conflicts. Train overlap 9,776 (2.90% external), val 1,007 (0.30%),
  test 3,399 (1.01%). Strict zero-overlap subset = 323,151 rows (95.80%).
- **Blind paired test hybrid vs GAT-only:** AUROC 0.5337 vs 0.5351 (delta GAT-only−hybrid
  +0.0014, paired-bootstrap 95% CI [+0.0010, +0.0018], B=1000, DeLong p≈5.18e-10; AUPRC 0.6019
  vs 0.6026, delta +0.0007, 95% CI [+0.0003, +0.0011], bootstrap p=0.002). Strict unseen-pair
  AUROC 0.5303 vs 0.5318 (delta +0.0015, 95% CI [+0.0011, +0.0019], B=500, DeLong p≈8.68e-12).
  Full results are in `blind_paired_tests.csv`.
- **Hubness/degree:** endpoint positive-degree-sum alone gives AUROC 0.7765 / AUPRC 0.8177;
  model prob vs degree-sum correlation 0.092. Top-decile hub Jaccard 0.0398 all canonical
  (9 hubs), 0.0476 among seen drugs (3 hubs); Spearman degree correlation 0.246. External labels
  are degree/hubness-dominated with database-specific hubs.
- **Implication:** do not add GNN layers to chase blind AUROC; report strict slices, and fix the
  target/features (external degree or inductive signals, or disjoint adaptation data).

### 11.2 Adapted mixed cross-DB (separate `checkpoints/model_mixed_crossdb.pt`, not zero-shot)

- Deterministic reconstruction matches saved test overall: n=161,470, AUROC 0.7287, AUPRC 0.7572;
  zero train/val/test drug overlap and canonical-pair overlap.
- External subset n=119,541, pos rate 0.5701, AUROC 0.7336, AUPRC 0.7840; BioSNAP subset
  n=41,929, pos rate 0.4850, AUROC 0.7131, AUPRC 0.6601. Raw AUPRC gap 0.1239; prevalence gap
  0.0851 explains ~68.7%; AUROC gap only 0.0205.
- Operating points (external / BioSNAP): @0.36 F1 0.7047 / 0.6609; val-tuned 0.12 F1 0.7449 /
  0.6901; PR-optimal oracle F1 0.7493 / 0.6902 (oracle diagnostic only).
- Always keep **zero-shot blind** (`model.pt`) separate from **adapted mixed** (`model_mixed_crossdb.pt`).

---

## 12. XAI, 3D conformers, and checkpoint provenance

- **Model-level XAI** (`xai_summary.json`) is tied to `checkpoints/model.pt`
  (SHA256 `0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a`, threshold 0.36):
  gradient×input attributions and `PairDecoder.explain_gate` are computed from that frozen model.
- **2D Morgan highlights** show shared radius-2 Morgan substructures (structure-only similarity cue),
  not model saliency or a confirmed binding site.
- **3D RDKit conformers** in the dashboard are MMFF-generated structure-only visualizations; the GNN
  consumes the 2D molecular graph, not 3D coordinates, so 3D views are not model inputs/attributions.
- **Warm/cold benchmark numbers** in the dashboard (`results/ablation.json`) come from the frozen
  BioSNAP checkpoint `checkpoints/model.pt`; the separate mixed cross-DB checkpoint is not used there
  or in the 2D/3D panels.
