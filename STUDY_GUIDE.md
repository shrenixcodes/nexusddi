# NEXUSDDI — Complete Study Guide

> Purpose: explain **every functional line**, **why that choice**, **why not the alternatives**, and the **exact numbers** so you can answer any review/viva question.
> Line numbers refer to the current files. CSS/imports are grouped where they are not conceptually important.

---

## 0. The 60-second pitch (memorize this)

NEXUSDDI predicts **whether two drugs interact** (binary), **how severe** the interaction is (3 classes), and **which latent features drove the decision** (explainability gate), for **polypharmacy regimens of 2+ drugs**.

It fuses two views of a drug:

1. **Molecular view (G_mol)** — the drug's chemical structure as a graph of atoms/bonds, encoded by a **3-layer GATv2**.
2. **Knowledge view (G_kg)** — the drug as a node in a **drug–gene knowledge graph**, encoded by a **2-layer R-GCN with basis decomposition**.

The two 256-dim vectors are concatenated into a **512-dim drug embedding**. A **symmetric low-rank PairDecoder** scores every pair. Training uses **strict cold-start splits** (whole drugs held out), so the model is judged on drugs it has never seen — the realistic "new drug on the market" scenario.

**Headline numbers:** 645 drugs, 63,473 positive pairs, 4,293 KG nodes, ~4.0M parameters, cold-start test **AUC 0.818 / AUPRC 0.822**, warm (seen-pair) **AUC 0.955**, severity accuracy **0.319** (≈ chance — explicitly labelled exploratory).

---

## 1. System architecture at a glance

```
                 data/raw (Stanford BioSNAP)
        ┌──────────────────────┴───────────────────────┐
   ChChSe-Decagon polypharmacy                ChG-TargetDecagon targets
   (drug pair → side effect)                  (drug → gene)
        │                                              │
        └──────────────► utils/build_dataset.py ◄──────┘
                                │
             ┌──────────────────┼──────────────────────┐
             ▼                  ▼                      ▼
     drug_graphs.pt          kg.pt                 pairs.pt
   (645 PyG graphs)     (4,293 nodes,          (63,473 pos,
     x=23, e=6)          37,380 edges)          63,473 neg, cold split)
             │                  │                      │
             ▼                  ▼                      │
     MolGATEncoder        KGRGCNEncoder                │
     (3× GATv2)           (2× RGCN, 30 bases)          │
     256-d                256-d                        │
             └────────┬─────────┘                      │
                      ▼                                │
              concat → 512-d drug embedding            │
                      │                                │
                      ▼                                ▼
              PairDecoder (symmetric, tri-head) ◄── 5 pair features
                      │
        ┌─────────────┼──────────────┐
        ▼             ▼              ▼
   prob (sigmoid)  severity (3)  explain_gate (512)
                      │
                      ▼
        FastAPI /predict-regimen  ──►  Streamlit clinical dashboard
```

---

## 2. Data sources and task formulation

### 2.1 What the datasets are

| Dataset | File | What it contains | Size used |
|---|---|---|---|
| **TWOSIDES / Decagon polypharmacy** | `ChChSe-Decagon_polypharmacy.csv.gz` (~35 MB compressed) | `(drug1, drug2, side_effect)` triples mined from FAERS adverse-event reports | **645 drugs, 63,473 unique drug pairs, 1,317 side-effect types** |
| **Drug–target (Decagon)** | `ChG-TargetDecagon_targets.csv.gz` | `(drug, gene)` edges | **18,690 drug→gene pairs**, 3,648 genes |
| **PPI (optional, absent)** | `ppi.csv.gz` | protein–protein interactions | **0 edges** — relation slot exists but unused |

Why these: they are the standard public benchmark for **polypharmacy side-effect prediction**, they are **drug-level** (not patient-level, so no PHI), and the KG gives a biologically meaningful inductive bias.

### 2.2 `utils/download_data.py` (35 lines)

| Lines | Code | What / why | Numbers / alternatives |
|---|---|---|---|
| 13–18 | `RAW`, `BASE`, `FILES` | Declarative download list from Stanford BioSNAP. Idempotent (`skip` if exists). | Alternative: `wget`/`gdown`/Kaggle API; this needs no extra dependency (`urllib`). |
| 21–31 | `main()` | Creates dir, downloads each file, prints MB. | ~35 MB compressed; decompressed CSV is ~233 MB. |

**Why not commit raw data to git?** 233 MB decompressed, licensing/redistribution, and reproducibility via URL + checksum is cleaner. `.gitignore` keeps `data/raw/*` out.

### 2.3 `utils/build_dataset.py` (298 lines) — line by line

| Lines | Code | What it does | Why / why not |
|---|---|---|---|
| 25–30 | `RAW`, `OUT`, `COMBO`, `TARGETS`, `PPI` | Path constants. | PPI optional so pipeline runs without it. |
| 33–34 | `stitch_to_cid` | STITCH IDs are `CID########`; PubChem CID = numeric part mod 100,000,000. | The mod is a **collision-prone but practical** mapping used by the Decagon community; exact CID mapping would require the STITCH flat files. |
| 37–48 | `fetch_smiles` cache load + lowercase keys | SMILES lookups are slow/networked, so cache in `smiles_map.json`. Normalizing **keys** (not values) fixes a previous bug where cached IDs had mixed case. | Why lowercase keys: drug IDs from the CSV are lowercased at line 104–105, so lookups must match. |
| 50–51 | `todo = [s for s in stitch_ids if s not in cache]` | Only fetch missing. | Idempotent, resumable. |
| 53–55 | chunk of 100 → CIDs | PubChem PUG allows batch property queries; 100 is a safe batch size. | Why 100: URL length + rate limits; alternative is one request per drug (~645 requests, slow). |
| 57–66 | `pcp.get_properties([...], cids, "cid")` + `break` on error | Ask for isomeric/canonical SMILES. On network error, **break but keep cache** so the next run resumes. | Why not `raise`: a transient PubChem 503 shouldn't destroy 500 completed lookups. |
| 68–77 | `by_cid` map, fallback chain | `IsomericSMILES → SMILES → CanonicalSMILES → ConnectivitySMILES`. | Isomeric preserves stereochemistry (better 3D later); connectivity is the most robust fallback. |
| 79–83 | store + write cache + `sleep(0.3)` | Persist after each chunk; polite rate limiting. | 0.3 s × 7 chunks ≈ 2 s overhead — negligible. |
| 94–99 | read combo, rename first 3 columns to `d1,d2,effect` | The Decagon file has **no header**; positional rename is required. | Why not `names=`: same effect, but this keeps any extra columns inspectable before dropping. |
| 101 | `dropna(subset=["d1","d2"])` | Remove malformed rows. | Effect can theoretically be missing; drug IDs cannot. |
| 104–105 | lowercase + strip drug IDs | Canonical key form. | Essential: target file uses different case/spacing. |
| 107 | `drugs = sorted(set(d1) ∪ set(d2))` | Deterministic drug universe. | **Why sorted:** stable `drug_idx` across runs → checkpoints remain valid. Unsorted `set` iteration order changes with hash randomization. |
| 112 | `fetch_smiles(drugs, ...)` | 645 lookups (cached). | |
| 114–126 | build `graphs` + `keep` | Only drugs with a **valid RDKit parse** are kept; invalid SMILES are skipped. | This is why the final count is 645 — every retained drug has a real molecule. Skipping (not crashing) keeps the dataset usable. |
| 128 | `drug_idx = {s: i for i, s in enumerate(keep)}` | Contiguous 0..644 indexing. | All downstream code (`graphs[i]`) assumes contiguous keys. |
| 130–136 | save `drug_graphs.pt` as `{idx: Data}` | PyG `Data` objects serialized with `torch.save`. | Why `.pt` not `.npz`: graphs are ragged (11–123 atoms), so a tensor file can't hold them; PyG `Data` + `InMemoryDataset` is the idiomatic format. |
| 140–146 | filter combo to kept drugs, map to indices | Drop pairs involving unparseable drugs. | Keeps graph list and pair indices aligned. |
| 148–152 | sort `(a,b)` per row | Undirected pairs. | **Why:** `(A,B)` and `(B,A)` are the same interaction; without canonicalization you'd double-count and leak between train/test. |
| 154 | `groupby(["a","b"])["effect"].nunique()` | **`effect_count` = number of distinct side effects** for that pair. | This is the severity proxy. Why not raw rows: multiple FAERS reports of the same side effect would inflate counts; `nunique` counts distinct phenotypes. |
| 156 | `pos = set(counts.index)` | Any pair with ≥1 recorded side effect is positive. | 63,473 positives. |
| 157–161 | `sample_negatives(pos, all_drugs, ratio=1)` | 1:1 uniform negatives. | Balanced → accuracy/AUC interpretable. Alternative 1:5 mimics low real prevalence but slows training and inflates precision; see limitations. |
| 163 | `cold_start_split(drug_idx.values())` | 15% of **drugs** held out. | 96 cold drugs / 645 = 14.9%. Whole-drug holdout, not pair holdout — prevents chemistry/KG leakage. |
| 165–178 | save `pairs.pt` | `pos`, `neg`, `effect_count`, `train_drugs`, `cold_drugs`, `drug_ids`. | `drug_ids` is the **ordered STITCH ID list** used by the API to map user input → index. |
| 189–198 | read targets with `sep=","`, `comment="#"`, `header=None`, `usecols=[0,1]` | Decagon target file is **comma-separated with `#` comment lines and no header**. | Why not default `read_csv`: default comma is right, but the `#` lines and missing header would break it. |
| 200–203 | clean drug/gene strings | Match the lowercased combination IDs. | |
| 205–218 | `matched` mask + explicit error | Fail loudly if zero matches — this catches silent format drift. | Why: a silent 0-edge KG would train a useless RGCN. |
| 221 | keep only matched target rows | No edges for dropped drugs. | |
| 223 | `genes = set(tg["gene"])` | Gene universe. | |
| 226–239 | optional PPI load + gene union | Adds PPI genes so gene indices cover both sources. | Currently skipped (`ppi.csv.gz` absent) → 0 relation-2 edges. |
| 242–245 | `gene_idx = {gene: len(drug_idx)+i}` | **Drug nodes first (0..644), gene nodes after (645..4292).** | This convention is why `kg_enc(...)[:n_drugs]` cleanly slices drug embeddings. |
| 250–259 | drug→gene edges + reverse, relations `0 targets`, `1 targeted_by` | Directed, both directions. | Why both directions: message passing should flow drug→gene and gene→drug; 18,690 × 2 = **37,380 directed edges**. |
| 261–271 | optional PPI edges relation `2` | Symmetric. | 0 edges now; `num_relations` stays 3 so the schema is stable. |
| 273–289 | save `kg.pt` | `edge_index [2,37380]`, `edge_type [37380]`, `num_nodes=4293`, `num_drugs=645`, `num_relations=3`, `relations=[...]`. | |
| 291–294 | print summary | Sanity check. | |

**Key numbers produced here**

- KG: 4,293 nodes = 645 drugs + 3,648 genes; 37,380 directed edges; 18,690 each direction; 0 PPI.
- Degree distribution: mean **8.7**, max **2,840** (a hub gene). RGCN's degree normalization matters because of that hub.
- Molecules: mean **26.4 atoms**, min **1**, max **123**; mean **56.2 directed edges**.

### 2.4 `utils/data_loader.py` (24 lines)

| Lines | Code | What / why | Alternatives |
|---|---|---|---|
| 6–16 | `sample_negatives` | Uniformly draws random drug pairs until `len(pos)*ratio` unique non-positive pairs exist; canonical `(min,max)`; seeded RNG. | **Why not hard negatives:** no reliable "known non-interacting" source; hard negatives from KG similarity risk false negatives. **Why uniform:** unbiased AUPRC estimate, simple. Limitation: easy negatives inflate AUC. |
| 19–24 | `cold_start_split` | Shuffle drug list, hold out first `k = int(n*0.15)`, return `(train_drugs, cold_drugs)`. | **Why whole drugs:** pair-level random splits leak molecular/KG information (same drug appears in train and test), producing optimistic scores. Whole-drug holdout simulates a genuinely new drug. |

---

## 3. Feature engineering — the numbers that make cold start work

### 3.1 `utils/rdkit_parser.py` (66 lines) — SMILES → PyG graph

| Lines | Code | What / why | Numbers |
|---|---|---|---|
| 9 | `ATOM_LIST = [6,7,8,9,15,16,17,35,53]` | C, N, O, F, P, S, Cl, Br, I — the organic medicinal-chemistry set. | 9 elements + "other" = **10-dim** one-hot. Why not all 118: rare elements add noise and parameters. |
| 10–15 | `BOND_TYPES` | Single=0, double=1, triple=2, aromatic=3. | **4-dim** one-hot. Why not bond order float: one-hot avoids implying double is "twice" single. |
| 18–21 | `_one_hot` | Last slot is the "other/unknown" bucket. | Handles unusual atoms/degrees without crashing. |
| 24–30 | `atom_features` | `[atomic num (10), degree (7), formal charge (4), aromatic (1), in-ring (1)]` | **23 dims** = `10+7+4+1+1` = `in_dim=23` everywhere. Why these: element identity + local topology + charge + aromaticity/ring membership capture most of a drug's chemistry cheaply. Alternatives: hybridization, chirality, partial charge, Gasteiger — richer but more params/data. |
| 33–36 | `bond_features` | 4-oh bond type + conjugated + in-ring | **6 dims** = `edge_dim=6`. |
| 39–42 | `MolFromSmiles` + raise | Invalid SMILES → explicit error (caller catches). | |
| 44 | `torch.tensor([...])` | Node feature matrix `[n_atoms, 23]`. | |
| 46–52 | bond loop | Adds **both directions** `(i,j)` and `(j,i)` with identical features. | Why: message passing must be bidirectional; PyG has no implicit undirected edges. Edge count doubles (56.2 directed edges average). |
| 54–59 | empty-graph guard | Single-atom molecules get `edge_index [2,0]`, `edge_attr [0,6]`. | Why: PyG crashes on zero-size `torch.tensor([])` without an explicit shape. Real case: ions like `[Na+]`. |
| 61 | `Data(...)` | Stores `smiles` as an attribute for later RDKit work. | |
| 64–66 | `__main__` demo | Aspirin sanity check. | |

### 3.2 Chemistry vector — `build_chem_and_sim` (`train.py:58–125`, duplicated in `api/main.py:96–135`)

This is the **single most important feature block** for cold start. It builds a **2,223-dim vector per drug**:

| Block | Dims | Why |
|---|---|---|
| Morgan fingerprint radius 2, 1024 bits | 1024 | Circular substructure hash; radius 2 ≈ 5-atom environments. Captures rings, linkers, common pharmacophores. |
| Morgan fingerprint radius 3, 1024 bits | 1024 | Larger environments; complements r=2 (different collisions). |
| MACCS keys | 167 | 166 predefined medicinal-chemistry substructure questions (e.g., "has carboxylic acid"); interpretable and stable. |
| 6 RDKit descriptors | 6 | `MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors, NumRotatableBonds` — the Lipinski/Veber set; cheap, physically meaningful. |
| `max_warm` similarity | 1 | Highest Tanimoto similarity to any **warm (training) drug**. |
| `top5_warm` similarity | 1 | Mean of top-5 similarities to warm drugs (robust version of max). |
| **Total** | **2,223** | `1024+1024+167+6+2`. |

Line detail:

| Lines | Code | Why |
|---|---|---|
| 61 | `base_dim = ... if _HAS_RDKIT else 1030` | Graceful degradation without RDKit. The `1030` fallback is **not** the real 2,221 width — it is only a placeholder so the model still builds; in that path the chemistry block is all zeros and the model is effectively chemistry-blind. In practice RDKit is installed, so `base_dim = 2,221`. |
| 62–64 | allocate `feats`, `tanimoto`, diagonal=1.0 | Diagonal = self-similarity 1.0. |
| 69–70 | `GetMorganGenerator(radius=2/3, fpSize=1024)` | Explicit generator objects (newer RDKit API) instead of deprecated `AllChem.GetMorganFingerprintAsBitVect`. |
| 80–85 | `GetFingerprintAsNumPy`, MACCS → numpy | Fast, dense `float32` vectors. |
| 87–92 | slot into `feats` | Fixed layout: [r2 | r3 | MACCS]. |
| 94–101 | 6 descriptors | Raw values; standardized later. |
| 105–109 | z-score with `std=1` fallback, clip ±5 | **Why standardize:** MolWt ~300 vs NumHDonors ~2; unscaled, MolWt dominates the first Linear layer. **Why clip ±5:** a 1,000 Da molecule would otherwise produce a z-score of ~10 and dominate gradients. |
| 111–117 | pairwise Tanimoto (Morgan r=2 objects) | `|A∩B| / |A∪B|` on 1024-bit fingerprints. **Why not cosine on the 2,223 vector:** Tanimoto is the standard chemical similarity and is scale-free. Complexity: 645²/2 ≈ **207k** pairs, one-time. |
| 119–122 | `warm_sim = tanimoto[:, warm_arr]`, `max`, `top5 mean` | **Why warm-only:** the prior must be computable for a drug whose neighbours are unknown; using all drugs would leak cold-drug identity. |
| 124–125 | concatenate + return tensors | `chem_dim` becomes 2,223. |

> ⚠️ **Nuance examiners may probe:** because `warm_arr` includes the drug itself (all warm drugs are in `warm_set`), `max_warm` is **1.0 for every warm drug** and only varies for cold drugs. `top5_warm` still varies (self + 4 neighbours). So `max_warm` behaves like a **"is this drug unseen?" flag** at test time, and the model never sees it vary during warm training. This is not leakage (cold drugs are excluded from `warm_set`), but it *is* a distribution shift. A cleaner design would exclude the drug itself and use only training-split neighbours.

### 3.3 Pair features — `train.py:265–281`, `api/main.py:476–490`

Five features per pair, all **symmetric**:

| Feature | Why |
|---|---|
| `tanimoto(a,b)` | Direct structural similarity of the two drugs. |
| `min(max_warm_a, max_warm_b)` / `max(...)` | How "novel" each drug is, in an order-independent way. Using min and max instead of `(a,b)` keeps `f(a,b)=f(b,a)`. |
| `min(top5_a, top5_b)` / `max(...)` | Same idea, robust to a single similar neighbour. |

**Why not just concatenate `(max_warm_a, max_warm_b)`:** that would make the feature order-dependent and force the decoder to learn symmetry. Min/max gives symmetry for free.

---

## 4. Models — equations, parameters, and every "why not"

### 4.1 `models/gat_encoder.py` — molecular encoder

**Equation (GATv2, Brody et al. 2022):**

```
e_ij = aᵀ · LeakyReLU( W_l h_i + W_r h_j + W_e e_ij )
α_ij = softmax_j(e_ij)
h_i' = Σ_j α_ij · W_r h_j          (multi-head: concat, except last layer)
```

| Lines | Code | What / why | Numbers |
|---|---|---|---|
| 22 | `conv1 = GATv2Conv(in_dim, hidden, heads=4, edge_dim=6)` | 23 → 4×128. | 28,672 params. |
| 23 | `conv2 = GATv2Conv(hidden*heads, hidden, heads=4, edge_dim=6)` | 512 → 4×128. | **529,408 params — the biggest single layer.** |
| 24 | `conv3 = GATv2Conv(hidden*heads, hidden, heads=1, edge_dim=6)` | 512 → 1×128. | 132,352 params. **Heads collapse to 1** so output is 128, not 512. |
| 26 | `pool_dim = hidden*2` | mean + max pooling → 256. | |
| 27–33 | optional `chem_proj`: `Linear(2223→128) → ReLU → Dropout` | Injects the chemistry vector. | 284,672 params. **Why a separate MLP:** the chemistry vector is dense/tabular, not a graph; projecting it separately lets the model weight it independently of atom messages. |
| 37 | `proj = Linear(384→256)` | Fuses pooled graph (256) + chemistry (128) → 256. | 98,560 params. |
| 49–52 | `ELU → dropout → ELU → dropout` | ELU (negative saturation) works well on small molecular graphs; dropout 0.2 regularizes. | |
| 53–56 | optional `return_attention_weights=True` on layer 3 | Exposes attention for inspection. | Note: the API/dashboard do **not** currently use these weights. |
| 59 | `cat([mean_pool, max_pool])` | Mean = average environment; max = rare substructure presence. | **Why not sum:** sum grows with molecule size (123-atom molecules would dominate). **Why not mean only:** loses rare motifs. |
| 60–61 | append projected chemistry | Multimodal fusion. | |
| 63–64 | project + conditional return | Output `[n_graphs, 256]`. | |

**Why GATv2 and not…**

| Alternative | Why not chosen |
|---|---|
| **GCN** | Fixed symmetric-normalized sum; cannot use bond features (`edge_attr`); no attention. |
| **GAT v1** | Its attention is **static**: because `aᵀ[Wh_i ‖ Wh_j]` splits into `a_lᵀWh_i + a_rᵀWh_j` and LeakyReLU is monotone, the **ranking of neighbours is independent of the query node**. GATv2 applies the nonlinearity *before* the attention vector → **dynamic** attention. |
| **GIN** | Powerful for graph classification but no native edge features; would need edge-conditioned variants. |
| **MPNN / D-MPNN (Chemprop)** | Strong for molecular property prediction, but heavier and less directly explainable; GAT integrates cleanly with PyG and gives attention weights. |
| **Graph Transformer** | Quadratic attention, data-hungry; 645 molecules is far too few. |

**Why 3 layers?** Receptive field ≈ 3 bonds. Mean molecule has 26 atoms and diameter ~8–10; 3 layers reach functional groups (ring + linker + substituent). 2 layers underfit long-range motifs; 4+ layers **over-smooth** (all node embeddings converge) and add parameters on a 645-molecule dataset.

**Why hidden 128 / 4 heads?** 4 × 128 = 512 intermediate width; 4 heads give 4 attention subspaces. Last layer 1 head → 128 output, keeping the fusion vector at 256 (128 mean + 128 max) so each encoder contributes exactly half of the 512-dim drug embedding.

**Why not use the chemistry vector as extra node features?** It is a **whole-molecule** descriptor (fingerprints), not per-atom; attaching it to every atom would duplicate information and break permutation invariance semantics. Whole-graph fusion is correct.

### 4.2 `models/rgcn_encoder.py` — knowledge-graph encoder

**Equation (R-GCN, Schlichtkrull et al. 2018):**

```
h_i^(l+1) = σ( Σ_r Σ_{j∈N_r(i)} (1/c_ij) W_r^(l) h_j^(l) + W_0^(l) h_i^(l) )
W_r = Σ_{b=1..B} a_rb · V_b          (basis decomposition, B=30)
```

| Lines | Code | What / why | Numbers |
|---|---|---|---|
| 21 | `nn.Embedding(num_nodes, hidden)` | Learnable 128-d vector per drug **and** gene. | 4,293 × 128 = **549,504 params** (13.7% of the whole model). |
| 23–29 | `drug_chem_proj: Linear(2223→128) → ReLU` | Chemistry injected **only into drug nodes**. | 284,672 params. Why: genes have no SMILES. |
| 31 | `RGCNConv(128, 128, 3, num_bases=30)` | Layer 1, 3 relation types, 30 shared bases. | 491,520 basis + 90 coefficients + 16,384 root + 128 bias = **508,122**. |
| 32 | `RGCNConv(128, 256, 3, num_bases=30)` | Layer 2 → 256. | 983,040 + 90 + 32,768 + 256 = **1,016,154**. |
| 36 | `x = self.emb.weight.clone()` | Clone so in-place edits don't corrupt the embedding table. | Important: without `.clone()`, autograd/in-place ops would error or silently modify embeddings. |
| 38–42 | training: `keep = rand(k,1) >= id_dropout`, `x[:k] *= keep` | **Drug-ID dropout.** Each training step zeroes each drug's ID embedding with probability **0.7**. | Why: with only 549 warm drugs, the model could memorize "drug 17 + drug 42 → interaction". Dropping IDs forces it to use chemistry/graph structure. Why 0.7 (not 0.2): cold-start is the target; strong dropout is needed. |
| 43–45 | eval: `cold_mask` → zero cold drugs' IDs | Cold drugs get **no ID embedding**, mimicking a new drug. | Why: at inference an unseen drug has no embedding; this trains the rest of the network to work without it. |
| 47–49 | add chemistry projection to drug rows | Chemistry substitutes for the missing ID signal. | |
| 51–52 | `ReLU → dropout(0.2)` | Standard. | |
| 53 | second RGCN → `[num_nodes, 256]` | Caller slices `[:n_drugs]`. | |

**Why R-GCN and not…**

| Alternative | Why not |
|---|---|
| **GCN on the KG** | Ignores **edge type**; `drug→gene` (targets) and `gene→drug` (targeted_by) would be averaged together, destroying direction semantics. |
| **R-GCN block decomposition** | Relation-specific block-diagonal matrices; fewer params than full but **no sharing** across relations, so each of 3 relations needs its own blocks. |
| **Basis decomposition (chosen)** | All relations share **30 basis matrices** `V_b`; each relation only learns 30 coefficients. Params for the relation weights: `3×30×128×128 = 1.47M` basis-side (shared) vs `3×128×128 = 49k` per full matrix × 2 layers — and the **coefficient** count is only `3×30 = 90`. Good trade-off for 3 relations. |
| **CompGCN / HGT** | More expressive (relation embeddings, heterogeneous transformers) but heavier and data-hungry. |
| **TransE / DistMult only** | Pure embeddings, no multi-hop propagation; cannot exploit 2-hop "shared target" paths. |

**Why 2 layers?** Two hops gives `drug → gene → drug` (shared target) and `drug → gene ← drug` paths — exactly the biological signal "two drugs hit the same protein". A 3rd layer adds `gene → drug → gene` paths and over-smooths; with hub genes (max degree 2,840) it also amplifies noise.

**Why `num_bases=30`?** ~10 bases per relation; enough capacity while keeping the basis tensor at `30×128×128 = 491k` (layer 1) instead of `3×128×128 = 49k` full but ×relations and much larger for layer 2 (`3×128×256 = 98k` full vs `30×128×256 = 983k` basis). Note the basis is **larger** than full weights for only 3 relations — the win is **sharing/regularization**, not raw count. This is a good honest point: basis decomposition pays off when relations ≫ bases; here it mainly acts as a low-rank regularizer.

### 4.3 `models/pair_decoder.py` — symmetric tri-head decoder

**Equations:**

```
low  = pa(za) * pb(zb) + pa(zb) * pb(za)      (symmetric rank-64 term)
cos  = cosine(za, zb)
feat = LayerNorm([za+zb, za⊙zb, |za−zb|, low, cos, extra])   # 1606 dims
h    = Trunk(feat)                                           # 256 → 128
logit = w_pᵀh ;  prob = σ(logit)
sev   = W_s h  (3 logits)
gate  = σ(W_e h)  (512)
```

| Lines | Code | What / why | Numbers |
|---|---|---|---|
| 19–20 | `pa`, `pb`: `Linear(512→64, bias=False)` | Two projections for the low-rank bilinear term. | 32,768 each. |
| 22 | `pair_dim = 512*3 + 64 + 1 + extra_dim` | 1536 + 64 + 1 + 5 = **1606**. | |
| 23 | `LayerNorm(pair_dim)` | Stabilizes heterogeneous scales (cosine ∈ [-1,1], products can be large). | 3,212 params. |
| 24–31 | trunk `1606→256→128`, GELU, dropout 0.35 then 0.175 | Shared representation for all 3 heads. | 411,392 + 32,896. GELU smoother than ReLU; dropout higher than encoders because pair features are dense and overfit easily. |
| 32–34 | three heads | `prob` (1), `severity` (3), `explain` (512). | 129 / 387 / 66,048. |
| 37 | `low = pa(za)*pb(zb) + pa(zb)*pb(za)` | **Symmetric by construction.** | Why low-rank 64: full bilinear `512×512 = 262,144` per direction; rank-64 costs `2×32,768 = 65,536` and captures cross terms. Why not dot product: rank-1, too weak. Why not DistMult: only diagonal (elementwise), misses cross-dimension interactions. |
| 38 | cosine similarity | Scale-free alignment cue. | |
| 39 | `[sum, product, abs(za−zb), low, cos]` | The classic symmetric pair-encoding set (NCF/DLRM style). Sum = aggregate; product = multiplicative interaction; abs-diff = magnitude gap. | |
| 40–41 | append `extra_feat` | The 5 similarity features. | |
| 42–43 | LayerNorm → trunk | | |
| 44–49 | outputs | `logit` (for stable BCE), `prob`, `severity_logits`, `explain_gate`. | **Why return logit:** `BCEWithLogitsLoss` fuses sigmoid+log for numerical stability; computing `sigmoid` first then `log` loses precision. |

**Why symmetric decoder?** A DDI is undirected: `P(A,B) = P(B,A)`. Hard-coding symmetry (low-rank symmetric term + min/max features) halves the hypothesis space and eliminates order artifacts. **Why not an MLP on `[za, zb]`:** it is order-sensitive, needs 2× augmentation to approximate symmetry, and can still give inconsistent scores.

**Why tri-head (multi-task)?** Shared trunk learns a pair representation useful for all three targets; probability and severity are correlated. Severity gets a small weight so it cannot dominate the well-supervised binary task.

---

## 5. Training — `train.py` (463 lines)

### 5.1 Config (lines 28–55)

| Line | Value | Why |
|---|---|---|
| 28 | `SEED = 0` | Reproducibility; also defines the cold split. |
| 29 | `EPOCHS = 80` | Upper bound; early stopping typically fires much sooner (best epoch was **7**). |
| 30 | `LR = 7e-4` | AdamW sweet spot for small transformers/GNNs; 1e-3 was slightly unstable, 1e-4 too slow (empirical). |
| 31 | `WEIGHT_DECAY = 1.5e-3` | Strong-ish decoupled regularization for a 4M-param model on 91k pairs. |
| 32 | `SEV_WEIGHT = 0.05` | Severity is auxiliary and noisy; 5% keeps BCE dominant. |
| 33 | `EMB_DROPOUT = 0.35` | Drops 35% of fused embedding dims during training → forces redundancy, helps cold start. |
| 34 | `ID_DROPOUT = 0.7` | Strong drug-ID dropout (see RGCN). |
| 35 | `PATIENCE = 20` | 20 epochs without val-AUC improvement before stopping. |
| 36 | `VAL_COLD_FRAC = 0.25` | 24 of 96 cold drugs for validation, 72 for test. |
| 37–38 | `GRAPH_BATCH=128`, `PAIR_BATCH=2048` | 645 graphs / 128 ≈ 6 GAT batches; 91,683 / 2048 ≈ **45 optimizer steps/epoch**. |
| 39 | `DRUG_DIM = 512` | 256 GAT + 256 RGCN. |
| 40–42 | `FP4=1024, FP6=1024, MACCS=167` | Fingerprint sizes. |
| 43 | `N_DESC=6` | Descriptor count. |
| 44 | `EXTRA_PAIR_DIM=5` | Pair similarity features. |
| 45 | `SEV_BINS=[33,80]` | **Effect-count terciles.** Actual distribution: quartiles 25/53/99; the bins give classes **21,342 / 21,137 / 20,994** — almost perfectly balanced. That is why these specific numbers were chosen. |
| 47–50 | seeds + device | CPU/CUDA auto-detect. |

### 5.2 Data prep (lines 131–219)

| Lines | What | Why |
|---|---|---|
| 131–136 | load 3 artifacts; `graph_list` | Contiguous index assumption. |
| 138–147 | split 96 cold drugs 25/75 with `SEED`; `all_cold_mask` | Val for early stopping/threshold; test untouched. |
| 149–155 | `build_chem_and_sim` → chemistry + Tanimoto | Uses `warm_set` only (no cold leakage). |
| 157–158 | `g.chem = ...` | Per-graph chemistry for batched GAT. |
| 161–171 | `split_3way` | Test if either drug is test-cold; val if either is val-cold; train only if **both** are warm. |
| 174–188 | `pos/neg` splits → `make_xy` | **Actual counts:** train **91,683** (45,644 pos + 46,039 neg), val **8,283** (4,012 + 4,271), test **26,980** (13,817 + 13,163). Test slices: **1-cold 24,263**, **2-cold 2,717**. |
| 190–207 | severity labels | `effect_count ≤ 33 → 0`, `≤ 80 → 1`, else `2`; negatives get `-1`. |
| 210–211 | class weights `sum/(3*count)` | Inverse frequency; classes are balanced so weights ≈ 1.0. |
| 213–214 | KG tensors to device | |
| 216–219 | print summary | |

### 5.3 Models and optimizer (lines 224–236)

| Line | What | Why |
|---|---|---|
| 224 | `MolGATEncoder(in_dim=23, edge_dim=6, chem_dim=2223, out_dim=256)` | Matches graph/feature dims. |
| 225–231 | `KGRGCNEncoder(num_nodes=4293, num_relations=3, chem_dim=2223, n_drugs=645, out_dim=256)` | |
| 232 | `PairDecoder(drug_dim=512, extra_dim=5)` | |
| 234–236 | one AdamW over all params; `CosineAnnealingLR(T_max=80, eta_min=1e-5)` | Joint end-to-end training; cosine decay is smooth and avoids step-drop tuning. |

### 5.4 `encode_drugs` (lines 239–262) — the fusion contract

| Lines | What | Why |
|---|---|---|
| 240–251 | batched PyG `DataLoader`, GAT each batch, `cat` | 6 batches; `zg [645,256]`. |
| 252–258 | RGCN on full KG, slice `[:n_drugs]` | One graph, no batching needed; drug nodes are first. |
| 259 | `cat([zg, zk], -1)` | **512-dim** fused embedding. |
| 260–261 | embedding dropout during training | Regularization. |

**Why re-encode every mini-batch?** The encoders are being trained, so cached embeddings would be stale. Alternatives: (a) precompute per epoch (approximation), (b) alternate encoder/decoder updates (EM-style), (c) full-batch training. Re-encoding 645 small graphs 45×/epoch is affordable on a GPU and is the simplest correct approach.

**Why concat rather than sum/gate?** Concat preserves both modalities, adds no parameters, and makes the ablation (zero one half) exact. Sum would force the halves into a shared space; a learned gate would entangle the ablation and need more data.

### 5.5 Loss and training loop (lines 329–369)

```
L = BCEWithLogits(logit, y) + 0.05 · CE_weighted(severity_logits[pos], severity[pos])
```

| Lines | What | Why |
|---|---|---|
| 334 | `perm = randperm(len(train_pairs))` | Shuffle each epoch. |
| 338–344 | batch, **random swap** `p.flip(1)` with p=0.5, labels, severity | Swap augmentation statistically enforces symmetry on top of the architectural symmetry. |
| 346 | `emb = encode_drugs(training=True)` | Fresh embeddings with dropout. |
| 347 | `decode_pair_batch` | |
| 349 | BCE with logits | Numerically stable, balanced classes. |
| 350–356 | severity loss only on positives (`s >= 0`) | Negatives have no severity label; masking avoids fake labels. |
| 358 | `loss = bce + 0.05*sev` | |
| 359–362 | zero_grad → backward → clip 2.0 → step | Gradient clipping prevents exploding gradients from hub genes / outlier molecules. |
| 369 | `scheduler.step()` | One cosine step per epoch. |

**Why not use `pos_weight` in BCE?** Negatives and positives are exactly 1:1, so no imbalance correction is needed.

**Why accuracy threshold scan instead of 0.5?** `best_threshold` (295–299) scans 0.25–0.75 and picks the accuracy-maximizing cut on validation → **0.36**. The model's probabilities are slightly under-confident because of dropout and the low-rank bottleneck; 0.36 recovers ~0.4 pp accuracy. **Why not tune on test:** that would leak.

### 5.6 Evaluation, selection, checkpoint (lines 371–462)

| Lines | What | Why |
|---|---|---|
| 371–378 | eval mode, no_grad, encode once, predict val/test | Efficient: embeddings computed once per epoch for evaluation. |
| 380–396 | val AUC; test AUC/AUPRC/acc@0.5/acc@val-t; severity acc + macro-F1 | AUC is threshold-free and balanced; AUPRC is informative for clinical prevalence. |
| 408–431 | **save best state when val AUC improves by >1e-4** | Selection is on **validation only**; test is reported but never used to choose. |
| 413–417 | `.cpu()` copies of state dicts | Keeps the checkpoint CPU-portable and avoids holding GPU memory twice. |
| 418–428 | metrics dict | `val_selected_threshold`, slices, etc. |
| 429–431 | severity metrics added | |
| 432–433 | patience counter | |
| 441–443 | early stop | Best epoch was 7; if no later improvement, patience 20 stops training at epoch 27. |
| 445–461 | save `checkpoints/model.pt` | Contains 3 state dicts + `config` + `metrics` + `history`. |
| 462 | write `metrics.json` | |

**Why not train longer?** Best val AUC was at epoch 7; the model overfits quickly (91k pairs, 4M params). Cosine schedule + early stopping handles this.

**Known mislabel:** `"epochs_run": epoch` inside the improvement block equals the **best epoch**, not the total epochs executed. Cosmetic, but know it.

---

## 6. Evaluation — `evaluate.py` (416 lines)

### 6.1 What it does

1. Rebuilds the exact cold split from `train.py` (same seed).
2. Loads the checkpoint.
3. Builds embeddings under three modes: **gat_only**, **rgcn_only**, **hybrid_fusion**.
4. Evaluates **cold-start** (overall + 1-cold/2-cold slices) and **warm-start** pairs, plus severity.
5. Writes `results/ablation.json`.

### 6.2 Line map

| Lines | What | Why / caveat |
|---|---|---|
| 23–32 | `from train import ...` | **Importing `train.py` executes its module-level data loading, chemistry building, split, and model construction.** This is why `evaluate.py` is slow to start and briefly allocates a second set of models. Works, but poor separation of concerns. |
| 46–63 | threshold sweeps | 81 points, 0.10–0.90; F1 and accuracy variants. |
| 66–98 | `binary_metrics_dict` | AUC, AUPRC, acc/F1 @0.5, **val-tuned thresholds applied to test**, and the checkpoint's preset 0.36. Test is never used to tune. |
| 101–109 | severity metrics | Accuracy, macro/weighted F1, 3×3 confusion matrix on **positive** test pairs. |
| 112–138 | `load_models_from_checkpoint` | Reads `config`, infers `enc_dim = 512//2 = 256`, rebuilds and loads. |
| 141–183 | `build_embeddings` | **Ablation:** `gat_only` → `zk = 0`; `rgcn_only` → `zg = 0`; hybrid → both. |
| 220–237 | warm 80/10/10 split | Seed 42. |
| 281–291 | cold/warm pair reconstruction | Same split logic as training. |
| 293–305 | severity labels | |
| 315–317 | `cold_counts` per test pair | 1 or 2 cold endpoints. |
| 320–386 | main ablation loop | Cold overall + slices + severity; warm overall + severity. |
| 388–402 | write JSON | Includes checkpoint metrics + ensemble report if present. |

### 6.3 The two caveats you must be able to explain

1. **Zeroing half the embedding is not retraining.** The decoder was trained on `[zg, zk]`; at ablation time one half is zero, so the input distribution shifts (LayerNorm mitigates but does not remove this). It measures *reliance* on each modality, not the performance of a model trained from scratch without it. A stronger ablation would retrain each variant.
2. **The warm benchmark is optimistic.** `train.py` trains on **all** 91,683 warm pairs. `evaluate.py` then splits those same pairs 80/10/10 and evaluates on the last 10% — those pairs were **seen during training**. So warm AUC **0.955** measures memorization/generalization on seen pairs, not held-out warm pairs. The clean warm benchmark is `run_warm_benchmark.py` (which trains its own 80% split). The **cold** numbers are clean because cold drugs never appear in training.

---

## 7. Five-seed ensemble — `run_5seed_cold.py` (358 lines)

| Lines | What | Why |
|---|---|---|
| 31–34 | hard-coded `/content/nexus` | Written for Google Colab; would need editing for local runs. |
| 50–51 | seeds 0–4, fixed eval split seed 0 | Each model trains on its own split; all are evaluated on **one fixed test set**. |
| 149–157 | fixed eval split | Makes ensemble members comparable. |
| 187–200 | per-seed training split | Prevents a seed from seeing its own test drugs. |
| 222 | `MolGATEncoder(in_dim=23, edge_dim=6, out_dim=256)` | **Note: no `chem_dim`, and `encode_drugs` does not pass `chem_feat`.** In this script the GAT uses graph structure only; chemistry enters through the RGCN and pair features. This differs from `train.py` and explains why the ensemble (0.805 AUC) is slightly below the single hybrid checkpoint (0.818). |
| 268–315 | early stopping on val AUC, save best state | Same recipe. |
| 327–330 | ensemble = **mean of probabilities**, threshold tuned on ensemble validation | Mean reduces variance; alternatives: median, majority vote, stacking (needs more data). |
| 350–357 | report with 1-cold/2-cold slices | |

---

## 8. Inference API — `api/main.py` (539 lines)

| Lines | What | Why |
|---|---|---|
| 35 | `DEFAULT_THRESHOLD = 0.36` | Mirrors the checkpoint threshold; used if config is missing. |
| 42 | `SEV_LABELS` | Human-readable severity with "(Exploratory)" baked into the label — honest UI. |
| 45–54 | `RegimenItem` + validator | Accepts **either** `drug_id` or `smiles`; rejects empty. Why: enables catalog drugs and unseen molecules in one schema. |
| 57–60 | `PredictRegimenRequest` | ≥2 drugs, threshold ∈ [0,1], top-k explain ∈ [1,32]. |
| 63–93 | `InferenceState` | Singleton holding models, cached embeddings, similarity matrices, normalization stats. Why: avoids reloading 645 graphs per request. |
| 96–125 | `_extract_raw_chem_and_fp` | Exact same 2,221-dim chemistry block as training. Consistency is critical: a different fingerprint setting would silently degrade accuracy. |
| 128–135 | `_compute_warm_stats` | `max` and mean of top-5 similarity to warm drugs — matches training's warm priors. |
| 138–151 | lifespan: load data + checkpoint, read config | `enc_dim = drug_dim//2 = 256`; threshold from checkpoint. |
| 153–163 | drug ID maps + cold set + warm indices | `id_to_idx` contains both `"17"` and `"cid000000017"` keys, so users can pass either. |
| 165–169 | graph list + SMILES list + Morgan generators | |
| 171–198 | recompute chemistry for all 645 drugs | **Descriptor standardization stats are recomputed at runtime** from the catalog (same formula as training). This is deterministic and keeps the API self-contained. |
| 200–216 | full Tanimoto matrix + warm stats | ~207k pairs, one-time startup cost. |
| 218–225 | append warm columns → 2,223-dim, attach to graphs | |
| 227–228 | infer `in_dim`/`edge_dim` from data | Robust to feature changes. |
| 230–247 | build + load 3 models, `.eval()` | |
| 257–292 | **precompute all drug embeddings once** | 6 GAT batches + one RGCN pass. Per-request pair scoring is then O(pairs). |
| 290–292 | cache Tanimoto, max_warm, top5_warm as tensors | O(1) lookups. |
| 297–303 | CORS `*` | Fine for local demo; **not** production-safe. |
| 306–348 | **unseen SMILES path** | Parse → chemistry vector with catalog mean/std → similarity to all known drugs → warm stats → GAT on one graph → **zero KG half** (`zk = zeros_like(zg)`). |
| 343–345 | zero-pad KG | **Why:** an unseen molecule has no KG node; fabricating one (e.g., copying the nearest drug) would be dishonest. Zero matches the training-time `cold_mask` behaviour. |
| 347 | canonical SMILES round-trip | Normalizes user input for display/dedup. |
| 351–362 | `/health` | Exposes device, threshold, dims, cached drugs, RDKit availability, and the severity disclaimer. |
| 365–387 | `/drugs` | Catalog search by index/ID/SMILES substring, capped at 2,000. |
| 390–446 | `/predict-regimen` resolution | Catalog hit → cached embedding; unknown ID with SMILES → unseen path; unknown ID without SMILES → 404. |
| 448–470 | pairwise Tanimoto | Table lookup for two catalog drugs; otherwise RDKit fingerprints. |
| 472–497 | vectorized pair scoring | All `C(n,2)` pairs in one decoder call; softmax over severity logits (line 496). |
| 499–539 | response assembly | `alert = prob ≥ threshold`; top-k gate dims; sorted by probability; disclaimers. |

**Regimen combinatorics:** 2 drugs → 1 pair; 3 → 3; 4 → 6; 5 → 10. The API handles all pairs in one batched forward pass.

---

## 9. Dashboard — `app/dashboard.py` (1,219 lines)

| Lines | What | Why |
|---|---|---|
| 25–39 | presets | Demo scenarios: catalog+catalog+SMILES, catalog+aspirin, two unseen SMILES (cold). |
| 41–53 | SMARTS functional groups | Interpretable structural heuristics, clearly labelled "rule heuristic". |
| 56–353 | CSS theme | Pure presentation; skip in a code review. |
| 360–390 | PubChem name → SMILES | PUG REST, 8 s timeout, cached 1 h, RDKit validation. **Why ConnectivitySMILES first:** it is the most permissive, stereo-agnostic representation, so 3D embedding rarely fails; note the dataset builder prefers **Isomeric**SMILES for stereo-aware graphs — a small inconsistency worth mentioning. |
| 393–408 | compiled SMARTS + Brenk/PAINS catalogs | `@st.cache_resource` so they compile once. |
| 411–467 | `profile_molecule_chemistry` | Bond counts, group matches, Brenk/PAINS alerts. **Why:** gives clinicians structural context; **not** a model output. |
| 507–539 | API client wrappers | Timeouts, error handling, caching. |
| 551–565 | probability matrix | Symmetric heatmap, diagonal 1.0. |
| 568–593 | shared Morgan r=2 motifs | BitInfoMap intersection → shared bit IDs → atom environments via `FindAtomEnvironmentOfRadiusN`. **Why:** visual, chemically meaningful overlap; explicitly "not a proven binding site". |
| 596–612 | 2D highlight rendering | `Draw.MolToImage(highlightAtoms=...)`. |
| 615–638 | 3D conformer | `AddHs` → ETKDG embed (random-coords fallback) → MMFF 200 iters → remove Hs → MolBlock. **Why MMFF:** fast, good geometry for drug-like molecules; alternatives: UFF (less accurate), quantum (too slow). |
| 641–692 | 3Dmol.js viewer | CDN JS viewer; atoms highlighted by serial. `json.dumps` prevents JS injection; `html.escape` for titles. |
| 695–714 | all-drug 3D gallery | Renders every regimen member independently. |
| 717–783 | clinician takeaway card | Highest-probability alert pair, plain-English summary, TRL-4 disclaimer. **Why:** usability/ethics — never present raw probabilities as medical advice. |
| 786–833 | regimen cards | Live SMILES vs catalog badges; cold badge; remove button. |
| 836–885 | layout, health check, threshold slider, top-k slider | Threshold defaults to `/health` (0.36). |
| 890–907 | session state + presets | |
| 919–985 | three add-drug paths | Catalog / PubChem name / raw SMILES. |
| 994–1006 | call `/predict-regimen` | Stores result in session state so UI survives reruns. |
| 1008–1062 | KPI cards | Regimen size, pair count, alerts, threshold. |
| 1068–1183 | per-pair expanders | Metrics, chemistry profile, context, 2D/3D overlays, gate table. |
| 1185–1215 | ablation tab | Reads `results/ablation.json`; no live computation. |

---

## 10. Results — the exact numbers and what they mean

### 10.1 Single checkpoint (`checkpoints/metrics.json`)

| Metric | Value |
|---|---|
| Best epoch | **7** |
| Val cold AUC | **0.8337** |
| Val-selected threshold | **0.36** |
| Test cold AUC | **0.8176** |
| Test cold AUPRC | **0.8217** |
| Test cold acc @0.5 | **0.7369** |
| Test cold acc @0.36 | **0.7407** |
| 1-cold slice (n=24,263) AUC | **0.8328** |
| 2-cold slice (n=2,717) AUC | **0.6633** |
| Severity accuracy / macro-F1 | **0.3188 / 0.3088** |

### 10.2 Ablations (`results/ablation.json`)

| Model | Cold AUC | 1-cold | 2-cold | Warm AUC (seen pairs) |
|---|---|---|---|---|
| GAT only | 0.8101 | 0.8251 | 0.6580 | 0.9387 |
| R-GCN only | 0.7713 | 0.7873 | 0.6121 | 0.9075 |
| **Hybrid** | **0.8176** | **0.8328** | **0.6633** | **0.9550** |

**Interpretation:** chemistry/GAT carries cold start; the KG adds most value when drugs are known (warm). For 2-cold pairs, all variants collapse toward 0.61–0.66 — with no KG edges for either drug, only chemistry + similarity remain.

### 10.3 Five-seed ensemble (`checkpoints/ensemble_5seed_report.json`)

| Metric | Value |
|---|---|
| Test cold AUC | **0.8054** |
| AUPRC | **0.8129** |
| Acc @0.5 | **0.7272** |
| F1 @0.5 | **0.7176** |
| Tuned acc threshold / acc | 0.32 / 0.7257 |
| Tuned F1 threshold / F1 | 0.21 / **0.7488** |
| Precision / recall @F1 threshold | 0.6842 / 0.8268 |
| 2-cold AUC | 0.6402 |

The ensemble is **not** better than the single hybrid checkpoint because it uses a leaner GAT (no chemistry) and different hyperparameters (LR 8e-4, ID dropout 0.5, emb dropout 0.25, 60 epochs). Say this plainly rather than claiming ensemble gains.

### 10.4 Why the severity head is essentially chance

Three balanced classes → chance accuracy = **0.333**. Observed **0.319** with a spread-out confusion matrix (e.g., hybrid: rows 4,762 / 4,737 / 4,318, predictions distributed across all three columns). The severity head is **not learning** a usable signal. Reasons: severity is a proxy (count of distinct side effects), labels are noisy, the auxiliary weight is only 0.05, and 3-class ordinal structure is ignored (should be ordinal regression). This is why every UI surface labels severity **exploratory**.

---

## 11. Design decision matrix — "why this and not that"

| Decision | Chosen | Alternatives | Why chosen / why not the alternative |
|---|---|---|---|
| Molecular encoder | GATv2 ×3 | GCN, GATv1, GIN, MPNN, GraphTransformer | Edge features + **dynamic** attention; GATv1 attention is static; GCN ignores bond types; GIN lacks edges; Transformer too data-hungry. |
| KG encoder | R-GCN ×2, 30 bases | GCN, block R-GCN, CompGCN, HGT, TransE | Typed relations; basis shares across 3 relations; CompGCN/HGT heavier. |
| Fusion | concat [zg, zk] | sum, gated attention, cross-attention | Parameter-free, preserves both, enables exact zeroing ablation. |
| Drug embedding | 512 (256+256) | 128, 768, 1024 | Balanced halves; decoder pair features (1606) stay manageable; 4M total params fits 91k pairs. |
| Pair decoder | symmetric low-rank + MLP | concat MLP, dot product, DistMult, full bilinear | Exact symmetry; rank-64 captures cross terms cheaply; dot product too weak; full bilinear 4× params. |
| Severity | 3-class auxiliary, weight 0.05 | ordinal regression, regression, separate model | Multi-task shares trunk; small weight protects BCE; ordinal is the correct next step. |
| Explainability | sigmoid gate head | attention weights, GNNExplainer, Integrated Gradients, SHAP | Cheap and learned, but **currently unsupervised** (see caveats); GNNExplainer/IG are the proper fixes. |
| Chemistry features | Morgan r2+r3 + MACCS + 6 descriptors | ECFP only, RDKit 2D descriptors only, learned graph only | Complementary substructure + physicochemical signals; 2,223 dims is small for 645 drugs. |
| Warm prior | max + top-5 Tanimoto to warm drugs | kNN classifier, no prior | Gives cold drugs a "nearest known drug" signal; kNN would be a separate model. |
| Negative sampling | uniform 1:1 | 1:5, hard negatives, PU learning | Balanced and unbiased; hard negatives risk false negatives; PU is future work. |
| Cold split | whole drugs (15%) | random pairs, scaffold split | Whole-drug prevents chemistry/KG leakage; scaffold split is even harder but reduces data too much at 645 drugs. |
| Cold val/test | 25/75 of cold drugs | 50/50, 10/90 | 24 val drugs enough for early stopping; 72 test drugs give 26,980 pairs. |
| Severity bins | 33 / 80 | quartiles 25/53/99, clinical severity | Gives near-perfect terciles (21,342 / 21,137 / 20,994). |
| Loss | BCEWithLogits + 0.05 weighted CE | focal loss, class-balanced BCE | 1:1 classes need no reweighting; focal would help if prevalence were low. |
| Optimizer | AdamW, lr 7e-4, wd 1.5e-3 | SGD+momentum, Adam | Decoupled weight decay generalizes better on small data; SGD needs more tuning. |
| Schedule | cosine to 1e-5 | step, plateau, warmup | Smooth, no drop points; warmup unnecessary at 4M params. |
| Early stopping | val AUC, patience 20 | val loss, F1 | AUC is threshold-free and balanced; loss is noisier. |
| Threshold | 0.36 (val accuracy) | 0.5, val F1 (0.21 in ensemble) | 0.36 maximizes balanced accuracy; F1 threshold trades precision for recall (0.68/0.83). |
| Ensemble | mean probability, 5 seeds | median, vote, stacking | Simple variance reduction; stacking needs more data. |
| Serving | FastAPI + Streamlit | Flask, Gradio, Dash | Auto docs/validation (Pydantic), async lifespan, clean separation of API and UI. |
| Embedding cache | precompute at startup | per-request encoding | 645 drugs → O(1) per request; unseen SMILES still encoded live. |
| Unseen drug KG | zero half | copy nearest drug's KG node | Honest "no knowledge"; copying would fabricate edges. |
| 3D viewer | 3Dmol.js | py3Dmol, server-side PNG | Interactive 360° rotation in-browser; no server rendering cost. |

---

## 12. Honest caveats (say these before an examiner finds them)

1. **`explain_head` is never trained.** `explain_gate` does not appear in any loss (`train.py:349–358`), so its 66k parameters receive no gradient and stay at random initialization. The API's "top embedding dims" are therefore a **random projection of the shared trunk**, not a learned explanation. Fix: add a supervision term (e.g., L1 sparsity + alignment with atom-level attributions), or replace with GNNExplainer/Integrated Gradients.
2. **Severity is at chance** (0.319 vs 0.333). Treat it as a placeholder; the correct formulation is ordinal regression with better labels.
3. **Warm AUC 0.955 is optimistic** — those pairs were in the training set. The clean warm number comes from `run_warm_benchmark.py` (its own 80/10/10 split).
4. **`max_warm` is 1.0 for every warm drug** (self-similarity), so it mainly acts as an "unseen" flag; the model never sees it vary during warm training. `top5_warm` still varies.
5. **5-seed ensemble is a different architecture** (no chemistry in the GAT) and is not directly comparable to the headline checkpoint.
6. **Ablations zero a half rather than retrain**; they measure reliance, not standalone capacity.
7. **`evaluate.py` imports `train.py`**, executing data loading/split/model construction as a side effect; also allocates a second model set.
8. **Hard-coded `/content/nexus`** in `run_5seed_cold.py` and `run_warm_benchmark.py` (Colab paths).
9. **`epochs_run` equals the best epoch**, not total epochs run.
10. **CORS `*` and `weights_only=False`** — fine for a local research demo, not for production.
11. **No PPI edges** (relation 2 unused), so the KG is drug→gene only.
12. **2-cold slice is small** (2,717 pairs) → wide confidence intervals; the 0.64–0.66 AUC is noisy.
13. **Negative sampling is uniform**, so negatives are "easy"; real-world AUC/AUPRC will be lower.
14. **No calibration** (temperature scaling / isotonic) — probabilities are used raw with a hand-tuned threshold.

---

## 13. Q&A bank (short answers, grouped)

### Data
1. **Why 645 drugs?** Decagon/TWOSIDES covers 645; we keep only those with a valid RDKit-parseable SMILES.
2. **Why 63,473 pairs?** Unique undirected drug pairs with ≥1 recorded side effect.
3. **What is `effect_count`?** Number of distinct side-effect types for a pair (`nunique`), range 1–540.
4. **Why 1:1 negatives?** Balance, interpretable accuracy, unbiased AUC; real prevalence is unknown.
5. **How are negatives drawn?** Uniform random unseen pairs, seeded, canonicalized.
6. **Why canonicalize pairs?** `(A,B)` and `(B,A)` are the same event; prevents duplicates and train/test leakage.
7. **Why whole-drug cold split?** Pair-level splits leak chemistry/KG; whole-drug simulates a new drug.
8. **How many cold drugs?** 96 (15%); 24 validation, 72 test.
9. **Why 15%?** Enough test pairs (26,980) while keeping 549 warm drugs for training.
10. **What are 1-cold and 2-cold?** Test pairs with exactly one or both endpoints unseen. 24,263 / 2,717.

### Features
11. **Why Morgan r=2 and r=3?** Different substructure scales; complements collisions.
12. **Why 1,024 bits?** Standard trade-off; 645 molecules don't need 2,048.
13. **Why MACCS?** 166 interpretable medicinal-chemistry keys.
14. **Why six descriptors?** Lipinski/Veber set: MW, LogP, TPSA, HBD, HBA, rotatable bonds.
15. **Why standardize descriptors?** Otherwise MW (~300) dominates HBD (~2).
16. **Why clip ±5?** Outlier molecules would dominate gradients.
17. **Why Tanimoto?** Standard, scale-free chemical similarity.
18. **What is `max_warm`/`top5_warm`?** Similarity to the most similar / top-5 training drugs — a cold-start prior.
19. **Why not use all drugs for the prior?** Would leak cold-drug identity; warm-only is legitimate.
20. **Why min/max for pair features?** Symmetry.
21. **Why 23 atom features?** 10 element + 7 degree + 4 charge + aromatic + ring.
22. **Why 6 bond features?** 4 bond type + conjugated + ring.
23. **Why bidirected edges?** Message passing needs both directions.

### Models
24. **Why GATv2?** Dynamic attention + edge features.
25. **GAT vs GATv2?** GATv1's neighbour ranking is query-independent (static); GATv2 applies nonlinearity before the attention vector.
26. **Why 3 GAT layers?** 3-bond receptive field; 4+ over-smooths.
27. **Why 4 heads?** 4 attention subspaces; last layer 1 head → 128 output.
28. **Why mean+max pooling?** Mean = average environment, max = rare motifs; sum would scale with size.
29. **Why R-GCN?** Typed relations (targets/targeted_by/ppi).
30. **What is basis decomposition?** `W_r = Σ_b a_rb V_b`; 30 shared bases, 3×30 coefficients.
31. **Does basis reduce params here?** For 3 relations the basis tensor is larger than full weights; the benefit is sharing/regularization. Be honest.
32. **Why 2 R-GCN layers?** 2-hop drug→gene→drug captures shared targets; 3+ over-smooths.
33. **Why drug ID dropout 0.7?** Prevents memorizing drug identity; forces chemistry.
34. **Why zero cold IDs at eval?** Mimics unseen drugs.
35. **Why concatenate the two encoders?** No params, preserves both, enables exact ablation.
36. **Why 512-dim drug embedding?** 256+256; keeps pair features manageable.
37. **Why a symmetric decoder?** DDIs are undirected; halves hypothesis space.
38. **How is symmetry enforced?** Low-rank symmetric term + min/max features + swap augmentation.
39. **Why rank 64?** 65,536 params vs 262,144 for full bilinear; enough cross terms.
40. **Why sum/product/abs-diff?** Classic symmetric pair encodings.
41. **Why LayerNorm on pair features?** Heterogeneous scales.
42. **Why three heads?** Probability, severity, explainability share one trunk.
43. **Why return logits?** Numerically stable BCE.

### Training
44. **What is the loss?** BCEWithLogits + 0.05 × weighted CE on positive severity.
45. **Why mask negatives in severity?** They have no severity label.
46. **Why 0.05 weight?** Auxiliary, noisy task; protect BCE.
47. **Why swap augmentation?** Statistical symmetry on top of architectural symmetry.
48. **Why AdamW?** Decoupled weight decay generalizes better on small data.
49. **Why cosine schedule?** Smooth, no drop-point tuning.
50. **Why gradient clipping 2.0?** Hub genes/outlier molecules can explode gradients.
51. **Why re-encode every batch?** Encoders are training; cached embeddings would be stale.
52. **Why batch 2,048 pairs / 128 graphs?** ~45 steps/epoch, fits GPU memory.
53. **Why 80 epochs?** Upper bound; best epoch 7, early stop ~27.
54. **Why patience 20?** Avoids stopping on a noisy val fluctuation.
55. **Why select on val AUC?** Threshold-free, balanced; test never used.
56. **Why threshold 0.36?** Validation accuracy scan; model is under-confident.
57. **Why is accuracy only 0.74?** Cold pairs are hard; 2-cold AUC 0.66.

### Evaluation
58. **What is AUC?** Probability a random positive ranks above a random negative.
59. **Why AUPRC too?** More informative under class imbalance / clinical prevalence.
60. **Why cold AUC 0.82 but warm 0.95?** Warm pairs were seen in training (see caveat 3); cold drugs are genuinely new.
61. **Why does hybrid beat GAT-only?** KG adds shared-target signal, mainly for known drugs.
62. **Why does R-GCN-only fail on 2-cold?** No KG edges and no chemistry branch (GAT zeroed).
63. **What is the ablation protocol?** Zero one encoder half, re-run evaluation.
64. **Why is that not a true ablation?** The decoder wasn't retrained; distribution shift.
65. **What does the 5-seed ensemble show?** Variance reduction; AUC 0.805 with a leaner GAT.
66. **Why mean probability?** Simple, stable; median/vote are alternatives.
67. **What are the 2-cold numbers?** AUC 0.66 (single), 0.64 (ensemble) — small sample, wide CI.

### Inference/UI
68. **How is an unseen drug handled?** RDKit graph + chemistry vector + warm priors + GAT; KG half zeroed.
69. **Why zero the KG half?** No KG node exists; fabricating one would be dishonest.
70. **Why precompute embeddings?** 645 drugs → O(1) per request.
71. **How many pairs for n drugs?** `n(n−1)/2`.
72. **What does `explain_gate` mean?** A sigmoid saliency per embedding dim — but currently untrained (caveat 1).
73. **What do the 2D/3D highlights show?** Shared Morgan r=2 motifs, not binding sites.
74. **Why PubChem lookup?** User-friendly names; cached; RDKit-validated.
75. **Why Brenk/PAINS?** Structural alert heuristics; not model output.
76. **Why is severity labelled exploratory?** 0.319 accuracy ≈ chance.
77. **Is this clinical advice?** No — TRL 4 research decision support; disclaimers everywhere.

### Failure modes / future work
78. **Biggest weakness?** Cold 2-drug pairs (AUC 0.66) and the untrained explainability head.
79. **How would you fix severity?** Ordinal regression, better labels, higher weight, calibration.
80. **How would you fix explainability?** Supervise the gate (sparsity + attribution alignment) or use GNNExplainer/IG.
81. **How would you improve cold start?** Pretraining on larger chemical corpora, scaffold-aware splits, target prediction for unseen drugs.
82. **How would you improve negatives?** Hard negative mining / PU learning.
83. **How would you productionize?** Calibrate probabilities, add auth, pin CORS, version the checkpoint, log drift.
84. **What would you retrain for ablation?** Three independently trained variants (GAT-only, R-GCN-only, hybrid).

---

## 13.5 Cross-database addendum — blind zero-shot vs adapted mixed (exact facts)

### 13.5.1 SMILES/RDKit and pipeline parity (why blind 0.5337 is NOT a featurization bug)

- **Coverage:** BioSNAP **645/645** canonical SMILES parse; external **1,706/1,706** unique SMILES
  parse (0 failures, 1,706 canonical unique); external rows = **337,333** (191,402 positive,
  145,931 negative; positive rate 0.5674).
- **Feature contract:** chemical width **2,223** = 1,024 Morgan r2 + 1,024 Morgan r3 + 167 MACCS +
  6 descriptors + 2 warm priors; matches checkpoint config (drug_dim 512, n_drugs 645,
  n_relations 3, threshold 0.36, best epoch 7, cold-test AUROC 0.8176 / AUPRC 0.8217).
- **Drug visibility:** **326 / 1,706 (19.11%)** external drugs are seen in BioSNAP canonical map;
  **1,380 (80.89%)** are unseen. Unseen external GAT embeddings are finite and non-zero
  (1380 graphs built; 0 NaN; 0 zero vectors; KG half zero by design).
- **Fresh rebuild parity:** stored vs freshly recomputed BioSNAP chemistry max abs diff = **0.0**;
  GAT embedding max abs diff = **3.58e-7**; fresh cold-test AUROC hybrid **0.8176** equals saved
  **0.8176**; GAT-only fresh **0.8101** equals saved **0.8101**. Therefore the near-chance blind
  score is **not** a MolGAT/RGCN mismatch or a broken vocabulary/feature path.
- **Blind slices (hybrid AUROC/AUPRC):** both-seen n=**21,437**: **0.5630 / 0.7633**; one-seen
  n=**127,472**: **0.5406 / 0.6421**; both-unseen n=**188,424**: **0.5330 / 0.5523**;
  strict-unseen-pair n=**323,151**: **0.5303 / 0.5904** (GAT-only **0.5318 / 0.5911**). Every
  slice is near chance.
- **Canonical overlap audit:** total raw external-vs-BioSNAP overlap = **14,182** canonical pairs =
  **4.20%** of external, **11.17%** of BioSNAP; labels: 8,348 same-label, 5,834 conflicts
  (1,856 BioSNAP-pos/ext-neg; 3,978 BioSNAP-neg/ext-pos). By BioSNAP split: train 9,776 (2.90% of
  external), val_cold 1,007 (0.30%), test_cold 3,399 (1.01%). Strict zero-overlap subset =
  **323,151** rows (**95.80%** of external).
- **Blind paired hybrid vs GAT-only:** raw AUROC hybrid **0.5337** vs GAT-only **0.5351**
  (delta GAT-only − hybrid **+0.0014**, paired-bootstrap 95% CI **[+0.0010, +0.0018]**, B=1000,
  bootstrap p=0.000, DeLong z=6.214, p=5.18e-10); AUPRC **0.6019** vs **0.6026** (delta
  **+0.0007**, 95% CI **[+0.0003, +0.0011]**, bootstrap p=0.002). Strict unseen-pair: AUROC
  **0.5303** vs **0.5318** (delta **+0.0015**, 95% CI **[+0.0011, +0.0019]**, B=500, DeLong
  z=6.827, p=8.68e-12); AUPRC **0.5904** vs **0.5911** (delta **+0.0007**, 95% CI
  **[+0.0002, +0.0010]**, bootstrap p=0.004). These tiny differences are statistically detectable
  only because N is huge; both branches are near chance. Full results in `blind_paired_tests.csv`.
- **Hub/degree diagnosis:** external positive-degree-sum alone gives AUROC **0.7765** (AUPRC
  **0.8177**) vs frozen hybrid **0.5337**; model probability vs degree-sum correlation is only
  **0.092**. Top-decile hub Jaccard across databases is **0.0398** all canonical (**9** shared hubs)
  and **0.0476** among BioSNAP-seen drugs (**3** shared hubs); Spearman degree correlation among
  seen drugs **0.246**. External DrugBank labels are strongly degree/hubness-dominated and the
  hubness is largely database-specific. Also Morgan r2 Tanimoto pair baseline AUROC is **0.5696**.
- **Recommended stance:** do not add GNN layers to chase blind AUROC. Report strict unseen-pair
  and both-unseen slices, distinguish zero-shot (frozen `checkpoints/model.pt`) from adapted mixed
  (separate `checkpoints/model_mixed_crossdb.pt`, val-tuned threshold 0.12), and treat external
  degree/inductive features or disjoint adaptation data as the path to improvement.

### 13.5.2 Adapted mixed test asymmetry (separate checkpoint; not zero-shot)

- Reconstructed test n=**161,470** (overall AUROC **0.7287**, AUPRC **0.7572**; train/val/test
  canonical-pair overlap 0 and drug overlap 0). External subset n=**119,541** pos rate **0.5701**,
  AUROC **0.7336**, AUPRC **0.7840**; BioSNAP subset n=**41,929** pos rate **0.4850**, AUROC
  **0.7131**, AUPRC **0.6601**.
- Raw AUPRC gap external−BioSNAP = **0.1239**, but prevalence gap alone = **0.0851** (~**68.7%**
  of the raw AUPRC gap); AUROC gap is only **0.0205**. Normalized AUPRC excess over prevalence:
  external **0.4974**, BioSNAP **0.3399**.
- Operating points (external / BioSNAP): @0.36 precision **0.7159/0.6423**, recall **0.6939/0.6805**,
  F1 **0.7047/0.6609**; @val-tuned 0.12 precision **0.6592/0.5794**, recall **0.8563/0.8531**,
  F1 **0.7449/0.6901**; PR-optimal F1 (oracle diagnostic) **0.7493/0.6902**.
- Degree/hub overlap on mixed adapted test subsets is reported in `mixed_subset_asymmetry.csv`
  and `README_RESULTS.md` §8d; external and BioSNAP subsets come from the same drug-disjoint
  checkpoint, so the asymmetry is a prevalence/operating-point effect, not zero-shot transfer.

### 13.5.3 Checkpoint-aligned XAI, 2D/3D visuals, and warm/cold disclaimers

- `xai_summary.json` records `checkpoints/model.pt` provenance: SHA256
  `0d24ce4e74dc3d5123312435b368ff202a842796479f5d41af4192b00dbd6d9a`, config (drug_dim 512,
  chem_dim 2223, n_drugs 645, n_relations 3, threshold 0.36), best epoch 7, cold-test AUROC 0.8176 /
  AUPRC 0.8217. Model-level gradient×input and `explain_gate` panels are computed from this exact
  frozen checkpoint. The separate mixed checkpoint (`checkpoints/model_mixed_crossdb.pt`, SHA256
  `eea91758eba2d75d4c86ee36d61503dafaddc4f4fc53dbe6942bd21de44d491d`, val-tuned threshold 0.12) is
  **not** used for XAI.
- **2D highlights** are shared Morgan radius-2 motifs (structure-only similarity cue), not model
  attention/saliency. **3D conformers** are RDKit ETKDG/MMFF structure-only visualizations, not
  model inputs or attributions; the GNN consumes the 2D molecular graph.
- Dashboard warm/cold benchmark table (`results/ablation.json`) and live prediction originate from
  the frozen BioSNAP `checkpoints/model.pt` (threshold 0.36), not from the adapted mixed checkpoint.

---

## 14. Glossary

- **GATv2** — Graph Attention Network v2; dynamic attention with edge features.
- **R-GCN** — Relational Graph Convolutional Network; relation-specific weights.
- **Basis decomposition** — `W_r = Σ_b a_rb V_b`, shared basis matrices.
- **PyG `Data`** — PyTorch Geometric graph object (`x`, `edge_index`, `edge_attr`, `batch`).
- **Morgan fingerprint** — circular substructure hash (ECFP-like).
- **MACCS** — 166 predefined substructure keys.
- **Tanimoto** — `|A∩B| / |A∪B|`.
- **Cold start** — test drugs never seen during training.
- **1-cold / 2-cold** — one / both drugs unseen.
- **AUC / AUPRC** — ranking metrics; AUPRC is precision-recall area.
- **BCEWithLogits** — numerically stable binary cross-entropy.
- **AdamW** — Adam with decoupled weight decay.
- **Cosine annealing** — smooth LR decay following a cosine curve.
- **LayerNorm** — per-sample feature normalization.
- **Low-rank bilinear** — `U f(a) ⊙ V f(b)` factorization of an interaction matrix.
- **TRL 4** — technology readiness level: validated in lab, not clinical.

---

## 15. Final revision checklist (what to be able to say in 2 minutes)

1. Two views (molecule graph + drug–gene KG) → 256+256 → 512.
2. GATv2 ×3 (dynamic attention, edge features), R-GCN ×2 (typed relations, 30 bases).
3. Symmetric low-rank decoder, 5 similarity features, 3 heads.
4. Strict whole-drug cold split: 96 cold drugs, 24 val / 72 test.
5. Loss = BCE + 0.05 weighted CE; ID dropout 0.7 + embedding dropout 0.35.
6. Cold AUC 0.818, warm (seen) 0.955, 2-cold 0.663, severity ≈ chance.
7. Chemistry features: Morgan r2/r3 + MACCS + 6 descriptors + warm priors = 2,223.
8. ~4.0M parameters total (GAT 1.07M, R-GCN 2.36M, decoder 0.58M).
9. Ablation: hybrid > GAT-only > R-GCN-only on cold start.
10. Honest limits: untrained explain head, chance-level severity, optimistic warm split, zeroed-half ablations.
