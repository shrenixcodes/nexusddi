# Graph Report - nexusddi-integrate  (2026-12-26)

## Corpus Check
- 97 files · ~60,564 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 10 file(s) not represented in the graph (top: (none) 8, .conf 1, .csv 1)

## Summary
- 953 nodes · 2156 edges · 49 communities (38 shown, 11 thin omitted)
- Extraction: 96% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 74 edges (avg confidence: 0.87)
- Token cost: 348,256 input · 0 output

## Community Hubs (Navigation)
- Workspace React Components
- Network Scene Layout
- Streamlit Clinician Dashboard
- API Request Models and Routes
- Icons and Disclaimer UI
- Model Metric Charts
- Frontend Architecture Docs
- Frontend npm Dependencies
- Model Encoder Modules
- Three.js Network Scene
- Dataset Building and SMILES Fetch
- Scene Body Instancing
- Evaluation and Threshold Search
- CI Workflow
- Inference Service Startup
- Frontend App TS Config
- Scene Geometry Helpers
- Workspace Scaffold and Download
- Encoder and Decoder Forward Passes
- Workspace Route Tests
- Recent Checks Storage
- Frontend Node TS Config
- Scene Colour Palette
- Dashboard Explainability Features
- Camera Rig and Framing
- Benchmark Reports and Drift
- Cold-Start Results and Future Work
- Scene Motion Easing
- Chemistry Feature Vector
- Knowledge Graph Encoder Design
- Severity Labels and Loss
- Molecular Encoder Design
- Knowledge Graph Construction
- Training Loop and Optimizer
- Raw Data Sources and Mapping
- Processed Artifact Verification
- Decoder and Repository Overview
- Frontend Lint Rules
- Scene Animation Steps
- Pipeline Stages and Run Notes
- Ablation and Warm Benchmark
- Symmetry and Pipeline Checks
- Chemistry Priors and Leakage Control
- Brand Mark and Palette
- TS Project References
- Benchmark Data Download

## God Nodes (most connected - your core abstractions)
1. `Drug` - 38 edges
2. `NetworkScene` - 38 edges
3. `react` - 24 edges
4. `main()` - 22 edges
5. `NetworkModel` - 22 edges
6. `LiveNetwork()` - 21 edges
7. `CameraRig` - 21 edges
8. `PairResult()` - 18 edges
9. `compilerOptions` - 18 edges
10. `build_router()` - 17 edges

## Surprising Connections (you probably didn't know these)
- `Explanation Gate over Fused Embedding` --semantically_similar_to--> `Live 3D Drug Network Stage`  [INFERRED] [semantically similar]
  README.md → frontend/README.md
- `Streamlit Clinician Dashboard` --semantically_similar_to--> `NexusDDI React Workspace`  [INFERRED] [semantically similar]
  README.md → frontend/README.md
- `build_embeddings()` --uses--> `MolGATEncoder`  [INFERRED]
  evaluate.py → models/gat_encoder.py
- `build_embeddings()` --uses--> `KGRGCNEncoder`  [INFERRED]
  evaluate.py → models/rgcn_encoder.py
- `predict_pairs()` --uses--> `PairDecoder`  [INFERRED]
  evaluate.py → models/pair_decoder.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Mechanisms That Make Cold Start Work** — study_guide_cold_start_split, study_guide_chemistry_vector, study_guide_warm_prior, study_guide_drug_id_dropout, study_guide_embedding_dropout, study_guide_unseen_smiles_path [EXTRACTED 1.00]
- **Hybrid Fusion Prediction Pipeline** — study_guide_molgatencoder, study_guide_kgrgcnencoder, study_guide_concat_fusion, study_guide_encode_drugs, study_guide_pairdecoder, study_guide_pair_features [EXTRACTED 1.00]
- **Honest Caveats Qualifying the Reported Metrics** — study_guide_explain_gate, study_guide_severity_head, study_guide_warm_benchmark_caveat, study_guide_ablation_protocol, study_guide_max_warm_flag_caveat, study_guide_two_cold_slice, study_guide_api_security_caveats [EXTRACTED 1.00]
- **Mechanisms that enforce pair order-invariance** — review_guide_symmetry_guarantee, review_guide_drug_canonicalisation, review_guide_low_rank_bilinear, review_guide_symmetry_augmentation, review_guide_pair_feature_symmetrisation, review_guide_verify_pipeline [EXTRACTED 1.00]
- **Cold-start generalisation strategy** — review_guide_cold_start_split, review_guide_three_way_cold_split, review_guide_id_dropout, review_guide_cold_mask_zeroing, review_guide_warm_similarity_priors, review_guide_leakage_prevention [EXTRACTED 1.00]
- **Pipeline stage-to-artifact flow** — pipeline_pipeline_stages, pipeline_smiles_map, pipeline_drug_graphs, pipeline_kg, pipeline_pairs, pipeline_model_forward_verification [EXTRACTED 1.00]
- **Two-View Encode, Fuse and Score Flow** — readme_molecule_view, readme_biology_view, readme_symmetric_pair_decoder, readme_severity_head, readme_explanation_gate [EXTRACTED 1.00]
- **Local Artifact Rebuild and Verification Chain** — readme_data_rebuild_pipeline, readme_decagon_biosnap, readme_pubchem_name_resolution, readme_artifact_dependent_tests, readme_stale_report_caveat [EXTRACTED 1.00]
- **Frontend-to-Backend Typed Contract** — frontend_readme_api_service_wrapper, frontend_readme_api_type_mirror, frontend_readme_vite_api_base_url, readme_api_v1_workspace_routes, requirements_serving_stack [INFERRED 0.85]

## Communities (49 total, 11 thin omitted)

### Community 0 - "Workspace React Components"
Cohesion: 0.07
Nodes (74): App(), DegreeHistogram(), DrugBall(), DrugField(), choose(), close(), handleKeyDown(), highlight() (+66 more)

### Community 1 - "Network Scene Layout"
Cohesion: 0.05
Nodes (70): boundsOf(), Capsule, Caption, caption(), compose(), composeFocus(), direction(), drugComposition() (+62 more)

### Community 2 - "Streamlit Clinician Dashboard"
Cohesion: 0.08
Nodes (27): build_mechanism_explanation_html(), build_plain_english_summary_html(), build_probability_matrix(), build_regimen_side_effect_checklist(), build_side_effects_html(), call_predict_regimen(), collect_side_effect_cues(), describe_tanimoto_similarity() (+19 more)

### Community 3 - "API Request Models and Routes"
Cohesion: 0.09
Nodes (29): predict_regimen(), PredictRegimenRequest, RegimenItem, build_router(), analyze(), grouping(), label_of(), model_info() (+21 more)

### Community 4 - "Icons and Disclaimer UI"
Cohesion: 0.10
Nodes (36): Disclaimer(), CloseIcon(), ExpandIcon(), HomeIcon(), Icon(), Mark(), MinusIcon(), ModelIcon() (+28 more)

### Community 5 - "Model Metric Charts"
Cohesion: 0.09
Nodes (36): MetricDumbbell(), MetricKey, METRICS, MetricTable(), percent(), Props, shown(), TICKS (+28 more)

### Community 6 - "Frontend Architecture Docs"
Cohesion: 0.07
Nodes (25): Vite HTML Entry Document, #root Mount Point, docs/api-guide.md, Typed Fetch API Wrapper (src/services/api.ts), Recent Checks Persisted in localStorage, Route-to-Page Map (Home, Pair, Regimen, Network, Model), VITE_API_BASE_URL Configuration, NexusDDI React Workspace (+17 more)

### Community 7 - "Frontend npm Dependencies"
Cohesion: 0.07
Nodes (37): dependencies, @fontsource-variable/atkinson-hyperlegible-next@~5.3.1, react@^19.3.1, react-dom@^19.3.1, react-router-dom@^7.18.7, three@^0.187.0, devDependencies, oxlint@^1.88.0 (+29 more)

### Community 8 - "Model Encoder Modules"
Cohesion: 0.09
Nodes (4): decode_batch(), pred_pairs(), decode_pair_batch(), predict()

### Community 9 - "Three.js Network Scene"
Cohesion: 0.16
Nodes (6): Focus, gainedLinks(), instanced(), NetworkScene, sameDrugs(), Stage

### Community 10 - "Dataset Building and SMILES Fetch"
Cohesion: 0.15
Nodes (9): fetch_smiles(), main(), stitch_to_cid(), cold_start_split(), sample_negatives(), atom_features(), bond_features(), _one_hot() (+1 more)

### Community 11 - "Scene Body Instancing"
Cohesion: 0.13
Nodes (5): Bodies, dataOf(), dataTexture(), stateOf(), release()

### Community 12 - "Evaluation and Threshold Search"
Cohesion: 0.17
Nodes (13): binary_metrics_dict(), build_embeddings(), build_warm_val_test(), find_best_acc_threshold(), find_best_f1_threshold(), load_models_from_checkpoint(), main(), predict_pairs() (+5 more)

### Community 13 - "CI Workflow"
Cohesion: 0.11
Nodes (21): runs-on, steps, jobs, frontend, python, name, on, pull_request (+13 more)

### Community 14 - "Inference Service Startup"
Cohesion: 0.15
Nodes (7): _compute_warm_stats(), _extract_raw_chem_and_fp(), _featurize_unseen_smiles(), health(), lifespan(), list_drugs(), load_drug_names()

### Community 15 - "Frontend App TS Config"
Cohesion: 0.10
Nodes (19): compilerOptions, allowArbitraryExtensions, allowImportingTsExtensions, erasableSyntaxOnly, jsx, lib, module, moduleDetection (+11 more)

### Community 16 - "Scene Geometry Helpers"
Cohesion: 0.16
Nodes (16): Vec3, hexagonGeometry(), tubeGeometry(), Bond, Movement, SceneEvents, Spot, Uniforms (+8 more)

### Community 17 - "Workspace Scaffold and Download"
Cohesion: 0.15
Nodes (4): cid_number(), fetch_batch(), main(), resolve()

### Community 18 - "Encoder and Decoder Forward Passes"
Cohesion: 0.17
Nodes (7): InferenceState, MolGATEncoder, PairDecoder, KGRGCNEncoder, check(), main(), report()

### Community 20 - "Recent Checks Storage"
Cohesion: 0.15
Nodes (12): checks, clearRecentChecks(), isCheck(), isPartOf(), listeners, read(), RecentCheck, subscribe() (+4 more)

### Community 21 - "Frontend Node TS Config"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, erasableSyntaxOnly, lib, module, moduleDetection, noEmit, noFallthroughCasesInSwitch (+8 more)

### Community 22 - "Scene Colour Palette"
Cohesion: 0.17
Nodes (15): airbrush(), CLAY, GROUP_TINTS, JADE, MIST, mix(), SEAFOAM, SKY (+7 more)

### Community 23 - "Dashboard Explainability Features"
Cohesion: 0.18
Nodes (7): app/dashboard.py (Streamlit clinical dashboard), effect_count (severity proxy), explain_gate (untrained explainability head), GNNExplainer / Integrated Gradients Alternative, PairDecoder (models/pair_decoder.py), /predict-regimen endpoint, Severity Head (3-class auxiliary)

### Community 25 - "Benchmark Reports and Drift"
Cohesion: 0.21
Nodes (7): Gap: report files drift from the committed weights, checkpoints/model.pt artifact, Known issue: mis-unpacked tuple in evaluate.py, Headline benchmark numbers, Reported metric suite and cold slices, FastAPI / Streamlit serving scaffold (not wired), Known issue: importing train.py retrains at module import

### Community 26 - "Cold-Start Results and Future Work"
Cohesion: 0.17
Nodes (5): Cold-Start Results (AUC 0.818), NEXUSDDI System, run_5seed_cold.py (five-seed ensemble), Training Loss (BCEWithLogits + 0.05 weighted CE), 2-Cold Slice (AUC 0.663, n=2,717)

### Community 27 - "Scene Motion Easing"
Cohesion: 0.31
Nodes (7): clamp01(), easeInOut(), MOVE_MS, Glide, SLOPE, UP, three

### Community 28 - "Chemistry Feature Vector"
Cohesion: 0.29
Nodes (6): api/main.py (FastAPI inference service), 2,223-dim Chemistry Vector, MACCS Keys (167 dims), Morgan Fingerprints r2 and r3, Six RDKit Descriptors (Lipinski/Veber), Tanimoto Similarity

### Community 29 - "Knowledge Graph Encoder Design"
Cohesion: 0.22
Nodes (4): kg.pt (4,293 nodes, 37,380 edges), KGRGCNEncoder (models/rgcn_encoder.py), PPI Dataset (absent, relation 2 unused), Schlichtkrull et al. 2018 (R-GCN)

### Community 30 - "Severity Labels and Loss"
Cohesion: 0.28
Nodes (3): pairs.pt (positives, negatives, effect counts, cold split), Gap: severity head is exploratory, reported as a hint, Severity head near-chance accuracy (known weak point)

### Community 31 - "Molecular Encoder Design"
Cohesion: 0.25
Nodes (4): Brody et al. 2022 (GATv2), GATv2 Dynamic Attention, MolGATEncoder (models/gat_encoder.py), utils/rdkit_parser.py (SMILES to PyG graph)

### Community 32 - "Knowledge Graph Construction"
Cohesion: 0.32
Nodes (3): kg.pt knowledge graph tensor (4,293 nodes, 3 relations), Gap: PPI layer optional and absent, KGRGCNEncoder (2-layer RGCN knowledge-graph encoder)

### Community 33 - "Training Loop and Optimizer"
Cohesion: 0.25
Nodes (5): Basis Decomposition (num_bases=30), drug_graphs.pt (645 PyG graphs), pairs.pt (positives, negatives, split), Symmetric Low-Rank Bilinear Term (rank 64), train.py

### Community 34 - "Raw Data Sources and Mapping"
Cohesion: 0.32
Nodes (4): utils/build_dataset.py, ChG-TargetDecagon Drug-Target Dataset, ChChSe-Decagon Polypharmacy Dataset (TWOSIDES), utils/download_data.py

### Community 35 - "Processed Artifact Verification"
Cohesion: 0.38
Nodes (4): drug_graphs.pt (645 PyG molecular graphs), Verified processed artifacts (data/processed), smiles_map.json (645 STITCH IDs to SMILES), MolGATEncoder (3-layer GATv2 molecular encoder)

### Community 36 - "Decoder and Repository Overview"
Cohesion: 0.29
Nodes (4): explain_gate explainability head (512-d sigmoid gate), NexusDDI multi-modal DDI risk predictor, PairDecoder (symmetric low-rank tri-head decoder), Repository map (module roles)

### Community 37 - "Frontend Lint Rules"
Cohesion: 0.33
Nodes (5): plugins, rules, react/only-export-components, react/rules-of-hooks, $schema

### Community 39 - "Pipeline Stages and Run Notes"
Cohesion: 0.33
Nodes (3): Five-stage pipeline (download, build, verify, train, evaluate), VS Code / PowerShell venv run instructions, Known issue: PIPELINE.md is stale

### Community 43 - "Brand Mark and Palette"
Cohesion: 1.00
Nodes (3): Lime/Teal Brand Palette (#b9d62f, #00a492), NexusDDI Favicon Mark, Hexagon-with-Node Brand Motif

## Ambiguous Edges - Review These
- `FastAPI / Streamlit serving scaffold (not wired)` → `Gap: report files drift from the committed weights`  [AMBIGUOUS]
  PIPELINE.md · relation: conceptually_related_to
- `Headline benchmark numbers` → `Gap: severity head is exploratory, reported as a hint`  [AMBIGUOUS]
  PIPELINE.md · relation: references

## Knowledge Gaps
- **17 isolated node(s):** `ChG-TargetDecagon Drug-Target Dataset`, `Six RDKit Descriptors (Lipinski/Veber)`, `Brody et al. 2022 (GATv2)`, `Schlichtkrull et al. 2018 (R-GCN)`, `GNNExplainer / Integrated Gradients Alternative` (+12 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 260 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `react` connect `Workspace React Components` to `Icons and Disclaimer UI`, `Model Metric Charts`, `Frontend npm Dependencies`, `Recent Checks Storage`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **What connects `ChG-TargetDecagon Drug-Target Dataset`, `Six RDKit Descriptors (Lipinski/Veber)`, `Brody et al. 2022 (GATv2)` to the rest of the system?**
  _17 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Workspace React Components` be split into smaller, more focused modules?**
  _Cohesion score 0.07252747252747253 - nodes in this community are weakly interconnected._
- **Why does `NetworkScene` connect `Three.js Network Scene` to `Workspace React Components`, `Icons and Disclaimer UI`, `Scene Body Instancing`, `Scene Geometry Helpers`, `Camera Rig and Framing`, `Scene Animation Steps`?**
  _High betweenness centrality (0.021) - this node is a cross-community bridge._
- **Should `Network Scene Layout` be split into smaller, more focused modules?**
  _Cohesion score 0.05284810126582278 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `FastAPI / Streamlit serving scaffold (not wired)` and `Gap: report files drift from the committed weights`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Headline benchmark numbers` and `Gap: severity head is exploratory, reported as a hint`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._