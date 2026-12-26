# Graph Report - nexusddi  (2026-12-26)

## Corpus Check
- 101 files · ~63,205 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 9 file(s) not represented in the graph (top: (none) 7, .conf 1, .csv 1)

## Summary
- 1042 nodes · 2310 edges · 45 communities (37 shown, 8 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 102 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Workspace React Components
- Review 1 Architecture and Tests
- Streamlit Clinician Dashboard
- Icons and Disclaimer UI
- Network Scene Layout
- API Request Models and Routes
- Review Guide and Contracts
- Encoder and Decoder Modules
- Pipeline Stages and Artifacts
- Frontend npm Dependencies
- Frontend Docs and Entrypoint
- Three.js Network Scene
- Dataset Building and SMILES Fetch
- Model Metric Charts
- Scene Body Instancing
- Serving Stack and Dependencies
- CI Workflow
- Inference Service Startup
- Evaluation and Threshold Search
- Scene Geometry and Shaders
- Frontend App TS Config
- Encoder Forward Passes
- Workspace Scaffold and Download
- Scene Pair Links and Bonds
- Workspace Route Contract Tests
- Recent Checks Storage
- Frontend Node TS Config
- Scene Colour Palette
- Cold-Start Data and KG View
- Camera Rig and Framing
- Ablation and KG Encoder
- Molecular Encoder and RDKit
- Study Guide System Overview
- Favicon Brand Mark
- Chemistry Features and Priors
- Frontend Lint Rules
- Symmetric Pair Decoder
- Multi-Seed and Warm Benchmarks
- Scene Motion Easing
- Dashboard Chemistry Profiling
- TS Project References
- NetworkX Graph Utilities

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
- `build_embeddings()` --uses--> `MolGATEncoder`  [INFERRED]
  evaluate.py → models/gat_encoder.py
- `build_embeddings()` --uses--> `KGRGCNEncoder`  [INFERRED]
  evaluate.py → models/rgcn_encoder.py
- `predict_pairs()` --uses--> `PairDecoder`  [INFERRED]
  evaluate.py → models/pair_decoder.py
- `Architecture_Document.docx (Deliverable Entry)` --references--> `NexusDDI Architecture Document`  [INFERRED]
  Review-1/00-review-1-guidelines.md → graphify-out/converted/Architecture_Document_67321426.md
- `NEXUSDDI_Functional_Test_Cases.xlsx (Deliverable Entry)` --references--> `NEXUSDDI Functional Test Cases`  [INFERRED]
  Review-1/00-review-1-guidelines.md → graphify-out/converted/NEXUSDDI_Functional_Test_Cases_30fc234c.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Verified Processed Dataset Artifacts** — pipeline_smiles_map, pipeline_drug_graphs_pt, pipeline_kg_pt, pipeline_pairs_pt [EXTRACTED 1.00]
- **NexusDDI Multi-Modal Model Architecture** — readme_gat_encoder_mod, readme_rgcn_encoder_mod, readme_pair_decoder_mod, readme_nexusddi [EXTRACTED 1.00]
- **NexusDDI API and UI Surfaces** — readme_api_main_mod, readme_api_v1_mod, readme_react_frontend, readme_streamlit_dashboard [EXTRACTED 1.00]
- **Multi-Modal DDI Model Architecture** — review_guide_gat_encoder_py, review_guide_rgcn_encoder_py, review_guide_pair_decoder_py, review_guide_nexusddi [EXTRACTED 1.00]
- **NexusDDI Serving and UI Stack** — review_guide_api_main_py, review_guide_api_v1_py, review_guide_dashboard_py, review_guide_frontend, review_guide_checkpoint_model_pt [EXTRACTED 1.00]
- **Dataset Construction Pipeline** — review_guide_download_data_py, review_guide_rdkit_parser_py, review_guide_build_dataset_py, review_guide_data_loader_py, review_guide_processed_tensors [EXTRACTED 1.00]
- **Dual-View Drug Encoding and Symmetric Pair Decoding Pipeline** — study_guide_mol_gat_encoder, study_guide_kg_rgcn_encoder, study_guide_drug_embedding_fusion, study_guide_pair_decoder [EXTRACTED 1.00]
- **2,223-dim Cold-Start Chemistry Feature Block** — study_guide_morgan_fp, study_guide_maccs_keys, study_guide_rdkit_descriptors, study_guide_warm_sim_prior, study_guide_chem_vector [EXTRACTED 1.00]
- **Multi-Task Tri-Head Pair Decoder Outputs** — study_guide_pair_decoder, study_guide_binary_prob_head, study_guide_severity_head, study_guide_explain_gate [EXTRACTED 1.00]
- **Completed Review 1 Deliverables** — review_1_00_review_1_guidelines_sprint_1_deliverables, review_1_00_review_1_guidelines_arch_doc_ref, review_1_00_review_1_guidelines_test_cases_ref, review_1_00_review_1_guidelines_retro_ref [EXTRACTED 1.00]
- **NexusDDI Core Monolith Modules** — graphify_out_converted_architecture_document_67321426_molgat_encoder, graphify_out_converted_architecture_document_67321426_kgrgcn_encoder, graphify_out_converted_architecture_document_67321426_pair_decoder, graphify_out_converted_architecture_document_67321426_fastapi_service, graphify_out_converted_architecture_document_67321426_streamlit_dashboard [EXTRACTED 1.00]
- **Unseen Drug & Cold-Start Test Coverage** — graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc04_cold_start_smiles, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc05_two_cold_pair, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc07_pubchem_lookup, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc10_brenk_pains [INFERRED 0.85]
- **NexusDDI Frontend Core Technology Stack** — frontend_readme_nexusddi_frontend, frontend_readme_react, frontend_readme_typescript, frontend_readme_vite, frontend_readme_threejs [EXTRACTED 1.00]
- **NexusDDI Frontend Route Map** — frontend_readme_src_pages, frontend_readme_route_home, frontend_readme_route_pair, frontend_readme_route_regimen, frontend_readme_route_graph, frontend_readme_route_model [EXTRACTED 1.00]
- **Typed Frontend-to-Backend API Integration Layer** — frontend_readme_src_services_api, frontend_readme_src_types_api, frontend_readme_vite_api_base_url, frontend_readme_nexusddi_api, frontend_readme_pydantic_schemas [INFERRED 0.85]
- **Favicon Geometric Brand Mark Composition** — frontend_public_favicon_hexagon_ring, frontend_public_favicon_center_circle, frontend_public_favicon_lime_stroke, frontend_public_favicon_white_fill, frontend_public_favicon_teal_fill [EXTRACTED 1.00]

## Communities (45 total, 8 thin omitted)

### Community 0 - "Workspace React Components"
Cohesion: 0.05
Nodes (102): App(), DegreeHistogram(), DrugBall(), DrugField(), choose(), close(), handleKeyDown(), highlight() (+94 more)

### Community 1 - "Review 1 Architecture and Tests"
Cohesion: 0.07
Nodes (57): NexusDDI Architecture Document, Data Exchange Contract, GET /drugs Endpoint, /health Endpoint, /predict-regimen Endpoint, FastAPI Serving Layer (api/main.py), InferenceState (In-Memory Cache), KGRGCNEncoder (models/rgcn_encoder.py) (+49 more)

### Community 2 - "Streamlit Clinician Dashboard"
Cohesion: 0.09
Nodes (26): build_mechanism_explanation_html(), build_plain_english_summary_html(), build_regimen_side_effect_checklist(), build_side_effects_html(), call_predict_regimen(), collect_side_effect_cues(), describe_tanimoto_similarity(), _escape_caption() (+18 more)

### Community 3 - "Icons and Disclaimer UI"
Cohesion: 0.10
Nodes (39): Disclaimer(), CloseIcon(), ExpandIcon(), HomeIcon(), Icon(), Mark(), MinusIcon(), ModelIcon() (+31 more)

### Community 4 - "Network Scene Layout"
Cohesion: 0.09
Nodes (39): Body, boundsOf(), Capsule, Caption, caption(), compose(), composeFocus(), direction() (+31 more)

### Community 5 - "API Request Models and Routes"
Cohesion: 0.10
Nodes (29): predict_regimen(), PredictRegimenRequest, RegimenItem, build_router(), analyze(), grouping(), label_of(), model_info() (+21 more)

### Community 6 - "Review Guide and Contracts"
Cohesion: 0.09
Nodes (41): api/main.py, api/v1.py, Biomedical Knowledge Graph, utils/build_dataset.py, Model Checkpoint (checkpoints/model.pt), Chemistry Features (2,223-dim), Cold-Start Slices (1_cold / 2_cold), Cold-Start 3-Way Split (+33 more)

### Community 7 - "Encoder and Decoder Modules"
Cohesion: 0.08
Nodes (5): build_probability_matrix(), decode_batch(), pred_pairs(), decode_pair_batch(), predict()

### Community 8 - "Pipeline Stages and Artifacts"
Cohesion: 0.06
Nodes (38): Stanford BioSNAP Raw Data, drug_graphs.pt (645 PyG Molecular Graphs), kg.pt (Knowledge Graph Tensor), KGRGCNEncoder, MolGATEncoder, PairDecoder, pairs.pt (DDI Pairs and Cold-Start Split), Absent PPI Layer Gap (+30 more)

### Community 9 - "Frontend npm Dependencies"
Cohesion: 0.07
Nodes (36): dependencies, @fontsource-variable/atkinson-hyperlegible-next@~5.3.1, react@^19.3.1, react-dom@^19.3.1, react-router-dom@^7.18.7, devDependencies, oxlint@^1.88.0, @types/node@^24.19.2 (+28 more)

### Community 10 - "Frontend Docs and Entrypoint"
Cohesion: 0.09
Nodes (32): Favicon (/favicon.svg), Frontend HTML Entrypoint (index.html), Application Bootstrap Script (/src/main.tsx), NexusDDI Document Title, Root Mount Element (#root), API Guide (../docs/api-guide.md), Live 3D Drug Network, Environment Example (../.env.example) (+24 more)

### Community 11 - "Three.js Network Scene"
Cohesion: 0.15
Nodes (3): instanced(), NetworkScene, release()

### Community 12 - "Dataset Building and SMILES Fetch"
Cohesion: 0.13
Nodes (9): fetch_smiles(), main(), stitch_to_cid(), cold_start_split(), sample_negatives(), atom_features(), bond_features(), _one_hot() (+1 more)

### Community 13 - "Model Metric Charts"
Cohesion: 0.11
Nodes (23): MetricDumbbell(), MetricKey, METRICS, MetricTable(), percent(), Props, shown(), TICKS (+15 more)

### Community 14 - "Scene Body Instancing"
Cohesion: 0.16
Nodes (10): Bodies, clamp01(), dataOf(), dataTexture(), easeInOut(), MOVE_MS, stateOf(), Glide (+2 more)

### Community 15 - "Serving Stack and Dependencies"
Cohesion: 0.09
Nodes (23): api/main.py (FastAPI Screening Service), api/v1.py (Workspace API Routes), CI Validation Workflow, PubChem, utils/rdkit_parser.py, frontend/ (React Workspace), Merged Dual-Author Repository History, utils/resolve_names.py (+15 more)

### Community 16 - "CI Workflow"
Cohesion: 0.11
Nodes (21): runs-on, steps, jobs, frontend, python, name, on, pull_request (+13 more)

### Community 17 - "Inference Service Startup"
Cohesion: 0.14
Nodes (7): _compute_warm_stats(), _extract_raw_chem_and_fp(), _featurize_unseen_smiles(), health(), lifespan(), list_drugs(), load_drug_names()

### Community 18 - "Evaluation and Threshold Search"
Cohesion: 0.18
Nodes (12): binary_metrics_dict(), build_embeddings(), build_warm_val_test(), find_best_acc_threshold(), find_best_f1_threshold(), main(), predict_pairs(), set_seed() (+4 more)

### Community 19 - "Scene Geometry and Shaders"
Cohesion: 0.14
Nodes (18): three@^0.187.0, hexagonGeometry(), tubeGeometry(), gainedLinks(), Movement, sameDrugs(), SceneEvents, Spot (+10 more)

### Community 20 - "Frontend App TS Config"
Cohesion: 0.10
Nodes (19): compilerOptions, allowArbitraryExtensions, allowImportingTsExtensions, erasableSyntaxOnly, jsx, lib, module, moduleDetection (+11 more)

### Community 21 - "Encoder Forward Passes"
Cohesion: 0.16
Nodes (8): InferenceState, load_models_from_checkpoint(), MolGATEncoder, PairDecoder, KGRGCNEncoder, check(), main(), report()

### Community 22 - "Workspace Scaffold and Download"
Cohesion: 0.15
Nodes (4): cid_number(), fetch_batch(), main(), resolve()

### Community 23 - "Scene Pair Links and Bonds"
Cohesion: 0.20
Nodes (17): PairLink, Vec3, isRecorded(), partnersByGroup(), arcsFrom(), Bond, bow(), bundles() (+9 more)

### Community 25 - "Recent Checks Storage"
Cohesion: 0.15
Nodes (12): checks, clearRecentChecks(), isCheck(), isPartOf(), listeners, read(), RecentCheck, subscribe() (+4 more)

### Community 26 - "Frontend Node TS Config"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, erasableSyntaxOnly, lib, module, moduleDetection, noEmit, noFallthroughCasesInSwitch (+8 more)

### Community 27 - "Scene Colour Palette"
Cohesion: 0.17
Nodes (15): airbrush(), CLAY, GROUP_TINTS, JADE, MIST, mix(), SEAFOAM, SKY (+7 more)

### Community 28 - "Cold-Start Data and KG View"
Cohesion: 0.17
Nodes (16): utils/build_dataset.py, Strict Whole-Drug Cold-Start Split, utils/data_loader.py, Decagon Drug-Target Dataset, TWOSIDES / Decagon Polypharmacy Dataset, utils/download_data.py, effect_count (Severity Proxy), FAERS Adverse Event Reports (+8 more)

### Community 30 - "Ablation and KG Encoder"
Cohesion: 0.24
Nodes (11): results/ablation.json, Basis Decomposition (num_bases=30), 512-dim Concatenated Drug Embedding, Drug-ID Dropout (p=0.7), evaluate.py, KGRGCNEncoder (2-layer R-GCN), checkpoints/metrics.json, checkpoints/model.pt (+3 more)

### Community 31 - "Molecular Encoder and RDKit"
Cohesion: 0.22
Nodes (11): SMARTS Functional Groups & Brenk/PAINS Alerts, drug_graphs.pt, models/gat_encoder.py, GATv2 (Brody et al. 2022), MolGATEncoder (3-layer GATv2), Molecular Graph View (G_mol), PyTorch Geometric (PyG), RDKit (+3 more)

### Community 32 - "Study Guide System Overview"
Cohesion: 0.25
Nodes (9): api/main.py, app/dashboard.py, NEXUSDDI Complete Study Guide, FastAPI Inference Service, NEXUSDDI, /predict-regimen Endpoint, PubChem PUG REST API, Streamlit Clinical Dashboard (+1 more)

### Community 33 - "Favicon Brand Mark"
Cohesion: 0.32
Nodes (8): Frontend Browser Favicon Purpose, Centered Inner Circle (cx=16, cy=16, r=6), Pointy-Top Hexagon Outer Path (stroke-width 3.8, round linejoin), Lime Green Stroke Color (#b9d62f), Hexagonal Ring and Core Motif, Favicon SVG Brand Mark (32x32 viewBox), Teal Center Fill Color (#00a492), White Interior Fill Color (#ffffff)

### Community 34 - "Chemistry Features and Priors"
Cohesion: 0.32
Nodes (8): 3Dmol.js Viewer & ETKDG/MMFF Conformers, 2,223-dim Chemistry Vector, MACCS Keys (167-bit), Morgan Fingerprints (r=2, r=3), Symmetric Pair Features (5-dim), RDKit Lipinski/Veber Descriptors (6-dim), Pairwise Tanimoto Similarity, Warm Similarity Prior (max_warm, top5_warm)

### Community 35 - "Frontend Lint Rules"
Cohesion: 0.33
Nodes (5): plugins, rules, react/only-export-components, react/rules-of-hooks, $schema

### Community 36 - "Symmetric Pair Decoder"
Cohesion: 0.47
Nodes (6): Binary Interaction Head (logit / prob), Explainability Gate Head (512-dim), PairDecoder (Symmetric Low-Rank Tri-Head), models/pair_decoder.py, Severity Head (3-class, Exploratory), Training Recipe (AdamW + Cosine + Early Stopping)

### Community 38 - "Multi-Seed and Warm Benchmarks"
Cohesion: 0.40
Nodes (5): Hard-Coded Colab Paths (/content/nexus), checkpoints/ensemble_5seed_report.json, run_5seed_cold.py, run_warm_benchmark.py, Warm Split Optimism Caveat

### Community 40 - "Dashboard Chemistry Profiling"
Cohesion: 0.67
Nodes (4): Brenk/PAINS Chemistry Profiling, app/dashboard.py, PubChem, utils/resolve_names.py

## Knowledge Gaps
- **62 isolated node(s):** `smiles_map.json (645 STITCH IDs to SMILES)`, `pairs.pt (DDI Pairs and Cold-Start Split)`, `Absent PPI Layer Gap`, `Uncommitted Data and Checkpoints`, `torch.jit.script Deprecation Warning` (+57 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 282 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Five-Stage Data and Model Pipeline` connect `Pipeline Stages and Artifacts` to `Encoder Forward Passes`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **What connects `smiles_map.json (645 STITCH IDs to SMILES)`, `pairs.pt (DDI Pairs and Cold-Start Split)`, `Absent PPI Layer Gap` to the rest of the system?**
  _62 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Workspace React Components` be split into smaller, more focused modules?**
  _Cohesion score 0.05369617349598582 - nodes in this community are weakly interconnected._
- **Why does `react` connect `Workspace React Components` to `Frontend npm Dependencies`, `Icons and Disclaimer UI`, `Recent Checks Storage`?**
  _High betweenness centrality (0.022) - this node is a cross-community bridge._
- **Should `Review 1 Architecture and Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.06578947368421052 - nodes in this community are weakly interconnected._
- **Why does `Drug` connect `Workspace React Components` to `Icons and Disclaimer UI`, `Network Scene Layout`, `Scene Raycast and Projection`, `Three.js Network Scene`, `Scene Geometry and Shaders`, `Scene Pair Links and Bonds`, `Scene Colour Palette`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **Should `Streamlit Clinician Dashboard` be split into smaller, more focused modules?**
  _Cohesion score 0.08708272859216255 - nodes in this community are weakly interconnected._