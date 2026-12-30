# Graph Report - nexusddi  (2026-12-30)

## Corpus Check
- 204 files · ~226,193 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 66 file(s) not represented in the graph (top: .csv 33, .log 19, (none) 7)
- WARNING: 66 of 270 files seen (24%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 2028 nodes · 5413 edges · 89 communities (82 shown, 7 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 325 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Workspace API Routes and Serving
- Baseline and Analysis Plotting
- Streamlit Clinician Dashboard
- Review 1 Architecture and Tests
- Multi-Variant Inference Startup
- Multi-Source Dataset Cleanup Scripts
- Phase 2 Report Overview
- Frontend npm Dependencies
- Cross-DB Results and Benchmarks
- Review Guide and Serving Contracts
- Model Encoders and Decoder
- Unseen Drug KG Enrichment
- Phase 2 CPU Ablation Runner
- 2D/3D Chemistry Profile Viewers
- Study Guide Architecture Notes
- Evaluation and Threshold Search
- Workspace App Shell and Variants
- Drug Search and Histogram UI
- Icons and Disclaimer UI
- Multi-Source Dataset Builder
- Structure Cache Builder
- Network Scene Layout
- Three.js Network Scene
- Phase 2 GPU Ablation Runner
- Blind Bottleneck Diagnostics Script
- Cold-Test Feature Correlation Matrix
- LR Baseline and RGCN Reversal
- Scene Body Instancing
- Model Metric Charts
- Benchmark Markdown Generator
- Phase 2 Common Training Helpers
- Distribution Shift and Split Audit
- Frontend Network Model
- Blind Bottleneck Diagnostic Plots
- End-to-End Jacobian XAI Script
- Score Ladder and Recent Checks
- Workspace Route Contract Tests
- CI Workflow
- Cross-DB Evaluation Pipeline
- Bootstrap CI and Suite Common
- Pair Result and Modality UI
- Scene Geometry and Shaders
- Frontend App TS Config
- Frontend API Client and Regimen
- Camera Rig and Framing
- Phase 2 Forest Plot PNG
- Phase 2 Forest Plot SVG
- End-to-End XAI and Jacobian Plots
- Scene Pair Links and Bonds
- Recent Checks Storage
- Frontend Node TS Config
- Data Provenance Manifest Builder
- Scene Colour Palette
- Test-Set Bootstrap Statistics
- Review 1 Forest Plot Chart
- Cold-Test Residual Diagnostics
- DDI Type Normalization
- Calibration and Frozen Scorer
- Unified Multi-Source Dataset Card
- BioSNAP Pipeline and Artifacts
- Aspirin Ibuprofen Motif XAI
- Prostaglandin Chloramphenicol XAI
- Phase 2 Run Configs
- Frontend Architecture Docs
- Dataset Building and SMILES Fetch
- Phase 2 Loss and AUROC Curves
- Epoch vs Loss Convergence Plot
- Phase 2 Training Helper Core
- Scene Layout Unit Tests
- Phase 2 Annotated Loss Curves
- Phase 2 CPU Smoke Curves
- Network Stage Labels
- Modality Grad x Input Chart
- Phase 2 Evaluation Encoding
- Favicon Brand Mark
- Repository README Overview
- External DDI CSV Converter
- Study Guide Cross-DB Audits
- Frontend Lint Rules
- Frontend HTML Entrypoint
- Cheminformatics Dependencies
- API Serving Dependencies
- Dashboard Visualization Dependencies
- TS Project References
- PyTorch Geometric Stack
- NetworkX Graph Utilities

## God Nodes (most connected - your core abstractions)
1. `Drug` - 38 edges
2. `NetworkScene` - 38 edges
3. `device()` - 36 edges
4. `log_event()` - 33 edges
5. `build_router()` - 30 edges
6. `main()` - 30 edges
7. `KGRGCNEncoder` - 29 edges
8. `SplitBundle` - 28 edges
9. `Feature Correlation Matrix — Cold Test Pairs (with VIF check)` - 28 edges
10. `react` - 27 edges

## Surprising Connections (you probably didn't know these)
- `InferenceRuntime` --uses--> `MolGATEncoder`  [INFERRED]
  api/main.py → models/gat_encoder.py
- `InferenceRuntime` --uses--> `PairDecoder`  [INFERRED]
  api/main.py → models/pair_decoder.py
- `InferenceRuntime` --uses--> `KGRGCNEncoder`  [INFERRED]
  api/main.py → models/rgcn_encoder.py
- `build_lr_pair_features()` --uses--> `SplitBundle`  [INFERRED]
  baselines/lr_baseline.py → scripts/suite_common.py
- `build_chem_and_sim()` --indirect_call--> `device()`  [INFERRED]
  run_5seed_cold.py → scripts/suite_common.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Verified Processed Dataset Artifacts** — pipeline_smiles_map, pipeline_drug_graphs_pt, pipeline_kg_pt, pipeline_pairs_pt [EXTRACTED 1.00]
- **Completed Review 1 Deliverables** — review_1_00_review_1_guidelines_sprint_1_deliverables, review_1_00_review_1_guidelines_arch_doc_ref, review_1_00_review_1_guidelines_test_cases_ref, review_1_00_review_1_guidelines_retro_ref [EXTRACTED 1.00]
- **NexusDDI Core Monolith Modules** — graphify_out_converted_architecture_document_67321426_molgat_encoder, graphify_out_converted_architecture_document_67321426_kgrgcn_encoder, graphify_out_converted_architecture_document_67321426_pair_decoder, graphify_out_converted_architecture_document_67321426_fastapi_service, graphify_out_converted_architecture_document_67321426_streamlit_dashboard [EXTRACTED 1.00]
- **Unseen Drug & Cold-Start Test Coverage** — graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc04_cold_start_smiles, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc05_two_cold_pair, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc07_pubchem_lookup, graphify_out_converted_nexusddi_functional_test_cases_30fc234c_tc10_brenk_pains [INFERRED 0.85]
- **Favicon Geometric Brand Mark Composition** — frontend_public_favicon_hexagon_ring, frontend_public_favicon_center_circle, frontend_public_favicon_lime_stroke, frontend_public_favicon_white_fill, frontend_public_favicon_teal_fill [EXTRACTED 1.00]
- **Dual-Modality DDI Screening Architecture** — readme_molecular_gat, readme_biological_rgcn, readme_pair_decoder, readme_nexusddi [EXTRACTED 1.00]
- **Multi-Source DDI Integration Pipeline** — dataset_card_biosnap_source, dataset_card_mendeley_source, dataset_card_drugbank_source, dataset_card_identity_bridge_dedup, dataset_card_structure_resolution, dataset_card_unified_dataset [EXTRACTED 1.00]
- **NexusDDI Frontend 3D Workspace Architecture** — frontend_readme_pages, frontend_readme_components, frontend_readme_network_scene, frontend_readme_state, frontend_readme_api_service, frontend_readme_styles, frontend_readme_workspace [EXTRACTED 1.00]
- **Multi-Modal DDI Encoder-Decoder Core** — review_guide_gat_encoder_py, review_guide_rgcn_encoder_py, review_guide_pair_decoder_py, review_guide_nexusddi_predictor [EXTRACTED 1.00]
- **BioSNAP Data Preparation & Cold-Split Pipeline** — review_guide_download_data_py, review_guide_rdkit_parser_py, review_guide_build_dataset_py, review_guide_data_loader_py, review_guide_knowledge_graph_pt, review_guide_processed_artifacts [EXTRACTED 1.00]
- **Inference API & Clinical UI Serving Stack** — review_guide_api_main_py, review_guide_api_v1_py, review_guide_dashboard_py, review_guide_frontend_workspace, review_guide_checkpoint_model_pt [EXTRACTED 1.00]
- **Dual-View Molecular + KG Encoding and Symmetric Tri-Head Decoding** — study_guide_mol_gat_encoder, study_guide_kg_rgcn_encoder, study_guide_drug_embedding_fusion, study_guide_pair_decoder, study_guide_binary_prob_head, study_guide_severity_head, study_guide_explain_gate [EXTRACTED 1.00]
- **Cold-Start Chemistry Featurization and Inductive Inference Stack** — study_guide_rdkit_parser_py, study_guide_morgan_maccs_descriptors, study_guide_warm_tanimoto_priors, study_guide_chem_vector, study_guide_symmetric_pair_features, study_guide_unseen_smiles_inference [EXTRACTED 1.00]
- **Cross-Database Blind Zero-Shot vs Adapted Mixed Audit** — study_guide_single_checkpoint_metrics, study_guide_crossdb_blind_parity, study_guide_crossdb_overlap_and_paired_tests, study_guide_crossdb_hub_degree_bias, study_guide_adapted_mixed_checkpoint, study_guide_mixed_subset_asymmetry [EXTRACTED 1.00]
- **Phase 2 Converged 3-Way Ablation Suite** — results_phase2_readme_phase2_run_phase2_ablations_gpu_script, results_phase2_readme_phase2_ablation_variant_a, results_phase2_readme_phase2_ablation_variant_b, results_phase2_readme_phase2_ablation_variant_c, results_phase2_readme_phase2_ablation_results_json [EXTRACTED 1.00]
- **Phase 2 Cross-DB Calibration Policy and Serving Safeguards** — results_phase2_readme_phase2_drugbank_calibration_audit_script, results_phase2_readme_phase2_cross_db_abstention_policy, results_phase2_readme_phase2_api_main, results_phase2_readme_phase2_streamlit_dashboard, results_phase2_section_3k_architecture_disclosure_serving_safeguards [INFERRED 0.95]
- **NEXUSDDI Two-Tower Multimodal Neural Architecture** — results_phase2_section_3k_architecture_disclosure_two_tower_architecture, results_phase2_section_3k_architecture_disclosure_mol_encoder, results_phase2_section_3k_architecture_disclosure_kg_encoder, results_phase2_section_3k_architecture_disclosure_missing_modality_gating, results_phase2_section_3k_architecture_disclosure_pair_decoder [EXTRACTED 1.00]
- **BioSNAP Unified Model & Ablation Evaluation Suite** — results_sir_review_suite_readme_results_hybrid_fusion_model, results_sir_review_suite_readme_results_gat_only_ablation, results_sir_review_suite_readme_results_rgcn_only_ablation, results_sir_review_suite_readme_results_lr_baseline, results_sir_review_suite_readme_results_eval_probs_npz [EXTRACTED 1.00]
- **SIR Statistical, Stability & Diagnostic Verification Suite** — results_sir_review_suite_readme_results_statistical_validation, results_sir_review_suite_readme_results_stability_analysis, results_sir_review_suite_readme_results_multicollinearity_vif, results_sir_review_suite_readme_results_residual_diagnostics, results_sir_review_suite_readme_results_specification_limits [EXTRACTED 1.00]
- **Published SOTA vs Repo-Measured DDI Benchmark Comparison** — results_sir_review_suite_sota_comparison_decagon_zitnik_2018, results_sir_review_suite_sota_comparison_deepddi_ryu_2018, results_sir_review_suite_sota_comparison_ssi_ddi_niu_2021, results_sir_review_suite_sota_comparison_nexusddi_hybrid_gnn, results_sir_review_suite_sota_comparison_lr_baseline [EXTRACTED 1.00]
- **Phase 2 Variants A, B, C Comparison Cohort** — results_phase2_loss_curves_abc_variant_a, results_phase2_loss_curves_abc_variant_b, results_phase2_loss_curves_abc_variant_c, results_phase2_loss_curves_abc_cuda_amp_config [EXTRACTED 1.00]
- **10-Epoch Post-Best Stopping Cohort** — results_phase2_loss_curves_abc_variant_a, results_phase2_loss_curves_abc_variant_b, results_phase2_loss_curves_abc_variant_c, results_phase2_loss_curves_abc_early_stopping_patience_10 [INFERRED 0.85]
- **Cold-Start AUROC Benchmark Series (n=26980)** — results_phase2_sir_checklist_forest_plot_cold_auroc_split, results_phase2_sir_checklist_forest_plot_a_cold_auroc, results_phase2_sir_checklist_forest_plot_b_cold_auroc, results_phase2_sir_checklist_forest_plot_c_cold_auroc [EXTRACTED 1.00]
- **Warm-Start AUROC Benchmark Series (n=9170)** — results_phase2_sir_checklist_forest_plot_warm_auroc_split, results_phase2_sir_checklist_forest_plot_a_warm_auroc, results_phase2_sir_checklist_forest_plot_b_warm_auroc, results_phase2_sir_checklist_forest_plot_c_warm_auroc [EXTRACTED 1.00]
- **Phase 2 Split Difficulty Gradient Above Chance** — results_phase2_sir_checklist_forest_plot_warm_auroc_split, results_phase2_sir_checklist_forest_plot_cold_auroc_split, results_phase2_sir_checklist_forest_plot_drugbank_auroc_split, results_phase2_sir_checklist_forest_plot_chance_baseline, results_phase2_sir_checklist_forest_plot_split_generalization_gradient [INFERRED 0.95]
- **Phase 2 Cold-Start AUROC Comparison (n=26980)** — results_phase2_sir_checklist_forest_plot_svg_cold_auroc_split, results_phase2_sir_checklist_forest_plot_svg_a_cold_auroc, results_phase2_sir_checklist_forest_plot_svg_b_cold_auroc, results_phase2_sir_checklist_forest_plot_svg_c_cold_auroc [EXTRACTED 1.00]
- **Phase 2 Warm-Start AUROC Comparison (n=9170)** — results_phase2_sir_checklist_forest_plot_svg_warm_auroc_split, results_phase2_sir_checklist_forest_plot_svg_a_warm_auroc, results_phase2_sir_checklist_forest_plot_svg_b_warm_auroc, results_phase2_sir_checklist_forest_plot_svg_c_warm_auroc [EXTRACTED 1.00]
- **Phase 2 DrugBank External AUROC Comparison (n=10000)** — results_phase2_sir_checklist_forest_plot_svg_drugbank_auroc_split, results_phase2_sir_checklist_forest_plot_svg_b_drugbank_auroc, results_phase2_sir_checklist_forest_plot_svg_c_drugbank_auroc [EXTRACTED 1.00]
- **Phase 2 GPU Compared Variants (a, b, c)** — results_phase2_sir_checklist_loss_curves_annotated_variant_a, results_phase2_sir_checklist_loss_curves_annotated_variant_b, results_phase2_sir_checklist_loss_curves_annotated_variant_c, results_phase2_sir_checklist_loss_curves_annotated_phase_2_gpu [EXTRACTED 1.00]
- **Total Loss Decomposition into BCE and Sev Components** — results_phase2_sir_checklist_loss_curves_annotated_total_loss_metric, results_phase2_sir_checklist_loss_curves_annotated_bce_loss_component, results_phase2_sir_checklist_loss_curves_annotated_severity_weighted_loss_component [INFERRED 0.95]
- **Evaluated Input Modalities in XAI Attribution** — results_phase2_sir_checklist_xai_attribution_modality_chem_rdkit_feat, results_phase2_sir_checklist_xai_attribution_modality_kg_embed_h_kg, results_phase2_sir_checklist_xai_attribution_modality_mol_graph_h_s [EXTRACTED 1.00]
- **Compared Variants (a, b, c) in XAI Attribution** — results_phase2_sir_checklist_xai_attribution_variant_a, results_phase2_sir_checklist_xai_attribution_variant_b, results_phase2_sir_checklist_xai_attribution_variant_c [EXTRACTED 1.00]
- **Evaluated Phase 2 Model Variants (a, b, c)** — results_phase2_sir_checklist_xai_attribution_end2end_variant_a, results_phase2_sir_checklist_xai_attribution_end2end_variant_b, results_phase2_sir_checklist_xai_attribution_end2end_variant_c [EXTRACTED 1.00]
- **Five End-to-End Attribution Input Feature Groups** — results_phase2_sir_checklist_xai_attribution_end2end_mol_graph_node_features, results_phase2_sir_checklist_xai_attribution_end2end_mol_rdkit_chem_branch, results_phase2_sir_checklist_xai_attribution_end2end_kg_rdkit_chem_prior, results_phase2_sir_checklist_xai_attribution_end2end_kg_initial_drug_rows, results_phase2_sir_checklist_xai_attribution_end2end_pair_extra_features [EXTRACTED 1.00]
- **End-to-End XAI and Jacobian Stability Evaluation Dimensions** — results_phase2_sir_checklist_xai_attribution_end2end_biosnap_cold_test_probe_batch, results_phase2_sir_checklist_xai_attribution_end2end_mean_grad_x_input, results_phase2_sir_checklist_xai_attribution_end2end_jacobian_spectral_norm, results_phase2_sir_checklist_xai_attribution_end2end_chem_path, results_phase2_sir_checklist_xai_attribution_end2end_graph_path [INFERRED 0.95]
- **Phase 2 CPU Smoke Variants (a, b, c)** — results_phase2_smoke_cpu_loss_curves_abc_variant_a, results_phase2_smoke_cpu_loss_curves_abc_variant_b, results_phase2_smoke_cpu_loss_curves_abc_variant_c, results_phase2_smoke_cpu_loss_curves_abc_smoke_cpu_config [EXTRACTED 1.00]
- **Phase 2 CPU Smoke Chart Structure & Metrics** — results_phase2_smoke_cpu_loss_curves_abc_chart, results_phase2_smoke_cpu_loss_curves_abc_training_loss_panel, results_phase2_smoke_cpu_loss_curves_abc_cold_auroc_panel, results_phase2_smoke_cpu_loss_curves_abc_bce_weighted_severity_loss, results_phase2_smoke_cpu_loss_curves_abc_biosnap_cold_val_auroc [EXTRACTED 1.00]
- **Blind Drug Visibility Evaluation Slices** — results_sir_review_suite_blind_bottleneck_diagnostics_slice_both_seen, results_sir_review_suite_blind_bottleneck_diagnostics_slice_one_seen, results_sir_review_suite_blind_bottleneck_diagnostics_slice_both_unseen, results_sir_review_suite_blind_bottleneck_diagnostics_slice_strict_unseen_pair [EXTRACTED 1.00]
- **Blind Benchmark Model and Baseline Comparison** — results_sir_review_suite_blind_bottleneck_diagnostics_hybrid_model, results_sir_review_suite_blind_bottleneck_diagnostics_gat_only_blind, results_sir_review_suite_blind_bottleneck_diagnostics_tanimoto_morgan_r2, results_sir_review_suite_blind_bottleneck_diagnostics_external_degree_sum_baseline [EXTRACTED 1.00]
- **Mixed Adapted Prevalence-Adjusted Evaluation** — results_sir_review_suite_blind_bottleneck_diagnostics_auprc_metric, results_sir_review_suite_blind_bottleneck_diagnostics_positive_prevalence, results_sir_review_suite_blind_bottleneck_diagnostics_normalized_auprc_excess, results_sir_review_suite_blind_bottleneck_diagnostics_external_subset, results_sir_review_suite_blind_bottleneck_diagnostics_biosnap_subset [EXTRACTED 1.00]
- **Non-LogP Physicochemical High-Collinearity Block** — results_sir_review_suite_corr_heatmap_molwt_pair_mean, results_sir_review_suite_corr_heatmap_molwt_pair_absdiff, results_sir_review_suite_corr_heatmap_tpsa_pair_mean, results_sir_review_suite_corr_heatmap_tpsa_pair_absdiff, results_sir_review_suite_corr_heatmap_hdonors_pair_mean, results_sir_review_suite_corr_heatmap_hdonors_pair_absdiff, results_sir_review_suite_corr_heatmap_hacceptors_pair_mean, results_sir_review_suite_corr_heatmap_hacceptors_pair_absdiff, results_sir_review_suite_corr_heatmap_rotatablebonds_pair_mean, results_sir_review_suite_corr_heatmap_rotatablebonds_pair_absdiff [INFERRED 0.95]
- **MolLogP_pair_mean Anti-Correlation with MolLogP_pair_absdiff and Polarity Descriptors** — results_sir_review_suite_corr_heatmap_mollogp_pair_mean, results_sir_review_suite_corr_heatmap_mollogp_pair_absdiff, results_sir_review_suite_corr_heatmap_tpsa_pair_mean, results_sir_review_suite_corr_heatmap_tpsa_pair_absdiff, results_sir_review_suite_corr_heatmap_hdonors_pair_mean, results_sir_review_suite_corr_heatmap_hdonors_pair_absdiff, results_sir_review_suite_corr_heatmap_hacceptors_pair_mean, results_sir_review_suite_corr_heatmap_hacceptors_pair_absdiff [INFERRED 0.95]
- **Warm-Set Similarity Feature Block** — results_sir_review_suite_corr_heatmap_max_warm_min, results_sir_review_suite_corr_heatmap_max_warm_max, results_sir_review_suite_corr_heatmap_top5_warm_min, results_sir_review_suite_corr_heatmap_top5_warm_max [EXTRACTED 1.00]
- **NEXUSDDI Training and Validation Loss Components** — results_sir_review_suite_epoch_vs_loss_train_total_loss, results_sir_review_suite_epoch_vs_loss_train_bce_loss, results_sir_review_suite_epoch_vs_loss_train_sev_residual, results_sir_review_suite_epoch_vs_loss_val_total_loss [EXTRACTED 1.00]
- **Epoch 7 Best Checkpoint Selection Signals** — results_sir_review_suite_epoch_vs_loss_best_checkpoint, results_sir_review_suite_epoch_vs_loss_best_val_auroc, results_sir_review_suite_epoch_vs_loss_val_cold_auroc, results_sir_review_suite_epoch_vs_loss_val_total_loss, results_sir_review_suite_epoch_vs_loss_train_total_loss [INFERRED 0.95]
- **High-Performance Tier (>0.90 AUROC & AUPRC)** — results_sir_review_suite_forest_plot_top_red_entry, results_sir_review_suite_forest_plot_high_grey_cluster, results_sir_review_suite_forest_plot_auroc_metric, results_sir_review_suite_forest_plot_auprc_metric [EXTRACTED 1.00]
- **Mid-Performance Tier (~0.71–0.82 AUROC & AUPRC)** — results_sir_review_suite_forest_plot_mid_red_entry, results_sir_review_suite_forest_plot_mid_grey_cluster, results_sir_review_suite_forest_plot_mid_blue_entry [EXTRACTED 1.00]
- **Dual-Metric Bootstrap Forest Evaluation Framework** — results_sir_review_suite_forest_plot_auroc_panel, results_sir_review_suite_forest_plot_auprc_panel, results_sir_review_suite_forest_plot_bootstrap_ci, results_sir_review_suite_forest_plot_lr_cold_baseline [EXTRACTED 1.00]
- **Four-Panel Residual Diagnostics Suite** — results_sir_review_suite_residual_diagnostics_panel_rvp_logreg, results_sir_review_suite_residual_diagnostics_panel_rvp_nexusddi, results_sir_review_suite_residual_diagnostics_panel_histogram, results_sir_review_suite_residual_diagnostics_panel_qq [EXTRACTED 1.00]
- **Cold Test Residual Model Comparison** — results_sir_review_suite_residual_diagnostics_cold_test, results_sir_review_suite_residual_diagnostics_logistic_regression, results_sir_review_suite_residual_diagnostics_nexusddi_hybrid, results_sir_review_suite_residual_diagnostics_prediction_residual [EXTRACTED 1.00]
- **Shared Orange-Highlighted Molecular Motifs Across Aspirin and Ibuprofen** — results_sir_review_suite_xai_aspirin_ibuprofen_aspirin_benzene_ring, results_sir_review_suite_xai_aspirin_ibuprofen_aspirin_carboxylic_acid, results_sir_review_suite_xai_aspirin_ibuprofen_aspirin_acetoxy_carbonyl_methyl, results_sir_review_suite_xai_aspirin_ibuprofen_ibuprofen_benzene_ring, results_sir_review_suite_xai_aspirin_ibuprofen_ibuprofen_carboxylic_acid, results_sir_review_suite_xai_aspirin_ibuprofen_ibuprofen_terminal_methyls [INFERRED 0.85]
- **cid000000158 20-Carbon Hydroxycyclopentanone Scaffold** — results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_cyclopentanone_core, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_alpha_carboxylic_chain, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_omega_allylic_alcohol_chain [EXTRACTED 1.00]
- **cid000000298 Para-Nitrophenyl Dichloroacetamide Propanediol Scaffold** — results_sir_review_suite_xai_cid000000158_cid000000298_cid000000298_para_nitrophenyl_moiety, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000298_propanediol_backbone, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000298_dichloroacetamide_moiety [EXTRACTED 1.00]
- **Highlighted Polar Oxygenated Motifs Across Pair** — results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_cyclopentanone_core, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_alpha_carboxylic_chain, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000158_omega_allylic_alcohol_chain, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000298_propanediol_backbone, results_sir_review_suite_xai_cid000000158_cid000000298_cid000000298_dichloroacetamide_moiety, results_sir_review_suite_xai_cid000000158_cid000000298_polar_oxygenated_motif_attribution [INFERRED 0.85]

## Communities (89 total, 7 thin omitted)

### Community 0 - "Workspace API Routes and Serving"
Cohesion: 0.05
Nodes (69): _canonical_variant(), _get_or_load_runtime(), lifespan(), predict_regimen(), PredictRegimenRequest, RegimenItem, _resolve_runtime(), AblationRow (+61 more)

### Community 1 - "Baseline and Analysis Plotting"
Cohesion: 0.07
Nodes (32): main(), blind_cross_db(), get_biosnap_desc_stats(), main(), rdkit_features_for_smiles(), write_pending_status(), jacobian_for_split(), main() (+24 more)

### Community 2 - "Streamlit Clinician Dashboard"
Cohesion: 0.08
Nodes (36): build_mechanism_explanation_html(), build_plain_english_summary_html(), build_probability_matrix(), build_regimen_side_effect_checklist(), build_side_effects_html(), call_predict_regimen(), collect_side_effect_cues(), describe_tanimoto_similarity() (+28 more)

### Community 3 - "Review 1 Architecture and Tests"
Cohesion: 0.07
Nodes (57): NexusDDI Architecture Document, Data Exchange Contract, GET /drugs Endpoint, /health Endpoint, /predict-regimen Endpoint, FastAPI Serving Layer (api/main.py), InferenceState (In-Memory Cache), KGRGCNEncoder (models/rgcn_encoder.py) (+49 more)

### Community 4 - "Multi-Variant Inference Startup"
Cohesion: 0.10
Nodes (29): _build_modality_coverage_payload(), _catalog_node_payload(), _cold_split_from_pairs(), _collect_external_coverage(), _compute_warm_stats(), _DefaultRuntimeProxy, _extract_raw_chem_and_fp(), _featurize_unseen_smiles() (+21 more)

### Community 5 - "Multi-Source Dataset Cleanup Scripts"
Cohesion: 0.10
Nodes (17): main(), parse_args(), _clean_split_protocols(), _collect_removed_self_loops(), _locked_hashes(), main(), save_json(), sha256_file() (+9 more)

### Community 6 - "Phase 2 Report Overview"
Cohesion: 0.10
Nodes (39): Converged Ablation Results (results/phase2/ablation_results.json), Phase 2 Variant A (a_biosnap_only / phase2_a), Phase 2 Variant B (b_multisource_masked / phase2_b), Phase 2 Variant C (c_multisource_masked_has_smiles_gating / phase2_c), FastAPI Multi-Variant Serving Backend (api/main.py), Base Knowledge Graph Artifacts (kg.pt and kg_unified.pt), Blind Enriched Zero-Shot Evaluation (Negative Result), Blind Enriched Results (results/phase2/blind_enriched_results.json) (+31 more)

### Community 7 - "Frontend npm Dependencies"
Cohesion: 0.06
Nodes (41): dependencies, @fontsource-variable/atkinson-hyperlegible-next@~5.3.1, react@^19.3.1, react-dom@^19.3.1, react-router-dom@^7.18.7, three@^0.187.0, devDependencies, oxlint@^1.88.0 (+33 more)

### Community 8 - "Cross-DB Results and Benchmarks"
Cohesion: 0.08
Nodes (40): Adapted Mixed Cross-DB Results & Val-Tuned Threshold (0.1200), BioSNAP Processed Dataset & 3-Way Cold-Start Split, Blind Bottleneck Diagnostics (scripts/blind_bottleneck_diagnostics.py & .png), Zero-Shot Blind Cross-DB Results (checkpoints/model.pt), Bootstrap 95% CIs on AUROC & AUPRC (bootstrap_ci_summary.csv, B=1000), External vs BioSNAP Canonical Pair Overlap Audit (cross_db_overlap_audit.csv), Adapted Mixed Cross-DB Checkpoint (checkpoints/model_mixed_crossdb.pt), Frozen BioSNAP Checkpoint (checkpoints/model.pt) (+32 more)

### Community 9 - "Review Guide and Serving Contracts"
Cohesion: 0.09
Nodes (34): api/main.py (FastAPI Inference Service), api/v1.py (Workspace & Phase 2 Routes), utils/build_dataset.py, Frozen BioSNAP Checkpoint (checkpoints/model.pt), 2,223-d Chemistry Features & Warm-Similarity Priors (build_chem_and_sim), Cross-DB Blind Zero-Shot Evaluation (DrugBank External), app/dashboard.py (Streamlit Clinician Dashboard), utils/data_loader.py (+26 more)

### Community 10 - "Model Encoders and Decoder"
Cohesion: 0.09
Nodes (11): build_chem_and_sim(), decode_batch(), encode_drugs(), pred_pairs(), build_chem_and_sim(), encode_drugs(), pred(), device() (+3 more)

### Community 11 - "Unseen Drug KG Enrichment"
Cohesion: 0.13
Nodes (22): build_enriched_kgs(), classify_edge_kind(), _dedupe_edges(), _drugs_summary_dataframe(), _edges_to_dataframe(), enrich_one_drug(), fetch_chembl_mechanisms(), fetch_chembl_molecule() (+14 more)

### Community 12 - "Phase 2 CPU Ablation Runner"
Cohesion: 0.10
Nodes (17): build_or_load_cache(), _build_variant_training_tensors(), main(), parse_args(), prepare_ablation_data(), _save_json(), _sha256(), summarize_ablation() (+9 more)

### Community 13 - "2D/3D Chemistry Profile Viewers"
Cohesion: 0.07
Nodes (35): ELEMENT_COLORS, MoleculeViewer3D(), MoleculeViewer3DProps, DrugStructureSection(), PairStructureSection(), SvgImage(), getModelInfo(), querySuffix() (+27 more)

### Community 14 - "Study Guide Architecture Notes"
Cohesion: 0.10
Nodes (33): Modality Ablation & Seen-Warm Benchmark (results/ablation.json), Adapted Mixed Cross-DB Checkpoint (checkpoints/model_mixed_crossdb.pt), FastAPI Inference Server (api/main.py), Binary Interaction Logit / Probability Head, Stanford BioSNAP Decagon Datasets (TWOSIDES & Drug-Target), utils/build_dataset.py, 2,223-dim Drug Chemistry Vector (build_chem_and_sim), Whole-Drug Cold-Start Split (549 Warm / 96 Cold Drugs) (+25 more)

### Community 15 - "Evaluation and Threshold Search"
Cohesion: 0.11
Nodes (22): binary_metrics_dict(), build_embeddings(), build_warm_val_test(), find_best_acc_threshold(), find_best_f1_threshold(), load_models_from_checkpoint(), main(), predict_pairs() (+14 more)

### Community 16 - "Workspace App Shell and Variants"
Cohesion: 0.14
Nodes (25): App(), ErrorNotice(), Pending(), VariantPicker(), MAX_POLYPHARMACY_DRUGS, MIN_POLYPHARMACY_DRUGS, RESEARCH_PROTOTYPE_NOTICE, usePageTitle() (+17 more)

### Community 17 - "Drug Search and Histogram UI"
Cohesion: 0.14
Nodes (24): DegreeHistogram(), DrugBall(), DrugField(), choose(), close(), handleKeyDown(), highlight(), DrugFieldProps (+16 more)

### Community 18 - "Icons and Disclaimer UI"
Cohesion: 0.15
Nodes (30): Disclaimer(), CloseIcon(), ExpandIcon(), HomeIcon(), Icon(), Mark(), MinusIcon(), ModelIcon() (+22 more)

### Community 19 - "Multi-Source Dataset Builder"
Cohesion: 0.16
Nodes (21): load_local_smiles(), build_multisource(), _db_structure(), _local_canon(), build_unified_kg(), _canonical_biosnap_severity(), _canonical_severity_for_type(), _event() (+13 more)

### Community 20 - "Structure Cache Builder"
Cohesion: 0.12
Nodes (10): _http_json(), load_biosnap_warm_smiles(), main(), query_chembl(), query_pubchem(), QueryCache, RateLimiter, _resolve_one() (+2 more)

### Community 21 - "Network Scene Layout"
Cohesion: 0.15
Nodes (28): Body, boundsOf(), Capsule, caption(), compose(), composeFocus(), direction(), drugComposition() (+20 more)

### Community 22 - "Three.js Network Scene"
Cohesion: 0.16
Nodes (4): Drug, instanced(), NetworkScene, release()

### Community 23 - "Phase 2 GPU Ablation Runner"
Cohesion: 0.14
Nodes (17): build_or_load_cache(), _build_variant_training_tensors(), _device_metadata(), main(), parse_args(), _plot_loss_curves(), prepare_ablation_data(), _resolve_device() (+9 more)

### Community 24 - "Blind Bottleneck Diagnostics Script"
Cohesion: 0.14
Nodes (19): bio_canon_to_idx_inv(), bootstrap_ci_single(), build_biosnap_split_keys(), keys_of(), canonical_pair_key(), checkpoint_provenance(), clean(), _compute_midrank() (+11 more)

### Community 25 - "Cold-Test Feature Correlation Matrix"
Cohesion: 0.20
Nodes (29): Feature Correlation Matrix — Cold Test Pairs (with VIF check), Cold Test Pairs VIF Collinearity Check, HAcceptors_pair_absdiff, HAcceptors_pair_mean, HDonors_pair_absdiff, HDonors_pair_mean, max_warm_max, max_warm_min (+21 more)

### Community 26 - "LR Baseline and RGCN Reversal"
Cohesion: 0.10
Nodes (11): build_lr_pair_features(), symmetric_reverse_edges(), draw_highlighted_pair(), load_pair_dataset_info(), lr_attribution(), main(), motif_atoms(), motif_smiles() (+3 more)

### Community 27 - "Scene Body Instancing"
Cohesion: 0.13
Nodes (11): Bodies, clamp01(), dataOf(), dataTexture(), easeInOut(), MOVE_MS, stateOf(), Glide (+3 more)

### Community 28 - "Model Metric Charts"
Cohesion: 0.13
Nodes (24): MetricDumbbell(), MetricKey, METRICS, MetricTable(), percent(), Props, shown(), TICKS (+16 more)

### Community 29 - "Benchmark Markdown Generator"
Cohesion: 0.12
Nodes (11): load(), main(), fmt_ci(), metrics_row(), md_table(), fmt(), main(), cid_number() (+3 more)

### Community 30 - "Phase 2 Common Training Helpers"
Cohesion: 0.14
Nodes (17): _amp_ctx(), _make_scaler(), _pair_extra(), train_variant(), decode_eval(), encode_all(), eval_block(), predict_all() (+9 more)

### Community 31 - "Distribution Shift and Split Audit"
Cohesion: 0.18
Nodes (14): _build_degree_tables(), build_distribution_shift(), build_domain_classifier(), build_overlap_report(), build_splits(), _chi_square_missing(), _dist_summary(), _domain_clf() (+6 more)

### Community 32 - "Frontend Network Model"
Cohesion: 0.15
Nodes (20): buildNetworkModel(), byDegree(), DrugGroup, findDrugs(), matchRank(), pairsOf(), PartnerGroup, PartnerSplit (+12 more)

### Community 33 - "Blind Bottleneck Diagnostic Plots"
Cohesion: 0.16
Nodes (20): AUPRC Metric, AUROC Metric, BioSNAP Subset (Mixed Adapted Test), External Degree Sum Baseline, External Subset (Mixed Adapted Test), Blind Bottleneck Diagnostics Figure (2x2 Suite), GAT-Only Blind Model, Hybrid Blind Model (+12 more)

### Community 34 - "End-to-End Jacobian XAI Script"
Cohesion: 0.14
Nodes (11): analyze_variant(), load_proxy_reference(), main(), plot_xai(), _stripped_graph(), _summarize(), binary_metrics_full(), checkpoint_path() (+3 more)

### Community 35 - "Score Ladder and Recent Checks"
Cohesion: 0.20
Nodes (17): describe(), Ladder(), LadderProps, rungs(), SmallLadder(), Question(), RecentChecks(), Row() (+9 more)

### Community 37 - "CI Workflow"
Cohesion: 0.11
Nodes (21): runs-on, steps, jobs, frontend, python, name, on, pull_request (+13 more)

### Community 38 - "Cross-DB Evaluation Pipeline"
Cohesion: 0.13
Nodes (10): binary_metrics_at_threshold(), eval_block(), threshold_sweep(), train_mixed_cross_db(), add_pairs(), canon_pair_key(), atom_features(), bond_features() (+2 more)

### Community 39 - "Bootstrap CI and Suite Common"
Cohesion: 0.16
Nodes (14): bootstrap_ci_binary(), build_padded_kg_encoder_state(), canonical_pair_key(), device_meta(), _diff_metrics(), main(), _metric_point(), metrics_block() (+6 more)

### Community 40 - "Pair Result and Modality UI"
Cohesion: 0.20
Nodes (19): NoModelNotice(), WarningsBanner(), OverlapBar(), ExplainGatePanel(), ModalityBadges(), nameOf(), PairOperand, PairResult() (+11 more)

### Community 41 - "Scene Geometry and Shaders"
Cohesion: 0.15
Nodes (17): hexagonGeometry(), tubeGeometry(), gainedLinks(), Movement, sameDrugs(), SceneEvents, Spot, Uniforms (+9 more)

### Community 42 - "Frontend App TS Config"
Cohesion: 0.10
Nodes (19): compilerOptions, allowArbitraryExtensions, allowImportingTsExtensions, erasableSyntaxOnly, jsx, lib, module, moduleDetection (+11 more)

### Community 43 - "Frontend API Client and Regimen"
Cohesion: 0.18
Nodes (12): Outcome, RequestState, useRequest(), RegimenGallery(), ApiError, getVariants(), VariantContext, VariantState (+4 more)

### Community 45 - "Phase 2 Forest Plot PNG"
Cohesion: 0.26
Nodes (19): a — cold_auroc (n=26980), a — warm_auroc (n=9170), AUROC (Point Estimate, 95% Bootstrap CI), b — cold_auroc (n=26980), b — drugbank_auroc (n=10000), b — warm_auroc (n=9170), Parity Between Groups b and c vs. Higher Group a AUROC, c — cold_auroc (n=26980) (+11 more)

### Community 46 - "Phase 2 Forest Plot SVG"
Cohesion: 0.26
Nodes (18): a — cold_auroc (n=26980): 0.8112 [0.8064, 0.8163], a — warm_auroc (n=9170): 0.9887 [0.9873, 0.9901], AUROC (Point Estimate, 95% Bootstrap CI), b — cold_auroc (n=26980): 0.7979 [0.7931, 0.8024], b — drugbank_auroc (n=10000): 0.6397 [0.6292, 0.6504], b — warm_auroc (n=9170): 0.9466 [0.9420, 0.9499], c — cold_auroc (n=26980): 0.8068 [0.8023, 0.8116], c — drugbank_auroc (n=10000): 0.6405 [0.6294, 0.6520] (+10 more)

### Community 47 - "End-to-End XAI and Jacobian Plots"
Cohesion: 0.19
Nodes (18): Fixed BioSNAP Cold-Test Probe Batch, chem path, Chem Path Dominates End-to-End Jacobian Sensitivity, Phase 2 End-to-End XAI and Jacobian Stability Figure, graph path, End-to-End Input Attribution Chart (Real Encoders + Decoder), End-to-End Jacobian Spectral Norm Chart by Input Path, Metric: Jacobian Spectral Norm (||d logit / d input||_2) (+10 more)

### Community 48 - "Scene Pair Links and Bonds"
Cohesion: 0.21
Nodes (16): PairLink, Vec3, isRecorded(), partnersByGroup(), arcsFrom(), Bond, bow(), bundles() (+8 more)

### Community 49 - "Recent Checks Storage"
Cohesion: 0.15
Nodes (12): checks, clearRecentChecks(), isCheck(), isPartOf(), listeners, read(), RecentCheck, subscribe() (+4 more)

### Community 50 - "Frontend Node TS Config"
Cohesion: 0.12
Nodes (16): compilerOptions, allowImportingTsExtensions, erasableSyntaxOnly, lib, module, moduleDetection, noEmit, noFallthroughCasesInSwitch (+8 more)

### Community 51 - "Data Provenance Manifest Builder"
Cohesion: 0.28
Nodes (13): _add_file(), build_manifest(), _csv_row_count(), _fmt_list(), main(), parse_args(), _read_json(), _rel() (+5 more)

### Community 52 - "Scene Colour Palette"
Cohesion: 0.17
Nodes (15): airbrush(), CLAY, GROUP_TINTS, JADE, MIST, mix(), SEAFOAM, SKY (+7 more)

### Community 53 - "Test-Set Bootstrap Statistics"
Cohesion: 0.32
Nodes (8): _binary_metrics_full(), _binary_point_metrics(), _bootstrap_metric_arrays(), _bootstrap_p_two_sided(), _compare_variants(), main(), _per_sample_nll(), _stratified_resamples()

### Community 54 - "Review 1 Forest Plot Chart"
Cohesion: 0.30
Nodes (16): AUPRC (Point Estimate with 95% Bootstrap CI), Forest Plot — AUPRC Panel, Cross-Panel AUROC–AUPRC Tier Concordance, AUROC (Point Estimate with 95% Bootstrap CI), Forest Plot — AUROC Panel, 95% Bootstrap Confidence Interval, Forest Plot Comparison (AUROC & AUPRC), High-Performing Grey Entries (Rows 9–10: ~0.908–0.938 AUROC, ~0.907–0.943 AUPRC) (+8 more)

### Community 55 - "Cold-Test Residual Diagnostics"
Cohesion: 0.37
Nodes (12): Cold Test Evaluation Split, Residual Diagnostics 2x2 Comparison Figure (Cold Test), Logistic Regression Baseline Model, NEXUSDDI (hybrid) Model, Residual Histogram — Cold Test (Bottom-Left Panel), Residual Q-Q Plot — Cold Test (Bottom-Right Panel), Residuals vs Predicted — Logistic Regression (Top-Left Panel), Residuals vs Predicted — NEXUSDDI (hybrid) (Top-Right Panel) (+4 more)

### Community 56 - "DDI Type Normalization"
Cohesion: 0.23
Nodes (5): classify_interaction_type_fallback(), _find_xlsx_columns(), load_ddi_type_mapping(), _normalize(), _read_xlsx_robust()

### Community 57 - "Calibration and Frozen Scorer"
Cohesion: 0.19
Nodes (7): _bootstrap_multi(), _ece(), evaluate_frozen_and_calibration(), eval_set(), score_eval_df(), FrozenZeroShotScorer, _threshold_metric_block()

### Community 58 - "Unified Multi-Source Dataset Card"
Cohesion: 0.18
Nodes (12): BioSNAP Source Dataset (645 drugs, 126,946 pairs), DrugBank Source Dataset (15,235 snapshot drugs, 4,464 edge drugs, 1,421,940 positive pairs), Canonical SMILES Identity Bridge, Undirected Dedup and Positive-Wins Conflict Resolution, Mendeley DDI Source Dataset (1,866 drugs, 222,696 rows, 114 interaction types), Missing-Structure Modality Path (has_smiles=false, MolGATEncoder.missing_token), Five Split Protocols (random, cold_start_96, LOSO BioSNAP/DrugBank/Mendeley), PubChem/ChEMBL/Local Structure Resolution Cascade and 2,223-Dim Features, 3-Way Phase 2 Ablation Study (a_biosnap_only, b_multisource_masked, c_multisource_masked_has_smiles_gating) (+4 more)

### Community 59 - "BioSNAP Pipeline and Artifacts"
Cohesion: 0.19
Nodes (14): Stanford BioSNAP Raw Data, drug_graphs.pt (645 PyG Molecular Graphs), kg.pt (Knowledge Graph Tensor), KGRGCNEncoder, MolGATEncoder, PairDecoder, pairs.pt (DDI Pairs and Cold-Start Split), Absent PPI Layer Gap (+6 more)

### Community 60 - "Aspirin Ibuprofen Motif XAI"
Cohesion: 0.33
Nodes (13): Aspirin Acetoxy Carbonyl & Methyl Motif (-C(=O)CH3, 3/3 Atoms Highlighted), Aspirin Ortho-Disubstituted Benzene Ring (6/6 Carbons Highlighted), Aspirin Carboxylic Acid Motif (-C(=O)OH, 3/3 Atoms Highlighted), Aspirin Unhighlighted Ester Ether Oxygen (-O-, Red), cid000002244 (Aspirin), cid000003672 (Ibuprofen), Ibuprofen Unhighlighted Internal Aliphatic Linker Carbons (-CH2-, -CH<), Ibuprofen Para-Disubstituted Benzene Ring (6/6 Carbons Highlighted) (+5 more)

### Community 61 - "Prostaglandin Chloramphenicol XAI"
Cohesion: 0.31
Nodes (14): cid000000158 7-Carbon Carboxylic-Acid Alkenyl Chain, cid000000158 4-Hydroxycyclopentan-1-one Ring, cid000000158 Molecule Panel (cid000000158 (cid000000158)), cid000000158 8-Carbon Allylic-Alcohol Alkenyl Chain, cid000000158 Unhighlighted Alkenes and Terminal Methyl, cid000000298 Dichloroacetamide Group, cid000000298 Molecule Panel (cid000000298 (cid000000298)), cid000000298 Para-Nitrophenyl Ring and Nitro Group (+6 more)

### Community 62 - "Phase 2 Run Configs"
Cohesion: 0.15
Nodes (12): ablations_dir, audit_dir, biosnap_processed_dir, checkpoint_dir, data_dir, hash_raw_sources, multisource_dir, output_card (+4 more)

### Community 63 - "Frontend Architecture Docs"
Cohesion: 0.19
Nodes (12): Typed Backend API Client and Schemas (src/services/api.ts, src/types/api.ts), Frontend UI and Chemistry Viewer Components (src/components/), 3D Three.js Drug Network and V2000 Molblock Renderer (src/network/), Frontend Route Pages (src/pages/), Frontend Shared Network and Variant State (src/state/), Frontend Design Tokens and Stylesheets (src/styles/), NexusDDI Frontend Workspace (React + TypeScript + Vite), RDKit 2D/3D Chemistry Profiling (utils/chemistry_profile.py) (+4 more)

### Community 64 - "Dataset Building and SMILES Fetch"
Cohesion: 0.24
Nodes (5): fetch_smiles(), main(), stitch_to_cid(), cold_start_split(), sample_negatives()

### Community 65 - "Phase 2 Loss and AUROC Curves"
Cohesion: 0.40
Nodes (10): BioSNAP Cold Validation AUROC Metric, BioSNAP Dataset, CUDA AMP Training Configuration (device=cuda, amp=True), Phase 2 Training Loss and BioSNAP Cold Validation AUROC Curves (Variants A, B, C), Loss (BCE + Weighted Severity), Phase 2 Training Loss Panel, Phase 2 BioSNAP Cold Validation AUROC Panel, Variant A (36 Epochs, best_epoch=26) (+2 more)

### Community 66 - "Epoch vs Loss Convergence Plot"
Cohesion: 0.35
Nodes (13): Cold-Start AUROC Trajectory (Bottom Panel), Best Checkpoint (Epoch 7), Best Val AUROC = 0.8337 @ epoch 7, Training Epoch Range (Epochs 1-27), NEXUSDDI Training Convergence and Cold-Start AUROC Chart (epoch_vs_loss.png), NEXUSDDI Training Convergence — Loss Components & Best Checkpoint (Top Panel), Post-Epoch-7 Validation Saturation and Generalization Gap, Test Cold AUROC (+5 more)

### Community 67 - "Phase 2 Training Helper Core"
Cohesion: 0.23
Nodes (10): _pair_extra(), train_variant(), decode_eval_pairset(), encode_all(), eval_block(), predict_all(), _full_binary_metrics(), best_f1_threshold() (+2 more)

### Community 68 - "Scene Layout Unit Tests"
Cohesion: 0.20
Nodes (9): distance(), link, mean(), model, place(), resting, twoHubs(), views (+1 more)

### Community 69 - "Phase 2 Annotated Loss Curves"
Cohesion: 0.38
Nodes (12): BCE-Driven Convergence vs. Severity-Weighted Plateau Trend, BCE Loss Component (a: BCE, b: BCE, c: BCE), Phase 2 GPU Annotated Loss Curves Figure, Loss Components (BCE & Severity-Weighted) Plot, Phase 2 GPU Training Run, Severity-Weighted (Sev) Loss Component (a: Sev, b: Sev, c: Sev), Total Loss Metric, Epoch vs. Total Loss (Phase 2 GPU) Plot (+4 more)

### Community 70 - "Phase 2 CPU Smoke Curves"
Cohesion: 0.40
Nodes (9): Training Loss (BCE + Weighted Severity), BioSNAP Cold Validation AUROC, Phase 2 CPU Smoke Loss & Cold AUROC Chart, Phase 2 BioSNAP Cold Validation AUROC Subplot, CPU Smoke Runtime Settings (device=cpu, amp=False, best_epoch=1), Phase 2 Training Loss Subplot, Variant A (Blue Series), Variant B (Orange Series) (+1 more)

### Community 71 - "Network Stage Labels"
Cohesion: 0.24
Nodes (8): Box, captionText(), Label, labelsFor(), StageLabelsProps, Caption, Focus, Stage

### Community 72 - "Modality Grad x Input Chart"
Cohesion: 0.58
Nodes (8): XAI Modality Attribution (Grad x Input Proxy) Chart, Mean |Grad x Input| Attribution Metric, chem_rdkit_feat Modality, kg_embed_h_kg Modality, mol_graph_h_s Modality, Variant a, Variant b, Variant c

### Community 73 - "Phase 2 Evaluation Encoding"
Cohesion: 0.31
Nodes (5): encode_all_drugs(), load_ablation_data(), _logger(), pair_extra_tensor(), predict_pairs()

### Community 74 - "Favicon Brand Mark"
Cohesion: 0.32
Nodes (8): Frontend Browser Favicon Purpose, Centered Inner Circle (cx=16, cy=16, r=6), Pointy-Top Hexagon Outer Path (stroke-width 3.8, round linejoin), Lime Green Stroke Color (#b9d62f), Hexagonal Ring and Core Motif, Favicon SVG Brand Mark (32x32 viewBox), Teal Center Fill Color (#00a492), White Interior Fill Color (#ffffff)

### Community 75 - "Repository README Overview"
Cohesion: 0.43
Nodes (6): Biology RGCN Encoder (models/rgcn_encoder.py), BioSNAP Drug-Target Knowledge Graph (4,293 nodes, 37,380 edges), BioSNAP Data Pipeline (utils/download_data.py, utils/build_dataset.py, utils/rdkit_parser.py, utils/resolve_names.py, utils/data_loader.py), Molecule GAT Encoder (models/gat_encoder.py), NexusDDI (Multi-modal Polypharmacy Risk Forecasting Prototype), Symmetric Tri-Head Pair Decoder (models/pair_decoder.py)

### Community 76 - "External DDI CSV Converter"
Cohesion: 0.48
Nodes (4): build_external_csv(), canonicalize_map(), main(), pair_key()

### Community 77 - "Study Guide Cross-DB Audits"
Cohesion: 0.33
Nodes (6): Platt and Temperature Scaling Calibration Audit, External Blind DDI Evaluation Table (337,333 pairs), Cross-Source Distribution Shift and Domain Classifier Audit, Cold-Start Evaluation (evaluate.py, run_5seed_cold.py), 209-Feature Logistic Regression Baseline (baselines/lr_baseline.py), Training and Checkpointing Loop (train.py)

### Community 78 - "Frontend Lint Rules"
Cohesion: 0.33
Nodes (5): plugins, rules, react/only-export-components, react/rules-of-hooks, $schema

### Community 79 - "Frontend HTML Entrypoint"
Cohesion: 0.50
Nodes (5): Favicon (/favicon.svg), Frontend HTML Entrypoint (index.html), Application Bootstrap Script (/src/main.tsx), NexusDDI Document Title, Root Mount Element (#root)

### Community 80 - "Cheminformatics Dependencies"
Cohesion: 0.50
Nodes (4): chembl-webresource-client>=0.10.9, Cheminformatics and Bio-API Stack, pubchempy>=1.0.4, rdkit>=2023.9

### Community 81 - "API Serving Dependencies"
Cohesion: 0.50
Nodes (4): fastapi>=0.110, pydantic>=2.5, API Serving Stack, uvicorn[standard]>=0.29

### Community 82 - "Dashboard Visualization Dependencies"
Cohesion: 0.50
Nodes (4): matplotlib>=3.8, plotly>=5.20, streamlit>=1.33, Dashboard and Visualization Stack

### Community 85 - "PyTorch Geometric Stack"
Cohesion: 1.00
Nodes (3): Core ML and Graph Learning Stack, torch-geometric>=2.5, torch>=2.2

## Ambiguous Edges - Review These
- `Training Epoch Range (Epochs 1-27)` → `0.05 * Train Sev (inferred residual)`  [AMBIGUOUS]
  results/sir_review_suite/epoch_vs_loss.png · relation: references
- `LR cold baseline` → `Mid-Tier Blue Entry with Widest CI (Row 11: ~0.720 AUROC, ~0.715 AUPRC)`  [AMBIGUOUS]
  results/sir_review_suite/forest_plot.png · relation: semantically_similar_to

## Knowledge Gaps
- **57 isolated node(s):** `Stanford BioSNAP Raw Data`, `smiles_map.json (645 STITCH IDs to SMILES)`, `pairs.pt (DDI Pairs and Cold-Start Split)`, `Absent PPI Layer Gap`, `Uncommitted Data and Checkpoints` (+52 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 464 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Five-Stage Data and Model Pipeline` connect `BioSNAP Pipeline and Artifacts` to `Evaluation and Threshold Search`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **What connects `Stanford BioSNAP Raw Data`, `smiles_map.json (645 STITCH IDs to SMILES)`, `pairs.pt (DDI Pairs and Cold-Start Split)` to the rest of the system?**
  _57 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Workspace API Routes and Serving` be split into smaller, more focused modules?**
  _Cohesion score 0.051893408134642355 - nodes in this community are weakly interconnected._
- **Why does `Report File Drift Gap` connect `BioSNAP Pipeline and Artifacts` to `Study Guide Cross-DB Audits`?**
  _High betweenness centrality (0.018) - this node is a cross-community bridge._
- **Should `Baseline and Analysis Plotting` be split into smaller, more focused modules?**
  _Cohesion score 0.06935908691834942 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Training Epoch Range (Epochs 1-27)` and `0.05 * Train Sev (inferred residual)`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `LR cold baseline` and `Mid-Tier Blue Entry with Widest CI (Row 11: ~0.720 AUROC, ~0.715 AUPRC)`?**
  _Edge tagged AMBIGUOUS (relation: semantically_similar_to) - confidence is low._