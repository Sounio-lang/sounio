# Architecture Snapshot

## Repository Map

195 modules, 16793 symbols, grouped by area. Every module is in `facts.jsonl`, or query_facts(kind="module").

| Area | Modules | Symbols | Languages |
|------|---------|---------|-----------|
| `scripts` | 36 | 6491 | c, cpp, python, swift, typescript |
| `tests` | 30 | 2934 | c, cpp, rust |
| `tools` | 21 | 1993 | cpp, python, rust, typescript |
| `website` | 18 | 1262 | typescript |
| `bootstrap` | 5 | 1162 | c, cpp |
| `docs` | 25 | 838 | cpp, python |
| `ecosystem` | 9 | 522 | python, rust, typescript |
| `demos` | 3 | 385 | cpp |
| `site-next` | 11 | 318 | cpp, swift, typescript |
| `benchmarks` | 10 | 215 | cpp, python |
| `artifacts` | 6 | 189 | c, python |
| `stdlib` | 3 | 144 | cpp |
| `examples` | 5 | 126 | python |
| `experiments` | 2 | 51 | python |
| `hardware` | 2 | 44 | c, cpp |
| `runtime` | 1 | 44 | cpp |
| `interop` | 1 | 21 | c |
| `self-hosted` | 3 | 19 | c, cpp |
| `.` | 1 | 13 | python |
| `datasets` | 1 | 12 | python |
| `skills` | 1 | 7 | python |
| `demo` | 1 | 3 | python |

Largest modules:
- `scripts/research` — 3852 symbols (c)
- `tests/reference` — 1153 symbols (cpp)
- `bootstrap/model` — 1005 symbols (cpp)
- `scripts/dev` — 623 symbols (cpp)
- `docs/research` — 612 symbols (python)
- `website/src/lib` — 571 symbols (typescript)
- `tests/oracles/sass` — 492 symbols (cpp)
- `tools/science_boundary` — 480 symbols (python)
- `scripts/ci` — 475 symbols (cpp)
- `website/scripts` — 473 symbols (typescript)
- `tools/pireus` — 450 symbols (cpp)
- `scripts/omega` — 290 symbols (python)
- `demos/aris_bdq/ref` — 257 symbols (cpp)
- `ecosystem/sounio-py/python/sounio` — 227 symbols (python)
- `tools/pireus/continuity/ops` — 209 symbols (python)
- `scripts/docs` — 204 symbols (typescript)
- `tools/pireus/continuity/runtime` — 177 symbols (python)
- `tests/oracles/kir0` — 175 symbols (cpp)
- `scripts/gpu` — 169 symbols (c)
- `tests/oracles/gfx1201` — 168 symbols (cpp)

## Extraction Quality

- Files parsed: **4612** / 24235 seen (100 file(s) + 10 directory tree(s) skipped by ignore globs)
- Parse errors: 0

## Architecture Pattern

_No specific architecture pattern detected._

## Entry Points

61 handlers, 15 shown:
- **handler**: `artifacts/omega/souc-bin/runtime/native.__sounio_chiuratto_http_server_start_impl` (artifacts/omega/souc-bin/runtime/native/chiuratto_ffi.c)
- **handler**: `artifacts/omega/souc-bin/runtime/native.__sounio_chiuratto_http_server_stop_impl` (artifacts/omega/souc-bin/runtime/native/chiuratto_ffi.c)
- **handler**: `bootstrap/model.fpe_handler` (bootstrap/model/x86vm_diff_cpu.cpp)
- **handler**: `bootstrap/model.fuzz_sig_handler` (bootstrap/model/x86dec_fuzz_cpu.cpp)
- **handler**: `bootstrap/model.install_handlers` (bootstrap/model/aarch64_phys_fuzz.cpp)
- **handler**: `bootstrap/model.sig_handler` (bootstrap/model/aarch64_phys_fuzz.cpp)
- **handler**: `bootstrap/model.step_signal_handler` (bootstrap/model/tmr_fault_inject.cpp)
- **handler**: `bootstrap/model.straddle_sig_handler` (bootstrap/model/tmr_burst_straddle_cpu.cpp)
- **handler**: `bootstrap/model.tf_kernel_sig_handler` (bootstrap/model/tmr_burst_straddle_cpu.cpp)
- **handler**: `bootstrap/model.trap_handler` (bootstrap/model/aarch64_diff_cpu.cpp)
- **handler**: `demos/aris_bdq/ref.observe` (demos/aris_bdq/ref/bdq.cpp)
- **handler**: `ecosystem/sounio-py/python/sounio/dashboard.serve_dashboard` (ecosystem/sounio-py/python/sounio/dashboard.py)
- **handler**: `scripts/dev/registry_serve.main` (scripts/dev/registry_serve.py)
- **handler**: `scripts/docs.preservedProvenance` (scripts/docs/governance_registry.mjs)
- **handler**: `scripts/research/g2_zd_fibers_contract.check_G6_incidence_preserved` (scripts/research/g2_zd_fibers_contract.py)
- … and 46 more (query_facts(kind="route") for all)
- **main**: `artifacts/gpu/knowledge_vecmat_evidence_audit/slurm_runtime_probe.main` (artifacts/gpu/knowledge_vecmat_evidence_audit/slurm_runtime_probe/slurm_runtime_runner.c)
- **main**: `artifacts/ontology-frontiers/multi-ontology/gen_chebi_data.main` (artifacts/ontology-frontiers/multi-ontology/gen_chebi_data.py)
- **main**: `artifacts/ontology-frontiers/multi-ontology/gen_cross_ns_probe.main` (artifacts/ontology-frontiers/multi-ontology/gen_cross_ns_probe.py)
- **main**: `artifacts/ontology-frontiers/multi-ontology/gen_multi_data.main` (artifacts/ontology-frontiers/multi-ontology/gen_multi_data.py)
- **main**: `artifacts/ontology-frontiers/multi-ontology/gen_open_fillers_data.main` (artifacts/ontology-frontiers/multi-ontology/gen_open_fillers_data.py)
- **main**: `artifacts/ontology-frontiers/real-data/extract_tbox.main` (artifacts/ontology-frontiers/real-data/extract_tbox.py)
- **main**: `artifacts/ontology-frontiers/real-data/gen_sounio_data.main` (artifacts/ontology-frontiers/real-data/gen_sounio_data.py)
- **main**: `artifacts/ontology-frontiers/real-data/lexical_match.main` (artifacts/ontology-frontiers/real-data/lexical_match.py)
- **main**: `artifacts/ontology-frontiers/real-data/scale/gen_elplus_data.main` (artifacts/ontology-frontiers/real-data/scale/gen_elplus_data.py)
- **main**: `artifacts/ontology-frontiers/real-data/scale/gen_full_data.main` (artifacts/ontology-frontiers/real-data/scale/gen_full_data.py)
- **main**: `artifacts/ontology-frontiers/real-data/scale/gen_go_full_data.main` (artifacts/ontology-frontiers/real-data/scale/gen_go_full_data.py)
- **main**: `artifacts/ontology-frontiers/real-data/scale/gen_probes.main` (artifacts/ontology-frontiers/real-data/scale/gen_probes.py)
- **main**: `benchmarks/chemistry/audit_provenance.main` (benchmarks/chemistry/audit_provenance.py)
- **main**: `benchmarks/chemistry/cpp.main` (benchmarks/chemistry/cpp/gri30_h2_band_crosscheck.cpp)
- **main**: `benchmarks/chemistry/flame1d_cantera.main` (benchmarks/chemistry/flame1d_cantera.py)
- **main**: `benchmarks/chemistry/flame1d_replica.main` (benchmarks/chemistry/flame1d_replica.py)
- **main**: `benchmarks/chemistry/gri30_full_cantera_parity.main` (benchmarks/chemistry/gri30_full_cantera_parity.py)
- **main**: `benchmarks/chemistry/gri30_full_cantera_uq_reference.main` (benchmarks/chemistry/gri30_full_cantera_uq_reference.py)
- **main**: `benchmarks/chemistry/gri30_full_python_replica.main` (benchmarks/chemistry/gri30_full_python_replica.py)
- **main**: `benchmarks/chemistry/gri30_h2_adiabatic_cantera.main` (benchmarks/chemistry/gri30_h2_adiabatic_cantera.py)
- **main**: `benchmarks/chemistry/gri30_h2_adiabatic_replica.main` (benchmarks/chemistry/gri30_h2_adiabatic_replica.py)
- **main**: `benchmarks/chemistry/gri30_h2_cantera_parity.main` (benchmarks/chemistry/gri30_h2_cantera_parity.py)
- **main**: `benchmarks/chemistry/gri30_h2_python_replica.main` (benchmarks/chemistry/gri30_h2_python_replica.py)
- **main**: `benchmarks/chemistry/rep_1atm.main` (benchmarks/chemistry/rep_1atm.py)
- **main**: `benchmarks/chemistry/rep_adiabatic_bug.main` (benchmarks/chemistry/rep_adiabatic_bug.py)
- **main**: `benchmarks/chemistry/rep_floor_spread.main` (benchmarks/chemistry/rep_floor_spread.py)
- **main**: `benchmarks/chemistry/rep_prodfix.main` (benchmarks/chemistry/rep_prodfix.py)
- **main**: `benchmarks/chemistry/rep_resolution.main` (benchmarks/chemistry/rep_resolution.py)
- **main**: `benchmarks/chemistry/rep_stagnation.main` (benchmarks/chemistry/rep_stagnation.py)
- **main**: `benchmarks/chemistry/rep_tolerance.main` (benchmarks/chemistry/rep_tolerance.py)
- **main**: `benchmarks/chemistry/rep_traj_bug.main` (benchmarks/chemistry/rep_traj_bug.py)
- **main**: `benchmarks/comparison/linalg/python_bench.main` (benchmarks/comparison/linalg/python_bench.py)
- **main**: `benchmarks/comparison/ode/python_bench.main` (benchmarks/comparison/ode/python_bench.py)
- **main**: `benchmarks/comparison/uncertainty/python_bench.main` (benchmarks/comparison/uncertainty/python_bench.py)
- **main**: `benchmarks/multipl_e/eval_sounio.main` (benchmarks/multipl_e/eval_sounio.py)
- **main**: `benchmarks/multipl_e/humaneval_to_sounio.main` (benchmarks/multipl_e/humaneval_to_sounio.py)
- **main**: `bootstrap.main` (bootstrap/stage0.c)
- **main**: `bootstrap/model.main` (bootstrap/model/aarch64_diff_cpu.cpp)
- **main**: `bootstrap/roots/a.main` (bootstrap/roots/a/seed_a_ref.cpp)
- **main**: `bootstrap/roots/b.main` (bootstrap/roots/b/seed_b_ref.cpp)
- **main**: `bootstrap/roots/c.main` (bootstrap/roots/c/seed_c_ref.cpp)
- **main**: `datasets/sounio-ai-bracketing/probe_bracketing.main` (datasets/sounio-ai-bracketing/probe_bracketing.py)
- **main**: `datasets/sounio-ai-bracketing/rescore_bracketing.main` (datasets/sounio-ai-bracketing/rescore_bracketing.py)
- **main**: `demos/aris_bdq/ref.main` (demos/aris_bdq/ref/bdq.cpp)
- **main**: `demos/hydrogen/tools.main` (demos/hydrogen/tools/mh7_ceiling_crosscheck.cpp)
- **main**: `demos/hydrogen/tools/render_site_figures.main` (demos/hydrogen/tools/render_site_figures.py)
- **main**: `demos/quantum/tools.main` (demos/quantum/tools/device_run.cpp)
- **main**: `docs/audit/ADR_024_025_ORACLES_2026-10-28.main` (docs/audit/ADR_024_025_ORACLES_2026-10-28/adr024_epsilon.cpp)
- **main**: `docs/audit/EPISTEMIC_MERGE_2026-10-24.main` (docs/audit/EPISTEMIC_MERGE_2026-10-24/peelle.cpp)
- **main**: `docs/audit/EPISTEMIC_MERGE_PDG_2026-10-24.main` (docs/audit/EPISTEMIC_MERGE_PDG_2026-10-24/audit.cpp)
- **main**: `docs/audit/MADAROS_MEMORY_FOOTPRINT_2026-10-22.main` (docs/audit/MADAROS_MEMORY_FOOTPRINT_2026-10-22/bsscensus.cpp)
- **main**: `docs/audit/repro/eisa_origin/oracle.main` (docs/audit/repro/eisa_origin/oracle.py)
- **main**: `docs/audit/repro/let_place_source_alias_sweep.main` (docs/audit/repro/let_place_source_alias_sweep.py)
- **main**: `docs/evidence/bytewidth-active-20261102.main` (docs/evidence/bytewidth-active-20261102/oracle.cpp)
- **main**: `docs/evidence/ci-latency-20261102.main` (docs/evidence/ci-latency-20261102/timings.cpp)
- **main**: `docs/evidence/memory-contract-20261102.main` (docs/evidence/memory-contract-20261102/check.cpp)
- **main**: `docs/evidence/stdlib-SIO-165/ci_repair_20261025.main` (docs/evidence/stdlib-SIO-165/ci_repair_20261025/special_bits.cpp)
- **main**: `docs/evidence/stdlib-SIO-165/ci_repair_20261025/tuple_probe.main` (docs/evidence/stdlib-SIO-165/ci_repair_20261025/tuple_probe/reference.cpp)
- **main**: `docs/evidence/stdlib-SIO-170.main` (docs/evidence/stdlib-SIO-170/resource_report.cpp)
- **main**: `docs/evidence/stdlib-SIO-174/probe02.main` (docs/evidence/stdlib-SIO-174/probe02/reference.cpp)
- **main**: `docs/evidence/stdlib-SIO-174/probe03.main` (docs/evidence/stdlib-SIO-174/probe03/reference.cpp)
- **main**: `docs/evidence/stdlib-SIO-174/probe04.main` (docs/evidence/stdlib-SIO-174/probe04/reference.cpp)
- **main**: `docs/evidence/stdlib-SIO-174/time_diag11.main` (docs/evidence/stdlib-SIO-174/time_diag11/plan.cpp)
- **main**: `docs/evidence/stdlib-inference-document-2026-10-23/qualification/final02-pilot/tools.main` (docs/evidence/stdlib-inference-document-2026-10-23/qualification/final02-pilot/tools/pilot_resource_report.cpp)
- **main**: `docs/papers/main/scripts/bateman_convergence.main` (docs/papers/main/scripts/bateman_convergence.py)
- **main**: `docs/papers/main/scripts/check_references.main` (docs/papers/main/scripts/check_references.py)
- **main**: `docs/plans/artifacts/bars-20261020-v3.main` (docs/plans/artifacts/bars-20261020-v3/checker.cpp)
- **main**: `docs/plans/artifacts/bars-20261020-v5.main` (docs/plans/artifacts/bars-20261020-v5/checker.cpp)
- **main**: `docs/plans/artifacts/offload-20261020.main` (docs/plans/artifacts/offload-20261020/audit.cpp)
- **main**: `docs/plans/artifacts/source59-20261020.main` (docs/plans/artifacts/source59-20261020/source59-removal-audit.cpp)
- **main**: `docs/research/multiseed_lstm_init.main` (docs/research/multiseed_lstm_init.py)
- **main**: `docs/research/multiseed_resmlp.main` (docs/research/multiseed_resmlp.py)
- **main**: `docs/training/finetune/lora_finetune.main` (docs/training/finetune/lora_finetune.py)
- **main**: `docs/training/finetune/validate_lora_assets.main` (docs/training/finetune/validate_lora_assets.py)
- **main**: `ecosystem/demo.main` (ecosystem/demo.py)
- **main**: `ecosystem/examples/complete_demo.main` (ecosystem/examples/complete_demo.py)
- **main**: `examples/erdos/drup_to_lrat_rup.main` (examples/erdos/drup_to_lrat_rup.py)
- **main**: `examples/kernel_session_smoke.main` (examples/kernel_session_smoke.py)
- **main**: `examples/kmc/analysis/blind_evaluate.main` (examples/kmc/analysis/blind_evaluate.py)
- **main**: `examples/kmc/analysis/detectability_estimate.main` (examples/kmc/analysis/detectability_estimate.py)
- **main**: `examples/kmc/analysis/excluded_volume_correction.main` (examples/kmc/analysis/excluded_volume_correction.py)
- **main**: `examples/kmc/analysis/growth_scout_aggregate.main` (examples/kmc/analysis/growth_scout_aggregate.py)
- **main**: `examples/kmc/analysis/hot_atom_aggregate.main` (examples/kmc/analysis/hot_atom_aggregate.py)
- **main**: `examples/kmc/analysis/hot_atom_inverse.main` (examples/kmc/analysis/hot_atom_inverse.py)
- **main**: `examples/kmc/analysis/pd100_calibration_aggregate.main` (examples/kmc/analysis/pd100_calibration_aggregate.py)
- **main**: `examples/kmc/analysis/production_aggregate.main` (examples/kmc/analysis/production_aggregate.py)
- **main**: `examples/kmc/analysis/spot_prediction_card.main` (examples/kmc/analysis/spot_prediction_card.py)
- **main**: `examples/kmc/analysis/uptake_aggregate.main` (examples/kmc/analysis/uptake_aggregate.py)
- **main**: `examples/kmc/analysis/verify_kawasaki_mapping.main` (examples/kmc/analysis/verify_kawasaki_mapping.py)
- **main**: `examples/visual/export_svg.main` (examples/visual/export_svg.py)
- **main**: `experiments/cross_domain_fano_profile.main` (experiments/cross_domain_fano_profile.py)
- **main**: `experiments/non_assoc_connectomics/abide_fetch.main` (experiments/non_assoc_connectomics/abide_fetch.py)
- **main**: `experiments/non_assoc_connectomics/analysis.main` (experiments/non_assoc_connectomics/analysis.py)
- **main**: `experiments/non_assoc_connectomics/analysis_phase2.main` (experiments/non_assoc_connectomics/analysis_phase2.py)
- **main**: `experiments/non_assoc_connectomics/fano_taxonomy.main` (experiments/non_assoc_connectomics/fano_taxonomy.py)
- **main**: `experiments/non_assoc_connectomics/preprocess_zd_supports.main` (experiments/non_assoc_connectomics/preprocess_zd_supports.py)
- **main**: `hardware/fpga/u250_catastrophe_scan.main` (hardware/fpga/u250_catastrophe_scan/host.cpp)
- **main**: `hardware/fpga/u250_catastrophe_scan/cpu_baseline.main` (hardware/fpga/u250_catastrophe_scan/cpu_baseline/san_scan_cpu_baseline.c)
- **main**: `scripts/arrow_ext_check.main` (scripts/arrow_ext_check.py)
- **main**: `scripts/arrow_flight_check.main` (scripts/arrow_flight_check.py)
- **main**: `scripts/arrow_ipc_check.main` (scripts/arrow_ipc_check.py)
- **main**: `scripts/arrow_spec_check.main` (scripts/arrow_spec_check.py)
- **main**: `scripts/benchmarks/extract_mnist_subset.main` (scripts/benchmarks/extract_mnist_subset.py)
- **main**: `scripts/benchmarks/gum_h1_verify.main` (scripts/benchmarks/gum_h1_verify.py)
- **main**: `scripts/benchmarks/modal_gemm_bench.main` (scripts/benchmarks/modal_gemm_bench.py)
- **main**: `scripts/benchmarks/roofline_octonion_matmul.main` (scripts/benchmarks/roofline_octonion_matmul.py)
- **main**: `scripts/ci.main` (scripts/ci/arm64_macos_math_oracle.cpp)
- **main**: `scripts/ci/cayley_dickson_tower_oracle.main` (scripts/ci/cayley_dickson_tower_oracle.py)
- **main**: `scripts/ci/ci_watch_receipt.main` (scripts/ci/ci_watch_receipt.py)
- **main**: `scripts/ci/compute_sleep_coherence.main` (scripts/ci/compute_sleep_coherence.py)
- **main**: `scripts/ci/cultural_fidelity_gate.main` (scripts/ci/cultural_fidelity_gate.py)
- **main**: `scripts/ci/evaluate_ci_decision.main` (scripts/ci/evaluate_ci_decision.py)
- **main**: `scripts/ci/fixtures.main` (scripts/ci/fixtures/named_error_compiler.cpp)
- **main**: `scripts/ci/fixtures/sco_exact_integral_center.main` (scripts/ci/fixtures/sco_exact_integral_center/center_oracle.cpp)
- **main**: `scripts/ci/lean_proof_status_audit.main` (scripts/ci/lean_proof_status_audit.py)
- **main**: `scripts/ci/lib/builtin_id_coherence.main` (scripts/ci/lib/builtin_id_coherence.py)
- **main**: `scripts/ci/lib/keyword_newly_declared.main` (scripts/ci/lib/keyword_newly_declared.py)
- **main**: `scripts/ci/lib/reloc_capacity_coherence.main` (scripts/ci/lib/reloc_capacity_coherence.py)
- **main**: `scripts/ci/moonshot_a_phase_status_verify.main` (scripts/ci/moonshot_a_phase_status_verify.py)
- **main**: `scripts/ci/native_capacity_tiers_check.main` (scripts/ci/native_capacity_tiers_check.py)
- **main**: `scripts/ci/native_reloc_refusal_routes.main` (scripts/ci/native_reloc_refusal_routes.py)
- **main**: `scripts/ci/ontology_elplus_explanation_oracle.main` (scripts/ci/ontology_elplus_explanation_oracle.py)
- **main**: `scripts/ci/package_boundary_release_gate.main` (scripts/ci/package_boundary_release_gate.py)
- **main**: `scripts/ci/physical_extraction_canonical_cutover_approval_gate.main` (scripts/ci/physical_extraction_canonical_cutover_approval_gate.py)
- **main**: `scripts/ci/physical_extraction_canonical_cutover_execution_gate.main` (scripts/ci/physical_extraction_canonical_cutover_execution_gate.py)
- **main**: `scripts/ci/physical_extraction_canonical_production_gap_gate.main` (scripts/ci/physical_extraction_canonical_production_gap_gate.py)
- **main**: `scripts/ci/physical_extraction_canonical_production_mapping_decision_gate.main` (scripts/ci/physical_extraction_canonical_production_mapping_decision_gate.py)
- **main**: `scripts/ci/physical_extraction_canonical_production_repository_catalog_gate.main` (scripts/ci/physical_extraction_canonical_production_repository_catalog_gate.py)
- **main**: `scripts/ci/physical_extraction_inventory_gate.main` (scripts/ci/physical_extraction_inventory_gate.py)
- **main**: `scripts/ci/physical_extraction_materialization_gate.main` (scripts/ci/physical_extraction_materialization_gate.py)
- **main**: `scripts/ci/physical_extraction_source_removal_authorization_gate.main` (scripts/ci/physical_extraction_source_removal_authorization_gate.py)
- **main**: `scripts/ci/physical_extraction_source_removal_execution_gate.main` (scripts/ci/physical_extraction_source_removal_execution_gate.py)
- **main**: `scripts/ci/registry_attestation_spec_gate.main` (scripts/ci/registry_attestation_spec_gate.py)
- **main**: `scripts/ci/science_boundary_gate.main` (scripts/ci/science_boundary_gate.py)
- **main**: `scripts/ci/semantic_orc_swow16_kaxi_slurm_manifest_gate.main` (scripts/ci/semantic_orc_swow16_kaxi_slurm_manifest_gate.py)
- **main**: `scripts/ci/semantic_orc_swow16_kaxi_slurm_multisupport_manifest_gate.main` (scripts/ci/semantic_orc_swow16_kaxi_slurm_multisupport_manifest_gate.py)
- **main**: `scripts/ci/souc_build_lock_selftest.main` (scripts/ci/souc_build_lock_selftest.py)
- **main**: `scripts/ci/souc_lean_fallback_dispatch_gate.main` (scripts/ci/souc_lean_fallback_dispatch_gate.py)
- **main**: `scripts/clinical/data_synthetic/generate_realistic_cohort.main` (scripts/clinical/data_synthetic/generate_realistic_cohort.py)
- **main**: `scripts/clinical/validate_cohort.main` (scripts/clinical/validate_cohort.py)
- **main**: `scripts/dev.main` (scripts/dev/attribute_madaros_trace.cpp)
- **main**: `scripts/dev/batch_generate_sounio.main` (scripts/dev/batch_generate_sounio.py)
- **main**: `scripts/dev/beta_confidence_oracle.main` (scripts/dev/beta_confidence_oracle.py)
- **main**: `scripts/dev/build_sounio_ai_eval_prompts.main` (scripts/dev/build_sounio_ai_eval_prompts.py)
- **main**: `scripts/dev/build_sounio_ai_octonion_repair_dataset.main` (scripts/dev/build_sounio_ai_octonion_repair_dataset.py)
- **main**: `scripts/dev/build_sounio_ai_repair_dataset.main` (scripts/dev/build_sounio_ai_repair_dataset.py)
- **main**: `scripts/dev/build_sounio_ai_science_eval_slices.main` (scripts/dev/build_sounio_ai_science_eval_slices.py)
- **main**: `scripts/dev/build_sounio_ai_science_spine_prompts.main` (scripts/dev/build_sounio_ai_science_spine_prompts.py)
- **main**: `scripts/dev/build_sounio_ai_selector_distill_dataset.main` (scripts/dev/build_sounio_ai_selector_distill_dataset.py)
- **main**: `scripts/dev/build_sounio_ai_structure_hybrid_dataset.main` (scripts/dev/build_sounio_ai_structure_hybrid_dataset.py)
- **main**: `scripts/dev/ci_gate_leftover_class_pass2.main` (scripts/dev/ci_gate_leftover_class_pass2.py)
- **main**: `scripts/dev/ci_gate_workflow_reachability.main` (scripts/dev/ci_gate_workflow_reachability.py)
- **main**: `scripts/dev/claim_root_preflight.main` (scripts/dev/claim_root_preflight.py)
- **main**: `scripts/dev/e035_mod_blast_radius.main` (scripts/dev/e035_mod_blast_radius.py)
- **main**: `scripts/dev/effect_two_natures_census.main` (scripts/dev/effect_two_natures_census.py)
- **main**: `scripts/dev/export_hf_dataset.main` (scripts/dev/export_hf_dataset.py)
- **main**: `scripts/dev/gen_math_ffi_emitters.main` (scripts/dev/gen_math_ffi_emitters.py)
- **main**: `scripts/dev/gen_pow_tgamma_fixture.main` (scripts/dev/gen_pow_tgamma_fixture.py)
- **main**: `scripts/dev/gpu_knowledge_vec4_package_verify.main` (scripts/dev/gpu_knowledge_vec4_package_verify.py)
- **main**: `scripts/dev/gpu_knowledge_vec4_runtime_receipt_verify.main` (scripts/dev/gpu_knowledge_vec4_runtime_receipt_verify.py)
- **main**: `scripts/dev/gpu_knowledge_vecmat_completion_audit.main` (scripts/dev/gpu_knowledge_vecmat_completion_audit.py)
- **main**: `scripts/dev/local_generate_sounio.main` (scripts/dev/local_generate_sounio.py)
- **main**: `scripts/dev/lora_finetune.main` (scripts/dev/lora_finetune.py)
- **main**: `scripts/dev/madaros_v2_e1_enir_shadow_verify.main` (scripts/dev/madaros_v2_e1_enir_shadow_verify.py)
- **main**: `scripts/dev/madaros_v2_e2_enir_lowering_verify.main` (scripts/dev/madaros_v2_e2_enir_lowering_verify.py)
- **main**: `scripts/dev/madaros_v2_e2b_enir_cfg_verify.main` (scripts/dev/madaros_v2_e2b_enir_cfg_verify.py)
- **main**: `scripts/dev/madaros_v2_e2c_enir_fuel_blockargs_verify.main` (scripts/dev/madaros_v2_e2c_enir_fuel_blockargs_verify.py)
- **main**: `scripts/dev/madaros_v2_e2d_enir_rump_dd_verify.main` (scripts/dev/madaros_v2_e2d_enir_rump_dd_verify.py)
- **main**: `scripts/dev/madaros_v2_e2e_enir_qd128_verify.main` (scripts/dev/madaros_v2_e2e_enir_qd128_verify.py)
- **main**: `scripts/dev/madaros_v2_e2f_enir_rump_qd_verify.main` (scripts/dev/madaros_v2_e2f_enir_rump_qd_verify.py)
- **main**: `scripts/dev/madaros_v2_e2g_enir_fuel_control_frail_verify.main` (scripts/dev/madaros_v2_e2g_enir_fuel_control_frail_verify.py)
- **main**: `scripts/dev/madaros_v2_e2h_enir_memory_move_poison_verify.main` (scripts/dev/madaros_v2_e2h_enir_memory_move_poison_verify.py)
- **main**: `scripts/dev/madaros_v2_e3a_enir_mir_qd128_verify.main` (scripts/dev/madaros_v2_e3a_enir_mir_qd128_verify.py)
- **main**: `scripts/dev/madaros_v2_e3b_enir_mir_memory_verify.main` (scripts/dev/madaros_v2_e3b_enir_mir_memory_verify.py)
- **main**: `scripts/dev/madaros_v2_e3c_cfg_memory_ssa_verify.main` (scripts/dev/madaros_v2_e3c_cfg_memory_ssa_verify.py)
- **main**: `scripts/dev/madaros_v2_e3d_multipred_scalar_memory_ssa_verify.main` (scripts/dev/madaros_v2_e3d_multipred_scalar_memory_ssa_verify.py)
- **main**: `scripts/dev/profiling.main` (scripts/dev/profiling/rip_sampler.cpp)
- **main**: `scripts/dev/qd128_transcendental_accuracy_check.main` (scripts/dev/qd128_transcendental_accuracy_check.py)
- **main**: `scripts/dev/registry_serve.main` (scripts/dev/registry_serve.py)
- **main**: `scripts/dev/seven_fibers_measure.main` (scripts/dev/seven_fibers_measure.py)
- **main**: `scripts/dev/souc_build_lock.main` (scripts/dev/souc_build_lock.py)
- **main**: `scripts/dev/sounio-lint.main` (scripts/dev/sounio-lint.py)
- **main**: `scripts/dev/sounio_ai_eval.main` (scripts/dev/sounio_ai_eval.py)
- **main**: `scripts/dev/sounio_ai_eval_failures.main` (scripts/dev/sounio_ai_eval_failures.py)
- **main**: `scripts/dev/sounio_ai_eval_report.main` (scripts/dev/sounio_ai_eval_report.py)
- **main**: `scripts/dev/stdlib_type_census.main` (scripts/dev/stdlib_type_census.py)
- **main**: `scripts/dev/thesis_fo_arity_traverse_census.main` (scripts/dev/thesis_fo_arity_traverse_census.py)
- **main**: `scripts/dev/type_enum_denominator_measure.main` (scripts/dev/type_enu

---
*[Truncated in: Entry Points]*
## Routes

| Method | Path | File | Type |
|--------|------|------|------|
| GET | `/` | `ecosystem/sounio-py/python/sounio/dashboard.py` |  |
| GET | `/api/knowledge/<prov_id>` | `ecosystem/sounio-py/python/sounio/dashboard.py` |  |
| POST | `/api/pipeline/run` | `ecosystem/sounio-py/python/sounio/dashboard.py` |  |
| GET | `/api/pipeline/status` | `ecosystem/sounio-py/python/sounio/dashboard.py` |  |
| POST | `/auth/login` | `tools/registry/openapi.yaml` |  |
| POST | `/auth/register` | `tools/registry/openapi.yaml` |  |
| GET | `/auth/tokens` | `tools/registry/openapi.yaml` |  |
| POST | `/auth/tokens` | `tools/registry/openapi.yaml` |  |
| DELETE | `/auth/tokens/{token_id}` | `tools/registry/openapi.yaml` |  |
| GET | `/me` | `tools/registry/openapi.yaml` |  |
| GET | `/packages` | `tools/registry/openapi.yaml` |  |
| POST | `/packages` | `tools/registry/openapi.yaml` |  |
| PATCH | `/packages/{name}` | `tools/registry/openapi.yaml` |  |
| GET | `/packages/{name}` | `tools/registry/openapi.yaml` |  |
| DELETE | `/packages/{name}` | `tools/registry/openapi.yaml` |  |
| GET | `/packages/{name}/stats` | `tools/registry/openapi.yaml` |  |
| GET | `/packages/{name}/versions` | `tools/registry/openapi.yaml` |  |
| POST | `/packages/{name}/versions` | `tools/registry/openapi.yaml` |  |
| GET | `/packages/{name}/versions/{version}` | `tools/registry/openapi.yaml` |  |
| GET | `/packages/{name}/versions/{version}/download` | `tools/registry/openapi.yaml` |  |
| POST | `/packages/{name}/versions/{version}/unyank` | `tools/registry/openapi.yaml` |  |
| POST | `/packages/{name}/versions/{version}/yank` | `tools/registry/openapi.yaml` |  |
| GET | `/search` | `tools/registry/openapi.yaml` |  |
| GET | `/stats` | `tools/registry/openapi.yaml` |  |
| GET | `/users/{username}` | `tools/registry/openapi.yaml` |  |
| GET | `/users/{username}/packages` | `tools/registry/openapi.yaml` |  |

## Dependency Rules

- `.` -> `ecosystem/sounio-jupyter/sounio_kernel`
- `.` -> `ecosystem/sounio-py/python/sounio/integrations`
- `.` -> `scripts/lib`
- `.` -> `website/src/lib`
- `artifacts/ontology-frontiers` -> `artifacts/ontology-frontiers/real-data/scale`
- `artifacts/ontology-frontiers` -> `artifacts/ontology-frontiers/real-data`
- `ecosystem/examples` -> `ecosystem/sounio-py/python/sounio`
- `ecosystem/sounio-jupyter/sounio_kernel` -> `ecosystem/sounio-py/python/sounio`
- `ecosystem/sounio-py/python/sounio/integrations` -> `.`
- `ecosystem/sounio-py/python/sounio` -> `.`
- `ecosystem/sounio-py/src` -> `ecosystem/sounio-py/src`
- `ecosystem` -> `ecosystem/sounio-py/python/sounio/integrations`
- `ecosystem` -> `ecosystem/sounio-py/python/sounio`
- `scripts/research/ossm_168_dryrun` -> `.`
- `scripts/research` -> `scripts/research/r13`
- `scripts/research` -> `scripts/research`
- `scripts` -> `scripts/lib`
- `scripts` -> `tools/science_boundary`
- `site-next/swift/Sources/sitegen` -> `site-next/swift/Sources/Evidence`
- `site-next/web/src` -> `site-next/web/src/evidence`
- `site-next/web/src` -> `site-next/web/src`
- `stdlib/molecular/oracles` -> `stdlib/molecular/oracles`
- `tests/oracles/langmuir_h2_sii_lattice` -> `tests/oracles/langmuir_h2_sii_lattice`
- `tests/oracles/langmuir_h2_sii` -> `tests/oracles/langmuir_h2_sii`
- `tests/oracles/sass` -> `tests/oracles/sass`
- `tools/mcp/sounio_mcp` -> `.`
- `tools/mcp` -> `tools/mcp/sounio_mcp`
- `tools/odep-prover/src` -> `tools/odep-prover/src`
- `tools/pireus/continuity` -> `tools/pireus/continuity/runtime`
- `tools/pireus/continuity` -> `tools/pireus/continuity`
- `tools/pireus` -> `tools/pireus/continuity/runtime`
- `tools/pireus` -> `tools/pireus`
- `tools` -> `tools/sounio-llm`
- `website/src/components` -> `website/src/hooks`
- `website/src/components` -> `website/src/lib`
- `website/src` -> `scripts/docs`
- `website/src` -> `website/src/lib`
- `website` -> `scripts/docs`
- `website` -> `website/src/lib`

## Critical Modules

| Module | Fan-In | Fan-Out | Criticality |
|--------|--------|---------|-------------|
| `.` | 24 | 4 | high |
| `scripts/research/ossm_168_dryrun` | 0 | 16 | high |
| `ecosystem/sounio-py/python/sounio` | 9 | 3 | high |
| `tools/odep-prover/src` | 6 | 6 | high |
| `tests/oracles/sass` | 4 | 4 | medium |
| `ecosystem` | 0 | 7 | medium |
| `tools/pireus` | 3 | 4 | medium |
| `website/src/lib` | 7 | 0 | medium |
| `ecosystem/sounio-py/python/sounio/integrations` | 2 | 4 | medium |
| `ecosystem/sounio-py/src` | 3 | 3 | medium |

## Risk Zones

- **Cyclic dependency detected (2 modules)** (confidence: 100%): The following modules form a dependency cycle: ecosystem/sounio-py/python/sounio -> ecosystem/sounio-py/python/sounio/integrations -> ecosystem/sounio-py/python/sounio. This can cause initialization issues, make refactoring harder, and indicates tight coupling.
- **Cyclic dependency detected (3 modules)** (confidence: 100%): The following modules form a dependency cycle: site-next/web/src -> site-next/web/src/components -> site-next/web/src/pages -> site-next/web/src. This can cause initialization issues, make refactoring harder, and indicates tight coupling.
- **Cyclic dependency detected (2 modules)** (confidence: 100%): The following modules form a dependency cycle: website -> website/src/lib -> website. This can cause initialization issues, make refactoring harder, and indicates tight coupling.

---

*Generated at 2026-12-09T19:11:40Z in 6.821609231s. 54511 facts, 203 insights.*
