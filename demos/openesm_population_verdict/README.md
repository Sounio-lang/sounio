# Multi-Patient `OpenESM` Psychiatric Cohort Verdict (`Studies 1313 / 1414`)

Breaks the `n = 1` limitation of Kossakowski (2017) (`Studies 909/1010`) using three multi-patient EMA cohorts (`geschwind` `U=128/126 active`, `fisher` `U=40`, `kuczynski` `U=431/428 active`; `599` total fixture units).

- `PREREGISTRATION_2027-01-01.md` + `protocol.sha256` — frozen before running the new evaluator; explicitly discloses prior Forman-Ricci exposure from `examples/hyperbolic_semantic_networks/openesm_stouffer.sio`.
- `VERDICT_RECEIPT_2027-01-01.md` — full measured results separating Tier 1 confirmatory Forman-Ricci replication from Tier 2 unseen blind Ollivier-Ricci (`H2a`) and weighted Gromov 4-point `delta` (`H2b`) tests.
- `openesm_population_core.sio` — concatenated after each `examples/hyperbolic_semantic_networks/openesm_<cohort>_data.sio`.
- `openesm_population_stouffer.sio` — computes 3-cohort Stouffer Z and writes signed V4 records `study1313_openesm_disc.evd` and `study1414_openesm_heldout.evd`.
- `year2_grand_federation_router.sio` — blind 14-cohort / 6-domain federation auditor over 16 signed V4 `.evd` records with zero hardcoded study IDs and fail-closed `tampered_sem.evd` rejection.
- `gates/` — two `# G1 SCG` compile-time epistemic safety gates (`openesm_within_subject_centered_gate.sio`, `openesm_excluded_min_obs_imputed_gate.sio`).
- Oracle twin: `tests/oracles/openesm_population_verdict_twin.cpp`.
- CI gate: `bash scripts/ci/year2_cross_lingual_openesm_verdict_gate.sh --require-4way`.
