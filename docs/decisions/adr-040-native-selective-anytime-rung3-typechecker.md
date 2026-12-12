<!-- docs:meta
topic_id: repo.docs.decisions.adr-040-native-selective-anytime-rung3-typechecker
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: adr040_native_epistemic_and_64k_trial_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-040-native-selective-anytime-rung3-typechecker
-->

# ADR-040: Native Compiler Enforcement (`EPI40`) for Selective Inference (`E361..E364`), Stopping Times (`E371`), Rung-3 Abduction (`E372..E373`), and Numerical Sources (`E374`)

- **Status:** **Accepted — Native Madaros Frontend Enforcement & Multi-GPU Verified** (2026-12-12)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Enforces:**
  - `ADR-032` (Noise-symbol abstract domain `(*c).ns_table` `ns_union` / `ns_disjoint`)
  - `ADR-034` (`fuse_seq` and `fuse_joint*` GLS fusion)
  - `ADR-037` (`SC_rev` `counterfactual` blocks)
  - `ADR-038` (`E361..E364` selective inference & column-space sufficiency)
  - `ADR-039` (`E371..E374` Ville stopping times, Rung-3 abduction, & numerical discretization sources)

---

## 1. Overview

`ADR-038` and `ADR-039` proved the mathematical soundness of selective epistemic inference (`α`), post-selection column-space sufficiency (`α × γ`), adaptive stopping-time supermartingales (`δ`), Pearl Rung-3 causal abduction (`ε`), and correlated numerical solver sources (`ζ`) in Lean 4 and C++23 oracles. `ADR-040` promotes all eight safety boundaries (`E361..E364`, `E371..E374`) into **live native type-checker passes inside `self-hosted/check/check.sio` (`EPI40`)**, backed by pure-Sounio typed surfaces in `stdlib/epistemic/selective_fusion.sio` and a 65,536-patient cross-silicon clinical trial (`benchmarks/gpu/adr040_64k_selective_ville_rung3_trial.sio`).

## 2. Compiler Rules Enforced Before Codegen (`self-hosted/check/check.sio`)

- **`E361`** (`post-selection unconditioned fusion over a source consulted by branch selection`): Tracks both active conditional predicates (`if c { ... }`) and escaped selection provenance (`let y = if x.value > cut { x } else { ... }`) over `(*c).ns_table`. Refuses `fuse_seq` / `fuse_joint*` when any operand overlaps the selection source mask unless explicitly conditioned (`selective_fuse_polyhedral`) or certified contrast-orthogonal (`contrast_orthogonal`).
- **`E362`** (`drop_selection cannot sever shared calibrator or batch source overlap`): Refuses `drop_selection(target, screened_by)` unless `ns_disjoint((*c).ns_table, target, screened_by)` holds statically.
- **`E363`** (`nonlinear or opaque selection predicate cannot discharge polyhedral conditioning`): Refuses `selective_fuse_polyhedral` when selection provenance includes sourced multiplication/division or opaque nonlinear function calls.
- **`E364`** (`sequential scalar fusion reduction omits global BLUE weights outside column space`): Refuses `certify_blue_sufficient` on correlated nested `fuse_seq` reductions (`EPI40_F_SEQ_NONLAM`), while accepting `fuse_joint*` whose column space contains the global GLS weights.
- **`E371`** (`fixed-horizon epistemic confidence crosses adaptive stopping boundary`): Refuses `fixed_horizon_ci(est, z)` when `est` overlaps an adaptive `while` / `break` stopping predicate over `(*c).ns_table`; lifted cleanly via `anytime_ville_cs`.
- **`E372`** (`confounded observational estimate used as causal intervention outside counterfactual`): Refuses `intervene_do` on an `observe_confounded` value outside `counterfactual`.
- **`E373`** (`non-modular structural abduction shares confounder with intervened policy`): Refuses `abduct_intervene(state, policy, mech)` unless `ns_disjoint((*c).ns_table, policy, mech)` holds.
- **`E374`** (`trajectory fusion strips correlated numerical discretization epistemic source`): Refuses `fuse_trajectory_iid` on any operand tagged by `numerical_source`; requires `fuse_trajectory_numerical` preserving the `+1`-correlated discretization covariance floor.

## 3. Verification Artifacts

- **Native Type Checker & Error Catalog:** `self-hosted/check/check.sio` (`EPI40` pass + `print_error_{message,help,note}_epi40`), `docs/llm-guide/error-catalog.md`.
- **Stdlib Typed Surface:** `stdlib/epistemic/selective_fusion.sio`.
- **8 Pre-Codegen `compile-fail` Witnesses:** `tests/compile-fail/adr040_e36{1,2,3,4}_*.sio`, `tests/compile-fail/adr040_e37{1,2,3,4}_*.sio`.
- **Positive Native Witness & 65,536-Patient Cross-Silicon Benchmark:** `tests/run-pass/adr040_native_selective_anytime_rung3.sio`, `benchmarks/gpu/adr040_64k_selective_ville_rung3_trial.sio`.
- **CI Gate:** `scripts/ci/adr040_native_epistemic_and_64k_trial_gate.sh`.
