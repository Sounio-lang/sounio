<!-- docs:meta
topic_id: repo.docs.decisions.adr-040-native-selective-anytime-rung3-typechecker
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: adr040_native_epistemic_and_64k_trial_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-040-native-selective-anytime-rung3-typechecker
-->

# ADR-040: Native Compiler Enforcement (`EPI40`) for Interprocedural Event-Preserving Selective Inference (`E361..E365`), Stopping Times (`E371`), Rung-3 Abduction (`E372..E373`), and Numerical Sources (`E374`)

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

`ADR-038` and `ADR-039` proved the mathematical soundness of selective epistemic inference (`α`), post-selection column-space sufficiency (`α × γ`), adaptive stopping-time supermartingales (`δ`), Pearl Rung-3 causal abduction (`ε`), and correlated numerical solver sources (`ζ`) in Lean 4 and C++23 oracles. `ADR-040` promotes all nine safety boundaries (`E361..E365`, `E371..E374`) into **live native type-checker passes inside `self-hosted/check/check.sio` (`EPI40`)**, backed by module-persistent interprocedural function selection summaries (`EPI40_FN_SUMMARY`), event-class discrimination (`SymmetricAncillaryContrast` vs `AsymmetricLocationThreshold` vs `NonlinearOpaque`), pure-Sounio typed surfaces in `stdlib/epistemic/selective_fusion.sio`, and a 65,536-patient cross-silicon clinical trial (`benchmarks/gpu/adr040_64k_selective_ville_rung3_trial.sio`).

## 2. Compiler Rules Enforced Before Codegen (`self-hosted/check/check.sio`)

- **`E361`** (`post-selection unconditioned fusion: fuse_joint/fuse_seq requires centered errors and justified covariance under the selection event`): Tracks active conditional predicates (`if c { ... }`), escaped selection provenance (`let y = if ...`), and interprocedural return/parameter transport (`EPI40_FN_SUMMARY` across filter and fusion helpers). Under asymmetric threshold events (e.g. Rademacher `x1 > 15 || x2 > 15` where $\mathbb{E}[\varepsilon_i \mid \mathcal{E}] = +1/3$ and $\operatorname{Cov} = -4/9$), both centeredness and covariance fail, so `justify_conditional_covariance` alone is still refused (`E361`); a raw `contrast_orthogonal` or `drop_selection` call retains selection metadata. Use an independent reading. The conditioning helper is a trusted model assumption and does not verify event identity.
- **`E362`** (`drop_selection cannot sever shared calibrator or batch source overlap`): Refuses `drop_selection(target, screened_by)` unless `ns_disjoint((*c).ns_table, target, screened_by)` holds statically.
- **`E363`** (`nonlinear or opaque selection predicate cannot discharge polyhedral conditioning`): Refuses `selective_fuse_polyhedral` when selection provenance includes sourced multiplication/division or opaque nonlinear function calls.
- **`E364`** (`sequential scalar fusion reduction omits global BLUE weights outside column space`): Refuses `certify_blue_sufficient` on correlated nested `fuse_seq` reductions (`EPI40_F_SEQ_NONLAM`), while accepting `fuse_joint*` whose column space contains the global GLS weights.
- **`E365`** (`post-selection fusion under symmetric ancillary contrast requires conditional covariance justification (error centeredness survived)`): Distinguishes sign-symmetric location-ancillary selection (e.g. Rademacher `x1 == x2` or `abs(x1 - x2) <= tol` over the exact same sources $\{s_1, s_2\}$ as `x1 > 15 || x2 > 15`): Lean 4 theorem `rademacher_eq_preserves_mean_shifts_cov_plus1` proves $\mathbb{E}[\varepsilon_i \mid \mathcal{E}_{\text{eq}}] = 0$ survives while $\operatorname{Cov}$ shifts $0 \mapsto +1$ (fused variance $1/2 \mapsto 1$). Refuses unadjusted `fuse_joint*`/`fuse_seq` with `E365`, and accepts cleanly once `justify_conditional_covariance` updates conditional covariance (whereas the same helper is refused with `E361` on `x1 > 15 || x2 > 15`).
- **`E371`** (`fixed-horizon epistemic confidence crosses adaptive stopping boundary`): Refuses `fixed_horizon_ci(est, z)` when `est` overlaps an adaptive `while` / `break` stopping predicate over `(*c).ns_table`; lifted cleanly via `anytime_ville_cs`.
- **`E372`** (`confounded observational estimate used as causal intervention outside counterfactual`): Refuses `intervene_do` on an `observe_confounded` value outside `counterfactual`.
- **`E373`** (`non-modular structural abduction shares confounder with intervened policy`): Refuses `abduct_intervene(state, policy, mech)` unless `ns_disjoint((*c).ns_table, policy, mech)` holds.
- **`E374`** (`trajectory fusion strips correlated numerical discretization epistemic source`): Refuses `fuse_trajectory_iid` on any operand tagged by `numerical_source`; requires `fuse_trajectory_numerical` preserving the `+1`-correlated discretization covariance floor.

## 3. Verification Artifacts

- **Native Type Checker & Error Catalog:** `self-hosted/check/check.sio` (`EPI40` pass + `EPI40_FN_SUMMARY` + `print_error_{message,help,note}_epi40`), `docs/llm-guide/error-catalog.md` (`E361..E365`, `E371..E374`).
- **Lean 4 Core CI Mechanization (`0 sorryAx`):** `formal/SCSelective.lean` (`rademacher_prior_centered_and_uncorrelated`, `rademacher_or_gt15_breaks_mean_and_cov`, `rademacher_eq_preserves_mean_shifts_cov_plus1`, `symmetric_event_pair_sum_zero`, `no_source_only_classifier_separates_rademacher_pair`).
- **Stdlib Typed Surface:** `stdlib/epistemic/selective_fusion.sio` (including `justify_conditional_covariance`).
- **11 Pre-Codegen `compile-fail` Witnesses:** `tests/compile-fail/adr040_e36{1,2,3,4,5}_*.sio`, `tests/compile-fail/adr040_e37{1,2,3,4}_*.sio`.
- **Positive Native Witness & 65,536-Patient Cross-Silicon Benchmark:** `tests/run-pass/adr040_native_selective_anytime_rung3.sio`, `benchmarks/gpu/adr040_64k_selective_ville_rung3_trial.sio`.
- **CI Gate:** `scripts/ci/adr040_native_epistemic_and_64k_trial_gate.sh`.
