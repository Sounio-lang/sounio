<!-- docs:meta
topic_id: repo.docs.decisions.adr-041-noncommutative-epistemic-triad
authority: repo_only
audience: users
last_validated: 2026-12-13
validated_by: adr041_noncommutative_triad_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-041-noncommutative-epistemic-triad
-->

# ADR-041: Non-Commutative Epistemic Calculus Over Reversible Dynamics (`η × θ × ι`: `E375..E379`)

- **Status:** **Accepted — Mechanized in Lean 4, Enforced in Madaros (`EPI40/41`), & L4 Verified** (2026-12-13)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Enforces:**
  - `ADR-025` (Cantelli decision-flip fragility `eps_flip` and retrospective `EVSI`)
  - `ADR-032` (Noise-symbol provenance domain `(*c).ns_table`: `ns_disjoint`, `ns_without`, signed coefficients)
  - `ADR-037` (`SC_rev` reversible bijection calculus `reversible fn`, `invert`, `counterfactual`, `qlift_rn`)
  - `ADR-040` (`EPI40` interprocedural selective, anytime, Rung-3, and numerical enforcement `E361..E365`, `E371..E374`)
  - `N-26` (`formal/N26GroupModel.lean` three-level group factor hierarchy `foldColumn` / `close_group`)

---

## 1. Overview: The Three Broken Commutators

Standard type systems, probabilistic DSLs, and reverse-mode autodiff engines silently assume that three epistemic operations commute. `ADR-041` closes all three commutativity defects inside a single unified type state $(\Pi_{\text{moral}}, \sigma^2_{\text{est}}, \Omega_{\text{het}}, \text{FixedQ}\langle I, F\rangle \times \text{Transcript}_{64})$:

1. **`η` — Conditioning $\times$ Independence (Lauritzen–Pearl Moralization & Mediator Escapes):**
   Numeric refinements are monotone under `if P`, whereas probabilistic independence (`ns_disjoint`) is **non-monotone**. Conditioning sequentially on chained colliders (`if u1 + u2 == 0` followed by `if u2 + u3 == 0`) leaves every marginal intact ($\mathbb{E}[U_i \mid E] = 0$, $\operatorname{Var}(U_i \mid E) = 1$) while inducing $\operatorname{Cov}(U_1, U_3 \mid E) = +1$ even though `u1` and `u3` never appear together in any single predicate and `u2` may be dropped from the return struct.
   A flat set of touched sources cannot distinguish the connected chain `{1,2} ∪ {2,3}` from disconnected filters `{1} ⊔ {3}` (`if abs(u1) == 1 && if abs(u3) == 1`). `ADR-041` replaces flat conditioning provenance in `EPI40` with an explicit **transitive moral partition** $\Pi_{\text{moral}}$ persisted across escaped return tuples/structs and interprocedural summaries, cut only by explicit mediator/genotype stratification (`stratify_mediator` / `stratify_ontology_evsi`).

2. **`θ` — Hierarchical Aggregation $\times$ Nonlinearity / Tail Safety (Jensen–Ecological Divergence & Mendelian Cantelli Saturation):**
   In `N-26`, `foldColumn` collapses `.groupLevel g` biological variance $\Omega_{\text{het}}$ into scalar `priv`. Taking a cohort mean over $N$ closed patients shrinks estimation error $\sigma^2_{\text{est}}$ by $1/N$, creating two silent failures:
   - **Jensen Bias (`E376`):** Evaluating a nonlinear operator $f(CL) = 12/CL$ after population-mean aggregation over a 50/50 `PM`/`UM` cohort ($CL \in \{1, 3\}$) reports $\hat{C} = 6.0$ (with $SE = 0.3$ at $N=100$), excluding the true population expectation $\mathbb{E}[12/CL] = 8.0$ by $6.67\sigma$ while half the real patients reach $C = 12.0 > 9.0$.
   - **Ecological Fallacy & Sub-Cantelli Mendelian Saturation (`E377`):** On a rare recessive `PM` allele ($p = 1/200$, $C_{\text{EM}} = 4$, $C_{\text{PM}} = 30$, threshold $\tau = 9$), $\mu = 4.13$ and $\sigma \approx 1.834$, so Gaussian $2\sigma$ ($\mu + 2\sigma \approx 7.80 < 9$) falsely certifies safety. Binary Mendelian mixtures **saturate Cantelli's inequality with exact equality** at $c_1 = 30$: $\frac{\sigma^2}{\sigma^2 + (c_1 - \mu)^2} = p$, and at $\tau = 9$ yield Cantelli flip risk $\frac{33631}{270800} \approx 0.12419 > \frac{1}{200}$.
   - **Group Lexical Sealing (`E378`):** If patient/group `g` is folded via `seal_fold_group`, any subsequent unsealed read carrying the same `group_id` must be refused instead of silently dropping $-x.\text{coef}(s)\,y.\text{coef}(s)$ (`cov_fold_singleton`).

   The joint unlock operator **`stratify_ontology_evsi`** simultaneously severs moral collider edges (`η`), decomposes bimodal Mendelian heterogeneity into unimodal genotype strata (`θ`), and prices the exact `ADR-025` retrospective `EVSI` gain ($\Delta \varepsilon_{\text{flip}}$).

3. **`ι` — Fixed-Point `qlift_rn` Scale Safety, Dual-Lane `Transcript64` Forensic Uniqueness (`229 → 1`), and Tape-Free `O(1)` Adjoint Quantization Tubes:**
   Instruction-level autopsy of the `NVIDIA L4` (`release.ptx`, Slurm `37962`/`37963`) collision between `(Day 4 [21,23], Day 5 [37,39])` and `(Day 4 [20,23], Day 5 [38,39])` exposes a two-stage `qlift_rn` quantization deadzone:
   - Entry Day 4 (`step = 2`, even) has `%sd0 = 56`, `%sd1 = 82`. Injecting `low` at `2^1` (`shl %sd13, %sd10, 1`) instead of `Q47.17` leaves `A: 98` vs `B: 96` in the same bucket `2` on the cubic shear and `56` vs `54` in the same bucket `22` on the `52429` central shear (`2 * 52429 = 104858 < 131072`).
   - Day 4 exits with identical words `1..15` and `%sd0` shifted by `-2` (`-8` vs `-10`), which coalesces bit-for-bit at Day 5 line 69 (`-8 + 2*37 = 66 = -10 + 2*38`).
   - Continuous autodiff (`0.8 * x`) misses the integer plateau `Δ_2 q = 0` (`g'(x) = 0.8 ≠ 0`), whereas `SC_rev` resolves stability vs forensic uniqueness cleanly via two orthogonal rules:
     * **`E379`:** Enforce dimensional `FixedQ` scale parity (`q_inject_scaled(lane, lane_frac, input, input_frac)` requires `lane_frac == input_frac`), and refuse `certify_forensic_unique` on a single `qlift_damped_lane` state unless an orthogonal reversible `Transcript64` lane (`attach_reversible_transcript`) is witnessed.
     * **`O(1)` Backward Quantization Tube (`adjoint_quant_tube_safe`):** Rewinding via `invert` propagates discrete backward sensitivities $a_t$ in `O(1)` memory and certifies $\sum_{t=1}^T |a_t|\,\epsilon_Q < |S - \tau|$ so hardware `qlift_rn` cannot flip any `Decide` verdict.

---

## 2. Compiler Rules Enforced Before Codegen (`self-hosted/check/check.sio`)

- **`E375`** (`collider-induced moral coupling violates conditional independence or causal modularity`): Maintained by transitive connected components across active multi-source predicate cliques `EPI41_CLIQUE_STACK` plus escaped provenance `moral_ns` stripped of stratified mediators `strat_ns` (`ns_without`), including interprocedural propagation across helper calls. Refuses `abduct_intervene` and `assert_independent_pair` when disjoint variables share a moral component; discharged by `stratify_mediator` or `stratify_ontology_evsi`.
- **`E376`** (`nonlinear operator applied to collapsed group heterogeneity without Jensen curvature transport`): Refuses nonlinear evaluation (e.g. `nonlinear_reciprocal_exposure`) on an operand tagged `HET_COLLAPSED` (`mean_across_groups`); discharged by individual-first `map_groups_nonlinear_inv` or certified curvature bounds `jensen_transport`.
- **`E377`** (`individual safety decision uses collapsed population-mean estimand or unstratified Gaussian tail`): Refuses `decide_individual_safety` on `POP_MEAN_ESTIMAND` and refuses `decide_gaussian_tail` on `POP_MEAN_ESTIMAND | HET_UNSTRATIFIED`; discharged by `decide_cantelli_safety` (with uncollapsed $\Omega_{\text{het}}$) or `stratify_ontology_evsi`.
- **`E378`** (`post-fold reference to sealed group-level source loses cross-observation covariance`): Records sealed `group_id` on `seal_fold_group(obs, gid)` and refuses any subsequent read/fusion/combine of an unsealed observation carrying that same `gid`.
- **`E379`** (`fixed-point scale mismatch or unwitnessed qlift_rn quantization deadzone in reversible forensic lane`): Refuses `q_inject_scaled` when `lane_frac != input_frac`, and refuses `certify_forensic_unique` on a `qlift_damped_lane` without an `attach_reversible_transcript` witness.

---

## 3. Verification Artifacts

- **Lean 4 Core CI Mechanization (`0 sorryAx`):** `formal/SCNonCommutativeTriad.lean` + `formal/AxiomReport.lean` (`{propext, Quot.sound}` only).
- **Native Type Checker & Error Catalog:** `self-hosted/check/noise_sets.sio` (`ns_without`, `ns_has_multi_sources`), `self-hosted/check/check.sio` (`E375..E379` pass + diagnostics), `docs/llm-guide/error-catalog.md`.
- **Stdlib Typed Surface:** `stdlib/epistemic/noncommutative_triad.sio`.
- **7 Pre-Codegen `compile-fail` Witnesses:** `tests/compile-fail/adr041_e37{5..9}_*.sio`.
- **Positive Witness, L4 Forensic `229 → 1` Verification, & 65,536-Patient Trial:** `tests/run-pass/adr041_noncommutative_triad.sio`, `benchmarks/gpu/adr041_l4_pireus_229_to_1_forensic.py`, `benchmarks/gpu/adr041_64k_noncommutative_triad_trial.sio`.
- **CI Gate:** `scripts/ci/adr041_noncommutative_triad_gate.sh`.
