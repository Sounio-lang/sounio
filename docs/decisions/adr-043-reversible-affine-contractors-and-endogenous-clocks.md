<!-- docs:meta
topic_id: repo.docs.decisions.adr-043-reversible-affine-contractors-and-endogenous-clocks
authority: repo_only
audience: users
last_validated: 2026-12-14
validated_by: adr043_reversible_affine_doob_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-043-reversible-affine-contractors-and-endogenous-clocks
-->

# ADR-043: Reversible Affine Contractors, Endogenous Clock Filtration, and Autocatalytic Lower-Seal Envelopes (`ξ × ν × ο`: `E386..E389`)

- **Status:** **Accepted — Mechanized in Lean 4, Enforced in Madaros (`EPI43`), & L4 Verified** (2026-12-14)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Ratified Design Choices:** **`1A × 2-Hybrid × ο`** (fixed-budget `O(1)`-memory reversible affine zonotope contractors `AffineZ4` with monotonic ULP remainder, silent implicit clock filtration `filt_ns` checked against Doob innovation orthogonality at persistent sampling boundaries, and certified lower seal horizon envelopes $\underline{T}_{\text{seal}}$ over contracted dark polymer compartments)
- **Builds On / Enforces:**
  - `ADR-037` (`SC_rev` reversible bijection calculus `reversible fn`, `invert`, `qlift_rn`, `seal_irrevocable` `E359`)
  - `ADR-038` / `ADR-040` (`EPI40` selective epistemic inference, anytime stopping boundaries, Rung-3 abduction, and `α × γ`)
  - `ADR-041` / `ADR-042` (`EPI41..42` non-commutative moral cliques, Mendelian Cantelli tails, `O(1)` 2-moment forensic decoding, Clarke quantization tubes, and pre-seal linear prescriptions `E375..E385`)

---

## 1. Overview: Closing Latent State Observability, Preferential Clocks, and Free-Boundary Seals (`ξ × ν × ο`)

Clinical biomaterials and pharmacometric protocols (e.g. PLLA/PLGA drug-eluting stents coupled to `CYP3A4`) rarely observe all compartment states at fixed exogenous intervals: peripheral blood assays project 1 coordinate out of 32 latent tissue/polymer degrees of freedom, and adaptive TDM schedules pick follow-up days *because* an earlier measurement drifted near toxicity. `ADR-043` closes the loop across three coupled theorems and static compiler obligations:

1. **`ξ` (`1A`) — Fixed-Budget Reversible Affine Contractors `AffineZ4` (`E386..E387`):**
   Lifting `reversible fn` kernels and their `invert` duals over integer-scaled affine forms
   $$\hat{s} = c_0 + \sum_{j=1}^{4} c_j \epsilon_j + [-r_{\text{ULP}}, +r_{\text{ULP}}], \qquad \epsilon_j \in [-1, 1],$$
   preserves cross-compartment linear correlations in $O(1)$ register memory while monotonically absorbing `qlift_rn`/integer division truncation slack into `rad_q` (`E386` refuses non-reversible kernels or stripped ULP radii via `drop_ulp_radius`). Intersecting sparse venous draws with forward cones (`contract_strip_obs_at_clock`) contracts unmeasured dark compartments (e.g., exact integer depot pre-image $[0, 20] \to [15, 17]$), while disjoint forward/backward intersections ($\mathcal{Z}_{\text{fwd}}(k) \cap \mathcal{Z}_{\text{bwd}}(k) = \emptyset$ via `falsify_bidirectional_meet`) certify structural model/batch/coating violation without Monte Carlo (`E387` forbids unwrapping dark compartments before strip contraction and non-empty meet certification).

2. **`ν` (`2-Hybrid`) — Implicit Epistemic Clock Filtration `filt_ns` & Doob Optional Sampling Discharge (`E388`):**
   Every scalar `i64` assigned under an epistemic condition (`let tau = if x1 > 10 { 2 } else { 3 }`) or returned from an adaptive clinical clock (`adaptive_tdm_clock`, `prescribe_optimal_tdm_window`) carries implicit filtration provenance `filt_ns`. Pure integer arithmetic and set-valued affine contraction (`ξ`) accept endogenous clocks without friction because set membership ($|\varepsilon_t| \le \delta\;\forall t$) is invariant under arbitrary stopping times. At stochastic pooling boundaries (`fuse_seq`, `fuse_joint*`), `sample_persistent_at(proc, tau)` is refused pre-codegen with **`E388`** whenever `tau.filt_ns` intersects `proc.persist_ns` (eliminating `+1/2` preferential sampling bias and `+1/2` error covariance shift across full unrejected cohorts), whereas Doob-orthogonal controls—independent white assay noise (`fresh_assay_innovation_at`) or conditional Markov innovation projection (`project_doob_innovation`)—pass automatically.

3. **`ο` — Endogenous Autocatalytic Lower-Envelope `T_seal` (`E389`):**
   Polymer percolation / autocatalytic hydrolysis (`T_seal`) depends on contracted dark compartment state (`DarkBounds`) rather than a fixed calendar constant. `prescribe_before_endogenous_seal` requires a certified lower seal horizon `SealEnvelope.lo_day` (refusing `mean_only_seal_horizon` and any assay turnaround `t_now + dt_assay >= env.lo_day` with **`E389`**, even when `t_now + dt_assay < env.mean_day`).

---

## 2. Compiler Rules Enforced Before Codegen (`self-hosted/check/check.sio`)

- **`E386`** (`non-reversible kernel or stripped ULP quantization radius in bidirectional affine contractor`): Refuses calling `contract_affine_fwd`, `contract_affine_bwd`, or `falsify_bidirectional_meet` with a non-`reversible fn` step or an `AffineZ4` tainted by `drop_ulp_radius`.
- **`E387`** (`unmeasured dark compartment unwrapped as point value or extracted without strip contraction and meet certification`): Refuses `unwrap_dark_point_unchecked` on any latent `AffineZ4` and refuses `extract_dark_bounds_checked` until stripped (`contract_strip_obs_at_clock`) and meet-certified (`certify_nonempty_meet`).
- **`E388`** (`preferential sampling bias from endogenous observation clock on persistent process without Doob martingale innovation`): Tracks implicit clock filtration `filt_ns` across `if/else` scalars and `adaptive_tdm_clock`, refusing `fuse_seq` / `fuse_joint*` on `sample_persistent_at(proc, tau)` (or correlated `fresh_assay_innovation_at`) until discharged via `project_doob_innovation`.
- **`E389`** (`prescription turnaround checked against mean percolation time instead of certified lower seal envelope`): Refuses `mean_only_seal_horizon` or any `prescribe_before_endogenous_seal` where `t_now + dt_assay >= env.lo_day`.

---

## 3. Verification Artifacts

- **Lean 4 Core CI Mechanization (`0 sorryAx`):** `formal/SCReversibleAffineDoob.lean` + `formal/AxiomReport.lean`.
- **Native Type Checker & Error Catalog:** `self-hosted/check/check.sio` (`EPI43` + `E386..E389`), `docs/llm-guide/error-catalog.md`.
- **Stdlib Typed Surface:** `stdlib/epistemic/reversible_affine_doob.sio`.
- **8 Pre-Codegen `compile-fail` Witnesses:** `tests/compile-fail/adr043_e38{6..9}_*.sio`.
- **Positive Witness, L4 PTX Bidirectional Proof, & 65,536-Patient Closed-Loop Trial:** `tests/run-pass/adr043_reversible_affine_and_doob_clock.sio`, `benchmarks/gpu/adr043_l4_bidirectional_affine_and_doob.py`, `benchmarks/gpu/adr043_64k_affine_doob_closed_loop_trial.sio`.
- **CI Gate & Workflow:** `scripts/ci/adr043_reversible_affine_doob_gate.sh`, `.github/workflows/adr043-reversible-affine-doob.yml`.
