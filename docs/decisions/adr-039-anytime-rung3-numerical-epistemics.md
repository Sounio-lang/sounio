<!-- docs:meta
topic_id: repo.docs.decisions.adr-039-anytime-rung3-numerical-epistemics
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: adr039_anytime_rung3_num_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-039-anytime-rung3-numerical-epistemics
-->

# ADR-039: Anytime Ville Supermartingale Loops (`δ`), Pearl Rung-3 Reversible Abduction (`ε`), and Numerical Epistemic Sources (`ζ`)

- **Status:** **Accepted — Mechanized in Lean 4 & Verified Against C++23 Oracle (`-ffp-contract=off`)** (2026-12-12)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Refines:**
  - ADR-019 (Certified intervals and separate statistical uncertainty)
  - ADR-025 (Decision flip budgets, attribution, and remeasurement value)
  - ADR-032 (Sounio Core `SC` — aleatory `A` and Knightian `K` source sets)
  - ADR-034 (Knowledge fusion with observation & error-source identity, `FuseJoint.lean`)
  - ADR-037 (`SC_rev` — bijective reversible calculus & `invert`)
  - ADR-038 (Selective epistemic inference `α`, column-space sufficiency `α × γ`, affine tubes `β`)

---

## 1. Overview

`ADR-039` closes three remaining compiler soundness gaps across adaptive loops (`δ`), counterfactual interventions (`ε`), and numerical solver discretization (`ζ`):

1. **Pillar `δ` — Stopping-Time Type Checking (`E371`), Ville Supermartingales, and E-Fusion:**
   - When a `while` / `break` predicate reads any aleatory source overlapping `data_mask`, sample count $\tau$ becomes an $\mathcal{F}_t$-stopping time. Exporting a `FixedHorizon` confidence interval or p-value is refused with **`E371`** (`fixed-horizon epistemic confidence crosses adaptive stopping boundary`).
   - Admits **Anytime-Valid Ville Supermartingales** ($M_0 = 1, M_t \ge 0, \mathbb{E}_{\theta_0}[M_t \mid \mathcal{F}_{t-1}] \le M_{t-1}$), specifically the closed-form normal mixture $M_n(\theta_0; \rho) = \sqrt{\frac{\rho}{\rho + n}}\exp\!\left(\frac{(\sum_{t=1}^n (Y_t - \theta_0)/\sigma)^2}{2(\rho + n)}\right)$ and its anytime confidence sequence.
   - Dual to `ADR-034` GLS: convex linear combination $\bar{E}_w = \sum_k w_k E_k$ ($w_k \ge 0, \sum w_k = 1$) preserves $\mathbb{E}[\bar{E}_w] \le 1$ under **arbitrary unknown correlation**, whereas product fusion violates Type-I control.

2. **Pillar `ε` — Typed Pearl Rung-3 `observe` vs. `abduct_intervene`:**
   - Separates observational conditioning (`observe`, Rung 1) and unconditioned population interventions (`do_population`, Rung 2) from true individual **Rung-3 counterfactuals** (`abduct_intervene`): (1) invert reversible patient trajectory via `SC_rev` `invert` to abduct latent individual defect $\hat{\eta}_i$; (2) sever endogenous policy edge (`policy_mask`); (3) simulate counterfactual regime forward.
   - Enforces **`E372`** (observational confounded predicate used as intervention without severing policy provenance) and **`E373`** (downstream structural step shares unabducted confounder with policy).

3. **Pillar `ζ` — Numerical Discretization as Correlated Source & `ADR-025` GPU-vs-WetLab Allocator:**
   - Models ODE / PCE truncation error across trajectory timepoints as a $+1$-correlated shared-source covariance floor $S_{\text{total}} = S_{\text{lab}} + \sigma_h^2 \mathbf{1}\mathbf{1}^\top$ (`FuseJointNumerical.lean`). Stripping `num_mask` during trajectory fusion is refused with **`E374`**.
   - Dual-grid Richardson extrapolation ($\hat{C}_{\text{Rich}} = (2^p \hat{C}_{h/2} - \hat{C}_h)/(2^p - 1)$, $\hat{\delta}_{\text{num}} = |\hat{C}_{h/2} - \hat{C}_h|/(2^p - 1)$) feeds an **`ADR-025` flip-attribution allocator** (`REFINE_GPU_MESH` vs. `DRAW_WETLAB_ASSAY` vs. `CERTIFIED_DECISION`).

---

## 2. Mechanization & Verification Artifacts

- **Lean 4 Core CI (zero Mathlib, zero `Classical.choice`):** `formal/SCAnytimeRung3Num.lean` (verified via `scripts/ci/lean_axiom_report.sh`).
- **Lean 4 Mathlib (`Matrix.PosDef`):** `formal/lean4/fusion/joint/FuseJointNumerical.lean` (`numCov_variance_unbiased`, `numCov_variance_floor`, `numCov_optimal_at_lab_weights`).
- **Independent C++23 Oracle (`-std=c++23 -ffp-contract=off`):** `docs/audit/ADR_039_ORACLES/adr039_anytime_rung3_num_oracle.cpp`.
- **Executable Sounio Runtime Witnesses:**
  - `tests/run-pass/adr039_ville_stopping_and_efusion.sio`
  - `tests/run-pass/adr039_rung3_abduct_intervene_vs_observe.sio`
  - `tests/run-pass/adr039_numerical_source_gpu_vs_wetlab.sio`
- **CI Gate:** `scripts/ci/adr039_anytime_rung3_num_gate.sh` (`--twin-only` and `--require-pass`).
