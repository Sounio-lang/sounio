<!-- docs:meta
topic_id: repo.docs.decisions.adr-038-selective-epistemic-inference
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: adr038_selective_inference_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-038-selective-epistemic-inference
-->

# ADR-038: Selective Epistemic Inference, Post-Selection Column-Space Sufficiency (`α × γ`), and Reversible Affine Reachability Tubes (`β`)

- **Status:** **Accepted — Mechanized in Lean 4 & Verified Against C++23 Oracle (`-ffp-contract=off`)** (2026-12-12)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Refines:**
  - ADR-019 (Certified intervals and separate statistical uncertainty)
  - ADR-023 / ADR-024 (Checked indexing & metrological pullback)
  - ADR-032 (Sounio Core `SC` — aleatory `A` and Knightian `K` source sets in types)
  - ADR-034 (Knowledge fusion with observation & error-source identity, `FuseJoint.lean`)
  - ADR-036 (Clinical & fMRI measurement custody)
  - ADR-037 (`SC_rev` — bijective reversible calculus & `O(1)` counterfactuals)
- **External Scientific Reference:** Lee, Sun, Sun & Taylor (2016), *Exact post-selection inference, with application to the Lasso* (arXiv:1311.6238).

---

## 1. The Scientific Fracture Addressed

Three previously disconnected Sounio subsystems intersect along every real screening, quality-control, and forensic clinical pipeline:

1. **Dual action of `if` (`α`):** When a program tests a noisy reading (`if observe_threshold(x > 15.0)`), the exact same branch simultaneously:
   - **tightens** the ADR-019 certified enclosure (`e ∩ (15, +∞)`), discharging ADR-023/ADR-024 bounds; and
   - **invalidates** the centered-error hypothesis ($\mathbb{E}[\varepsilon_s] = 0$) on every error source consulted by the branch predicate (*Winner's Curse* and Berkson collider bias between formerly independent latent traits and measurement noise).
2. **Parallel block reduction under selection (`α × γ`):** ADR-034 (`FuseJoint.lean`, commit `61d8b8774c9c`) proved that a block scalar reduction $\tilde{y} = B^\top y$ preserves global GLS optimality iff $w(S) \in \operatorname{col}(B)$. Even with laminar error-source supports (`U`, `U+V+T`, `V`), binary scalar `fuse_seq` gives variance $1/2$ instead of $1/3$. Worse: when selection follows reduction, losing $\operatorname{col}(B)$ corrupts **both** statistical efficiency **and** selective validity.
3. **Reversible interval wrapping (`β`):** Propagating Moore intervals `[lo, hi]` through ADR-037 bijections destroys reversibility (`[a,b] + [c,d] - [c,d]` strictly widens by `2*(d-c)` every step).

---

## 2. Pillar 1 (`α`): Two-Layer Selective Epistemic Typing

Sounio separates static soundness from conditioning representation:

1. **Static layer (`SC` types):** Every branch predicate, cohort screen, or filter contributes the consulted source footprint $S_{\text{sel}} \subseteq A \cup K$ to the context $\Gamma_{\text{sel}}$. Passing any `Knowledge[τ; A; K; m]` into unconditioned `fuse_seq` or `fuse_joint` when $A \cap \Gamma_{\text{sel}} \neq \emptyset$ is refused statically (`E361`), unless explicitly proved contrast-orthogonal on the global optimum (§3).
2. **Value/provenance layer (`Selected<T, Ev>`):** Carries the selection event `Ev`:
   - `Unselected`: no sample selection;
   - `Polyhedral(F y ≤ g)`: exact affine constraints from linear comparisons; admitted by Lee–Taylor conditioning (`lee_taylor_polyhedral_gls_3`);
   - `IncompleteSelection`: produced when `filter_discard` drops rejected units $R$ while survivors $S$ share an error source with rejected units ($A(S) \cap A(R) \neq \emptyset$, e.g., common calibrator/batch error); refused by `fuse_joint_selective`, which requires `partition_screened` retaining the sufficient boundary of $R$;
   - `OpaqueSelection`: non-linear / opaque predicate; refused on the exact Gaussian polyhedral path.
3. **Two-stage re-measurement theorem:** Screening on $X_i^{(1)} = \theta_i + \varepsilon_i^{(1)} > \tau$ and re-measuring with independent assay $X_i^{(2)} = \theta_i + \varepsilon_i^{(2)}$:
   - **Fixed-unit estimand ($\theta_i$ parameter):** $A_{\text{ind}}(X_i^{(2)}) = \{\varepsilon_i^{(2)}\}$ is disjoint from $S_{\text{sel}} = \{\varepsilon_i^{(1)}\}$ — unconditioned estimation on $X_i^{(2)}$ alone is **accepted**.
   - **Population-cohort estimand ($\theta_i = \mu_{\text{pop}} + \eta_i$):** biologic between-subject variance $\eta_i$ belongs to both $A_{\text{pop}}(X_i^{(2)}) = \{\eta_i, \varepsilon_i^{(2)}\}$ and $S_{\text{sel}} = \{\eta_i, \varepsilon_i^{(1)}\}$ — unconditioned `fuse_joint` is **refused** even though the second lab assay is fresh.

---

## 3. Pillar 2 (`α × γ`): Post-Selection Column-Space Sufficiency & Shift-Invariant QC

For $y \sim \mathcal{N}(\theta \mathbf{1}, S)$ ($S \succ 0$) under polyhedral selection $F y \le g$ ($F \in \mathbb{R}^{m \times n}$):

1. **Universal Lee–Taylor direction (`gls_lee_taylor_direction`):** By `joint_normal` ($S w = (\text{info } S)^{-1}\mathbf{1}$) and `joint_variance` ($w^\top S w = (\text{info } S)^{-1}$), for **every** SPD $S$:
   $$c = \frac{S w}{w^\top S w} = \mathbf{1}, \qquad z = y - \mathbf{1}\hat{\theta}_{\text{GLS}} \perp \hat{\theta}_{\text{GLS}}$$
   Exact truncated-normal conditioning depends on $y$ solely via $\hat{\theta}_{\text{GLS}} = w^\top y$ and $F y$.
2. **Post-selection regrouping theorem (`selective_regroup_iff`):** A parallel summary $\tilde{y} = B^\top y \in \mathbb{R}^k$ preserves **simultaneously** optimal GLS weights and exact Lee–Taylor polyhedral conditioning iff:
   $$\operatorname{col}\!\big([\,w(S) \;\; F^\top\,]\big) \subseteq \operatorname{col}(B)$$
   Each independent affine selection boundary costs at most `+1` summary dimension.
3. **Shift-invariant QC equivalence (`contrast_orthogonality_iff_weights`):** An unbiased linear estimator $x$ ($\mathbf{1}^\top x = 1$) has zero covariance with **every** shift-invariant QC predicate $f^\top \mathbf{1} = 0$ (e.g., `|y_0 - y_1| <= τ`) **if and only if** $x = w(S)$.
   - On `adrCov = [[1,1,0],[1,3,1],[0,1,1]]` with QC cut `f = [1, -1, 0]ᵀ`: global BLUE `w = [2/3, -1/3, 2/3]ᵀ` satisfies `fᵀ S w = 0` (variance `1/3`, zero QC selection bias), whereas sequential reduction `l = [1/2, 0, 1/2]ᵀ` fails column-space sufficiency and gives `fᵀ S l = -1/2 ≠ 0` (variance `1/2`, non-zero QC bias). Keeping a rank-2 block summary `B` spanning `[w, f]` restores `var = 1/3` and `cov_qc = 0`.

---

## 4. Pillar 3 (`β`): Source-Indexed Reversible Affine Reachability Tubes

Given single-source `reversible fn` dynamics $F$ and compiler-synthesized inverse $F_{\text{inv}} = \texttt{invert } F$:
- Each variable carries a fixed-point `i64` integer affine form $\hat{x} = x_0 + \sum_{s \in A} x_s \varepsilon_s$ indexed by canonical ADR-032 source identities plus a conservative remainder `r >= 0`.
- Across linear shears `a += b` and inverse shears `a -= b`, common noise coefficients cancel symbolically **bit-for-bit** (`ε_s - ε_s = 0`), preventing wrapping explosion while preserving certified containment (`tube_disjoint_falsifies_trajectory`).
- Defining $\mathcal{T}(k) = F^k(\mathcal{E}_0) \cap F_{\text{inv}}^{T-k}(\mathcal{E}_T)$: whenever $\mathcal{T}(k) = \emptyset$ for any $k \in \{0,\dots,T\}$, **no trajectory** under the model connects $\mathcal{E}_0$ to $\mathcal{E}_T$. On Sol's corrupted Day-4 reading (`[21,23] -> [20,23]`), Moore intervals widen across 6 days and overlap at every step (`moore_falsified = 0`), while affine tubes stay tight and prove $\mathcal{T}(3) = \emptyset$ (`affine_day3_empty = 1`).

---

## 5. Verification Ledger (`ESTABLISHED`)

- **Mathlib Lean 4 proofs:** [`formal/lean4/fusion/joint/FuseJointSelective.lean`](../../formal/lean4/fusion/joint/FuseJointSelective.lean) (0 `sorry`, axioms $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$).
- **Zero-Mathlib Core CI proofs:** [`formal/SCSelective.lean`](../../formal/SCSelective.lean) wired into `formal/AxiomReport.lean` & `scripts/ci/lean_axiom_report.sh` (0 `sorry`, axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$).
- **Stdlib, Sounio Witnesses & C++23 Twin:** [`stdlib/epistemic/selective_fusion.sio`](../../stdlib/epistemic/selective_fusion.sio), [`tests/run-pass/adr038_selective_gls_and_colspace_qc.sio`](../../tests/run-pass/adr038_selective_gls_and_colspace_qc.sio), [`tests/run-pass/adr038_reversible_affine_reachability_tube.sio`](../../tests/run-pass/adr038_reversible_affine_reachability_tube.sio), [`docs/audit/ADR_038_ORACLES/adr038_selective_gls_oracle.cpp`](../../docs/audit/ADR_038_ORACLES/adr038_selective_gls_oracle.cpp), gated by [`scripts/ci/adr038_selective_inference_gate.sh`](../../scripts/ci/adr038_selective_inference_gate.sh).
