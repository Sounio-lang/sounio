<!-- docs:meta
topic_id: repo.docs.decisions.adr-042-closed-loop-cybernetic-epistemics
authority: repo_only
audience: users
last_validated: 2026-12-13
validated_by: adr042_closed_loop_cybernetic_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-042-closed-loop-cybernetic-epistemics
-->

# ADR-042: Closed-Loop Cybernetic Epistemics Over Reversible Fixed-Point Dynamics (`κ × λ × μ`: `E381..E385`)

- **Status:** **Accepted — Mechanized in Lean 4, Enforced in Madaros (`EPI42`), & L4 Verified** (2026-12-13)
- **HR-C.8 scope** — The original hardware measurements describe the earlier revision. Current `decode_syndrome_o1` reports a candidate (3) for a plausible ratio, zero residual (0) or inconsistent input (2). The caller supplies the residual and packing assumptions. This interface cannot certify a unique history. The interval checks concern supplied bounds and do not derive gradients from model dynamics.
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Ratified Design Choices:** **`1a2a3a`** (`i64` two-moment non-overflowing syndromes, zero-excluding Clarke quantization intervals, mechanism-indexed linear `RefusedObligation -> Prescription` pre-seal eliminators)
- **Builds On / Enforces:**
  - `ADR-025` (Cantelli decision-flip fragility `eps_flip` and retrospective `EVSI`)
  - `ADR-037` (`SC_rev` reversible bijection calculus `reversible fn`, `invert`, `counterfactual`, `qlift_rn`, `seal_irrevocable` `E359`)
  - `ADR-040` / `ADR-041` (`EPI40/41` event-preserving selective, anytime, Rung-3, moral-graph, Mendelian Cantelli, and `FixedQ × Transcript64` checks)

---

## 1. Overview: Closing the Cybernetic Adjoint Loop (`μ × κ × λ`)

`ADR-041` resolved static forensic collision (`229 -> 1`) via brute-force candidate search, certified `O(1)` backward quantization drift on fixed trajectories, and flagged unsafe biological tails (`E375`, `E377`). `ADR-042` promotes forensic audit (`μ`), tape-free sensitivity differentiation (`κ`), and pre-necrosis experimental prescription (`λ`) into one coupled cybernetic loop over $\mathcal{S} = \mathbb{Z}_{Q47.17}^d \times \mathbb{Z}_{64}^2$:

1. **`μ` (`1a`) — $O(1)$ Search-Free Algebraic Forensics (`E385`):**
   Alongside the $d = 16$ nonlinear cubic-lifting PIREUS Variant D registers, two orthogonal reversible signed `i64` syndrome lanes accumulate exact step moments on observation $u_t = (\text{low}_t, \text{high}_t)$:
   $$\Sigma_0^{(t)} = \Sigma_0^{(t-1)} + \psi(u_t), \qquad \Sigma_1^{(t)} = \Sigma_1^{(t-1)} + t \cdot \psi(u_t), \qquad \psi(a, b) = a \cdot M + b$$
   Under injective packing ($|\Delta b| < M / 2$) and static non-overflow ($\frac{T(T+1)}{2} |\psi|_{\max} < 2^{62}$, enforced by **`E385`**), **one backward replay** returns $(R_0, R_1)$ at $t = 0$. Any isolated single-day tamper is recovered in **one exact integer division** $t^\star = R_1 / R_0$, $\Delta_\psi = R_0$ (zero candidate search), while any multi-day linear conspiracy where $R_0 \mid R_1$ spoofs $t_{\text{fake}} \in [1, T]$ is exposed by **one nonlinear verification rewind** over the $16$ PIREUS Variant D coordinates (`Intact` / `UniqueSingleFault` / `MultiFaultTamper` in $O(1)$ GPU passes).

2. **`κ` (`2a`) — $O(1)$-Memory Feistel Reverse-Mode Adjoint & Discrete Clarke Quantization Tubes (`E381..E382`):**
   For a reversible `qlift_rn` Feistel layer $y_1 = x_1 + q_1(x_0, u_t)$, $y_0 = x_0 - q_0(y_1, u_t)$ with $q_i(z) = \lfloor (g_i(z) + 2^{F-1}) / 2^F \rfloor$, backward replay in `O(1)` activation memory recomputes $x_0 = y_0 + q_0(y_1, u_t)$ bit-for-bit, propagates exact transposed Jacobians `VJP`, and restores $x_1 = y_1 - q_1(x_0, u_t)$. Every rounding step freely yields the exact ULP jump margin
   $$d_{\text{jump}}(N) = \min(r + 1,\; 2^F - r), \qquad r = N \bmod 2^F \in [0, 2^F - 1]$$
   Instead of Straight-Through Estimation (`STE`)—which reports spurious opposite-sign gradients near half-ULP boundaries—the compiler propagates **Clarke quantization interval cotangents** $[\underline{g}, \overline{g}]$. Crossings where $|Dg \cdot \delta\theta| \ge d_{\text{jump}}$ widen the interval by $|\bar{x}| \cdot 1_{\text{ULP}}$; optimization steps or optimal-window selections pass whenever the accumulated interval excludes zero ($0 \notin [\underline{g}, \overline{g}]$) and are statically refused with **`E382`** otherwise (or **`E381`** if a non-reversible or tape-allocated primal is passed).

3. **`λ` (`3a`) — Mechanism-Indexed Linear `RefusedObligation → Prescription` Before `seal_irrevocable` (`E383..E384`):**
   Refused clinical safety decisions carry linear witness `RefusedObligation` indexed by mechanism (`MoralCollider`, `MendelianTail`, `TubeStraddle`, `ClarkeSignAmbiguity`). Silently dropping a refusal (`_ = refused`) or substituting a population-mean fallback dose (`unwrap_or_default_dose`) is refused pre-codegen (`E383`). Discharging a refusal via `prescribe_*` requires mechanism-matched intervention (e.g., `EL+` genotyping partition $C_{\text{EM}} \sqcup C_{\text{PM}}$ for `MendelianTail`; `κ`-certified separation peak $t^\star < t_{\text{seal}}$ for `TubeStraddle`) strictly inside the pre-necrosis / pre-percolation window $t_{\text{now}} + \Delta t_{\text{assay}} < t_{\text{seal}}$ (`E384`, coupled to `ADR-037` `E359`).

---

## 2. Compiler Rules Enforced Before Codegen (`self-hosted/check/check.sio`)

- **`E381`** (`non-reversible primal or dynamic activation tape inside O(1) reversible adjoint`): Refuses calling `adjoint_o1_raw_ste` or `adjoint_o1_clarke_step` with a non-`reversible fn` kernel or a `tape_allocated_primal` trace.
- **`E382`** (`uncertified straight-through gradient or zero-straddling Clarke quantization tube in descent/window certification`): Refuses `certify_descent_step` and `prescribe_optimal_tdm_window` on unknown or inverted bounds, `RAW_STE` gradients or `CLARKE_STRADDLES_ZERO` tubes ($0 \in [\underline{g}, \overline{g}]$).
- **`E383`** (`linear RefusedObligation dropped silently or bypassed via uncertified fallback dose`): Enforces linear consumption of every `RefusedObligation` before function exit or reassignment (`EPI42_PEND_*`), refuses wildcard drops `let _ = refused`, and refuses fallback helper `unwrap_or_default_dose`.
- **`E384`** (`prescription mechanism mismatch for RefusedObligation or futile post-seal assay turnaround`): Refuses mechanism-mismatched eliminators (e.g. TDM window for `MendelianTail`), unknown clocks, backdating before the recorded refusal, changed seals, negative delays, statically non-positive EVSI/precision gains, or turnaround $t_{\text{now}} + \Delta t_{\text{assay}} \ge t_{\text{seal}}$.
- **`E385`** (`non-injective syndrome packing, missing second moment, or i64 syndrome overflow risk in O(1) forensic decode`): Refuses `pack_obs_syndrome` when `pack_stride <= 2 * max_bound_span`, refuses `witness_syndrome_2moment` when `max_packed_abs * (T*(T+1)/2)` risks `i64` overflow, and refuses `decode_syndrome_o1` without a certified 2-moment `syndrome2_mix_step` witness.

---

## 3. Verification Artifacts

- **Lean 4 Core CI Mechanization (`0 sorryAx`):** `formal/SCCyberneticLoop.lean` + `formal/AxiomReport.lean`.
- **Native Type Checker & Error Catalog:** `self-hosted/check/check.sio` (`EPI42` linear refusal + `E381..E385`), `docs/llm-guide/error-catalog.md`.
- **Stdlib Typed Surface:** `stdlib/epistemic/cybernetic_loop.sio`.
- **9 Pre-Codegen `compile-fail` Witnesses:** `tests/compile-fail/adr042_e38{1..5}_*.sio`.
- **Positive Witness, L4 $O(1)$ Syndrome + Clarke Adjoint Proof, & 65,536-Patient Closed-Loop Trial:** `tests/run-pass/adr042_closed_loop_cybernetic_triad.sio`, `benchmarks/gpu/adr042_l4_o1_syndrome_and_clarke_adjoint.py`, `benchmarks/gpu/adr042_64k_cybernetic_closed_loop_trial.sio`.
- **CI Gate & Workflow:** `scripts/ci/adr042_closed_loop_cybernetic_gate.sh`, `.github/workflows/adr042-closed-loop-cybernetic.yml`.
