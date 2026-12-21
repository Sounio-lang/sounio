<!-- docs:meta
topic_id: repo.docs.decisions.adr-047-multi-silicon-integrity-triad-kulisch-f64-hurwitz-tmr
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: adr047_triad_integrity_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-047-multi-silicon-integrity-triad-kulisch-f64-hurwitz-tmr
-->

# ADR-047: Unified Multi-Silicon Integrity Triad — Constructive IEEE-754 Finite Epistemics & 72-Limb KulischF64Acc, Hurwitz–Degen–Moufang Algebra Boundary, and Anti-Collapse Datapath TMR

- Status: accepted
- Date: 2026-12-15
- Deciders: Demetrios Chiuratto Agourakis
- Formal core: [`formal/SCTriadIntegrity.lean`](../../formal/SCTriadIntegrity.lean), [`formal/Epistemic.lean`](../../formal/Epistemic.lean), [`formal/HessianAD.lean`](../../formal/HessianAD.lean), [`formal/SecondOrderGUM.lean`](../../formal/SecondOrderGUM.lean), [`formal/TypeCheckerSoundness.lean`](../../formal/TypeCheckerSoundness.lean), [`formal/OctonionAlgebra.lean`](../../formal/OctonionAlgebra.lean), [`formal/lean4/SounioImpossibilityChain.lean`](../../formal/lean4/SounioImpossibilityChain.lean)

## Context

Previously, `formal/` carried 47 custom axioms across epistemic floating-point modules (`Epistemic.lean`: 20, `HessianAD.lean`: 6, `SecondOrderGUM.lean`: 4, `TypeCheckerSoundness.lean`: 3) and non-associative algebra modules (`OctonionAlgebra.lean`: 13, `SounioImpossibilityChain.lean`: 1). Several `Float` axioms asserted exact field identities over IEEE-754 Binary64 or could be instantiated cleanly only under finite-rational guards. Simultaneously, multi-silicon kernels targeting x86-64, GPUs, and Alveo U250 FPGA require:
1. Exact Binary64 reproducible accumulation (`II = 1` at `250 MHz`) with fail-closed `NaN`/non-finite rejection (`@finite_epistemic`);
2. Explicit compiler enforcement of the Hurwitz–Degen–Moufang boundary (`∀ n, NormMultCD n ↔ n < 4`) and certified octonion Moufang/norm e-graph rewrites; and
3. Optimizer/HLS anti-collapse barriers (`ocp_cse`/`ocp_gvn` + `#pragma HLS INLINE off`) for triple modular redundant datapaths (`@fault_tolerant(tmr, domain = datapath)`).

## Decision

1. **Eliminate 47 Legacy Formal Axioms (`58 → 11`):**
   - Replace all 33 `Float` axioms across `Epistemic.lean`, `HessianAD.lean`, `SecondOrderGUM.lean`, and `TypeCheckerSoundness.lean` with constructive `Rat`-guarded / finite-guarded theorems (`0` axioms remaining in all 4 files).
   - Replace all 14 Cayley–Dickson/octonion axioms in `OctonionAlgebra.lean` (13) and `lean4/SounioImpossibilityChain.lean` (1) with constructive reflective polynomial normalization over `ℤ` (`OctonionAlgebra.lean` and `SounioImpossibilityChain.lean` at `0` custom axioms).
   - Prove the unified triad in `formal/SCTriadIntegrity.lean` (`0` axioms, `0` `sorry`):
     - 72-limb radix-`2^30` `KulischF64Acc` 3-limb split exactness, signed `i64` overflow freedom up to `2^32` summands, tree-partition permutation invariance, and fail-closed IEEE-754 NaN comparison semantics;
     - Constructive `∀ n : Nat, NormMultCD n ↔ n < 4` across the Cayley–Dickson tower (`ℝ`, `ℂ`, `ℍ`, `𝕆` hold; `S₁₆` and all `CD (4 + k)` fail constructively via explicit zero divisors and Moufang counterexamples);
     - Bitwise 64-lane majority voter `bitVote64` masking single-replica bursts and disjoint 3-replica upsets, CSE collapse `100%` silent-data-corruption hazard, and explicit post-voter boundary.
2. **Enforce `E403..E408` and Emit Hardware/Optimizer Integrity Contracts:**
   - `@finite_epistemic` refuses fail-open IEEE-754 threshold comparisons (`E403`) and negative/non-finite uncertainty literals (`E404`).
   - `algebra` contracts enforce constructive structure-constant proofs for `norm: multiplicative` (`E405`) and `reassociate: moufang_certified` (`E406`), unlocking certified Moufang middle `(x*y)*(z*x) -> x*((y*z)*x)` and Degen norm factorization `norm_sq(x*y) -> norm_sq(x)*norm_sq(y)` in `self-hosted/ir/egraph.sio` (`T94..T95`, `T143l..T143m`) while blocking non-Fano general associativity and all `S₁₆` rewrites.
   - `@fault_tolerant(tmr, domain = datapath)` refuses unmasked full-chip/voter claims (`E407`) and collapsed/unbarriered voters (`E408`), bypasses replica collapse in `ocp_cse` and `ocp_gvn` (`T145b`), and emits `II = 1` HLS C++ with input-side `tmr_lane_barrier_i64` (`#pragma HLS INLINE off`, `#pragma HLS PIPELINE II=1`, `#pragma HLS LATENCY min=1 max=1`, `#pragma HLS FUNCTION_INSTANTIATE variable=lane_tag`, per-lane `volatile` zero masks preventing Vitis HLS datapath CSE) alongside `KulischF64Acc` 72-limb partitioned storage in `self-hosted/compiler/codegen/hardware/fpga_emit.sio`.

## Consequences

- `formal/AXIOM_INVENTORY.md` records `11` axioms across `3` files (`SounioIEEE754Spec.lean`, `SounioFloatInstance.lean`, `SounioErdos90UnitSpectrum.lean`) and `0` `sorry` placeholders across the tracked Lean 4 formal suite.
- Native CPU, GPU (PTX), Vitis HLS (`II = 1` @ `250 MHz`), and Xilinx Alveo U250 hardware execute identical `KulischF64Acc`, algebraic certification, and anti-collapse datapath TMR contracts.
