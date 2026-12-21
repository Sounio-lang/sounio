<!-- docs:meta
topic_id: repo.docs.decisions.adr-048-zero-axiom-lean-exact-f64-dot-audited-syndrome-tmr
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: adr048_zero_axiom_dot_syndrome_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-048-zero-axiom-lean-exact-f64-dot-audited-syndrome-tmr
-->

# ADR-048: Zero-Axiom Lean Verification, 144-Limb Exact Binary64 Dot-Product Superaccumulation (`@exact_dot`), and Audited-Syndrome Datapath TMR (`E409..E414`)

- Status: accepted
- Date: 2026-12-15
- Deciders: Demetrios Chiuratto Agourakis
- Formal core: [`formal/SCZeroAxiomDotSyndrome.lean`](../../formal/SCZeroAxiomDotSyndrome.lean), [`formal/lean4/SounioIEEE754Spec.lean`](../../formal/lean4/SounioIEEE754Spec.lean), [`formal/lean4/SounioFloatInstance.lean`](../../formal/lean4/SounioFloatInstance.lean), [`formal/lean4/SounioErdos90UnitSpectrum.lean`](../../formal/lean4/SounioErdos90UnitSpectrum.lean), [`formal/lean4/SounioPBoxSemantics.lean`](../../formal/lean4/SounioPBoxSemantics.lean), [`formal/lean4/SounioTacrolimusDDI.lean`](../../formal/lean4/SounioTacrolimusDDI.lean)

## Context

After ADR-047 reduced repository custom axioms from `58` to `11`, three remaining gaps stood between Sounio's formal core and multi-silicon hardware guarantees:
1. Eleven remaining axioms (`SounioIEEE754Spec.lean`: 6, `SounioFloatInstance.lean`: 4, `SounioErdos90UnitSpectrum.lean`: 1), including unconditional `Float` ordering axioms that fail under IEEE-754 non-finite arithmetic (`+Inf * 0.0 = qNaN`, `-Inf + +Inf = qNaN`);
2. Inner dot products `sum_i a_i * b_i` cannot remain exact inside the 72-limb `KulischF64Acc` sum accumulator without intermediate product rounding (`II = 1` requires carry-free 144-limb, 4,320-bit radix-`2^30` accumulation `@exact_dot`); and
3. Silent majority TMR masks single-lane datapath faults without surfacing disagreement syndromes or fail-closed multi-lane fault indicators (`syndrome = audited`, status codes `{0, 1, 2}`).

## Decision

1. **Zero Custom Axioms Across Both Lean 4 Packages (`58 → 11 → 0`):**
   - Replace all 6 axioms in `formal/lean4/SounioIEEE754Spec.lean` with constructive `BFloat64` bit packing (`ofBits64_toBits64`), IEEE-754 RNE projection (`roundRatRNE64`), and explicit counterexamples (`unsound_inf_mul_zero_counterexample`, `unsound_inf_add_neginf_counterexample`).
   - Replace all 4 axioms in `formal/lean4/SounioFloatInstance.lean` with `BFloat64.*_from_spec`, zero-axiom `BoundedOrderedCarrier Rat`, `vancomycin_cmin_frechet_enclosure_rat`, and `vancomycin_cmin_frechet_enclosure_bfloat64`, updating `SounioPBoxSemantics.lean` (`PBoxB64`) and `SounioTacrolimusDDI.lean` (`DDIParamsB64`).
   - Replace the final axiom `planar_udg_K23_free` in `formal/lean4/SounioErdos90UnitSpectrum.lean` with a constructive 2D intersection proof (`two_unit_circles_at_most_two_intersections`).
   - Enforce `@finite_epistemic` guards against unguarded `* 0.0` (`E409`) and `x - x` (`E410`).
2. **144-Limb `KulischF64DotAcc` (`@exact_dot`, `E411..E412`):**
   - Prove 4×15-bit significand chunk multiplication, 5-limb radix-`2^30` barrel-shift exactness, limb bounds `c0 + 4 <= 140 < 144`, overflow freedom to `2^32` terms, and tree-partition permutation invariance in `formal/SCZeroAxiomDotSyndrome.lean`.
   - Ship `stdlib/hardware/kulisch_f64_dot.sio`, enforce `@exact_dot` (`E411`, `E412`), and emit unrolled `II = 1` @ `250 MHz` HLS C++ in `self-hosted/compiler/codegen/hardware/fpga_emit.sio`.
3. **Audited-Syndrome Datapath TMR (`@fault_tolerant(tmr, domain = datapath, syndrome = audited)`, `E413..E414`):**
   - Prove `tmr_clean_status_zero`, `tmr_single_fault_masked_and_flagged`, `tmr_double_distinct_fault_detected_status_two`, and `tmr_double_colliding_fault_impossibility` in `formal/SCZeroAxiomDotSyndrome.lean`.
   - Extend `stdlib/hardware/fault_tolerant_tmr.sio`, bypass replica collapse in `ocp_cse`/`ocp_gvn` (`T145c`), emit `tmr_syndrome_i64`/`tmr_status_i64` alongside 3 instantiated `tmr_lane_barrier_i64` modules in `fpga_emit.sio`, and enforce `E413..E414`.

## Consequences

- `formal/AXIOM_INVENTORY.md` tracks `axioms=0`, `axiom_files=0`, and `sorry=0` across all 501 Lean 4 files (`formal/` and `formal/lean4/`).
- Native CPU, NVIDIA GPUs (`L4`, `RTX 4000 Ada`), Vitis HLS (`II = 1` @ `250 MHz`), and Xilinx Alveo U250 hardware verify identical 144-limb exact dot products (`0` ULP, `0` bit diffs) and audited syndrome TMR fault detection (`0` single-lane SDC, `100%` distinct double-fault detection).
