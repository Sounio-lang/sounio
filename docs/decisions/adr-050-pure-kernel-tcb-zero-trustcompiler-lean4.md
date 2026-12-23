<!-- docs:meta
topic_id: repo.docs.decisions.adr-050-pure-kernel-tcb-zero-trustcompiler-lean4
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-050-pure-kernel-tcb-zero-trustcompiler-lean4
-->

# ADR-050: Pure-Kernel Lean 4 Trusted Computing Base (`0` `trustCompiler` Headline Theorems & `0 / 98` Primary `formal/` `native_decide`)

- **Status:** Accepted
- **Date:** 2026-12-16
- **Context / Predecessors:** ADR-047, ADR-048, ADR-049

## Context

By ADR-049, the Sounio repository achieved `0` custom `axiom` declarations and `0` `sorry` across all Lean 4 files. However, external epistemic auditing of the `#print axioms` output produced by `scripts/ci/lean_axiom_report.sh` revealed a remaining Trusted Computing Base (TCB) gap: `25` headline and printed theorems depended transitively on synthetic `._native.native_decide.ax_*` axioms (`Lean.ofReduceBool` / `Lean.trustCompiler`), and `759` `native_decide` invocations existed across `114` Lean files (`98` across `21` files in the primary `formal/` package and `661` in `formal/lean4/`).

Additionally, `scripts/ci/lean_axiom_report.sh` previously failed only on `sorryAx`, allowing `._native.native_decide.ax_*`, `Lean.ofReduceBool`, and `Lean.trustCompiler` through headline CI checks, while four concrete IEEE-754 witnesses in `formal/Epistemic.lean` and `formal/TypeCheckerSoundness.lean` relied on `@[extern]` C FFI `Float` reduction via `native_decide`.

## Decision

1. **Zero `trustCompiler` Across 100% of Printed & Headline Theorems:**
   - Replace `native_decide` across all dependencies of `formal/AxiomReport.lean`, `formal/lean4/AxiomReport.lean`, and `formal/Bootstrap/AxiomReport.lean`:
     - `formal/OctonionAlgebra.lean`: prove `oct_moufang_left`, `oct_moufang_right`, `oct_moufang_middle`, and `oct_norm_multiplicative` constructively in the pure kernel (`[propext, Classical.choice, Quot.sound]`) using core Lean `v4.33.0` `grind`, clearing both Octonion headline theorems and all `5` Hurwitz theorems in `formal/SCTriadIntegrity.lean` (`cd_norm_mult_0..3`, `hurwitz_degen_cd_norm_mult_iff`).
     - `formal/SCStructureConstantCert.lean`: replace all `8` `native_decide` proofs with pure kernel `decide` (`maxRecDepth 40000` / `maxHeartbeats 4000000` on the `84 × 84` annihilating-pair census).
     - `formal/SecondOrderGUM.lean` and `formal/FreeConvolveRTransform.lean`: replace non-definitional `Rat` comparisons with core `grind`.
     - `formal/Epistemic.lean` and `formal/TypeCheckerSoundness.lean`: replace `@[extern]` C `Float` witnesses with pure-kernel `IEEE64Bits` bit-level witnesses (`decide`) and exact rational (`Rat`) resting-state witnesses.
     - `formal/lean4/SounioErdos90UnitSpectrum.lean` (`witness_contains_K23` → `decide`), `formal/lean4/SounioMultiquadRing.lean` (`→ decide`), `formal/lean4/SounioSatCheckSpike.lean` (`→ decide`): clear `Sounio.Erdos90.witness_not_planar_unit_distance`, `MultiquadRing`, `MultiquadQuotient`, `SounioMultiquadHom`, and `tinyCnf_unsat`.
2. **`0 / 98` `native_decide` Across the Primary `formal/` Package:**
   - Eliminate every remaining `native_decide` in `formal/*.lean`, including `ClaimStatusInterval.lean`, all `13` `Ontology*.lean` files (`maxRecDepth 4096` where needed), and a self-contained single-pass pure-kernel proof in `formal/FanoLabellingOrbits.lean` (`fanoAuts_eq_explicit`, structural `s7_card`, Lehmer-code reverse embedding `buildFromCode_mem_allPerms7`, sharp 2-transitive `fastCosetRep` equivalence `cosetRep_eq_fast`, `fano_labelling_orbits_count`, `lagrange_consistency`, `0` imports).
   - Reduce `formal/lean4/` `native_decide` across exact-`Rat` towers (`SounioHydrogen*`, `SounioSqrtFieldReal`, `SounioRootedFieldReal`, `SounioNewtonSqrtImpl`, `SounioMultiquad*`, `SounioRealOrderAxiomsImpl`) and finite algebraic/surgical modules (`759 → 463` repo-wide, `0` in primary `formal/`).
3. **Mechanized Pure-Kernel TCB Contract (`formal/SCPureKernelTCB.lean`):**
   - Formalize the 4-tier `TCBTier` semilattice (`PureKernel < ClassicalStd < CompiledEvaluator < UnsoundSorry`), transitive taint theorem (`tcb_transitive_taint`), fail-closed `pureKernelFootprintGate` soundness/completeness, monomial $O(N^5) \to O(N^3)$ structure-constant contraction (`monomial_associator_closed_form`), and pure-kernel bit-level IEEE-754 gate theorems (`0` axioms, `0` `sorry`, `0` `native_decide`).
4. **Fail-Closed CI Allowlist & Monotone Ratchet:**
   - Harden `scripts/ci/lean_axiom_report.sh` to parse multi-line `#print axioms` footprints and fail closed (`exit 1`) if any axiom falls outside `{"propext", "Classical.choice", "Quot.sound"}`.
   - Enforce `0` `sorry`, `0` `axiom`, `0` primary `formal/` `native_decide`, and a monotone ratchet ceiling (`<= 463`) via `scripts/ci/adr050_pure_kernel_tcb_gate.sh` and `.github/workflows/adr050-pure-kernel-tcb.yml`, without altering hash-pinned `.github/workflows/ci.yml` or `gen2_receipt_inputs.txt`.
