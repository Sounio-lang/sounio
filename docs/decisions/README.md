<!-- docs:meta
topic_id: repo.docs.decisions.readme
authority: repo_only
audience: users
last_validated: 2026-09-06
validated_by: A2
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.readme
-->

# Architecture Decision Records (ADRs)

Decision records for the Sounio compiler and language. Each ADR captures a
decision that was already made and validated — not a proposal.

## Format

```
ADR-NNN: Title
Status: accepted | experimental | superseded | deprecated
Date: YYYY-MM-DD
Superseded by: ADR-NNN (optional, only when status=superseded)
Context: why the decision was needed
Decision: what was chosen
Consequences: what follows
Grounded in: commit, artifact, or empirical result
```

## Status Convention

- `accepted`: current decision of record
- `experimental`: evidence-backed direction still under active validation and
  not yet the default long-term rule
- `superseded`: kept for lineage, but replaced by a later ADR
- `deprecated`: still historically relevant, but no longer recommended and not
  yet replaced by a single successor

## Maintenance Rules

- ADR numbering is append-only.
- Existing ADRs should not be rewritten to change history; new decisions should
  be captured in new ADRs.
- When an ADR becomes superseded, update its status and add `Superseded by`.
- The index below is the scan surface for current lifecycle state and should be
  kept in sync with the file headers.

## Index

| ADR | Title | Status | Date |
|-----|-------|--------|------|
| 001 | Bundle-as-authority | accepted | 2026-03-30 |
| 002 | Truth layers are independent | accepted | 2026-03-30 |
| 003 | Wrapper provenance preserved | accepted | 2026-03-30 |
| 004 | Capacity guards over silent corruption | accepted | 2026-03-30 |
| 005 | `algebra` keyword is compiler infrastructure | accepted | 2026-03-30 |
| 006 | Self-hosting fixed-point as trust anchor | accepted | 2026-03-30 |
| 007 | Madaros second-order compilation | experimental | 2026-07-12 |
| 008 | Single semantic clock for language/library claims | accepted | 2026-08-06 |
| 009 | Verified foreign reference oracles | accepted | 2026-09-04 |
| 010 | Madaros region reclamation at function return | experimental | 2026-10-06 |
| 011 | Boundary and scope of Mathlib in formal verification | accepted | 2026-09-24 |
| 012 | Bridge `IrHyperMulO` to the native-v2 backend pipeline | experimental | 2026-09-24 |
| 013 | Format printing with `{}` placeholders | accepted | 2026-10-22 |
| 014 | `&&` and `\|\|` short-circuit | accepted | 2026-10-23 |
| 015 | Lexical structure (the thirteen rulings of D-33) | accepted | 2026-10-24 |
| 016 | Epistemic merge, contradiction, typed zeros and provenance trust | accepted | 2026-10-24 |
| 018 | Release trains, editions and the compatibility contract | accepted | 2026-10-24 |
| 019 | Certified intervals and separate statistical uncertainty | accepted design; implementation in progress | 2026-10-24 |
| 020 | Eight rulings from the 2026-10-25 decision session (D-15, D-16, D-20, D-22, D-24–D-27) | accepted | 2026-10-25 |
| 021 | Oracle stack for the Sounio-to-FPGA backend (U250) | experimental | 2026-10-26 |
| 022 | FPGA backend MVP — profile subset, kernel IR, first kernel | experimental | 2026-10-26 |
| 023 | Checked indexing, path-conditioned obligations and proof-erased `Panic` | accepted | 2026-10-28 |
| 024 | Metrological index obligations and graded `Panic ≤ ε` | accepted | 2026-10-28 |
| 025 | Epistemic decisions: flip budgets, attribution and the value of remeasuring | accepted | 2026-10-28 |
| 026 | Phase arenas for Madaros self-compilation (amended 2026-11-09: field resolution) | experimental | 2026-10-31 |
| 027 | Layered CI, graph-directed test selection and receipts | phase 1 accepted; compiler fan-out implemented; later phases proposed | 2026-11-01 |
| 028 | Rulings from the 2026-11-09 decision session (all of `PENDING.md`, plus D-35) | accepted | 2026-11-09 |
| 029 | The committed seed is the provenance root of the bootstrap (D-10) | accepted | 2026-11-04 |
| 030 | The Madaros generation chain (gen2 to gen7) and what each layer shows | proposed | 2026-11-10 |
| 031 | Integer overflow and division by zero fail; one text form for `f64`; the seed changes only in its own PR | accepted (implementation pending) | 2026-11-13 |
| 032 | Sounio Core: an explicitly typed, epistemic core between the checker and the lowerer | proposed | 2026-11-25 |
| 033 | One elaborator infers implicit arguments; specialization is a pass over Sounio Core | proposed | 2026-12-03 |
| 034 | Fusion of Knowledge with identity: `fuse_seq`, `fuse_joint`, corrected partial overlap | proposed | 2026-12-05 |
| 036 | Phase 0 of the Smyrnis fMRI analysis: measurement layer, stations, oracles (Stan admitted under ADR-009), data custody | proposed | 2026-12-08 |
| 037 | `SC_rev` — first-class reversible computations, zero-divisor algebraic non-interference, and `O(1)` counterfactual calculus | accepted (Founder Rulings 1–3 ratified) | 2026-12-11 |
| 038 | Selective epistemic inference, post-selection column-space sufficiency (`α × γ`), and reversible affine reachability tubes (`β`) | accepted | 2026-12-12 |
| 039 | Anytime Ville supermartingale loops (`δ`), Pearl Rung-3 reversible abduction (`ε`), and numerical epistemic sources (`ζ`) | accepted | 2026-12-12 |
| 040 | Native compiler enforcement (`EPI40`) for selective inference, anytime stopping times, Rung-3 abduction, and numerical sources (`E361..E364`, `E371..E374`) | accepted | 2026-12-12 |
| 041 | Non-commutative epistemic calculus over reversible dynamics (`η × θ × ι`: moral clique induction, hierarchical heterogeneity/Cantelli safety, and `FixedQ × Transcript64` forensic uniqueness, `E375..E379`) | accepted | 2026-12-13 |
| 042 | Closed-loop cybernetic epistemics over reversible fixed-point dynamics (`κ × λ × μ`: `O(1)` 2-moment forensic decoding, tape-free Clarke quantization tubes, and pre-seal constructive prescriptions, `E381..E385`) | accepted | 2026-12-13 |
| 043 | Reversible affine contractors, endogenous clock filtration with Doob discharge, and autocatalytic lower-seal envelopes (`ξ × ν × ο`: `E386..E389`) | accepted | 2026-12-14 |
| 044 | Verified spatial compilation of reproducible floating-point reductions (`@pipeline`, `@clock`, `@memory_ports`, `@reproducible`, `@exact_rounded`, `E391..E394`) | accepted | 2026-12-14 |
| 045 | Certified algebraic laws from structure constants, constructive Fano decidability, and IEEE-754 zero-divisor safety (`E395..E398`, hardened `E252`) | accepted | 2026-12-15 |
| 046 | Continuation multiplicity intervals `[lo..hi]` and substructural linear/affine resource conservation (`E399..E402`) | accepted | 2026-12-15 |
| 047 | Multi-silicon integrity triad: finite-guarded epistemics & `KulischF64Acc`, Hurwitz–Degen–Moufang boundary, and anti-collapse datapath TMR (`E403..E408`, 47 Lean axioms eliminated) | accepted | 2026-12-15 |
| 048 | Zero-axiom Lean verification, 144-limb `KulischF64DotAcc` (`@exact_dot`), and audited-syndrome datapath TMR (`E409..E414`, `0` custom Lean axioms remaining) | accepted | 2026-12-15 |
| 049 | Epistemic silicon triad: unified 136-limb radix-`2^32` 4-phase LUTRAM `Kulisch136Acc` + bitwise TMR -> `Knowledge<f64>`, $O(1)$ reversible counterfactual unadd, and `--emit-lean-cert` (`E415..E420`, zero custom axioms / `native_decide`) | accepted | 2026-12-16 |

Reserved by open pull requests (not yet on `main`):

| ADR | Title | PR |
|-----|-------|----|
| 017 | Single authority for IR memory effects (`ir::effects`) | #2686 (renumbered from a colliding 013) |

The next free number is **051** (035 is held by an unpublished draft).

## Files

- [ADR-001](./adr-001-bundle-as-authority.md)
- [ADR-002](./adr-002-truth-layers-independent.md)
- [ADR-003](./adr-003-wrapper-provenance-preserved.md)
- [ADR-004](./adr-004-capacity-guards-over-silent-corruption.md)
- [ADR-005](./adr-005-algebra-keyword-compiler-infrastructure.md)
- [ADR-006](./adr-006-fixed-point-trust-anchor.md)
- [ADR-007](./adr-007-second-order-compilation.md)
- [ADR-008](./adr-008-claim-oracle-semantic-clock.md)
- [ADR-009](./adr-009-verified-foreign-reference.md)
- [ADR-010](./adr-010-madaros-region-reclamation.md)
- [ADR-011](./adr-011-mathlib-scope-in-formal-verification.md)
- [ADR-012](./adr-012-hyper-native-v2-bridge.md)
- [ADR-013](./adr-013-format-printing.md)
- [ADR-014](./adr-014-short-circuit-logical-operators.md)
- [ADR-015](./adr-015-lexical-structure.md)
- [ADR-016](./adr-016-epistemic-merge-and-provenance-trust.md)
- [ADR-018](./adr-018-release-cycle-and-versioning.md)
- [ADR-019](./adr-019-certified-intervals.md)
- [ADR-020](./adr-020-rulings-2026-10-25.md)
- [ADR-021](./adr-021-fpga-backend-oracle-stack.md)
- [ADR-022](./adr-022-fpga-backend-mvp.md)
- [ADR-023](./adr-023-checked-indexing-and-proof-erased-panic.md)
- [ADR-024](./adr-024-metrological-index-obligations.md)
- [ADR-025](./adr-025-decision-flip-budget-and-attribution.md)
- [ADR-026](./adr-026-phase-arenas.md)
- [ADR-027](./adr-027-layered-ci-graph-and-receipts.md)
- [ADR-028](./adr-028-rulings-2026-11-09.md)
- [ADR-029](./adr-029-bootstrap-provenance-root.md)
- [ADR-030](./adr-030-madaros-generation-chain.md)
- [ADR-031](./adr-031-integer-overflow-division-and-f64-text.md)
- [ADR-032](./adr-032-epistemic-typed-core.md)
- [ADR-033](./adr-033-sc-elaboration-and-specialization.md)
- [ADR-034](./adr-034-knowledge-fusion-with-identity.md)
- [ADR-036](./adr-036-fmri-smyrnis-phase0.md)
- [ADR-037](./adr-037-reversible-counterfactual-calculus.md)
- [ADR-038](./adr-038-selective-epistemic-inference.md)
- [ADR-039](./adr-039-anytime-rung3-numerical-epistemics.md)
- [ADR-040](./adr-040-native-selective-anytime-rung3-typechecker.md)
- [ADR-041](./adr-041-noncommutative-epistemic-triad.md)
- [ADR-042](./adr-042-closed-loop-cybernetic-epistemics.md)
- [ADR-043](./adr-043-reversible-affine-contractors-and-endogenous-clocks.md)
- [ADR-044](./adr-044-verified-spatial-reproducible-fpga-reductions.md)
- [ADR-045](./adr-045-certified-structure-constant-algebras-and-fano-decidability.md)
- [ADR-046](./adr-046-linear-resources-and-continuation-multiplicity.md)
- [ADR-047](./adr-047-multi-silicon-integrity-triad-kulisch-f64-hurwitz-tmr.md)
- [ADR-048](./adr-048-zero-axiom-ieee754-kulisch-dot-and-audited-tmr.md)
- [ADR-049](./adr-049-epistemic-silicon-kulisch136-tmr-reversible-lean-cert.md)
- [ADR-050](./adr-050-pure-kernel-tcb-zero-trustcompiler-lean4.md)
- [ADR-053](./adr-053-hardware-syndrome-selective-epistemic-conditioning.md)
- [Claim-oracle inventory schema](./claim_oracle_inventory.schema.md)

## Related Docs

- [compiler-maturity-blueprint.md](../architecture/compiler-maturity-blueprint.md)
- [truth-layers.md](../architecture/truth-layers.md)
- [module-closure-truth.md](../architecture/module-closure-truth.md)
- [scientific-core.md](../architecture/scientific-core.md)
