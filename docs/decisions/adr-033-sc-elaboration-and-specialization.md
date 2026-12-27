<!-- docs:meta
topic_id: repo.docs.decisions.adr-033-sc-elaboration-and-specialization
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-033-sc-elaboration-and-specialization
-->

# ADR-033: One elaborator infers implicit arguments; specialization is a pass over Sounio Core

- Status: **Proposed** (2026-12-03; decisions 9 and 10 added 2026-12-04)
- Deciders: Demetrios Chiuratto Agourakis
- Refines: ADR-032 migration step 2 (node ids; elaboration to SC alongside today's path). Interacts with ADR-030 (generation chain) and ADR-026 (phase arenas).

## Context

Since #3792 (S3b, main `a9b471768f`), Madaros checks generic templates **unspecialized**, typed by substitution. To do that, the check lane re-derives type arguments that the specializer (`self-hosted/check/specializer.sio`, 5,423 lines) already infers. Measured on main `a9b471768f`, the same inference rule now lives in two places:

| Rule | Specializer | Checker copy (S3b) |
|---|---|---|
| Type arguments of a generic call, including literal-scalar inference | `spec_infer_call_type_args` (specializer.sio:2303) | `s3b_infer_scalar_args_inplace` (check.sio:38892) |
| Impl parameters of associated functions; impl turbofish order | `spec_mi_infer_assoc_targs` (specializer.sio:3194) | impl-parameter ordering in `checker_check_call_direct_sig_generics_inplace` (check.sio:16053) |

OBSERVED in the review of #3792: from review round 4 onward, **every** round found a real regression of one kind, a rule rebuilt by hand in the checker that disagreed with the specializer's (borrowed bounds, name capture, callback signatures, tuple equality, associated-function impl parameters, turbofish order). Four of those shapes were absent from the ~7,900-file corpus and surfaced only in review. Two engines re-deriving types from the surface AST is the gap ADR-032 exists to close ("the lowerer consumes types without re-deriving any"); here it appears one stage earlier, between checker and specializer.

Two further facts shape the decision:
- Specialization runs as a **surface-AST pre-pass** before checking (`self-hosted/compiler/main.sio:1534`: `program.items = specialize_generics(program.items)`; multi-module: `specialize_generics_multi`). The checker therefore sees a mix of specialized and unspecialized items; S3b had to bridge that split.
- The multi-module specializer resolves names through a **global module cursor** (`SPEC_CURRENT_MODULE_ID`, specializer.sio:465). That cursor was the root of the round-4/5 qualified-callee defect.

## Decision

Decisions taken by the founder on 2026-12-03 (numbered as in `claude/backlog/2026-12-03-single-type-arg-inference-pass.md`; 1–2 are recorded for context).

1. **One engine infers; every consumer reads.** The specializer stops being the only holder of type-argument inference. Sequenced after #3792 (done).
2. **No synthesized turbofish.** Inferred arguments are never written into the surface AST as turbofish nodes. The surface AST keeps exactly what the programmer wrote (a synthesized turbofish is indistinguishable from a written one), and turbofish nodes already take their own path (anomaly F4, 2026-11-29: `Pair::<Na,Cl>{…}` lost its method set; not yet classified).
3. **The single engine is the ADR-032 step-2 elaborator.** Implicit arguments — inferred type arguments, impl parameters, callback signatures — become **metavariables of SC**, solved by that one elaborator. A solved metavariable becomes an explicit type application in the elaborated SC, so nothing downstream infers again. There is no separate inference pass.
4. **Specialization is a pass over SC** (GHC/Lean style). The generic program is elaborated once; checking and Core Lint run on generic SC; monomorphization runs afterwards as an SC → SC pass. The surface-AST pre-pass (`specialize_generics`, `specialize_generics_multi`) is retired, and with it the specialized-vs-unspecialized split. Cost accepted: the specializer is rewritten.
5. **Migration in shadow mode.** The new pipeline (elaborate → check/lint on SC → monomorphize on SC) runs beside the old one and decides nothing. A corpus measurement compares them program by program. Every disagreement is logged as an anomaly and classified **before** deciding which side is wrong: the diversity rule applied to the compiler itself, with the old pipeline as the new one's twin. The switch happens when disagreement is zero on the whole corpus and the gen2 fixed point holds.
6. **Agreement relation in layers; the lowered IR decides.** During step 2 the lowerer is shared (lowering from SC is ADR-032 step 3), so both pipelines must produce **byte-identical IR**; any difference comes from elaboration or specialization, not from naming or emission order. Layers, each a readable diagnostic for the next:
   - (a) verdict and diagnostics;
   - (b) the set of monomorphized instances, with their types;
   - (c) the lowered IR, byte for byte — **the switch criterion**.

   Calibrated on #3792: (a) catches wrong refusals (review rounds 5–6); (b) catches a wrong instance that still compiles (round 8); (c) catches a difference inside an instance that (a) and (b) both miss. The window closes when step 3 changes the lowerer, so the switch must happen before step 3 starts.
7. **Elaboration after module merge; each item carries its module.** The elaborator works on the merged item list and resolves every name, qualified callees included, from the defining module stored in the item itself. No global module cursor. Separate compilation with per-module interfaces (`.hi`-style) is out of scope.
8. **Slices, in order, one PR each:**
   1. free generic functions — literal inference, turbofish, bounds (witnesses `s3b_infer_*`, `s3b_nested_*`, `s3b_bound_*`, `s3b_borrowed_bound`, `s3b_qual_*`);
   2. generic impls — methods, associated functions, impl turbofish order (`s3b_assoc_*`, `s3b_pair_*`, `s3b_method_capture*`, `s3b_method_own_param`);
   3. function types — callbacks, rebuilt signatures, tuples (`s3b_fnarg_*`);
   4. generic structs — fields, including phantom parameters (`s3b_phantom`) and function-typed fields (with the pre-existing E016 on a function-typed field of a generic struct).

   **Coverage rule (a requirement, not an option).** A construct outside the slices merged so far makes the new pipeline answer an explicit `uncovered`. The harness then classifies the whole program **Undecided-u**, a fourth class beside agree / disagree and the existing Undecided-c (censored timeout) and Undecided-n (nondeterministic under an A/A rerun). Partial coverage can therefore never read as agreement. Coverage per slice is a measured number on the corpus. Each slice PR: zero disagreement inside the slice; everything else Undecided-u.

## What step 2 needs that main does not have (OBSERVED on `a9b471768f`)

Decision 3 says solved metavariables are checked by Core Lint and its two twins (the executable `typeOf` of `formal/SCCore.lean`, and an OCaml twin; ADR-032 decision 2 as amended 2026-11-26). Three prerequisites are missing today:

1. **SC has no type parameters.** `docs/compiler/SC_GRAMMAR_AND_TYPING.md` and `formal/SCCore.lean` cover literals, `let`, arithmetic, Knowledge with A/K sets, pairs, calls instantiated per call site, opaque calls and `require`/`requireExact`. There is no type abstraction, no type application and no bound. Generic SC (decision 4) cannot be linted or proved until they exist.
2. **No Core Lint implementation exists**, neither in Sounio nor in OCaml.
3. **The parser has no node ids** (ADR-032 step 2's first item).

Consequences for sequencing:
- **Order (decision 9 below): generic SC is completed before any slice.** The shadow comparison (decisions 5–6) does not itself need the lint, since layers (a)–(c) compare two pipelines; the founder chose to have every slice born checked by Core Lint and its twins rather than validated by the shadow alone.
- Lint/twin agreement on generic SC is also ADR-032's step-2 exit criterion (gen2 holds and the elaborated SC of the corpus passes Core Lint) and the N-12 DEMONSTRATED criterion (Sounio lint and both twins agree on the whole corpus).
- **Grammar and Lean extension:** SC gains item-level type abstraction over types, explicit type application at use sites, and bounds as obligations the lint re-checks on every explicit type argument (the elaborator's E315 refusals must coincide with the lint's).

## Proof obligation added to ADR-032

**(e) Monomorphization preserves typing and source sets.** For the fragment covered: if generic SC `p` is well typed, every instance produced by the SC → SC monomorphization pass is well typed at the substituted type, and keeps its template's source summaries and refusals (an instance is never more precise than its template; E230/E314 refusals of the template survive substitution). Like (c), (e) is a typing statement and does not imply semantic refinement (d). `#print axioms` on it.

## Prior art and delta

- Elaboration with implicit arguments as metavariables, then a typed core: Lean 4 (elaborator, `MetavarContext`), GHC (type checker producing Core with explicit type applications), Agda. Monomorphization as a core-to-core pass: GHC specialisation, MLton, rustc's collector over MIR.
- **Justification-carrying elaboration** (recording why each metavariable got its solution) is **KILLED** as a novelty claim (K-15; Duggan & Bent 1996; Chameleon 2003; Hazel, POPL 2024; "Getting into the Flow" 2024; Lean InfoTree).
- **Shadow migration with byte-identical IR** is translation validation and differential testing applied to a pipeline change (Pnueli et al. 1998; Necula 2000; Csmith-style differential testing). Engineering, not a claim.
- What can carry a claim stays inside N-12 (source sets in every SC node, refusals proved in Lean): obligation (e) is the classical "specialization preserves typing" with the epistemic label carried. No delta is stated yet; this ADR claims no novelty.

## Consequences

- Inference has one implementation. The S3b copies (`s3b_infer_scalar_args_inplace`, the impl-parameter ordering in `checker_check_call_direct_sig_generics_inplace`) and the specializer's (`spec_infer_call_type_args`, `spec_mi_infer_assoc_targs`) are deleted at the switch.
- The global module cursor is deleted (decision 7).
- The surface AST stays as parsed; F4 is classified before slice 2, since it is a turbofish-path defect.
- Cost: the specializer is rewritten; during the shadow phase Madaros runs both pipelines, so the gen2 memory budget (MaxRSS 39,642,116 K at Slurm 34026) is a constraint to measure per slice, not assume.
- The lean_single seed does not get SC (ADR-032, decision of 2026-11-25).

## Exit criteria

- Per slice: every witness of `tests/generic_body_check` in the slice passes the gate under the new pipeline; full-corpus shadow comparison with zero disagreement inside the slice on (a), (b) and (c); coverage reported as a number; gen2 fixed point.
- For the switch (retiring the pre-pass): coverage 100 % (no Undecided-u), zero disagreement on (c) over the whole corpus, gen2 fixed point; inside the step-3 window.

## Decision 9 (founder, 2026-12-04): generic SC first, complete

Before slice 1 of the elaborator, all three land:
1. the generic extension of `docs/compiler/SC_GRAMMAR_AND_TYPING.md` (type abstraction, explicit type application, bounds as obligations);
2. the same extension in `formal/SCCore.lean`, with `typeOf` covering it and theorems (a)/(b) re-proved over it; `#print axioms` on each;
3. Core Lint, in Sounio and its OCaml twin, covering the extended fragment, with the agreement of both (and of the Lean `typeOf`) measured on hand-written generic SC witnesses.

Rejected: starting slice 1 now (risk of fixing an SC shape before the grammar exists) and grammar-only first with Lean and lint in parallel (slices would be validated by the shadow comparison alone until the lint arrives). Cost accepted: the elaborator starts later.

## Decision 10 (founder, 2026-12-04): bounds carry epistemic contracts

In a generic SC template, an operation through a bound (`x * y` with `T: Mul`) calls the instance's method, whose source summary is unknown while `T` is abstract. The template's summary therefore has one hole per bound method, filled at instantiation.

**Decided: a bound may carry an epistemic contract on its methods' source summaries** (for example `T: Mul + PreservesNoK`: if no operand carries a Knightian source, neither does the result).
In [generic SC §7](../compiler/SC_GRAMMAR_AND_TYPING.md#the-scalar-bound-precise), `T: Mul + Precise` supplies the scalar empty-K evidence for each operand of a `PreservesNoK` method.

- The template is typed against the contract. A `require` fed through a hole types if and only if the contract guarantees it.
- Each `impl` is checked against the contract of every bound it satisfies. An impl that injects a hidden Knightian source is refused at the impl, not at a distant `require`.

Rejected alternatives:
- refusing every hole-dependent `require` in the template (fail closed, no mechanism);
- deferring the check to instantiation (C++-template style). Deferring would empty decision 4 at exactly the epistemic point, and its errors would point inside the library.

**Not novelty (K-20, KILLED).** The mechanism is typeclass refinements (Liu, Parker, Redmond, Kuper, Hicks, Vazou, OOPSLA 2020) combined with associated effects (Lutze & Madsen, PLDI 2024), over sets-in-types with polymorphism as in polymorphic reachability types (Wei, Bračevac, Jia et al., POPL 2024). Classified as engineering. Record: `claude/novelty/2026-12-04-K-20-epistemic-bound-contracts.md` (project).

**Proposed with it, not yet decided:**
- **Summary representation.** Represent source summaries as relations, in IFDS form (Reps, Horwitz, Sagiv 1995). The SC residue rule is distributive, so this needs no conditional set types.
- **Source-driven residue.** Make the Mul residue source-driven: create it, type it and flag it only when some source reaches an operand. Today `tyMul` adds it whenever both operands are Knowledge, and `mulV` creates a zero-width term. With this change the relation summary is the same for `num` and `Knowledge` instantiations.
