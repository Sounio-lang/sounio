<!-- docs:meta
topic_id: repo.docs.decisions.adr-046-linear-resources-and-continuation-multiplicity
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: adr046_linear_continuation_multiplicity_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-046-linear-resources-and-continuation-multiplicity
-->

# ADR-046: Continuation Multiplicity Intervals `[lo..hi]` and Substructural Linear/Affine Resource Conservation

- Status: accepted
- Date: 2026-12-15
- Deciders: Demetrios Chiuratto Agourakis
- Supersedes: —
- Superseded by: —

## Context

Previously, Sounio's algebraic effect checker rejected every `perform` while any linear or affine binding was live (`E298` via `fx_has_live_linear`), conflating:

1. `affine struct` (`<= 1` uses) with strict `linear struct` (`== 1` use);
2. handlers whose continuation is resumed exactly once (`[1..1]`) with non-resuming or aborting handlers (`[0..0]`, `[0..1]`); and
3. upper-bound-only `fx_uses_*` counting with exact path-sensitive lower/upper continuation multiplicity intervals `[lo..hi]`, where early `return` on one branch drops `lo` to `0` even if `resume` appears later in sequence.

In addition, the native x86-64 lowering refused `perform` across function call boundaries (`fx_refuse(4)` in `self-hosted/ir/lower.sio`), even though `emit_builtin_fx_install_into` already executes handler bodies on an independent 1 MB `mmap`-backed segmented stack where local variables across caller frames remain undisturbed across suspension.

## Decision

1. **Lean 4 Core Formalization ([SCLinearEffectMultiplicity.lean](../../formal/SCLinearEffectMultiplicity.lean)):**
   Prove soundness of the two-channel `(norm, exit)` abstract domain (`analyzeClause_sound`, `clauseInterval_sound`), `linear_conservation_exact_once` for `@resumes(once)` (`[1..1]`), `affine_conservation_single_shot` for any single-shot handler (`hi <= 1`), `compensated_abort_linear_conservation`, refutations for abandonment (`E298`/`E401`/`E402`) and duplication (`E294`), and `n`-step interprocedural `[1..1]` composition (`n_step_interprocedural_once_conservation`) in pure Lean 4 core with no custom axioms.
2. **Operation Multiplicity Contracts Inside Effect Declarations:**
   Preserve top-level `effect Name { ... }` / `pub effect Name { ... }` headers (`effect_name_closed_list_gate.sh`) and allow `@resumes(once)` (`[1..1]`), `@resumes(at_most_once)` (`[0..1]`, default when unannotated), and `@resumes(never)` (`[0..0]`) on operations via the Boot4-safe `FX_OP_MULT_*` parser side-table in `self-hosted/parser/ast.sio` and `self-hosted/parser/items.sio`.
3. **Two-Channel `[lo..hi]` Interval Inference & Substructural Separation (`E298`, `E399..E402`):**
   Replace single-number `fx_uses_*` with `(norm, exit)` two-channel interval inference in `self-hosted/check/check.sio`:
   - `E399`: handler clause (or catch-all `on _`) may abandon continuation (`lo == 0`) for an `@resumes(once)` operation (`if c { return 99 }; resume(x)`).
   - `E400`: handler clause invokes `resume` (`hi >= 1`) for an `@resumes(never)` operation.
   - `E401`: `perform` with live strict `linear` resource targets a `@resumes(never)` or `@resumes(at_most_once)` operation without `[1..1]` guarantee.
   - `E402`: interprocedural call holding live strict `linear` resource invokes a function declaring a user algebraic effect (`eff_id >= 100`) not proven `[1..1]` for all its operations.
   - Selective `E298` relaxation: `affine struct` is admitted across any single-shot `perform` (`hi <= 1`), and strict `linear struct` is admitted across `@resumes(once)` `[1..1]` or lexically enclosing inferred `[1..1]` `handle<Eff>` frames while preserving post-resumption `E039`/`E040` tracking.
4. **Interprocedural x86-64 Delimited Continuations (`__sounio_fx_top_frame`):**
   Append `runtime_context_field_fx_top_frame()` at offset `272` (`runtime_context_size() == 280`), maintain the dynamic active-handler chain across `fx_install` / `fx_perform` / `fx_resume` / `fx_body_done` / `emit_fx_return_to_host`, and replace `fx_refuse(4)` with builtin `86` (`__sounio_fx_top_frame`) after evaluating `perform` arguments.
5. **Stdlib & Enforcement Gate:**
   Publish `stdlib/effects/linear_continuation.sio` and gate all compile-fail (`E298`, `E399`, `E400`, `E401`, `E402`, `E039`, `E040`), native run-pass (`tests/run-pass/adr046_linear_continuation_conservation.sio`), and Lean proof checks via `scripts/ci/adr046_linear_continuation_multiplicity_gate.sh`.

## Consequences

- `linear` capabilities safely survive `perform` -> `resume` suspensions across both intra-procedural `[1..1]` handlers and cross-function `@resumes(once)` calls without losing single-use conservation (`E039`/`E040`).
- `affine` capabilities safely cross single-shot handlers including `[0..0]` `@resumes(never)` and `[0..1]` `@resumes(at_most_once)` aborts.
- Handler contracts and caller resource invariants are verified at compile time with zero false positives on balanced early-return `[1..1]` clauses (`if c { return resume(10) }; resume(20)`).
