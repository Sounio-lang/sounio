<!-- docs:meta
topic_id: repo.docs.compiler.sc-core-lint-e12
authority: repo_only
audience: contributors
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-core-lint-e12
-->

# Core Lint over generic SC (E12 design + start) — L2/E12, ADR-033 decision 9.3

Status: **Started.** Gate P1 approved with conditions (recorded §2). This is
the Sounio lint only: no OCaml twin, no three-way agreement (E13, not
started), no Lean edits (E11 owns `formal/SCCore.lean`).

Parents: [ADR-032](../decisions/adr-032-epistemic-typed-core.md) decision 4
(Core Lint: well-formedness, not meaning),
[ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
decisions 3, 4, 9, 10, step-1 rules in
[`SC_GRAMMAR_AND_TYPING.md`](SC_GRAMMAR_AND_TYPING.md), generic shape in
[`SC_GENERIC_SHAPE_P1.md`](SC_GENERIC_SHAPE_P1.md) (imported from branch
`muse/l2-sc-generic-p1`, the E11 coordination branch, with its corpus
`tests/sc_generic_p1/`).

## 1. What the lint is

An independent re-checker of elaborated SC. It runs after elaboration and
after every SC→SC pass (ADR-032.4). It **reads** solved form only:

- item-level `tabs <α, …>` and `where` obligations from the item;
- explicit `e [τ, …]` at every use site — the arguments are *in the node*;
- types `num | Knowledge[A; K] | (τ, τ) | α` with A/K source sets.

**No re-derivation.** The lint never infers a type argument, never
reconstructs a turbofish, and never consults the surface AST. A use site
without `e [τ]` where the callee has `tabs` is itself a refusal
(`OBL-TAPP-MISSING`), not a cue to infer. This is ADR-033 decision 3 read
as a lint precondition: anything downstream of the elaborator that infers
again is the defect class of #3792.

The lint checks well-formedness, not meaning (ADR-032.4): types, source
sets, scope, arity, bounds, contracts. A type-correct value-changing
rewrite (`x + 1` → `x + 2`) passes; semantic refinement is obligation (d),
out of scope here.

## 2. Gate P1 conditions, as implemented

1. **Shape `tabs` / `e [τ]` / `where` approved** — taken as-is from
   `SC_GENERIC_SHAPE_P1.md` §§1–3; E12 changes no grammar.
2. **E315 coincidence is mandatory, same named obligation.** Every bound
   refusal names the obligation `OBL-BOUND-<Trait>-on-<α>` (code
   `SCL_OBL_BOUND`, diagnostic class E315) and carries the same triple the
   elaborator's E315 names — type argument τ, trait B, type parameter α of
   item f (cf. `spec_check_instance_bounds` in
   `self-hosted/check/specializer.sio`, whose wording the lint mirrors).
   Coincidence is testable: for each corpus witness the elaborator verdict
   and the lint verdict must agree *and name the same obligation*; a
   refusal without the obligation name is a lint defect, not a style nit.
3. **`P` minimum is `PreservesNoK`, fixed in E11.** Fixed by
   `SC_GENERIC_SHAPE_P1.md` §8 and Lean `holeTy`/`holeClean`
   (`formal/SCCore.lean`, axioms {propext, Quot.sound}); §4 states the
   aligned rule as implemented. Only `scl_contract_hole_ty` embodies it;
   the `where` position and `OBL-CONTRACT-PRESERVESNOK` are stable.

Coordination with E11: shape shared via the imported P1 doc/corpus;
`formal/` untouched by E12. Where Lean `typeOf` (E11) and this lint could
diverge, the typing tables of `SC_GRAMMAR_AND_TYPING.md` §4 are the shared
contract until E13 measures agreement.

## 3. Obligation registry (every refusal names one)

| Obligation | Code | Class | Refused shape |
|---|---|---|---|
| `OBL-SCOPE-ALPHA` | `SCL_OBL_SCOPE` | — | `α` free outside its `tabs` (in τ or body) |
| `OBL-TAPP-MISSING` | `SCL_OBL_TAPP_MISSING` | — | call of a `tabs` item without `e [τ]` |
| `OBL-TAPP-ARITY` | `SCL_OBL_TAPP_ARITY` | — | `|τ⃗| ≠ |tabs|` at a use site |
| `OBL-BOUND-<B>-on-<α>` | `SCL_OBL_BOUND` | E315 | no `impl B for τ` for the argument bound to α (coincidence set, §2.2) |
| `OBL-CONTRACT-PRESERVESNOK` | `SCL_OBL_CONTRACT` | — | an `impl` of a `+ PreservesNoK` bound whose method summary injects a Knightian source; refused at the impl |
| `OBL-REQUIRE-NOK` | `SCL_OBL_REQUIRE` | E230/E314 | `require(e)`, K non-empty or Unknown |
| `OBL-REQUIREEXACT-NOSRC` | `SCL_OBL_REQUIRE_EXACT` | E314 | `requireExact(e)`, A or K non-empty or Unknown |
| `OBL-KNIGHT-BOUNDS` | `SCL_OBL_KNIGHT_BOUNDS` | E314 | `knight(s, lo, hi)` with `lo > hi` |
| `OBL-KNIGHT-CONSISTENT` | `SCL_OBL_KNIGHT_CONSISTENT` | E314 | one named source, two different bound pairs |
| `OBL-PROJ-PAIR` | `SCL_OBL_PROJ` | — | `e.0` / `e.1` on a non-pair |
| `OBL-VAR-UNBOUND` | `SCL_OBL_VAR` | — | variable with no Γ entry |
| `OBL-TYPE-SHAPE` | `SCL_OBL_TYPE` | — | arithmetic/require on a pair or bare `α` operand |
| `OBL-OPAQUE-AT-REQUIRE` | (via require) | E230 | `opaque f(e)` is `K[Unknown; Unknown]`, so require refuses by `OBL-REQUIRE-NOK` |

Instance-never-more-precise (obligation (e), ADR-033): the lint re-checks
each `e [τ]` against the template's `where`; a template refusal therefore
survives substitution by construction. Proving (e) is E11 (Lean); the lint
is the executable half.

## 4. `PreservesNoK` as fixed by E11 (aligned)

Normative source: `SC_GENERIC_SHAPE_P1.md` §8.2 = Lean `holeTy`. The hole
(`bound-op(α, m, a)`, lint kind 17) always returns Knowledge with
**A = Unknown** (the contract constrains only K, so `requireExact`
through a hole always refuses); K = ∅ with tracked-empty form iff the
operand is `num`, or Knowledge with K = Known(∅) **and a tracked quiet
form** (`holeClean`: form `some l`, not live); a `tvar` or pair operand
is a conservative open hole (K = Unknown, untracked) — an abstract
operand never discharges. Calling through an **undeclared** bound (α not
in the enclosing item's `where`) refuses naming `OBL-BOUND` (E315 class,
§8.2); the contract is read from the enclosing item (`scl_bound_of`),
never from the use site. Impl side stays as before: `k_injects` impls
refuse with `OBL-CONTRACT-PRESERVESNOK`.

Form tracking in the lint is a 3-state abstraction of Lean's
`Option LinF` (untracked / quiet / live; joining two live forms is
untracked, so proved cancellation of two live forms needs K = ∅ here —
conservative, stated in `sc_core_lint.sio`). `require` follows Lean
`reqOK`: K empty or tracked quiet form. `e [τ]` typing follows Lean
`gcall`: the argument-instantiated **body** is typed under the callee's
bounds (depth-capped at 16), then the result type is substituted.

## 5. Implementation start (this change)

`self-hosted/check/sc_core_lint.sio` — self-contained, flat-array style of
`check/lint.sio`, integer ids (as in Lean `Nat` names), no pipeline wiring
yet (there is no elaborator to wire to; slice work starts after E11–E13).

- Tables: types, expressions (step-1 constructors + `tapp` + bound-op
  hole), items (`tabs`/`where`/body), impls (trait, type, `k_injects`).
- `scl_typeof` re-derives each node's type from its children per §4 rules
  (source-driven residue for `*ₙ`), recording refusals as
  `(obligation, a, b)` triples; `scl_lint_program` checks every item:
  scope of α, body type vs declared return (after substitution at `tapp`),
  knight-bound consistency over the whole program.
- `scl_run_tests()` in-file tests (repo convention, 27 assertions):
  accept and refusal witnesses per obligation; the E11 hole rows (clean
  gauss/num, `requireExact` always refused, undeclared bound, abstract
  operand); and `scl_test_p1_coincidence`, one SC encoding per
  `tests/sc_generic_p1/` witness — 8 accepted, `p1_bound_refused`
  refused naming `OBL-BOUND-Shape-on-T`.
  `tests/sc_core_lint/coincidence_p1.sh` runs both sides (surface
  `souc check` + SC lint) and prints `COINCIDENCE_P1_OK`.

Executable witness: `tests/sc_core_lint/run_sc_lint_tests.sh` concatenates
the lint with a `main` that prints the test count; library check is
`./bin/souc check self-hosted/check/sc_core_lint.sio`.

## 6. Non-goals / next

- No E13: no OCaml twin, no three-way agreement measurement.
- No elaborator, no monomorphizer, no `main.sio` wiring, no shadow mode.
- No summaries-as-data: calls instantiate the callee body type through
  `tapp` substitution, matching the Lean fragment's stance.
- Next: E13 adds the OCaml twin and measures three-way agreement (Sounio
  lint, OCaml twin, Lean `typeOf`) on `tests/sc_generic_p1/`
  hand-elaborated to SC; full `LinF` coefficient tracking replaces the
  3-state form there if the twins need it.
