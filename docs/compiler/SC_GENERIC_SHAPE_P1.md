<!-- docs:meta
topic_id: repo.docs.compiler.sc-generic-shape-p1
authority: repo_only
audience: contributors
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-generic-shape-p1
-->

# Generic SC shape (P1 spec) — L2/E10, ADR-033 decision 9

Status: **Gate approved with conditions (2026-12-20); E11 starts. E13 not started.**

Gate conditions (fixed by the §8 addendum before any theorem is proved):
minimal `P` with only `PreservesNoK` and its hole typing rule; `α`
scope and capture fixed. No vacuous theorems: every rule below has a
kernel witness in `formal/SCCore.lean` §13.

Scope of this document (P1): the **shape only** — grammar delta, typing
rules, and the corpus that pins them. No Lean (`formal/`), no OCaml twin,
no Sounio lint yet. Those are E11–E13 and start only after this gate.

Parent decisions: [ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
(decisions 3, 4, 7, 9, 10). Step-1 grammar:
[`SC_GRAMMAR_AND_TYPING.md`](SC_GRAMMAR_AND_TYPING.md).

## 1. What P1 adds to SC

Three nodes, all at item level or use sites. No first-class polymorphism:
abstraction lives on items, application on uses.

```
τ ::= … (unchanged: num | Knowledge[A; K] | (τ, τ))
    | α                        type variable (bound by an enclosing tabs)

e ::= … (all step-1 constructors unchanged)
    | e [τ, …]                 explicit type application at a use site

item ::= fn f tabs? (x: τ, …) -> τ where? { e }
tabs ::= <α, …>                item-level type abstraction over types
where ::= C, …                 bounds as obligations (see §3)
```

Conventions:

- `tabs` binds `α` over the parameter types, the return type, the `where`
  obligations, and the body. One binder per generic item; methods take the
  impl's `tabs` outer and their own `tabs` inner (impl parameters first,
  then method parameters — the turbofish order of decision 8 slice 2).
- A use site always carries `e [τ, …]` once elaborated. A surface call
  **without** a turbofish elaborates to `e [τ, …]` with the inferred
  arguments recorded there; the surface AST is never rewritten (ADR-033
  decision 2: no synthesized turbofish). A surface turbofish elaborates to
  the same node with the written arguments.
- `α` never appears in a runtime value: monomorphization (SC → SC pass,
  decision 4) substitutes every `α` before lowering. An SC program with a
  free `α` outside its `tabs` is ill-scoped and refused.

## 2. Why this shape (and not the alternatives)

- Item-level `tabs` (not expression-level `Λ`): the elaborator runs after
  module merge with each item carrying its module (decision 7); generics
  are items, so the binder lives where separate-compilation boundaries
  would be. Expression-level abstraction would need first-class
  polymorphism in the lint with no consumer — rejected.
- Explicit `e [τ]` (not implicit application solved late): decision 3
  requires solved metavariables to become explicit applications so that
  nothing downstream infers again. Core Lint reads `e [τ]`; it never
  re-derives arguments.
- `α` as a type constructor (not an SC expression): types already carry
  source sets (`Knowledge[A; K]`); a variable must stand where a type
  stands, including inside `Knowledge[α]`-shaped positions after
  substitution, never as a value node.

## 3. Bounds as obligations

A bound `T: B` is an obligation the lint re-checks on **every** explicit
type argument — at the template (against `α`) and at each instantiation
(against the substituted `τ`). The elaborator's E315 refusals (argument
violates a bound, or no argument can be inferred) must coincide with the
lint's refusals on the elaborated `e [τ]`: same programs refused, same
obligation named.

```
C ::= α : B (+ P)?            bound B on a type variable, optional epistemic contract P
B ::= Trait                   a trait with a known method set
P ::= PreservesNoK | …        contract on the bound methods' source summaries (§4)
```

Checking rule (template): `Γ; π ⊢ e : τ` extends with `α : B (+ P)?`; an
operation through the bound (e.g. `x * y` with `α : Mul`) types against
the method's declared signature, and its source summary is the hole
described in §4. Checking rule (instantiation): `e [τ]` re-checks each
`τ` against every `C` on its `α`; failure is refused at the use site, and
an instance is never more precise than its template (obligation (e):
E230/E314 refusals of the template survive substitution).

## 4. Epistemic contracts on bounds (decision 10, shape hook)

Per decision 10, a bound may carry a contract on its methods' source
summaries (e.g. `T: Mul + PreservesNoK`: if no operand carries a Knightian
source, neither does the result). Shape consequences for P1:

- The contract `P` is part of the `where` obligation, not a side table:
  it travels with `tabs` so the template, the lint, and each `impl` check
  all read the same obligation.
- The template is typed against `P`: a `require` fed through a hole types
  iff `P` guarantees it.
- Each `impl` is checked against the `P` of every bound it satisfies; an
  impl that injects a hidden Knightian source is refused at the impl.

The contract language itself (which `P` exist, their exact summary
semantics) is E11–E13 detail, not P1. P1 reserves only the position. The
witness `p1_bound_method_hole.sio` (§6) pins the shape: one hole per bound
method, filled at instantiation.

NOT decided here (still proposed in ADR-033 decision 10): summary
representation as IFDS relations, and source-driven residue — the latter
already landed 2026-12-04 in `SC_GRAMMAR_AND_TYPING.md` §4 and is assumed,
not re-decided.

## 5. Non-goals (explicitly out of P1)

- Lean `SCCore.lean` extension with `typeOf` + re-proved (a)/(b) — E11.
- Core Lint in Sounio + OCaml twin + three-way agreement — E12/E13.
- Parser node ids (ADR-033 prereq 3) — separate track, not P1.
- Slice implementation (free fns, impls, callbacks, structs) — starts at
  slice 1 after this gate; partial coverage answers `uncovered`
  (Undecided-u), never agreement.
- `.hi`-style per-module interfaces — out of scope (decision 7).

## 6. Corpus

`tests/sc_generic_p1/`: nine surface witnesses, one per shape point. Each
header names the SC node it exercises. Valid witnesses must
`./bin/souc check` clean on the old pipeline today (they pin elaborator
inputs, not new-pipeline outputs); the one refused witness pins the
E315/lint coincidence requirement. Not wired to CI in P1.

| Witness | Shape point | ADR-033 slice |
|---|---|---|
| `p1_identity_infer.sio` | inferred args become `e [τ]` | 1 |
| `p1_turbofish_explicit.sio` | written turbofish is the same node | 1 |
| `p1_bound_valid.sio` | bound obligation discharged | 1 |
| `p1_bound_refused.sio` | E315 ⟺ lint refusal (must coincide) | 1 |
| `p1_assoc_impl.sio` | impl `tabs` outer, assoc fn, impl turbofish order | 2 |
| `p1_method_nocapture.sio` | method `tabs` inner shadows nothing | 2 |
| `p1_callback_tuple.sio` | fn-typed params, rebuilt signatures, tuples | 3 |
| `p1_phantom_struct.sio` | phantom `α` (unused in fields) | 4 |
| `p1_bound_method_hole.sio` | one hole per bound method (§4) | 4 + decision 10 |

## 7. Gate checklist (what the founder approves)

1. The three nodes (`α`, `e [τ]`, `where` obligations) and their
   positions — anything missing for slices 1–4?
2. The coincidence requirement (E315 ⟺ lint refusal) as the switch-criterion
   hook for layer (a).
3. The contract position in `where` (§4) — enough of decision 10 for E11
   to start, or must the `P` language be fixed here?
4. The corpus: does one witness per shape point suffice, or are further
   surface shapes needed before E11?

After approval: E11 (Lean extension + re-proved theorems with
`#print axioms`), E12 (Sounio Core Lint), E13 (OCaml twin + three-way
agreement on this corpus).

## 8. Addendum E11 (gate conditions fixed; minimal P)

This section fixes what the gate required before any theorem is proved.
It is normative for E11 (`formal/SCCore.lean` §§13–14); E12/E13 extend it,
never reinterpret it.

### 8.1 Minimal P: only `PreservesNoK`

The contract language has exactly one contract:

```
P ::= PreservesNoK
```

`PreservesNoK` on a bound method `m`: if no operand carries a Knightian
source, neither does the result. It says nothing about aleatory sources:
the method may introduce aleatory uncertainty of its own, so the hole's
A set is always `Unknown`. Future contracts are new `P` constructors with
their own typing rules (E12+); E11 proves nothing about them.

Impl-side checking ("each `impl` is checked against the `P` of every
bound it satisfies", §4) lives at impl definitions, outside the SC
fragment: the fragment models the call side. What the fragment checks is
the template side (the hole rule below) and the discharge side (arity of
`e [τ]` against `tabs`, declared bounds of hole callees).

### 8.2 The hole typing rule (template side)

A use of a bound method is `bound-op(α, m, a)`: method `m` of the bound
on `α`, applied to operand `a`. In the fragment it is `Expr.mcall tv m a`
(`tv` indexes the `where` clause, `m` the method, both `Nat`). The rule:

```
Δ ∋ (α : B + PreservesNoK)         Γ; π; Δ ⊢ a : τ_a
──────────────────────────────────────────────────── (Hole-PreservesNoK)
Γ; π; Δ ⊢ bound-op(α, m, a) : Knowledge[A_h; K_h] with untracked form,
  τ_a = num               → A_h = Unknown, K_h = ∅, form tracked-empty
  τ_a = Knowledge[A;K],f  → A_h = Unknown; K_h = ∅ and form tracked-empty
                            iff K = ∅ and f is quiet (not live);
                            else K_h = Unknown, form untracked
  τ_a = α' (abstract)     → A_h = K_h = Unknown, form untracked
  τ_a = pair              → A_h = K_h = Unknown, form untracked
                           (conservative open hole; projecting first
                           is surface guidance, E12)
```

Consequences, all kernel-checked in E11:

- A `require` fed through a hole types **iff** the contract guarantees
  it: the operand is concretely Knightian-clean (first two rows, clean
  sub-case). An abstract operand never discharges (third row), however
  clean its instantiation may later be.
- The hole's A set is always `Unknown`: `PreservesNoK` constrains only
  the Knightian side. A `requireExact` through a hole is therefore always
  refused.
- Calling through an undeclared bound (`α` not in `Δ`) is refused
  (E315 class): bounds do real work in the fragment, not just the
  contract.

At run time the method is unknown code, modelled as an oracle
(`μ m v`, mirroring `opq`/`orc`): a method oracle returns a Knowledge
value built from propagated or fresh-residue terms, and — the runtime
content of `PreservesNoK` — introduces no Knightian term when the
operand's Knightian form is quiet (`MethOK`, `formal/SCCore.lean` §13).

### 8.3 Scope and capture of `α` (fixed)

- `tvar α`: `α` is bound by the nearest enclosing item `tabs` of arity
  `n`; well-scoped iff `α < n`. Types never bind: `Knowledge[A; K]` sets
  range over sources (`Src`), never over type variables.
- `mcall tv m a`: `tv` is bound by the nearest enclosing item `where`
  (`Δ`); well-scoped iff `tv < Δ.length`. A `where` entry constrains one
  of the item's own `tabs` parameters (entry index `< n`).
- Capture is impossible by construction: `tabs`/`where` bind at items,
  and no `Expr` constructor binds a type variable (no first-class
  polymorphism, §1), so substitution never goes under a type binder. E11
  proves scope preservation (`substTy_WFT`); there is no capture lemma to
  prove because there is no binder to capture under.

### 8.4 What (e) covers (no vacuous reading)

Monomorphization substitutes the item's type parameters. Hole summaries
contain no type variables (sets range over `Src`), so substitution keeps
every set and every refusal — **except where it fills a hole**: replacing
an abstract hole receiver by a concretely clean type discharges the hole
by design (that is the "filled at instantiation" half of decision 10,
i.e. linking, not silent refinement). E11 proves:

- `(e) mono_subst`: substitution preserves typing at the substituted
  type, with identical source sets and surviving refusals, for
  substitutions that fill no hole (a global hypothesis on `σ`, stated not
  hidden; generic-to-generic substitution never fills, so it is an
  unconditional corollary);
- `hole_fill_clean`: filling a hole with a clean instantiation refines
  soundly (the instance is still well typed; a `require` may flip from
  refused to accepted — kernel witness, not a silent exception).
