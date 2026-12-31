<!-- docs:meta
topic_id: repo.docs.compiler.sc-grammar-and-typing
authority: repo_only
audience: contributors
last_validated: 2026-12-09
validated_by: claude
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-grammar-and-typing
-->

# Sounio Core (SC): grammar and typing rules — ADR-032 step 1

This is the step-1 artifact of [ADR-032](../decisions/adr-032-epistemic-typed-core.md). The ADR names three parts: this document, the Lean fragment [`formal/SCCore.lean`](../../formal/SCCore.lean), and the step-1 witness programs. §1–§4 specify SC. §5 states what the Lean fragment covers and proves. §6 lists the obligations, each with its status.

Claim labels follow the project's convention: OBSERVED (seen in a run), ESTABLISHED (proved or measured with a stated model), NOT ESTABLISHED.

## 1. Shape: a graph with explicit effect edges

ADR-032 decision 1 (2026-11-25) fixes the shape. An SC module is a directed graph.

- **Nodes** carry a canonical id (§3) and one of the constructors in §2.
- **Data edges** run from an operand to its use. A value shared by two uses is one node with two outgoing data edges. In tree notation this is a `let`: sharing is expressed by binding, never by duplicating a subtree.
- **Effect edges** order the nodes that perform effects (`IO`, `Mut`, `Alloc`, `Panic`, `Div`, `Epistemic`). They form a chain per function body, so the lint, the semantics and the lowerer all read the order from the same structure (Bračevac-style).
- **Source edges** run from each Knowledge-typed node to the Knightian sources (§3) its value may carry. Statically they appear as the K set of the node's type (§4).

The tree notation below is the textual form of this graph, and it is the form the Lean fragment uses.

## 2. Grammar

```
e ::= n                          integer literal (Lean coefficient domain)
    | knight(s, lo, hi, id)          named Knightian source s with declared bounds
    | gauss(s, sd)               named aleatory source s (GUM standard uncertainty)
    | x                          variable
    | let x = e in e             sharing (one node, many uses)
    | e + e | e - e              linear
    | c * e                      scaling by a constant
    | e *ₙ e                     bilinear at node n (may create a residue)
    | f@ₛ(e)                     call of an analysed function at call site s
    | opaque f(e)                call summarised as Unknown (recursion, extern)
    | require(e)                 precise requirement: no live Knightian term (E230/E313/E314)
    | requireExact(e)            exact requirement: no source at all
    | (e, e)                     aggregate (pairs in the Lean fragment)
    | e.fᵢ                       field projection (e.0, e.1 in the Lean fragment)
```

Function bodies are SC expressions whose parameters are variables. Every function is defined before its callers, a rule Sounio's surface syntax already enforces, so analysed calls are well-founded. A function that calls itself, directly or through others, or whose body is unavailable, is reached only through `opaque`.

## 3. Sources and canonical identity

```
src ::= quantity(n) | occurrence(n,key) | fresh(n,π)
id  ::= quantity | occurrence(key)
key ::= io(digest,row) | author(label)
π   ::= [] | site :: π
```

Names, keys, nodes and sites use natural numbers. Knight chooses the source by applying its identity to its name. Gauss uses quantity(n). The whole-program Knight declaration table checks bounds by name across identities and keys, independently of import order (E314). Knight checks lo ≤ hi locally and refuses inverted bounds with E314. Only quantities and io occurrences can cancel by identity. A fresh residue is identified by its node and the entire path, innermost site first.
- Canonical ids (ADR-032 decision 3) are what step 2 must produce: the node id `n` from the parser and the call site `s`. They must not depend on module load order.

## 4. Types and typing rules

```
S ::= Known(S)   (S a finite set of sources)   |   Unknown
τ ::= num | Knowledge[A;K;f] | (τ,τ)
f ::= none | some [(src,integer), ...]
```

Write ∅ for Known(empty), U for Unknown and T(A,K,f) for Knowledge. Join is extensional union (Lean concatenates representation lists), with U absorbing. Forms are ordered raw lists. Concatenation and coefficient scaling lift strictly over none. To test liveness, sum coefficients by source for releasing identities, retaining each non-releasing coefficient separately. Any nonzero result is live. Normalization for this test never edits the type. Coefficients are mathematical integers throughout parsing, scaling and normalization: a consumer unable to represent a value must stop with exit status 2 and no verdict before wraparound or an incorrect release can occur.

In the judgement Γ;π ⊢ e : τ the following rows give operand premises and the resulting type. Unlisted operand shapes fail.

| Rule | Premises | Conclusion |
|---|---|---|
| Lit | integer | num |
| Knight | consistent declarations, lo ≤ hi, source h selected by id | T(∅,{h},some [(h,1)]) |
| Gauss | source h = quantity(s) | T({h},∅,some []) |
| Var | x bound | Γ(x) |
| Let | type initializer, then body under Γ extended with its type | body type |
| Add/Sub | for subtraction first scale the right type by −1 | two nums give num, one num forwards the other scalar, two tracked operands join each set and concatenate forms left to right |
| Scale | literal integer and scalar | num stays num, tracked retains sets and scales its form |
| Mul | node n, scalar operands | two nums give num. One num forwards tracked sets and retains only some [] (all other forms become none). Two tracked operands with all sets empty give T(∅,∅,some []). Otherwise join each set with its counterpart, add fresh(n,π) to A and also to K unless both K inputs are empty. Result form is some [] iff both raw forms are some [], otherwise none. |
| Pair | both operands typed | pair of their types |
| Proj | pair | selected component type |
| Call | argument typed, body typed with only its parameter bound to the argument type under site::π | body type |
| Opaque | argument typed | T(U,U,none) |
| Require | num or tracked with K empty or a known non-live form | num |
| RequireExact | num or tracked with A and K both empty | num |

**Scalar boundary (#3944).** These are separate checks over ScalarTy in Lean, outside Expr and the sc_sound induction. num embeds as exact, Knowledge as tracked. A discarded scalar carries the nonempty reason and center, with empty source sets and no terms. Pairs do not embed.

| Boundary | Premises | Result |
|---|---|---|
| Drop | checked scalar, supplied nonempty reason | discarded(reason), otherwise E351 |
| Precise / exact | discarded(reason) | precise admits it, exact refuses E352 |
| Truncate | scalar, declared method | accept |
| Truncate | unresolved method name | E353 |
| Truncate | omitted method | E350 if either set is known nonempty, including zero-coefficient terms. Otherwise if either set is Unknown, check actual terms at runtime (E350 on any term). Otherwise accept. |

A variance shadow is selected iff some operand has a known nonempty set. D25 measure(center,name,sd) rejects literal sd=0 before constructing Lit + Gauss (diagnostic unnumbered in Lean). The core Gauss constructor itself has no such guard.

**Summaries.** The Call rule types the callee's body under the extended path `s::π`. A summary is a memoised form of that rule: the parameter sets it forwards, the named sources it declares, and the fresh nodes that the call site instantiates with `s`. The Lean fragment uses the rule itself. Proving the summary-as-data form equal to it is NOT ESTABLISHED (§5).

**Projection.** A projection's type is the field's own type, not the join over the aggregate. This is ADR-032's per-field projection, and it is proved for pairs in the Lean fragment (`proj_carries_field_set`, §5).

## 5. The Lean fragment (`formal/SCCore.lean`)

For the extended fragment of §7, soundness admits exactly fuel exhaustion, a value of the static type, or E350 raised by a residual `checkTerms` truncation guard.

**Covered.**
- Literals, variables and `let`.
- Two named sources: `knight` (Knightian, with declared bounds and a declared identity, §5.1) and `gauss` (aleatory).
- Arithmetic: `+`, `-`, constant scaling, and bilinear `*ₙ` with a fresh residue.
- Pairs with per-field projection (`fst`, `snd`).
- Calls to earlier-defined functions, instantiated per call path, and `opaque` calls.
- `require` (no Knightian term that is not provably zero, §5.1) and `requireExact` (no source at all).

Runtime values are affine forms: a centre plus terms `(src, lo, hi, coefficient, kind)`, where kind is aleatory or Knightian, plus pairs of values. The types carry A, K and the optional raw Knightian form. A runtime term must lie in the static set of its own kind.

The residue of a bilinear node is **source-driven** (2026-12-04). At run time it is created only when at least one operand carries a term; a product of two term-free values is exact. Statically it enters A unless all four input sets are `Known(∅)`, and it enters K as well unless both operands' K sets are `Known(∅)`, in which case no Knightian term can reach the product. Until 2026-12-04 the rule was shape-driven: any product of two Knowledge values created a zero-width residue and typed it in A. The change makes one source summary serve every instantiation of a generic, whether a type parameter becomes `num` or `Knowledge` (ADR-033, decision 10). In closed programs of this fragment it is invisible, because no closed Expr produces tracked empty sets; it shows on open terms, which the examples at the end of `SCCore.lean` exercise. Evaluation is big-step with fuel. A runtime `conflict` check refuses a term list that holds two Knightian terms of one named source with different bounds.

**Not covered** (each stated, none hidden):
- **Summaries as data.** The fragment types a call by instantiating the callee's body under the call path. A summary is a memoised form of that rule, but the bilinear rule branches on whether the argument's K set is empty. A summary therefore has to carry that condition symbolically. Proving it equal to body instantiation is open: NOT ESTABLISHED.
- Core Lint.
- Semantic refinement (theorem d).
- f64 rounding: coefficients are integers, so the algebra is exact.

**Theorems.** The prediction, written before each check, was no `sorry` and axioms ⊆ {propext, Quot.sound, Classical.choice}. Both checks were OBSERVED on 2026-11-26 with Lean 4.33.0, first for the K-only fragment (#3745) and then for this one. The prediction held both times. No `Classical.choice` appears.

| Theorem | Statement | `#print axioms` |
|---|---|---|
| `sc_sound` — (a) | If `typeOf … e = some τ` and the environment's values have their types, then `eval` either runs out of fuel or returns `v` with `HasTy v τ`: every runtime term lies in the static set of its kind. So evaluation is never `stuck`, never `imprecise` and never `conflict` under consistent declarations and an admissible oracle. | propext, Quot.sound |
| `require_never_imprecise` — (b, E230) | A `require` the checker types never fails at run time as imprecise. | propext, Quot.sound |
| `requireExact_never_imprecise` — (b) | Neither does a typed `requireExact`. | propext, Quot.sound |
| `consistent_never_conflict` — (b, E314) | If the program's named-bound table is consistent, no runtime term list holds two Knightian terms of one named source with different bounds. | propext, Quot.sound |
| `opaque_refused_at_require` — (b, Unknown) | `require(opaque f(e))` is never typed. | propext |
| `proj_carries_field_set` | The type of `fst e` (resp. `snd e`) is exactly the first (second) field's type, not a join over the aggregate. | propext |
| `consistentB_sound` | The decidable E314 check implies the consistency hypothesis. | propext, Quot.sound |
| `consistent_perm` | Consistency is invariant under permutation of the declarations, so import order is irrelevant to E314. | propext |

`sc_sound` rests on an invariant with two parts:
- A value's runtime sources of each kind are contained in that kind's static set (`HasTy`).
- Every runtime named Knightian term carries bounds that appear in the program's declaration table (`NamedOK`).

This static/dynamic correspondence is what makes the refusals sound.

Without declared identity the checker could not model cancellation: `k - k` has type `Known{k}` and is refused. Amendment A1 changes this; see §5.1. The checker is still **sound, not complete**: it may refuse a value whose sources cancel at run time, and it never accepts a value that carries a Knightian term that is not provably zero. An aleatory value passes `require`, because a GUM uncertainty is a precise bound. It does not pass `requireExact`.

### 5.1 Declared Knightian identity and release of the Knightian precise-requirement refusal (E314) (ADR-032 Amendment A1)

[ADR-032 Amendment A1](../decisions/adr-032-epistemic-typed-core.md) (A1.3 and A1.4) is modelled in `formal/SCCore.lean`. Status of the Amendment: Proposed. This section states what the Lean model proves. Madaros implements A1.4 (declared identity) and A1.3 (release, below); the Lean model is not generated from the compiler.

**Madaros, A1.3.** The in-place checker keeps, per Knightian value, a form `(source slot, exact rational p/q)` (`check/noise_sets.sio`, `kf_*`), built from `knight(..)`, `+`, `-` and multiplication by a literal constant. Decimal literals are read as rationals from their source text (`float_decimal_pack_from_source`), never from the binary64 value. A `quantity` source merges by slot; an `author` occurrence never merges. A value whose every coefficient is 0 is *released*: the precision requirement sees an empty Knightian set, its epsilon is 0 when nothing aleatory is mixed in, the sources stay in the type (printed `[released]`, listed under `SOUNIO_NS_TRACE=1` as `Zd`/`Zc`), and the lowerer clears the affine handle of that expression. Anything else (a product of two Knightian values, a non-literal factor, a `var`, a branch join, a call result, an exact-arithmetic overflow, a full table) has no form and keeps today's refusal. In Madaros `require(e)` is spelled as passing `e` to a parameter typed `Knowledge[f64, ε < x]`, and its refusal for a live Knightian term is E314.

- **Declared identity.** `knight n lo hi id` carries `id : Ident`, either `quantity` (one unknown shared by name) or `occurrence key`. A source is `quantity n`, `occurrence n key` or a fresh residue. A key is `io digest row` (only the dataset reader yields one in the language) or `author label`; a declared join is modelled as an `author` key.
- **Release only where identity is proved.** `quantity` and `io` sources release; `author` keys and fresh residues never do. E314 ranges over the name of a quantity and of an occurrence alike.
- **Normal form and liveness.** The Knightian terms of a value form a list of `(source, coefficient)` pairs. `normF` merges releasing entries with equal source by summing their coefficients and drops a merged sum of 0 (`Zc`); it keeps non-releasing entries as they are, in order. A form is `live` when its normal form has a non-zero coefficient. The decision is symbolic, on integer coefficients; it never compares a float. `scaleV` and `addV` still keep every term, so `0 × U` keeps U's term with coefficient 0 (A1.2); a coefficient that was multiplied by the literal `0` is the `Zd` case and merges to a dropped entry the same way.
- **Run time and checker.** `require` fails as imprecise exactly when the runtime form is live. Each static `Knowledge` type carries the form `f : Option (List (Src × Int))`, mirroring the runtime list: `knight` gives `some [(src, 1)]`, `gauss` and literals `some []`, `+` concatenates, `-` concatenates the negated right side, scaling multiplies the coefficients, a product with a residue is `some []` only when each Knightian side is `some []`, and anything else (including opaque calls) is `none`. The checker accepts `require` when the K set is empty, or when `f = some l` and `l` is not live.

**Theorems added or re-proved** (axioms ⊆ {propext, Quot.sound} for each, listed in `formal/AxiomReport.lean`):

| Theorem | Statement |
|---|---|
| `sc_sound`, `require_never_imprecise`, `requireExact_never_imprecise`, `consistent_never_conflict`, `opaque_refused_at_require`, `proj_carries_field_set`, `consistentB_sound`, `consistent_perm` | Re-proved. `HasTy` gains a conjunct: if the static form is `some l`, the runtime Knightian form equals `l`. With it, the soundness of `require` is a rewrite. |
| `normF_releasing_coeff` | For a releasing source, its coefficient in `normF l` is its sum over `l`. |
| `normF_nonreleasing` | The non-releasing entries of `normF l` are those of `l`, in order. |
| `require_refused_iff` | If `typeOf … a = some (.kn A K f)`, the checker refuses `require a` iff `K ≠ known []` and (`f = none` or `f = some l` with `live l`). |
| `author_never_releases` | If every entry of `l` has a non-releasing source and one has a non-zero coefficient, `live l`. It holds for every author name and key; `author_knight_refused` and `author_sub_self_refused` state it for the expression. |
| `no_invented_cancellation` | Liveness never drops a non-releasing entry with a non-zero coefficient. |

**Witnesses** (named theorems, by `rfl`; each pins the checker verdict and the run-time value or error). Bounds `[0, 1]` throughout:

| Witness | Program | Verdict |
|---|---|---|
| `w1_quantity_self` | `let x = knight q quantity in require (x - x)` | accepted, evaluates to 0 |
| `w2_quantity_shared` | `require (knight q quantity - knight q quantity)` (two separate declarations) | accepted, 0 |
| `w2_io_same` | the same `io` key on both sides | accepted, 0 |
| `w2_io_distinct` | `io d 1` against `io d 2` | refused (E314), `imprecise` at run time |
| `w2_author_same` | the same `author 7` on both sides | refused, `imprecise` |
| `w3_distinct_names` | `q - r` | refused, `imprecise` |
| `zd_scale_zero` | `require (scale 0 (knight q quantity))` | accepted, 0 |

**Not represented, and assumed.**
- E335 (a Knightian source with no `identity:`) and E337 (`occurrence` given a key that is not an `ObsKey` or `author(...)`) are unrepresentable in the model: `Expr.knight` always carries an `Ident`, and `Key` has only two constructors. Those are refusals before this fragment starts.
- The model lets a program write an `io` key directly; in the language only the reader yields one. Equality of `io` keys is **assumed** to be datum identity (same digest and same row). That is the reader station's obligation (A1.6.4, ADR-036 S2); nothing here proves it. If the reader does not guarantee it, `w2_io_same` accepts a program that it should refuse.

Run it: `cd formal && lake build SCCore && lake env lean AxiomReport.lean`, or the CI step `scripts/ci/lean_axiom_report.sh`.

### 5.2 Generic templates and dictionary entry

`SCCore.Generic` checks rigid item parameters, every explicit bound, simultaneous type and path substitution, nominal dictionaries, structural Precise, both Knowledge representatives, independent Self input matching at Knowledge, ordinary Self-result refinement, sealing, and all four tracked-result contracts. The checker retains a plan for each accepted function and each checked method representative. Instantiation selects the dictionary and its binder, evaluates the operand once, and enters the body through an identity widen at Knowledge heads. It keeps the caller's declared view and the representative's residual truncation plan. The executable `sc-core-check FILE.scg` checks the whole module and prints its static judgement.

`Generic.sc_sound` applies to the closed, certified judgement `Generic.typeOf`. Evaluation returns a value at the certified type with consistent named bounds, exhausts fuel, or refuses at a residual E350 guard. For E350 the theorem supplies the instantiated code and a `GuardReached` witness for its executed path to a nonempty term list. The kernel reduction `Generic.residual_trunc_counterexample` exhibits that third outcome on `G1_residual_trunc`. The value-or-fuel conclusion holds under guard success (`Generic.sc_sound_of_guard_success`). The four refusal theorems are `Generic.require_never_imprecise`, `Generic.requireExact_never_imprecise`, `Generic.consistent_never_conflict`, and `Generic.opaque_refused_at_require`. The open checker `Generic.infer` and closed instance validation are distinct judgements. Deriving every instance certificate from open checking alone remains part of (e).

## 6. Step-1 obligations (ADR-032 §Plan, item 1)

| Obligation | Status |
|---|---|
| Repeated identity calls preserve one shared source | ESTABLISHED in the fragment: a kernel-checked `example` (`id(k) - id(k)` carries two terms of `quantity 3`, coefficients `+1` and `−1`). In the compiler: #3748's `ident_repeated_id_e230` and #3741's `epi006_knight_same`. |
| Two calls that create fresh residues do not cancel | ESTABLISHED in the fragment (`fresh 7 [1] ≠ fresh 7 [2]`; residues are instantiated per call path). In the compiler: OBSERVED on #3748, `ident_fresh_per_call_no_cancel`. |
| Imported named source: same bounds agree, conflicting bounds refuse (E314) | ESTABLISHED: the `consistentB` examples plus `consistent_never_conflict`. Surface witness: `epi006_knight_import_conflict` (#3741). |
| `Unknown` (recursion) does not satisfy a precise requirement | ESTABLISHED: `opaque_refused_at_require`. |
| Reordering imports leaves identities and results unchanged | ESTABLISHED for E314 (`consistent_perm`), and by construction for declared identities. For `fresh(n,π)` it depends on canonical node ids that do not depend on load order (step 2). In the compiler: OBSERVED on #3748, `ident_import_order_ab/ba`. |
| A field projection carries the field's set | ESTABLISHED in the fragment: `proj_carries_field_set`, plus the witness `require (snd ⟨knight 3, 7⟩)` accepted while `require (fst …)` is refused. In the compiler: OBSERVED on #3748, `ident_struct_field_projection_precise`. |
| A and K are kept apart; an aleatory value meets `require` but not `requireExact` | ESTABLISHED in the fragment: the `typeOf` examples for `k3 + g5`, `require g5`, `requireExact g5`, and the square of an aleatory value (whose residue stays in A). |
| A type-correct, value-changing rewrite passes Core Lint and fails semantic refinement | Needs Core Lint and theorem (d). NOT ESTABLISHED; depends on step 2. |
| Generic type application, repeated evidence checks and path substitution agree across three implementations | ESTABLISHED across four independent implementations: Lean (`formal/SCCoreCheck.lean`), OCaml (`tools/sc_lint_ml/`), native Sounio (`tools/sc_lint/sc_lint.sio`), and C++23 (`tests/oracles/sc_generic/sc_lint_twin.cpp`); 109/109 verdict witnesses + R2 + malformed + C5 sabotage gated by `scripts/ci/sc_generic_core_lint_gate.sh` (mandatory 3-way `sounio,cpp23,ocaml` under `SC_LINT_REQUIRE_3WAY=1` in `Fast Checks`, mandatory 4-way `sounio,cpp23,ocaml,lean4` under `SC_LINT_REQUIRE_4WAY=1` in `Bootstrap Proofs`). |
| Internal `self-hosted/` AST → `# G1` `SCG` emission (`--emit-scg` / `check --emit-scg`) agrees 4-way with Madaros diagnostics | ESTABLISHED for the unspecialized epistemic + generic fragment via `self-hosted/check/scg_emit.sio` wired into `self-hosted/compiler/main.sio`: `scripts/ci/madaros_emit_scg_4way_gate.sh` passes `16/16` cases across `sounio,cpp23,ocaml,lean4` (including exact source-text rational LCM clearing for `0.1*x + 0.2*x - 0.3*x` vs `-0.300001*x`, `author()` non-cancellation, conflicting-bounds `E314`, fail-closed loop refusal, and two live Cleveland Clinic clinical gates). |
| Tracked contract views, including frozen conditional views, and refusal of a K-injecting impl | ESTABLISHED by `Generic.contract_view_sound`, `Generic.frozen_contract_sound`, `Generic.impl_noK_refused`, `Generic.impl_conditional_top_refused`, and `Generic.impl_preservesNoK_refused`. |
| Instance preservation (e) for the full monomorphization pass | NOT ESTABLISHED |
| Scalar Precise evidence survives substitution: for every closing substitution satisfying the binder bounds, a rigid Precise leaf becomes a scalar admitted by Require with result num. Every PreservesNoK input condition proved using these leaves still holds after substitution. | ESTABLISHED by `Generic.application_closing`, `Generic.precise_subst_require` and `Generic.allPrecise_subst`, including discard. |
| Widen preserves value typing: for every closed SCG value v and closed types t,r, HasTy v t and t ⊑ r imply HasTy v r (§7). | ESTABLISHED by `Generic.widen_preserves` for the extended value and type relation. |
| Variance shadows across dictionary entry: instance lowering must use the actual argument's source sets for shadow selection, or treat Unknown as selecting a shadow. | NOT ESTABLISHED. Owed by the specialization slices. The choice is open. Lean’s `emitShadow` selects iff some operand has a known nonempty A or K. Entry can hide that fact. |

Decision 3 of ADR-032 asks for (a) and (b) to be closed before step 3. Both are closed **for this fragment**, including fields, which step 3 lowers first. Summaries as data are the remaining extension before step 3's call construct.

## 7. Generic extension

P1 specifies elaborated SC. Decision 3 solves metavariables upstream. Decision 4 checks every item, including unused templates, before specialization. A template parameter is a rigid type, never inferred from a use. An impl supplies code for a summary hole. Its body cannot strengthen the summary visible to callers.

| Rule | Premises | Conclusion |
|---|---|---|
| Bound | fresh name in the bound namespace (Precise is predeclared), distinct methods, well-scoped signatures | register a nominal bound and one hole per qualified method per constrained parameter |
| Impl | earlier nominal bound B (impl Precise is E315), unique valid head h for B, exactly its declared methods | check each body and contract at declaration as specified below, then register (B,h). Invalid heads, duplicates, method signature and contract failures give E315 |
| Evidence | for a rigid type variable its binder lists B. For a closed type use the scalar test below if B is Precise, otherwise match an earlier nominal (B,h) by head | the argument satisfies B. Only nominal evidence supplies a method dictionary |
| Abstract | distinct fresh type parameters, bounds in scope, body checks with these rigid types and its single annotated parameter | bind function to the inferred result type expression with its path parameter and method holes |
| Apply | equal arity, Evidence for **every** listed bound of **every** explicit argument on each application, operand type equals substituted parameter type | instantiate the checked result by simultaneous capture-free substitution and path replacement πbody := site::π. Failed evidence is E315 |
| Require (rigid Precise) | operand has rigid type T and T’s binder lists Precise | require(operand) : num |
| Method | qualified method, dictionary evidence and matching operand as below | enter the selected impl at its checked input type. Export only the specified caller view |
| Widen (elaborated only) | Γ;π ⊢ e : t and t ⊑ r | Γ;π ⊢ widen[r](e) : r. Evaluate e once and return its value unchanged |

Only item binders introduce type variables. A bare variable admits Var, Let, forwarding, method dispatch and pairing. Proj requires a visible pair. The generic Require rule uses binder evidence. Other scalar operations keep their existing operand premises. Check without enumerating future impls. Substitution replaces leaves in types (recursively in pairs) and replaces the abstract path tail in fresh identities. A type argument pushes no site. Only the ordinary value call pushes one. A hole owns no fresh identity visible to its caller. Forwarding a type variable therefore preserves its entire substituted type including a discard trace. Checking an instance never reruns a refused template with extra information.

### The scalar bound Precise

`Precise` is the sole structural bound. It is in scope before the first item, has no methods and creates no hole or dictionary. At a closed explicit type argument its evidence is decided as follows.

| Argument type | Evidence for Precise |
|---|---|
| num or D(reason) | yes |
| K[A;K;f] | exactly when K is Known(∅), for any A and f |
| pair | never, including (num,num) |

Unknown K and known nonempty K both fail, even with a known non-live raw form. Apply checks Precise alongside every other listed bound on every explicit argument, including a rigid type forwarded to another template. A rigid variable supplies this evidence exactly when its own binder lists Precise. Failed evidence is E315 at the application, before checking its value operand. A user declaration cannot replace the built-in bound, and any impl for Precise is E315, regardless of head or methods. The wire reader also recognizes empty braces on a declaration or impl of Precise to report this declaration error.

**Substitution at Require.** If `e : T` and T’s binder lists Precise, the template derives `require(e) : num`. At each closed instance, Apply has checked the type substituted for T. For num, §4 Require uses its numeric premise. For D(reason), the scalar boundary admits the discarded center and returns num. For Knowledge, evidence supplies §4 Require’s empty-K premise: every runtime Knightian term would have to belong to the empty set. In all three cases the substituted operand admits the same result num. No pair can reach this rule through the binder. This is the hand argument for the §6 obligation; specialization retains the checked derivation. A rigid `requireExact(e)` still fails E230, because Precise does not establish empty A or exclude a discard trace.

A value may have type (T,U) with T:Precise and U:Precise. PreservesNoK tests the two leaves independently; the pair itself cannot be passed as a Precise type argument or consumed by Require. At a rigid leaf, evidence belongs to the variable whose binder promises it. An ordinary method result of type seal(T) remains opaque. Require on that result fails E314 even if T’s binder lists Precise.

### Dictionary entry and the two representatives

The founder’s decision of 2026-12-20 replaces impls keyed by exact source sets. It introduces no set variables. A head is `num`, `D(reason)`, `Knowledge` or a pair of heads. The first two match only themselves (including the reason). Knowledge matches every closed tracked type, and pair matching recurses with both components required. An explicit K[A;K;f] anywhere in a head is refused E315, even if both sets and the form are unknown. Thus a closed tracked argument satisfies a nominal bound B exactly when an earlier `impl B for Knowledge` exists. Two heads for B that match the same closed type are identical by induction on its shape. A duplicate is E315. An open composite still supplies no evidence.

At ordinary dispatch substitute the dispatch type for every Self in the signature and require exact operand type equality. In particular, dispatch at a closed K requires that **every** Self occurrence in the input have that very type. At `B.m[Knowledge](e)` select the earlier (B,Knowledge) dictionary and match each Self occurrence in the input independently against any visibly tracked type. Check every fixed input component by equality and descend through pairs. Thus two Self operands may have different sources. This spelling does not expose a hidden rigid type. For a rigid dispatch argument use binder evidence as before and resolve the dictionary at instantiation.

Write t ⊑ r for the following reflexive order. Known(S) ⊑ Known(S′) iff S ⊆ S′, and every set is below Unknown. A known raw form is below itself and none, and none is below only itself. Compare all three tracked fields componentwise. Compare pairs componentwise, num only with num and D(reason) only with the identical discard type. There are no other comparisons. The P2 obligation in §6 follows by hand from the shape of HasTy: enlarging either set retains membership of every runtime term of that kind. If the target form is some l, the source form must already be some l, so the runtime Knightian list equals l. Target none requires no list equality. Pairs use the argument on each field. Numeric values and discard traces keep their type and value.

For an impl head containing Knowledge, form the receiver representative by replacing **only the Knowledge leaves of the head** with T(U,U,none), preserving its pair structure, nums and discard reasons. Substitute that representative for every Self in the declared input to obtain r. In particular, fixed K annotations outside Self keep all their fields. With only x:r in scope, check the body at declaration for result shape, the declared ordinary result as specified below, and any unconditional contract. For a head without Knowledge, bind only x at the exact declared input after Self substitution, then check the body and contract there once.

For PreservesNoK on a head containing Knowledge, also check the body at declaration under x:r′, constructed in the same way with T(U,∅,none). Both checks must yield a tracked result. If the condition in the contract table holds at r′, its result must have empty K. A fixed input leaf can make the condition false even at r′. Failure of this second typing or proof is E315 at the impl, even when the top check succeeded. Body errors at the first check retain their expression diagnostic (for example E314 at require(x)); a typed body failing its contract gives E315. All declaration checks precede registration, including for unused methods.

At instance entry to a dictionary whose head contains Knowledge, let t be the actual operand type. Use `let x = widen[r](e) in body` with the derivation already checked at r. For PreservesNoK use r′ and its checked derivation when the actual input meets the condition, otherwise r. The caller retains its frozen contract view even if a concrete instance selects r′. Matching gives t ⊑ r, or t ⊑ r′ in the conditional case: each varying leaf then has empty K and all fixed components match. Each body therefore receives exactly its checked binder type. Preserve the checks and call paths in the selected derivation; never retype the body on the actual operand. In particular, omitted-method truncation on a widened Knowledge input sees Unknown and retains its runtime terms check in every instance. Only an executed residual `checkTerms` truncation guard finding at least one runtime term may raise E350 during evaluation of a typed program. Widen itself neither changes terms nor creates a site. Only Method entry inserts this node. Result comparison inserts no node, and Apply and nested closed Method operands still require exact input equality.

**Contracts.** Method inputs are ordinary types with optional Self leaves. Results are either ordinary types, checked as described below, or the existential result signature `tracked` for any Knowledge result. Contracts are allowed only on `tracked`; decision 10's source-summary holes apply to that result.

**Ordinary results.** For an impl whose head contains Knowledge, Self in a result means the receiver’s shape with some Knowledge of arbitrary sources and form at each Knowledge leaf. To check the body, walk the declared result and the inferred result together. At each Self occurrence substitute the head, replacing its Knowledge leaves by T(U,U,none). At exactly those substituted Knowledge positions, require the inferred leaf type to be below or equal to T(U,U,none) in the Widen order. Check pair structure and every other position by exact equality, including discard reasons and all fields of explicitly written K annotations. A mismatch is E315 at the impl. For a head without Knowledge, ordinary result comparison is exact equality throughout after Self substitution.

Widen binds the input at the representative used by the declaration in every Knowledge instance. At each result position checked by refinement, the body therefore produces a tracked value whose type is below top in every instance. Method gives the caller seal(result after Self substitution): replace every Knowledge leaf by (U,U,none), preserve num and D, and recurse over pairs. At dispatch with the argument `Knowledge`, each result Self thus prints `K[?;?;?]` regardless of the input operands. The seal hides all source and form information from these leaves. On a rigid variable keep seal(a) symbolic and opaque to scalar and pair rules. Substitution commutes with seal, and seal(seal(t)) = seal(t). A signature alone therefore cannot transmit a tracked form or support cancellation. Impl checks the ordinary result before sealing. At an existential result the impl check is shape plus the contract table below.

| tracked result contract | caller sees (A,K,f) | impl must prove from its inferred tracked result |
|---|---|---|
| omitted | (U,U,none) | any tracked result |
| NoK | (U,∅,some []) | K = ∅ |
| Exact | (∅,∅,some []) | A = K = ∅ (empty K excludes all runtime Knightian terms) |
| PreservesNoK | NoK if every input leaf is num, discarded, visibly tracked with empty K, or a rigid variable with Precise evidence, otherwise omitted | require empty result K under this condition on the declared input (at r′ for a head containing Knowledge) |

Empty K excludes every runtime Knightian term, including a term with coefficient zero. The raw Knightian list is therefore exactly empty for NoK and for the successful PreservesNoK branch.

The conditional is evaluated during template checking and its branch is frozen. Test the visible operand type recursively through pairs. A rigid leaf without Precise gives no empty-K evidence, even when its binder supplies this method. A precise check through an existential hole passes exactly for a guaranteed NoK or Exact result, and an exact check only for Exact. No contract transfers an operand's source identities into an existential result. Even two uses of the same uncontracted method on the same value cannot cancel. An alternative is a declared affine transfer contract that forwards the operand form. A method implemented by returning a shared quantity could then release its self-difference. Under omitted it fails E314 (G1 cancellation witness). NoK requires an actually empty K even if the implementation can release a nonempty K. This stronger promise supports truncation and downstream set inspection. A weaker promise of a non-live normalized form would support require alone.

**Decision 10 example.** Given `Mul.m : (Self,Self) -> tracked; contract PreservesNoK`, the template `fn f<T:Mul + Precise>(x:(T,T)) = require(Mul.m[T](x))` types as num. Mul supplies the method; Precise supplies the conditional premise for both T leaves, so the caller sees T(U,∅,some []). At a Knowledge instance the dictionary still uses its separately checked empty-K representative. Explicit dispatch at `[Knowledge]` still requires visibly tracked Self operands; a rigid Precise scalar might instead be num or discarded. See [the closed Gauss instance](../../tests/sc_generic/G1_precise_mul_gauss.scg).

**Obligation (e).** Never export a more precise instance than the substituted template. In particular the cancellation witness would pass if specialized by inlining its identity implementation. Its template refusal survives. Type substitution can reveal the type of a forwarded parameter, exactly as specified by the template. It cannot recover information hidden by a hole.

### Wire grammar for the witness corpus

UTF-8 restricted to ASCII, LF line endings. Skip space, tab, CR and LF between tokens. No comments except the mandatory first line, exactly `# G0` or `# G1`. G0 tests type abstraction/application/evidence, G1 method summaries. Maximal tokens: identifiers match `[A-Za-z_][A-Za-z_0-9]*`, naturals N match `0|[1-9][0-9]*`, I is an optional minus then N. Strings Q are double-quoted printable ASCII excluding quote and backslash, without escapes. Lowercase and uppercase word terminals in quotes are reserved wherever the grammar expects an identifier, except declared in a truncation method slot. The contextual source prefixes q,i,a,r are ordinary names outside source syntax. A name cannot be a whole reserved word. Punctuation is literal, including the two-character arrow. In this EBNF quotes denote tokens, braces repetition, brackets optionality, slash alternatives. Lists separated by commas are nonempty unless explicitly optional.

```
file = {item} "run" e EOF
item = "fn" name "<" param {"," param} ">" "(" name ":" t ")" "=" e
     / "bound" name "{" method {";" method} "}"
     / "impl" name "for" headSyntax "{" name "=" e {";" name "=" e} "}"
headSyntax = "num" / "D" "(" Q ")" / "Knowledge" / "(" headSyntax "," headSyntax ")"
           / trackedType
dispatch = t / "Knowledge"
param = name [":" name {"+" name}]
method = name ":" t "->" (t / "tracked") [";" "contract" C]
C = "NoK" / "Exact" / "PreservesNoK"
t = "num" / name / "Self" / "(" t "," t ")" / "D" "(" Q ")"
  / trackedType
trackedType = "K" "[" set ";" set ";" form "]"
set = "?" / "{" [src {"," src}] "}"
form = "?" / "[" [src ":" I {"," src ":" I}] "]"
src = "q" N / "i" N "." N "." N / "a" N "." N / "r" N "[" [N {"," N}] "]"
e = I / name / "knight" "(" N "," I "," I "," id ")" / "gauss" "(" N "," I ")"
  / "let" name "=" e "in" e / "(" e ("+" / "-" / ",") e ")"
  / "scale" "(" I "," e ")" / "mul" "(" N "," e "," e ")"
  / ("fst" / "snd" / "require" / "requireExact" / "opaque") "(" e ")"
  / name "@" N "[" t {"," t} "]" "(" e ")"
  / name "." name "[" dispatch "]" "(" e ")"
  / "drop" "(" e ["," Q] ")" / "trunc" "(" e ["," name] ")"
  / "independentAdd" "(" e "," e ")" / "runtimeMix" "(" e "," e ")"
id = "quantity" / "io" "(" N "," N ")" / "author" "(" N ")"
```

In src position the tag and first number are one compact token (q2, i3, a0, r7); subsequent fields denote digest and row, author label, or path respectively. Names are case-sensitive. Self is local to method signatures. Bodies see earlier items only. One namespace per kind of item, no duplicates. Sites and product nodes are explicit, unique per syntactic occurrence within their respective namespaces. Impl method x is implicit. An impl may supply methods in any order and must supply each declared method exactly once, with E315 for missing, extra or duplicate methods. For multiple methods the semicolon followed by contract belongs to the preceding signature. Use one dictionary key per (bound, head). Recognize a closed K type in a head position, including inside a pair, to report E315 at Impl. Knowledge is reserved for head leaves and the whole Method dispatch argument. It is never a value type, a function type argument, or a method signature annotation. The wire syntax has no widen expression. Closed K types in ordinary type positions still compare sets extensionally and raw forms by ordered list equality.

Drop returns D(reason). Precise admission of D yields num at the core requirement boundary; the original operand retains D. Trunc denotes the #3944 **check** and returns its operand type on static admission (including a residual runtime check). Only method name declared resolves (the name slot here admits that spelling). Opaque denotes the anonymous unknown oracle. Two explicit surface-boundary checks exercise diagnostic provenance without changing core Add: independentAdd requires tracked operands with known disjoint A sets, otherwise E230; on success apply Add. runtimeMix marks a runtime num operand mixed with tracked data, refused E313 (tracked first, num second). Every other runtimeMix operand shape is refused with E315 and has no Add fallback. Ordinary Add remains the Lean operation.

Check global Knight consistency first, then items in file order, then run under the empty path. Within each rule check children left to right; at Apply check evidence before the value operand. If an obligation has no evidence, including for an open composite dispatch type, it fails. Check impl methods and bounds in written order. The same x may shadow an outer value binding; bound names, functions and type parameters are resolved lexically in their respective namespaces. RequireExact on a rigid input fails E230. RequireExact on the opaque ordinary result seal(T) also fails E230. Failed Require on tracked yields E314; failed RequireExact on tracked yields E230 (source erasure). Use E314 for a precision requirement on a rigid type lacking a guarantee, E315 for other type, signature, arity, declaration or scope failures. A malformed token stream, duplicate site/node, or ill-formed type annotation is outside the conformance corpus. Each source in a known raw form must belong to K when K is known, and Unknown K admits every such source (including in K[?;?;[q2:1]]). D reasons must be nonempty. All tests are static.

The sibling .expect contains exactly one ASCII LF-terminated line, either `refused CODE` or `typed TYPE`. Print types with the grammar tokens above, no whitespace, minimal decimal integers (zero prints 0). Sort sets by constructor q,i,a,r then by numeric fields left to right, paths lexicographically with shorter prefixes first. Deduplicate sets. Preserve raw form order, multiplicity, signs and zeros; never print the normalized release test. The reason string is printed verbatim.

For opaque rigid seal results, equality is syntactic after applying the stated seal equations. The order is used at dictionary entry and in the designated ordinary Self-result comparisons. Only dictionary entry inserts a Widen node. Fresh path tails scope over results constructed by the body, never over types imported with its argument.

The arithmetic rows operate on num and Knowledge only. D may be passed, paired, projected, checked or discarded again. No arithmetic coercion from D exists. Check each function body once under a fresh symbolic path tail. An impl ordinary result comparison or contract check must hold for every path (a symbolic fresh(n,π) cannot equal a closed path constant). Shape errors in Require/RequireExact on pairs are E315. Parentheses in expression syntax delimit a binary operation or pair only. A file has no imports or implicit final expression.

## Rational LCM Invariance & Multi-Module `--emit-scg` Bridge

`formal/SCCore.lean` formally discharges the decimal-rational LCM denominator-clearing step used by `self-hosted/check/scg_emit.sio` (zero `sorry`, constructive axioms `[propext, Quot.sound]`):
- `SCCore.normF_scaleF`: for any nonzero `k : Int`, `normF (scaleF k l) = scaleF k (normF l)`.
- `SCCore.live_scaleF_eq`: for any nonzero `k : Int`, `live (scaleF k l) = live l`.
- `SCCore.lcm_scale_require_eq`: for any nonzero `k : Int`, `typeOf fns (fuel + 2) Γ p (.require (.scale k e)) = typeOf fns (fuel + 1) Γ p (.require e)`.
- `SCCore.w_decimal_lcm_cancel`: kernel witness for `0.1*q + 0.2*q - 0.3*q` cleared by `L = 10` (`[propext]`).

`self-hosted/check/scg_emit.sio` supports multi-module `use` closure lowering (`scg_begin` / `scg_collect_module` / `scg_emit_module_defs` / `scg_finish` / `scg_finish_mem` via `compiler_emit_scg_closure` in `self-hosted/compiler/main.sio`), distinguishing `Trait::m` from `module::fn`, plus `#3944` `drop(e[, reason])`, `trunc(e[, declared])`, and `requireExact(e)`. `self-hosted/check/scg_lint.sio` embeds the `# G1 SCG` Core Lint directly inside Madaros (`--scg-lint <file.scg>`, `--check-scg <src.sio>`, and `check <src.sio> --scg`), with zero `E309` module-level initializers, verified across **`30/30` 5-way cases** (Lean 4, OCaml, native Sounio, C++23, and embedded Madaros `--scg-lint` / `--check-scg`) in `scripts/ci/madaros_emit_scg_4way_gate.sh`.

## `ADR-033` Obligation `(e)` Path-Renaming Invariance (`formal/SCCore.lean`)

`formal/SCCore.lean` (`namespace Generic`) proves that `require` and `requireExact` precision verdicts are invariant under any path-renaming map `mapPath` preserving releasing vs non-releasing provenance (zero `sorry`, constructive axioms `[propext, Quot.sound]`):
- `SCCore.Generic.normF_mapPath`
- `SCCore.Generic.live_mapPath_eq`
- `SCCore.Generic.adr033_e_require_tracked_eq`
- `SCCore.Generic.adr033_e_requireExact_tracked_eq`
- `SCCore.Generic.adr033_e_require_closing_preserved`
