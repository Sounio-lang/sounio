<!-- docs:meta
topic_id: repo.docs.glossary
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.glossary
-->

# Sounio Glossary

Definitions of key terms in Sounio on `main` (`e787101ea200af73e9ba956537e55397a1a51a0b`).

---

## A

**Affine Type**
A type declared with `affine struct` whose value may be used at most once; reuse is refused with `E268` (`self-hosted/check/check.sio:27566`).

**Aleatory Source Set (`A`)**
Measurement uncertainty represented by a probabilistic GUM standard deviation, created with `measure(val, uncertainty: sd)`. Tracked in `Knowledge[τ; A; K]` (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:67-70`, `self-hosted/check/noise_sets.sio`).

**Algebraic Effect**
A tracked computational capability declared with `with Effect` (`IO`, `Mut`, `Div`, `Panic`, `Epistemic`, `Correlated`, or user `effect` declarations). Missing effects fail with `E035` (`tests/compile-fail/effect_missing.sio`); handler checks emit `E290`–`E299`.

**Anti-Garbling (`E230`)**
The compile-time rule refusing independence-assuming binary operations (`+`, `*`, `/`, or `-` without provably same-signed shared terms) over `Knowledge` operands that share a measurement noise source (`self-hosted/check/check.sio:20324, 27554`).

---

## C

**Contest (`Contest<T>`)**
An ADR-016 container created by `contest(x, y, ...)` holding disagreeing sources without combining them; exited explicitly via `retract(c, x, because: "...")` (`E306`, `tests/run-pass/epistemic_contest_retract.sio`).

**Correlated Effect (`with Correlated`)**
Required when a binary `Knowledge` expression reuses the exact same variable identifier (`x + x`), otherwise refused with `E236` (`self-hosted/check/check.sio:11918-11967`).

---

## D

**Decision 22 (on `main` since train 10 (`#3949`, `e787101ea2`))**
Integers inherit uncertainty; implicit float-to-integer truncation and sourced integer division are refused without `with_method(x, method: interval | monte_carlo)` (`E350`, `E353`); `drop_uncertainty(x, reason: "...")` explicitly discards uncertainty (`E351`) into a typed trace accepted by `require` and refused by `require_exact` (`E352`; `self-hosted/check/check.sio:10978-11330, 27611-27614`). Train 10 (`#3949`, `e787101ea2`) also assigns Box-Kite CMS tier-axis/ellipticity refusal to `E354` (`self-hosted/check/check.sio:18534, 27615`).

**Decision 25 (Planned only)**
`measure(..., uncertainty: 0.0)` will be refused; exactness must be written explicitly.

---

## E

**`Epistemic` (`epistemic::knowledge::Epistemic`)**
Standard-library record `{ val: f64, variance: f64, confidence: i64 }` (`stdlib/epistemic/knowledge.sio`) with free-function GUM arithmetic (`ep_measured`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_is_credible`, `ep_*_cov`). Distinct from the compiler-checked `Knowledge<T>` type.

**`Epistemic` Effect (`with Epistemic`)**
Required when reading `.value` on `Knowledge<T>` (`E170`, `self-hosted/check/check.sio:27512`).

---

## G

**GUM (Guide to the Expression of Uncertainty in Measurement)**
JCGM 100:2008 standard for propagating variance via first-order sensitivities (`tests/run-pass/madaros_knowledge_binary_arith.sio`, `stdlib/epistemic/knowledge.sio`).

---

## K

**`knight(name, lo, hi, identity: ...)`**
Constructor for a Knightian `Knowledge<f64>` value carrying bounded unknown uncertainty (`ε = ⊥`). Must specify `identity: quantity` or `identity: occurrence(author("label"))` (`E335` if omitted, `E337` for invalid occurrence keys; `self-hosted/check/check.sio:15924-16010`).

**Knightian Source Set (`K`)**
Non-probabilistic bounded unknowns (`[lo, hi]`) tracked separately from aleatory sources `A` in `Knowledge[τ; A; K]` (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:67-70`, `formal/SCCore.lean`). Passing a live Knightian value to a precise requirement triggers `E314`.

**`Knowledge<T>` / `Knowledge[T; A; K; ε]`**
Compiler-checked epistemic type tracking value, aleatory source set `A`, Knightian source set `K`, and error/confidence constraint `ε`.

---

## L

**`lean_single`**
The single-file bootstrap seed compiler (`self-hosted/compiler/lean_single.sio`, `bin/souc-lean-single-x86_64`), forced explicitly via `SOUNIO_SOUC_ENGINE=lean_single`.

**Linear Type**
A type declared with `linear struct` that must be consumed exactly once along every control-flow path (`E039` on reuse, `E040` on drop; `tests/run-pass/linear_balanced_branches.sio`).

---

## M

**Madaros**
The default self-hosted modular Sounio compiler (`self-hosted/compiler/main.sio`, invoked by `./bin/souc`).

**`meet(a, b)`**
ADR-016 generalized least squares fusion of measured channels extracted via `.value`, refusing inconsistent sources (`E_n > 1`) unless `consistency:` is declared (`E305`) or `meet_birge` is used (`tests/run-pass/epistemic_meet_gls.sio`).

---

## O

**`ObsKey`**
Opaque observation key `(dataset_sha256, row_key)` specified in ADR-032 A1.4 and ADR-036 S2; not yet implemented on `main` (`self-hosted/check/check.sio:15943`).

---

## P

**Proved-Zero Release (`Zd`, `Zc`)**
ADR-032 A1.3 rule implemented in `self-hosted/check/check.sio:16160-16210`: when every Knightian term in a symbolic exact-rational linear form has coefficient `0` — either from a zero literal factor (`Zd`) or same-identity `quantity` cancellation (`Zc`) — the `E314` precise-requirement refusal is released. `occurrence(author(...))` never cancels.

---

## Q

**`quantity` (Knightian identity)**
`identity: quantity` declares one unknown constant/parameter shared by name across calls and modules; conflicting bounds for the same name fail with `E314` (`self-hosted/check/check.sio:15971-16001`).

**`Quantity` (`units::lib::Quantity`)**
Runtime dimensioned measurement record `{ value, uncertainty, dim: UnitDim }` in `stdlib/units/lib.sio` (`tests/stdlib/units/test_units_stdlib.sio`).

---

## R

**`require` vs `requireExact`**
In Sounio Core (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:89-92`, `formal/SCCore.lean:1599-1604`), `require` admits aleatory values (`A`), proved-zero Knightian forms, and `drop_uncertainty` traces (`tests/run-pass/d22_drop_then_truncate_passes.sio`), while refusing live Knightian terms (`E314`). `requireExact` (written `require_exact(x)` on the `.sio` surface, `E352`, `on main since train 10 (#3949, e787101ea2)`, `self-hosted/check/check.sio:11071,11330`) admits only exact values with no source, `Unknown` source, or discard trace.

---

## S

**Sounio Core (SC)**
Explicitly typed epistemic core representation between the checker and lowerer specified in [ADR-032](decisions/adr-032-epistemic-typed-core.md), [SC_GRAMMAR_AND_TYPING.md](compiler/SC_GRAMMAR_AND_TYPING.md), and formalized in [`formal/SCCore.lean`](../formal/SCCore.lean).

---

## U

**Units of Measure**
Dimensional tracking via runtime `units::lib::Quantity` (`stdlib/units/lib.sio`) and compile-time base/derived unit annotations such as `let d: m = 100.0` and `f64<m/s>` (`tests/run-pass/unit_derived_let_binding_issue_2752.sio`, `tests/run-pass/unit_derived_annotation_mol_per_cm3.sio`; `E001` on binding/call dimension mismatch, `E041` on arithmetic/return unit mismatch, `E325` on unknown unit, `E301` on unit-table overflow).

---

## References

- [Language Tutorial](guide/tutorial.md)
- [Compiler Diagnostics Reference](reference/diagnostics.md)
- [ADR Index](decisions/README.md)
