<!-- docs:meta
topic_id: repo.docs.guide.programming
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.programming
-->

# Sounio Programming Reference

This reference describes the implemented Sounio language at commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. Every code example links to a verified file in [`docs/snippets/guide/`](../snippets/guide/). For compiler error codes, see [Compiler Diagnostics Reference](../reference/diagnostics.md).

## Contents

1. [Core Syntax and Types](#1-core-syntax-and-types)
2. [Ownership, References, and Linear Types](#2-ownership-references-and-linear-types)
3. [Effects and Effect Handlers](#3-effects-and-effect-handlers)
4. [Epistemic Core: Knowledge, Sources, Identity, and Proved-Zero Release](#4-epistemic-core-knowledge-sources-identity-and-proved-zero-release)
5. [Stdlib Epistemic and Units APIs](#5-stdlib-epistemic-and-units-apis)
6. [Packages and Modules](#6-packages-and-modules)
7. [Planned Work](#7-planned-work)

---

## 1. Core Syntax and Types

- **Bindings**: `let` is immutable (`E003` on reassignment); `var` is mutable (`self-hosted/parser/stmts.sio`).
- **Primitives**: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`, `f64`, `f128`, `bool`, `char`, `string` (`self-hosted/check/check.sio`, `docs/architecture/F128_F256_LADDER.md`). Madaros Linux `x86_64` codegen emits runtime overflow trap guards for `i64`/`i32` arithmetic (`self-hosted/native/codegen_x86_linux.sio:3035-3290, 12958-15842`) and compile-time out-of-range integer constants trigger `E300`; full `ADR-031` coverage across all integer widths, division-by-zero, and `lean_single` remains marked `implementation pending` (`docs/decisions/adr-031-integer-overflow-division-and-f64-text.md:12`).
- **Fixed arrays and dynamic arrays**: `[T; N]` for fixed arrays (`(*arr)[i] = v` for mutation through `&![T; N]`, `tests/run-pass/array_mut_ref.sio`) and `[T]` with `.push(v)` on Madaros (`CHANGELOG.md`).
- **Structs and inherent `impl` methods**: methods take explicit `self: &T` or `self: &!T` (`stdlib/collections/vec.sio`).
- **Payload enums**: non-generic enums with tuple or struct variants compile to tagged cells on Madaros (`docs/compiler/ENUM_PAYLOAD_LAYOUT.md`, `tests/run-pass/enum_payload_scalar.sio`), and minimal single-parameter generic payload enums (`enum E<T> { Empty, Value(T) }`) work when instantiated at a concrete 1-word scalar type (`tests/run-pass/enum_generic_payload_basic.sio`); multi-param, nested (`E264`), or uninferred (`E317`/`E318`) generic enums are refused (`docs/compiler/KNOWN_LIMITATIONS.md:463-475`). Matches must be exhaustive (`E280`), and `==` on payload enums is refused (`E279`).
- **Generics and function references**: explicit turbofish calls (`first::<i64, i64>(...)`, `tests/run-pass/generics_multi_param.sio`) and receiver-inferred generic struct methods (`HeapVec::<i64>::new()`, `CHANGELOG.md`) are supported, along with named function references (`fn(i64) -> i64`, `tests/run-pass/closure_fn_ref.sio`).

Snippet [`docs/snippets/guide/structs_and_enums.sio`](../snippets/guide/structs_and_enums.sio):

```sio
enum Shape {
    Rect { w: i64, h: i64 },
    Empty,
}

struct Point {
    x: i64,
    y: i64,
}

impl Point {
    fn sum(self: &Point) -> i64 {
        self.x + self.y
    }
}

fn area(s: Shape) -> i64 {
    match s {
        Shape::Rect { w, h } => w * h,
        Shape::Empty => 0,
    }
}

fn main() -> i32 with IO {
    let p = Point { x: 1, y: 2 }
    let _ = p.sum()
    let r = Shape::Rect { w: 3, h: 4 }
    print("area=")
    println(area(r))
    return 0
}
```

---

## 2. Ownership, References, and Linear Types

- **References**: `&T` is shared read-only (`E267` on assignment through `&T`); `&!T` is exclusive mutable (`E287` if `&mut T` is written, `E037`/`E038` on borrow conflicts).
- **Linear structs**: `linear struct` values must be consumed exactly once (`E039` on reuse, `E040` on unconsumed drop, `tests/run-pass/linear_balanced_branches.sio`).
- **Affine structs**: `affine struct` values may be used at most once (`E268` on reuse).

Snippet [`docs/snippets/guide/linear_resource.sio`](../snippets/guide/linear_resource.sio):

```sio
linear struct Token {
    id: i64,
}

fn consume(t: Token) -> i64 {
    t.id
}

fn main() -> i32 with IO {
    let t = Token { id: 7 }
    let id = consume(t)
    print("token=")
    println(id)
    return 0
}
```

---

## 3. Effects and Effect Handlers

Functions declare effects with `with ...` (`E035` when a called operation's effect is absent, `tests/compile-fail/effect_missing.sio`):

- Builtin effects: `IO`, `Mut`, `Div`, `Panic`, `Alloc`, `Epistemic`, `Correlated`, `Decide`, `ZD`, `Witness`, `Temporal`.
- User-declared `effect Name { fn op(...) -> i64 }`, `perform Name.op(...)`, and `handle<Name> { ... } with { on op(...) -> resume(...), return(x) -> x }` are supported on Madaros for scalar `i64` payloads/answers with linear one-shot `resume` (`E290`–`E299`, `tests/run-pass/fx2b_op_args.sio`, `docs/spec/S07_EFFECT_HANDLERS.md`).

Snippet [`docs/snippets/guide/effect_handlers_basic.sio`](../snippets/guide/effect_handlers_basic.sio):

```sio
effect Ask {
    fn get(n: i64) -> i64
}

fn main() -> i64 with IO, Mut, Panic, Div, Alloc {
    let r = handle<Ask> {
        let a = perform Ask.get(1)
        let b = perform Ask.get(2)
        a + b
    } with {
        on get(n) -> resume(n * 10)
        return(x) -> x
    }
    println(r)
    return 0
}
```

---

## 4. Epistemic Core: Knowledge, Sources, Identity, and Proved-Zero Release

### Aleatory (`A`) and Knightian (`K`) Sources

- **Aleatory (`A`)**: `measure(val, uncertainty: sd)` creates a `Knowledge<f64>` carrying a GUM standard uncertainty (`self-hosted/check/check.sio:15756`). Independent `Knowledge<f64>` values propagate first-order variance under `+`, `-`, `*`, `/` (`tests/run-pass/madaros_knowledge_binary_arith.sio`).
- **Knightian (`K`)**: `knight(name, lo, hi, identity: quantity | occurrence(author("label")))` creates a bounded unknown (`ε = ⊥`, `self-hosted/check/check.sio:15924-16010`).
- **Identity enforcement (ADR-032 A1.4)**:
  - Omitting `identity:` is refused with `E335` (`tests/compile-fail/knight_identity_missing_e335.sio`).
  - Passing anything other than `author("label")` to `occurrence(...)` is refused with `E337` (`tests/compile-fail/knight_identity_occurrence_literal_e337.sio`).
  - Declaring the same `quantity` name with conflicting bounds, non-constant bounds, or `lo > hi` is refused with `E314` (`self-hosted/check/check.sio:15971-16001`).
- **Proved-zero release (ADR-032 A1.3)**:
  - For linear combinations of `knight(...)` terms with `+`, `-`, and `*` by decimal/integer literal constants, Madaros computes an exact rational linear form from literal source text (`self-hosted/check/check.sio:16160-16210`).
  - When every Knightian term has a proved-zero coefficient (`Zd` from literal `0.0 * k` or `Zc` from same-identity `quantity` cancellation such as `q1 - q2` or `0.1 * q1 + 0.2 * q1 - 0.3 * q1`), the `E314` precise-requirement refusal is released (`tests/run-pass/a1_3_release_r1_self_cancel.sio`, `tests/run-pass/a1_3_release_r3_decimal_rationals.sio`).
  - `occurrence(author("..."))` never merges or cancels (`s - s` fails with `E314`, `tests/compile-fail/a1_3_refuse_author_same_binding.sio`), though `0.0 * s` (`Zd`) has a proved-zero coefficient (`tests/run-pass/a1_3_release_zd_author.sio`).
- **`require` vs `requireExact`**:
  - In Sounio Core (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:89-92`, `formal/SCCore.lean:1599-1604`), `require` accepts aleatory `A`, proved-zero Knightian forms, and `drop_uncertainty` traces while refusing live Knightian terms (`E314` on `.sio` precise parameters `Knowledge[f64, ε < x]` or `require_confidence`), whereas `requireExact` (written `require_exact(x)` on the `.sio` surface, `E352`, `on main since train 10 (#3949, e787101ea2)`, `self-hosted/check/check.sio:11071,11330`) accepts only exact values with no source, `Unknown` source, or discard trace.
- **Anti-garbling (`E230`, `E236`) and non-constant `f64` (`E313`)**:
  - `E230` refuses independence-assuming `Knowledge` operations (`+`, `*`, `/`, or unproved `-`) on operands sharing a measurement noise source (`tests/compile-fail/ident_repeated_id_e230.sio`).
  - `E236` requires `with Correlated` when reusing the exact same binding (`self-hosted/check/check.sio:11918-11967`).
  - `E313` refuses a non-constant `f64` operand in `Knowledge<f64> op f64` (`self-hosted/check/check.sio:11874-11917`).
- **Integer uncertainty, truncation, and `drop_uncertainty` (Decision 22, `on main since train 10 (#3949, e787101ea2)`)**:
  - Integer values derived from uncertain quantities inherit epistemic sources; casting an uncertain float to an integer, integer division/remainder, or `floor`/`ceil`/`trunc`/`round` on a sourced value is refused with `E350` unless wrapped with `with_method(x, method: interval | monte_carlo)` (`E353` for unknown methods) or discarded via `drop_uncertainty(x, reason: "...")` (`E351` without a non-empty string literal reason; `self-hosted/check/check.sio:10978-11330, 27611-27614`, `tests/compile-fail/d22_cast_sourced_refused.sio`, `tests/run-pass/d22_drop_then_truncate_passes.sio`). Values with `Unknown` sources compile to a fail-closed runtime guard (`tests/run-fail/d22_unknown_runtime_fails_closed.sio`). Train 10 (`#3949`, `e787101ea2`) also assigns the Box-Kite CMS tier-axis/ellipticity refusal to `E354` (`self-hosted/check/check.sio:18534, 27615`).

See [`docs/guide/tutorial.md`](tutorial.md#4-knowledge-values-sources-and-epistemic-rules) for complete positive and refusal snippets.

---

## 5. Stdlib Epistemic and Units APIs

- **`epistemic::knowledge`**: `Epistemic { val, variance, confidence }`, `ep_measured`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_is_credible`, `ep_*_cov` (`docs/snippets/guide/stdlib_epistemic_api.sio`, `tests/run-pass/ep_gum_covariance.sio`).
- **`units::lib`**: `Quantity`, `dim_*()`, `quantity_add/sub/mul/div`, `convert_*_to_*` (`docs/snippets/guide/units_quantity_runtime.sio`, `tests/stdlib/units/test_units_stdlib.sio`). Compile-time base and derived unit annotations (`let d: m = 100.0`, `f64<m/s>`, `f64<mol/cm3>`) compile and run on Madaros (`tests/run-pass/unit_derived_let_binding_issue_2752.sio:84-86`, `tests/run-pass/unit_derived_annotation_mol_per_cm3.sio`, fixing `#2752` in `4f2a392cad`), refusing binding/call dimension mismatches (`E001`), arithmetic/return unit mismatches (`E041`, `self-hosted/check/check.sio:9955,27000`, `tests/compile-fail/diagnostic_e041_unit_meaning.sio:3`), unknown units (`E325`), and unit-table overflow (`E301`).

---

## 6. Packages and Modules

Local package support is available through the checked `tools/sounio-pkg/sounio-pkg` wrapper (`tools/sounio-pkg/README.md`) and `./bin/souc init <name>` (`bin/souc:130-166`). There is no launched public package registry yet. Selective imports are checked against the target module (`E-USE-ITEM`, `tests/compile-fail/selective_import_unknown_name.sio`), and calling a `pub fn` without importing its module fails with `E-NOT-IMPORTED` (`self-hosted/compiler/private_fn_identity.sio:2923`).

---

## 7. Planned Work

- **Decision 22 and Box-Kite `E354` (shipped)**: Decision 22 (`E350`–`E353`, integer uncertainty inheritance, truncation refusal, `with_method`, `drop_uncertainty`, `require_exact`) and Box-Kite CMS `E354` are **`on main since train 10 (#3949, e787101ea2)`** (see §4 above and [Compiler Diagnostics Reference](../reference/diagnostics.md)).
- **Planned (not yet implemented)**: Decision 25 will refuse `measure(..., uncertainty: 0.0)` and require exactness to be written explicitly. Dataset `ObsKey` (`row.key`, `row.censored`) is specified in [ADR-032 A1.4](../decisions/adr-032-epistemic-typed-core.md) / ADR-036 S2 and not yet implemented on `main` (`self-hosted/check/check.sio:15943`).
