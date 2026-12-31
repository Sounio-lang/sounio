<!-- docs:meta
topic_id: repo.docs.guide.tutorial
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.tutorial
-->

# Sounio Language Tutorial

The first program uses a fresh checkout. The language examples in sections 2–6 target commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`.

Every runnable or intentionally-refused code block in this tutorial corresponds to a standalone file under [`docs/snippets/guide/`](../snippets/guide/). Compiler diagnostics are indexed in [Compiler Diagnostics Reference](../reference/diagnostics.md).

## Contents

1. [Build and Run](#1-build-and-run)
2. [Core Syntax, Types, and Ownership](#2-core-syntax-types-and-ownership)
3. [Effects and Effect Handlers](#3-effects-and-effect-handlers)
4. [Knowledge Values, Sources, and Epistemic Rules](#4-knowledge-values-sources-and-epistemic-rules)
5. [Stdlib Epistemic API and Units](#5-stdlib-epistemic-api-and-units)
6. [Decision 22 (`#3949`) and Planned Changes](#6-decision-22-3949-and-planned-changes)

---

## 1. Build and Run

On **Linux x86-64**, start in a writable directory with Git, HTTPS CA certificates, Bash, gzip and GNU coreutils. Install Node.js for the launcher’s advisory checks. The first invocation unpacks and verifies the bundled Madaros compiler. Keep the checkout intact and run the remaining commands from its root.

```bash
git clone --depth 1 https://github.com/Sounio-lang/sounio.git
cd sounio
./bin/souc info
./bin/souc --version
```

For Apple Silicon, follow the [native ARM64 guide](../compiler/MADAROS_MACOS_ARM64.md) instead.

Save this program as `hello.sio` beside the `bin/` directory, not inside it. It matches the [Hello snippet](../snippets/guide/hello.sio).

```sio
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
```

`main` is the entry point. `with IO` allows the call to `println`, and `return 0` signals success. Run these commands in order, stopping on failure:

```bash
./bin/souc check hello.sio
./bin/souc compile hello.sio -o hello.elf
./hello.elf
./bin/souc run hello.sio
```

Look for `check: OK`. `compile` writes the executable without running it. `./hello.elf` prints `Hello, Sounio` and exits with status 0. `run` builds a temporary executable and prints the same greeting after the compiler logs.

An `E-SRB-000` warning with `mode=advisory verdict=UNKNOWN` means the science boundary could not be classified. It is separate from the type check and program output.

---

<a id="2-basic-syntax"></a>
## 2. Core Syntax, Types, and Ownership

### Bindings and References

- `let` declares an immutable binding (`E003` on reassignment); `var` declares a mutable binding (`self-hosted/check/check.sio`).
- Shared references are `&T`; exclusive (mutable) references are `&!T`, not `&mut T` (`E287`, `tests/compile-fail/diagnostic_e287_mut_ref.sio`).
- Sounio has no Rust macros (`E043`): call `println(...)` and `assert(...)` as functions.
- Semicolons are accepted as statement separators (`self-hosted/parser/stmts.sio`), though line-delimited style is idiomatic.

Snippet [`docs/snippets/guide/variables_and_refs.sio`](../snippets/guide/variables_and_refs.sio):

```sio
fn increment(x: &!i32) with Mut {
    *x = *x + 1
}

fn read_ref(x: &i32) -> i32 {
    *x
}

fn main() -> i32 with IO, Mut {
    let base: i32 = 10
    var count: i32 = base + 1
    increment(&!count)
    println(read_ref(&count))
    return 0
}
```

### Control Flow and Fixed Arrays

- `if`/`else` is an expression whose branches must agree in type (`E007`).
- `while`, `loop { break val }`, and `for i in a..b` / `for i in a..=b` are supported (`tests/run-pass/for_in_loops.sio`).
- When mutating a fixed-size array through an exclusive reference `&![T; N]`, write `(*arr)[i] = v` (`tests/run-pass/array_mut_ref.sio`).

Snippet [`docs/snippets/guide/control_flow_and_arrays.sio`](../snippets/guide/control_flow_and_arrays.sio):

```sio
fn fill(arr: &![i64; 4]) with Mut, Panic {
    (*arr)[0] = 10
    (*arr)[1] = 20
    (*arr)[2] = 30
    (*arr)[3] = 40
}

fn main() -> i32 with IO, Mut, Panic {
    var buf: [i64; 4] = [0; 4]
    fill(&!buf)
    var sum: i64 = 0
    for i in 0..4 {
        sum = sum + buf[i as usize]
    }
    print("sum=")
    println(sum)
    return 0
}
```

### Structs, Methods, and Payload Enums

- Methods take explicit `self: &Type` or `self: &!Type` receivers in `impl Type { ... }` blocks (`stdlib/collections/vec.sio`).
- Non-generic enums with tuple or struct payloads compile to tagged cells under Madaros (`docs/compiler/ENUM_PAYLOAD_LAYOUT.md`, `tests/run-pass/enum_payload_scalar.sio`). `match` over payload enums must be exhaustive (`E280`), and `==` on a payload enum is refused (`E279`). Generic enums do not parse yet (`CHANGELOG.md`).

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

### Generics and Function References

- Explicit turbofish calls on generic functions (`first::<i64, i64>(...)`, `tests/run-pass/generics_multi_param.sio`) and generic struct method specialization from concrete receivers (`HeapVec::<i64>::new()`, `CHANGELOG.md`) are supported on Madaros.
- Named function references (`fn(i64) -> i64`) are first-class (`tests/run-pass/closure_fn_ref.sio`).

Snippet [`docs/snippets/guide/generics_and_fn_refs.sio`](../snippets/guide/generics_and_fn_refs.sio):

```sio
fn first<T, U>(a: T, b: U) -> T {
    a
}

fn double(x: i64) -> i64 {
    x * 2
}

fn apply(f: fn(i64) -> i64, x: i64) -> i64 {
    f(x)
}

fn main() -> i32 with IO {
    let x = first::<i64, i64>(21, 99)
    let r = apply(double, x)
    println(r)
    return 0
}
```

### Linear Types

- A `linear struct` must be consumed exactly once along every path (`tests/run-pass/linear_balanced_branches.sio`): reuse triggers `E039`, and dropping without consumption triggers `E040`.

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

Named functions declare required effects with `with ...`. Missing a required effect is refused with `E035` (`tests/compile-fail/effect_missing.sio`):

| Effect | Operations that require it |
|---|---|
| `IO` | `print`, `println`, `print_int`, `print_f64`, file I/O (note: `main` has an entry-point waiver for bare print builtins, `CHANGELOG.md`) |
| `Mut` | Stores through `&!T` (`self-hosted/check/check.sio`) |
| `Div` | `/` and `%` (`self-hosted/check/check.sio`) |
| `Panic` | `/` and `%`, array indexing, `assert`, `panic`, `as` casts (`self-hosted/check/check.sio`) |
| `Epistemic` | Reading `.value` on `Knowledge<T>` (`E170`, `self-hosted/check/check.sio:27512`) |
| `Correlated` | Reusing the exact same `Knowledge` binding in a binary expression (`E236`, `self-hosted/check/check.sio:11918-11967`) |

Snippet [`docs/snippets/guide/effects_basic.sio`](../snippets/guide/effects_basic.sio):

```sio
fn pure_add(a: i64, b: i64) -> i64 {
    a + b
}

fn safe_div(a: i64, b: i64) -> (i64, i32) with Div, Panic {
    if b == 0 {
        (0, 1)
    } else {
        (a / b, 0)
    }
}

fn main() -> i32 with IO, Div, Panic {
    let sum = pure_add(15, 5)
    let (q, err) = safe_div(sum, 4)
    if err != 0 {
        return 1
    }
    print("q=")
    println(q)
    return 0
}
```

### Algebraic Effect Declarations and Handlers

Madaros supports user-declared `effect` blocks, `perform Effect.op(...)`, and `handle<Effect> { ... } with { on op(...) -> resume(...), return(x) -> x }` for scalar `i64` operations and answers, with linear one-shot `resume` (`E290`–`E299`, `tests/run-pass/fx2b_op_args.sio`, `docs/spec/S07_EFFECT_HANDLERS.md`).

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

## 4. Knowledge Values, Sources, and Epistemic Rules

### 4.1 Aleatory (`A`) vs Knightian (`K`) Sources

Sounio's `Knowledge` type tracks two distinct source sets (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:60-92`, `formal/SCCore.lean:6-14`):

- **Aleatory (`A`)**: probabilistic measurement uncertainty with a GUM standard deviation, introduced by `measure(val, uncertainty: sd)` (`self-hosted/check/check.sio:15756`). Aleatory values propagate first-order variance under `+`, `-`, `*`, `/` (`tests/run-pass/madaros_knowledge_binary_arith.sio`) and satisfy precision/confidence requirements such as `Knowledge[f64, ε < 0.5]`.
- **Knightian (`K`)**: bounded unknown quantities with no probability distribution, introduced by `knight(name, lo, hi, identity: ...)` (`self-hosted/check/check.sio:15924-16010`). A live Knightian value carries `ε = ⊥`: it passes to `Knowledge[f64, ε=⊥]` or unannotated `Knowledge<f64>`, and is refused with `E314` when passed to a precise requirement (`self-hosted/check/check.sio:5355-5367`, `tests/run-pass/epi006_knight_bottom.sio`, `tests/compile-fail/epi006_knight_upper.sio`).
- Reading `.value` on `Knowledge<T>` requires `with Epistemic` (`E170`); casting `Knowledge<T>` directly to `T` is refused (`E171`); printing a `Knowledge<T>` directly is refused (`E310` — print `k.value`, `k.variance`, or `k.confidence` instead).

Snippet [`docs/snippets/guide/knowledge_aleatory_and_bounds.sio`](../snippets/guide/knowledge_aleatory_and_bounds.sio):

```sio
fn require_precise(k: Knowledge[f64, ε < 0.5]) -> f64 with Epistemic {
    k.value
}

fn accept_floor(k: Knowledge[f64, ε >= 0.5]) -> f64 with Epistemic {
    k.value
}

fn accept_exact_conf(k: Knowledge[f64, ε = 0.75]) -> f64 with Epistemic {
    accept_floor(k)
}

fn accept_bottom(k: Knowledge[f64, ε=⊥]) -> Knowledge[f64, ε=⊥] {
    k
}

fn main() -> i32 with IO, Epistemic {
    let m = measure(10.0, uncertainty: 0.1)
    let _ = require_precise(m)
    let _ = accept_exact_conf(Knowledge(2.0, ε = 0.75))
    let k = knight("unk", 0.0, 1.0, identity: quantity)
    let b = accept_bottom(k)
    if b.iv.0 != 0.0 || b.iv.1 != 1.0 {
        return 1
    }
    println("BOUNDS_OK")
    return 0
}
```

### 4.2 Binary Arithmetic on `Knowledge<f64>`

Two independent `Knowledge<f64>` values combine with `+`, `-`, `*`, `/` under first-order GUM variance (`tests/run-pass/madaros_knowledge_binary_arith.sio`). A mixed operation `Knowledge<f64> op f64` (`+`, `-`, `*`, `/`) is accepted only when the `f64` operand is a compile-time constant (`self-hosted/check/check.sio:11874-11917`).

Snippet [`docs/snippets/guide/knowledge_binary_arith.sio`](../snippets/guide/knowledge_binary_arith.sio):

```sio
fn main() -> i32 with IO, Mut, Div, Epistemic {
    let x: Knowledge<f64> = measure(2.0, uncertainty: 0.1)
    let y: Knowledge<f64> = measure(3.0, uncertainty: 0.2)
    let sum = x + y
    let prod = x * y
    let scaled = 2.0 * x
    if sum.value != 5.0 || prod.value != 6.0 || scaled.value != 4.0 {
        return 1
    }
    println("ARITH_OK")
    return 0
}
```

### 4.3 Declared Knightian Identity (ADR-032 A1.4)

Every `knight(...)` call must declare its `identity:` (`docs/decisions/adr-032-epistemic-typed-core.md:160-200`, `self-hosted/check/check.sio:15844-16010`):

- **`identity: quantity`**: one unknown quantity shared by name across calls and modules. Two declarations with the same name and bounds refer to the same source; conflicting bounds, non-constant bounds, or `lo > hi` are refused with `E314` (`self-hosted/check/check.sio:15971-16001`).
- **`identity: occurrence(author("label"))`**: one distinct unknown per observation (`self-hosted/check/check.sio:15847, 15924-15950`). Arithmetic keeps the source, and two `occurrence(author(...))` calls never share identity, even with the same label.
- **Missing identity (`E335`)**: `knight("k", 0.0, 1.0)` without `identity:` has no default and is refused (`self-hosted/check/check.sio:15942-15943`).
- **Invalid occurrence key (`E337`)**: `occurrence(...)` accepts only `author("label")` on `main`; passing a literal, variable, or other expression is refused (`self-hosted/check/check.sio:15945`). An `ObsKey` from a dataset reader `row.key` is specified in ADR-032 A1.4 / ADR-036 S2 and is not yet implemented on `main`.

Refusal [`docs/snippets/guide/knight_missing_identity_e335.sio`](../snippets/guide/knight_missing_identity_e335.sio) (`error[E335]`):

```sio
fn main() -> i64 with Epistemic {
    let x = knight("k", 0.0, 1.0)
    let _ = x.iv.0
    return 0
}
```

Refusal [`docs/snippets/guide/knight_bad_occurrence_key_e337.sio`](../snippets/guide/knight_bad_occurrence_key_e337.sio) (`error[E337]`):

```sio
fn main() -> i64 with Epistemic {
    let x = knight("k", 0.0, 1.0, identity: occurrence(42))
    let _ = x.iv.0
    return 0
}
```

Refusal [`docs/snippets/guide/knight_conflicting_bounds_e314.sio`](../snippets/guide/knight_conflicting_bounds_e314.sio) (`error[E314]`):

```sio
fn main() -> i64 with Epistemic {
    let a = knight("k", 0.0, 1.0, identity: quantity)
    let b = knight("k", 1.0, 2.0, identity: quantity)
    let _ = a.iv.0 + b.iv.0
    return 0
}
```

### 4.4 Proved-Zero Release (ADR-032 A1.3)

Madaros tracks a symbolic exact-rational linear form `(source, p/q)` for Knightian expressions built from `knight(...)`, `+`, `-`, and `*` by decimal or integer literal constants (`self-hosted/check/check.sio:16160-16210`, `docs/compiler/SC_GRAMMAR_AND_TYPING.md:143`):

- **Cancellation (`Zc`)**: when `identity: quantity` terms with the same name cancel to exact rational `0` (`q1 - q1`, `q1 - q2`, or `0.1 * q1 + 0.2 * q1 - 0.3 * q1`), the `E314` precise-requirement refusal is released. Decimal coefficients are parsed as exact rationals from source text, never binary64 floats (`tests/run-pass/a1_3_release_r3_decimal_rationals.sio`).
- **Definitional zero (`Zd`)**: multiplying any Knightian value (including `occurrence(author(...))`) by literal `0.0` gives a proved-zero coefficient (`tests/run-pass/a1_3_release_zd_author.sio`).
- **No cancellation for `occurrence(author(...))`**: `s - s` and `s1 - s2` for `occurrence(author("..."))` never merge and remain refused with `E314` (`tests/compile-fail/a1_3_refuse_author_same_binding.sio`, `tests/compile-fail/a1_3_refuse_r6_author_pair.sio`).
- Non-linear products (`K * K`), runtime scalar factors (`E313`), division, `var` reassignments, branch joins, and opaque calls have unknown form and keep `E314`.

Snippet [`docs/snippets/guide/knight_identity_quantity_release.sio`](../snippets/guide/knight_identity_quantity_release.sio):

```sio
fn require_precise(v: Knowledge[f64, ε < 0.5]) -> f64 with Epistemic {
    v.value
}

fn main() -> i32 with IO, Epistemic {
    let q1 = knight("lod_A", 0.0, 0.5, identity: quantity)
    let q2 = knight("lod_A", 0.0, 0.5, identity: quantity)

    // Same-identity cancellation (Zc) releases the E314 precise-requirement refusal.
    let v1 = require_precise(q1 - q1)
    let v2 = require_precise(q1 - q2)

    // Exact decimal rational cancellation: 1/10 + 2/10 - 3/10 = 0 (Zc),
    // so the affine interval width r3.iv.1 - r3.iv.0 is 0.0 even though IEEE binary64
    // evaluation of 0.1*x + 0.2*x - 0.3*x is non-zero.
    let r3 = 0.1 * q1 + 0.2 * q1 - 0.3 * q1
    let _ = require_precise(r3)

    if v1 != 0.0 || v2 != 0.0 || (r3.iv.1 - r3.iv.0) != 0.0 {
        return 1
    }
    println("RELEASE_OK")
    return 0
}
```

Snippet [`docs/snippets/guide/knight_identity_occurrence_zd.sio`](../snippets/guide/knight_identity_occurrence_zd.sio):

```sio
fn require_precise(v: Knowledge[f64, ε < 0.5]) -> f64 with Epistemic {
    v.value
}

fn main() -> i32 with IO, Epistemic {
    let s = knight("lod", 0.0, 0.5, identity: occurrence(author("lab2/s5")))
    // A literal 0.0 factor (Zd) gives a proved-zero coefficient without cancelling identities.
    let v = require_precise(0.0 * s)
    if v != 0.0 {
        return 1
    }
    println("OCC_ZD_OK")
    return 0
}
```

Refusal [`docs/snippets/guide/knight_author_no_cancel_e314.sio`](../snippets/guide/knight_author_no_cancel_e314.sio) (`error[E314]`):

```sio
fn require_precise(v: Knowledge[f64, ε < 0.5]) -> f64 with Epistemic {
    v.value
}

fn main() -> i64 with IO, Epistemic {
    let s = knight("lod", 0.0, 0.5, identity: occurrence(author("lab2/s5")))
    println(require_precise(s - s))
    return 0
}
```

### 4.5 `require` vs `requireExact`

In Sounio Core (`docs/compiler/SC_GRAMMAR_AND_TYPING.md:40-41, 89-92` and `formal/SCCore.lean:1599-1604`):

- **`require(e)`** admits `num`, aleatory `Knowledge[A; ∅]`, proved-zero Knightian forms, and `drop_uncertainty` traces (`tests/run-pass/d22_drop_then_truncate_passes.sio`), while refusing any live Knightian term (`E314` in Madaros). In `.sio` source, this is written as passing `e` to a parameter typed `Knowledge[f64, ε < x]` (or `ε >= x` / `ε = x`, `self-hosted/check/check.sio:5355-5367`, `tests/run-pass/a1_3_release_r1_self_cancel.sio:16-18`) or `require_confidence(k, p)` (`self-hosted/check/check.sio:1572`).
- **`requireExact(e)` (`require_exact(x)`)** admits only exact values with no aleatory source, Knightian source, `Unknown` source, or `drop_uncertainty` trace (`formal/SCCore.lean:1603-1604`). On the `.sio` surface, `require_exact(x)` is **on `main` since train 10 (`#3949`, `e787101ea2`)** (`self-hosted/check/check.sio:11071,11330`, `E352`, `tests/compile-fail/d22_require_exact_after_drop_refused.sio`), alongside compile-time constant `f64` operands in scalar arithmetic (`self-hosted/check/check.sio:11874-11917`).

### 4.6 Correlated Uncertainty (`E230`, `E236`) and Non-Constant `f64` (`E313`)

- **`E230` (anti-garbling)**: independence-assuming `Knowledge` operations (`+`, `*`, `/`, or `-` where shared sources are not provably same-signed) refuse operands that share a measurement noise source (`self-hosted/check/check.sio:20324, 27554`, `tests/compile-fail/ident_repeated_id_e230.sio`).
- **`E236` (`with Correlated`)**: reusing the exact same `Knowledge` identifier in a binary arithmetic expression (`x + x`) additionally requires `with Correlated` on the enclosing function (`self-hosted/check/check.sio:11918-11967`).
- **`E313` (non-constant `f64`)**: in `Knowledge<f64> op f64` (`+`, `-`, `*`, `/`), the `f64` operand is exact only if it is a float literal, its negation, or a unique unshadowed module-level `let`/`const` initialized to a float literal or its negation (`self-hosted/check/check.sio:11874-11917`). Any runtime `f64` (such as a function parameter or local variable) is refused with `E313`.

Refusal [`docs/snippets/guide/knowledge_shared_source_e230.sio`](../snippets/guide/knowledge_shared_source_e230.sio) (`error[E230]`):

```sio
fn id(x: Knowledge<f64>) -> Knowledge<f64> {
    x
}

fn main() -> i64 with Epistemic {
    let a = measure(10.0, uncertainty: 1.0)
    let p = id(a)
    let q = id(a)
    let s = p + q
    let _ = s.value
    return 0
}
```

Refusal [`docs/snippets/guide/knowledge_runtime_f64_e313.sio`](../snippets/guide/knowledge_runtime_f64_e313.sio) (`error[E313]`):

```sio
fn scale(k: Knowledge<f64>, s: f64) -> Knowledge<f64> {
    k * s
}

fn main() -> i64 with Epistemic {
    let k = measure(5.0, uncertainty: 0.1)
    let r = scale(k, 2.0)
    let _ = r.value
    return 0
}
```

### 4.7 Combining Sources: `meet`, `contest`, and `retract` (ADR-016)

Measured channels extracted with `.value` fuse via generalized least squares using `meet(a, b)` (which refuses inconsistent sources at `E_n > 1` unless `consistency:` is overridden with a positive numeric literal, `E305`, or via `meet_birge`). Disagreeing sources are held in `contest(x, y, z)` and narrowed explicitly with `retract(c, y, because: "...")` (`E306`, `tests/run-pass/epistemic_meet_gls.sio`, `tests/run-pass/epistemic_contest_retract.sio`).

Snippet [`docs/snippets/guide/knowledge_meet_contest.sio`](../snippets/guide/knowledge_meet_contest.sio):

```sio
fn main() -> i32 with IO, Mut, Div, Panic, Epistemic {
    let k0 = measure(10.0, uncertainty: 0.3)
    let k1 = measure(10.4, uncertainty: 0.4)
    let m = meet(k0.value, k1.value)
    let _ = variance_of(m)
    let _ = en_of(k0.value, k1.value)

    let c0 = measure(1.0, uncertainty: 0.1)
    let c1 = measure(1.3, uncertainty: 0.1)
    let c2 = measure(0.8, uncertainty: 0.1)
    let x = c0.value
    let y = c1.value
    let z = c2.value
    let c = contest(x, y, z)
    let c_clean = retract(c, y, because: "reference standard out of calibration")
    let _ = meet(c_clean)
    println("MEET_OK")
    return 0
}
```

---

## 5. Stdlib Epistemic API and Units

Alongside compiler-checked `Knowledge<T>`, the standard library provides:

- **`epistemic::knowledge`** (`stdlib/epistemic/knowledge.sio`): the `Epistemic { val: f64, variance: f64, confidence: i64 }` record (confidence 0..1000) and free functions `ep_measured`, `ep_certain`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_is_credible`, plus covariance-aware `ep_*_cov` (`tests/run-pass/ep_gum_covariance.sio`).
- **`epistemic::affine`** (`stdlib/epistemic/affine.sio`): affine source tracking (`tests/run-pass/affine_shared_source_add.sio`).
- **`units::lib`** (`stdlib/units/lib.sio`): runtime `Quantity { value, uncertainty, dim: UnitDim }` with `dim_*()`, `quantity_add/sub/mul/div`, and `convert_*_to_*` (`tests/stdlib/units/test_units_stdlib.sio`). Madaros also checks compile-time base and derived unit annotations (`let distance: m = 100.0`, `f64<m/s>`, `f64<mol/cm3>`; `#2752` fixed in `4f2a392cad`, `tests/run-pass/unit_derived_let_binding_issue_2752.sio:84-86`, `tests/run-pass/unit_derived_annotation_mol_per_cm3.sio`), refusing binding/call dimension mismatches (`E001`), arithmetic/return unit mismatches (`E041`), unknown units (`E325`), and table overflow (`E301`).

Snippet [`docs/snippets/guide/stdlib_epistemic_api.sio`](../snippets/guide/stdlib_epistemic_api.sio):

```sio
use epistemic::knowledge::{
    Epistemic, ep_measured, ep_add, ep_mul, ep_div, ep_merge, ep_val, ep_std, ep_is_credible
}

fn main() -> i32 with IO, Mut, Div, Panic {
    let dose = ep_measured(500.0, 2.5)
    let volume = ep_measured(50.0, 0.2)
    let conc = ep_div(&dose, &volume)
    let sum = ep_add(&dose, &dose)
    let prod = ep_mul(&dose, &volume)
    let fused = ep_merge(&dose, &dose)
    let _ = ep_val(&conc)
    let _ = ep_std(&sum)
    let _ = ep_val(&prod)
    if ep_is_credible(&fused, 800) {
        println("EP_OK")
        return 0
    }
    return 1
}
```

Snippet [`docs/snippets/guide/units_quantity_runtime.sio`](../snippets/guide/units_quantity_runtime.sio):

```sio
use units::lib::*

fn main() -> i32 with IO, Mut, Div, Panic {
    let distance = quantity_new(100.0, 0.5, dim_length())
    let time = quantity_new(10.0, 0.1, dim_time())
    let velocity = quantity_div(distance, time)
    if !dim_eq(velocity.dim, dim_velocity()) {
        return 1
    }
    println("UNITS_OK")
    return 0
}
```

---

## 6. Decision 22 (`#3949`) and Planned Changes

### Decision 22 and Box-Kite `E354` (`on main since train 10 (#3949, e787101ea2)`)

Implemented in `self-hosted/check/check.sio:10978-11330, 18534, 27611-27615` (`on main since train 10 (#3949, e787101ea2)`):

- **Integer uncertainty inheritance & truncation refusal (`E350`)**: Integer values derived from uncertain quantities inherit epistemic sources. Casting a sourced float to an integer, sourced integer division/remainder, or `floor`/`ceil`/`trunc`/`round` on a sourced value is refused with `E350` unless wrapped in `with_method(x, method: interval | monte_carlo)` (`E353` on unsupported method names; `tests/compile-fail/d22_cast_sourced_refused.sio`, `tests/compile-fail/d22_int_div_sourced_refused.sio`, `tests/run-pass/d22_int_div_method_passes.sio`). Values whose sources are `Unknown` compile to a fail-closed runtime guard (`tests/run-fail/d22_unknown_runtime_fails_closed.sio`).
- **Explicit discard (`drop_uncertainty`, `E351`, `E352`)**: `drop_uncertainty(x, reason: "...")` requires a non-empty string literal reason (`E351` if omitted, `tests/compile-fail/d22_drop_without_reason_refused.sio`), prints a `certificate: discard` line, and produces a typed trace accepted by `require` (`tests/run-pass/d22_drop_then_truncate_passes.sio`) but refused by `require_exact` (`E352`, `tests/compile-fail/d22_require_exact_after_drop_refused.sio`).
- **Box-Kite CMS tier refusal (`E354`)**: Box-Kite CMS tiers require disjoint kernel axes and elliptic SL(2,Z) parameters (`E354`, `tests/compile-fail/sedenion_boxkite_cms_non_elliptic_e354.sio`).

### Planned (Not Yet Implemented)

- **Decision 25**: `measure(..., uncertainty: 0.0)` will be refused; exactness must be written explicitly rather than disguised as zero uncertainty. (On `main`, `measure(val, uncertainty: 0.0)` is still accepted.)
- **Dataset `ObsKey` and `row.censored` (ADR-032 A1.4, ADR-036 S2)**: `dataset(path, sha256: ..., key: ...)` yielding unforgeable `ObsKey`s from `row.key` and `row.censored(col, lod:)` is specified in [ADR-032](../decisions/adr-032-epistemic-typed-core.md#a14-every-knightian-source-declares-its-identity) and not yet implemented (`self-hosted/check/check.sio:15943`).

---

## Next

- [Compiler Diagnostics Reference](../reference/diagnostics.md)
- [Getting Started](../GETTING_STARTED.md)
- [Cookbook](../COOKBOOK.md)
- [FAQ](../FAQ.md)
- [Glossary](../GLOSSARY.md)
