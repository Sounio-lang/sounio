<!-- docs:meta
topic_id: repo.docs.guide.sounio-quick-start
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.sounio-quick-start
-->

# Sounio Quick Start for LLMs

> **Canonical references**: [Getting Started](../GETTING_STARTED.md) | [Language Tutorial](tutorial.md) | [Diagnostics Reference](../reference/diagnostics.md) | [LLM Programming Guide](LLM_PROGRAMMING_GUIDE.md)

Sounio is **not** Rust. Every snippet below is backed by a checked file in [`docs/snippets/guide/`](../snippets/guide/).

## Core Differences from Rust

| Concept | Rust | Sounio | Evidence |
|---|---|---|---|
| Immutable / mutable binding | `let x` / `let mut x` | `let x` / `var x` | `E040`, `self-hosted/parser/stmts.sio:302` (`E003` on reassigning `let`) |
| Exclusive reference | `&mut T` | `&!T` | `E287`, `tests/compile-fail/diagnostic_e287_mut_ref.sio` |
| Printing / assertions | `println!(...)` / `assert!(...)` | `println(...)` / `assert(...)` | `E043`, `tests/compile-fail/parser_rust_macro.sio` |
| Effects | None | `with IO, Mut, Div, Panic, Epistemic` | `E035`, `tests/compile-fail/effect_missing.sio` |
| Aleatory measurement | Manual | `measure(val, uncertainty: sd)` | `self-hosted/check/check.sio:15756` |
| Knightian interval | Manual | `knight(name, lo, hi, identity: ...)` | `E335`, `E337`, `self-hosted/check/check.sio:15924` |
| Bare array `&!` write | `arr[i] = v` | `(*arr)[i] = v` | `tests/run-pass/array_mut_ref.sio` |

## Working Patterns

### Bindings, References, and Effects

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

### Generics and Function References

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

### Knowledge, Declared Identity, and Proved-Zero Release

- Aleatory uncertainty uses `measure(val, uncertainty: sd)`; Knightian bounds require `knight(name, lo, hi, identity: quantity | occurrence(author("label")))` (`E335` if `identity:` is omitted, `E337` for non-`author` occurrence keys).
- Reusing a shared noise source in `+`, `*`, `/` fails with `E230` (`tests/compile-fail/ident_repeated_id_e230.sio`). Mixing `Knowledge<f64>` with a non-constant `f64` fails with `E313` (`self-hosted/check/check.sio:11874`).
- Passing a live Knightian value to `Knowledge[f64, ε < x]` fails with `E314`, unless every Knightian term cancels symbolically via `quantity` (`Zc`) or literal `0.0 * k` (`Zd`). `occurrence(author(...))` never cancels.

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

## Verify Every Edit

```bash
./bin/souc check file.sio
./bin/souc run file.sio
```
