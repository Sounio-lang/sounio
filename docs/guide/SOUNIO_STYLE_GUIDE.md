<!-- docs:meta
topic_id: repo.docs.guide.sounio-style-guide
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.sounio-style-guide
-->

# Sounio Style Guide

Idiomatic Sounio conventions verified against commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. See [`docs/snippets/guide/`](../snippets/guide/) for complete checked files and [`tutorial.md`](tutorial.md) for the full language guide.

## 1. Bindings, References, and Formatting

- Prefer line-delimited statements without trailing semicolons (semicolons are accepted as separators by `self-hosted/parser/stmts.sio`, not required).
- Use `let` by default; use `var` only when reassigned.
- Use `&T` for shared borrows and `&!T` for exclusive borrows (`E287` on `&mut T`).
- Call `println(...)` and `assert(...)` as functions, never `println!(...)` or `assert!(...)` (`E043`).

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

## 2. Effects

Declare the exact effects required by the function body and its callees (`E035`):

| Effect | Required for |
|---|---|
| `IO` | `print`, `println`, file I/O (`main` has a bare print waiver) |
| `Mut` | Stores through `&!T` |
| `Div, Panic` | `/` and `%` |
| `Panic` | Array indexing, `assert`, `panic`, `as` casts |
| `Epistemic` | Reading `.value` on `Knowledge<T>` (`E170`) |
| `Correlated` | Reusing the same `Knowledge` binding in a binary op (`E236`) |

## 3. Epistemic Values

- Use `measure(val, uncertainty: sd)` for aleatory measurements (`A`).
- Always declare `identity: quantity` or `identity: occurrence(author("label"))` on `knight(...)` (`E335`, `E337`).
- Keep `Knowledge<T>` values wrapped across computations; extract `.value` only inside `with Epistemic` (`E170`) and print fields (`k.value`, `k.variance`, `k.confidence`) rather than `Knowledge<T>` directly (`E310`).
- Use `epistemic::knowledge` (`ep_measured`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_*_cov`) when working with explicit stdlib `Epistemic` records (`docs/snippets/guide/stdlib_epistemic_api.sio`).

## 4. Verification Loop

Check and lint every `.sio` file:

```bash
./bin/souc check file.sio
./bin/souc run file.sio
python3 scripts/dev/sounio-lint.py --errors-only file.sio
```

> **Note:** `scripts/dev/sounio-lint.py` applies legacy pre-Madaros regex heuristics (flagging `[T; N]` array repeat semicolons, `fn<T>` generics, and `impl` blocks on valid Madaros syntax); always treat `./bin/souc check` as authoritative.
