<!-- docs:meta
topic_id: repo.docs.guide.sounio-definitive-guide
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.sounio-definitive-guide
-->

# Definitive Sounio Syntax Overview

Verified against commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. See [Language Tutorial](tutorial.md), [Cookbook](../COOKBOOK.md), and [Compiler Diagnostics Reference](../reference/diagnostics.md).

## 1. Verified Basics

- `let` is immutable (`E003`); `var` is mutable.
- Exclusive references are `&!T` (`E287` on `&mut T`). Mutating a fixed array through `&![T; N]` uses `(*arr)[i] = v` (`docs/snippets/guide/control_flow_and_arrays.sio`).
- Effects are declared with `with IO, Mut, Div, Panic, Epistemic, Correlated` (`E035` when missing).
- Non-generic payload enums (`enum Shape { Rect { w: i64, h: i64 }, Empty }`), explicit turbofish generics (`first::<i64, i64>`), named function references (`fn(i64) -> i64`), `linear struct`, and scalar `i64` effect handlers (`effect` / `perform` / `handle`) are all part of Madaros at `faa353fb53`.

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

## 2. Knowledge and Identity Summary

- **Aleatory (`A`)**: `measure(val, uncertainty: sd)` (`self-hosted/check/check.sio:15363`).
- **Knightian (`K`)**: `knight(name, lo, hi, identity: quantity | occurrence(author("label")))` (`E335` if `identity:` is omitted, `E337` if `occurrence(...)` receives anything else).
- **Proved-zero release**: symbolic exact-rational `0` coefficients (`Zd` from `0.0 * k` or `Zc` from same-identity `quantity` cancellation) release `E314`; `occurrence(author(...))` never cancels (`tests/run-pass/a1_3_release_r1_self_cancel.sio`, `tests/compile-fail/a1_3_refuse_author_same_binding.sio`).
- **Anti-garbling and constants**: shared measurement sources in `+`, `*`, `/` raise `E230`; mixing `Knowledge<f64>` with a non-constant `f64` raises `E313`.

## 3. Verification Commands

```bash
./bin/souc check file.sio
./bin/souc run file.sio
python3 scripts/dev/sounio-lint.py --errors-only file.sio
```

> **Note:** `scripts/dev/sounio-lint.py` enforces legacy pre-Madaros regex rules (flagging valid Madaros `[T; N]`, `fn<T>`, and `impl` constructs); use `./bin/souc check` as the authoritative compiler check.
