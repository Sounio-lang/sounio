<!-- docs:meta
topic_id: repo.docs.guide.sounio-gotchas
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.sounio-gotchas
-->

# Sounio Gotchas & Common Mistakes

Real compiler diagnostics and syntax differences at commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. See [Compiler Diagnostics Reference](../reference/diagnostics.md) and [Language Tutorial](tutorial.md).

## 1. `&mut T` vs `&!T` (`E287`)

Sounio uses `&!T` for exclusive (mutable) references, not Rust's `&mut T` (`tests/compile-fail/diagnostic_e287_mut_ref.sio`).

## 2. `let mut` vs `var` (`E003`, `E040`)

`let` is immutable (`E003` on reassignment). Use `var` for mutable locals (`self-hosted/parser/stmts.sio`).

## 3. Missing Effects (`E035`, `E170`, `E236`)

Functions must declare required effects in their `with` clause (`E035`, `tests/compile-fail/effect_missing.sio`):
- `IO` for printing and file I/O (`main` has a waiver for bare print builtins)
- `Mut` for stores through `&!T`
- `Div, Panic` for `/` and `%`
- `Panic` for array indexing, `assert`, `panic`, `as` casts
- `Epistemic` for reading `.value` on `Knowledge<T>` (`E170`)
- `Correlated` when reusing the same `Knowledge` binding in a binary expression (`E236`)

## 4. No Rust Macros (`E043`)

Write `println(...)` and `assert(...)` as ordinary function calls, not `println!(...)` or `assert!(...)` (`tests/compile-fail/parser_rust_macro.sio`). Note `print`/`println` also support bare `{}` format placeholders with matching arguments (ADR-013), or single-argument printing.

## 5. `knight(...)` Without `identity:` (`E335`, `E337`)

Under ADR-032 A1.4 (`self-hosted/check/check.sio:15450-15557`):
- `knight("k", 0.0, 1.0)` without `identity:` fails with `E335` ([`docs/snippets/guide/knight_missing_identity_e335.sio`](../snippets/guide/knight_missing_identity_e335.sio)).
- `identity: occurrence(42)` or `occurrence(var)` fails with `E337` ([`docs/snippets/guide/knight_bad_occurrence_key_e337.sio`](../snippets/guide/knight_bad_occurrence_key_e337.sio)). Only `identity: quantity` and `identity: occurrence(author("label"))` are accepted on `main`.

## 6. Knightian Release and `occurrence(author(...))` (`E314`)

- A `quantity` source releases `E314` when all terms cancel symbolically (`q1 - q2`, `0.1 * q1 + 0.2 * q1 - 0.3 * q1`, [`docs/snippets/guide/knight_identity_quantity_release.sio`](../snippets/guide/knight_identity_quantity_release.sio)).
- An `occurrence(author("..."))` source never cancels (`s - s` is refused with `E314`, [`docs/snippets/guide/knight_author_no_cancel_e314.sio`](../snippets/guide/knight_author_no_cancel_e314.sio)); only a literal `0.0 * s` (`Zd`) releases ([`docs/snippets/guide/knight_identity_occurrence_zd.sio`](../snippets/guide/knight_identity_occurrence_zd.sio)).

## 7. Shared Measurement Sources (`E230`) and Runtime `f64` (`E313`)

- Adding, multiplying, or dividing two `Knowledge` values derived from the same `measure(...)` source triggers `E230` ([`docs/snippets/guide/knowledge_shared_source_e230.sio`](../snippets/guide/knowledge_shared_source_e230.sio)).
- Multiplying or adding a `Knowledge<f64>` with a runtime `f64` variable or parameter triggers `E313` ([`docs/snippets/guide/knowledge_runtime_f64_e313.sio`](../snippets/guide/knowledge_runtime_f64_e313.sio)); only float literals, negated literals, or unique unshadowed module-level literal constants are accepted.

## 8. Printing `Knowledge<T>` (`E310`) or Using `as string` (`E270`)

- Printing a `Knowledge<T>` directly fails with `E310`; print `k.value`, `k.variance`, or `k.confidence` instead (`self-hosted/check/check.sio:27138`).
- `n as string` fails with `E270`; use `print_int`, `print_f64`, or `println(n)` (`self-hosted/check/check.sio:27171`).

## 9. Mutating Bare Array References `&![T; N]`

Use explicit dereference `(*arr)[i] = v` (`tests/run-pass/array_mut_ref.sio`, [`docs/snippets/guide/control_flow_and_arrays.sio`](../snippets/guide/control_flow_and_arrays.sio)).

## 10. Notes on Corrected Historical Claims

- Semicolons are accepted as statement separators (`self-hosted/parser/stmts.sio`), though omitted in idiomatic style.
- Unary minus works directly on literals, variables, and expressions (`-x`, `self-hosted/parser/exprs.sio`).
- Bit shifts (`>>`, `<<`) take ordinary integer operands (`tests/run-pass/`).
- Generic functions with turbofish (`first::<i64, i64>`), receiver-inferred generic struct methods, non-generic payload enums (`KL-20`), and scalar `i64` effect handlers (`S07_EFFECT_HANDLERS.md`) are implemented on Madaros.
