<!-- docs:meta
topic_id: website.docs.getting-started
authority: dual
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#website.docs.getting-started
-->

# Getting Started with Sounio

> **See also**: [Root Getting Started](../GETTING_STARTED.md) | [Language Tutorial](tutorial.md) | [Diagnostics Reference](../reference/diagnostics.md)

This walkthrough targets commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205` using the default **Madaros** compiler via `./bin/souc`.

## 1. Materialize and Check

On Linux x86-64, `./bin/souc` materializes and verifies `bin/madaros-linux-x86_64` from `bin/madaros-linux-x86_64.gz` and `bin/madaros-linux-x86_64.sha256` on first use (`scripts/lib/materialize_madaros_prebuilt.sh`). For Apple Silicon, follow [`MADAROS_MACOS_ARM64.md`](../compiler/MADAROS_MACOS_ARM64.md).

```bash
git clone https://github.com/Sounio-lang/sounio.git
cd sounio
bash scripts/lib/materialize_madaros_prebuilt.sh

./bin/souc --version
./bin/souc info
./bin/souc check examples/hello.sio
./bin/souc run examples/hello.sio
```

When invoking `./bin/souc` outside the repository root, set `export SOUNIO_STDLIB_PATH=/path/to/sounio/stdlib`.

## 2. First Program

Snippet [`docs/snippets/guide/hello.sio`](../snippets/guide/hello.sio):

```sio
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
```

## 3. Core Differences from Rust

- Mutable locals use `var`, not `let mut` (`E003` on mutating a `let`).
- Exclusive references use `&!T`, not `&mut T` (`E287`).
- Builtin operations use ordinary calls (`println(...)`, `assert(...)`), not macros (`E043`).
- Functions declare effects with `with IO, Mut, Div, Panic, Epistemic` (`E035` when missing).
- Reading `.value` on `Knowledge<T>` requires `with Epistemic` (`E170`).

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

## 4. Scientific Values Today

- **Aleatory uncertainty (`A`)**: `measure(val, uncertainty: sd)` creates a `Knowledge<f64>` with GUM variance and satisfies precise requirements such as `Knowledge[f64, ε < 0.5]`. Shared measurement sources in `+`, `*`, `/` are refused with `E230` (`tests/compile-fail/ident_repeated_id_e230.sio`), and mixing `Knowledge<f64>` with a non-constant `f64` is refused with `E313` (`self-hosted/check/check.sio:11443-11513`).
- **Knightian uncertainty (`K`)**: `knight(name, lo, hi, identity: quantity | occurrence(author("label")))` creates a bounded unknown (`E335` if `identity:` is omitted, `E337` if `occurrence(...)` receives anything other than `author("label")`). Passing a live Knightian value to a precise requirement fails with `E314` unless every Knightian term has a symbolic proved-zero coefficient (`Zd` or same-identity `quantity` cancellation `Zc`; `occurrence(author(...))` never cancels). See [Language Tutorial §4](tutorial.md#4-knowledge-values-sources-and-epistemic-rules).
- **Stdlib APIs**: `epistemic::knowledge` (`Epistemic`, `ep_measured`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_is_credible`) and `units::lib` (`Quantity`, `dim_*()`, `quantity_div`) provide explicit library records (`tests/stdlib/units/test_units_stdlib.sio`).

## 5. CLI Reference

```bash
./bin/souc check <file.sio|project-dir>
./bin/souc compile <file.sio|project-dir> -o output.elf
./bin/souc build <file.sio|project-dir> -o output.elf
./bin/souc run <file.sio|project-dir>
./bin/souc init <name>
./bin/souc fmt <file.sio>
./bin/souc info
./bin/souc --version
```

Force the legacy bootstrap seed only when needed via `SOUNIO_SOUC_ENGINE=lean_single`. When `self-hosted/` advances ahead of the last prebuilt refresh (for example ADR-032 A1.3/A1.4 `knight(..., identity: ...)` at `faa353fb53`), rebuild Madaros from source (`make build-madaros`) so `./bin/souc` resolves `artifacts/self-hosted/madaros` ahead of the prebuilt (`bin/souc:106-108`). Heavy compiler rebuilds (`make build-madaros`, `make build`) belong in Slurm via [`scripts/slurm/checks.sbatch.in`](../../scripts/slurm/checks.sbatch.in).
