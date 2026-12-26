<!-- docs:meta
topic_id: repo.docs.faq
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.faq
-->

# Frequently Asked Questions

Common questions about Sounio on `main` (`e787101ea200af73e9ba956537e55397a1a51a0b`, with snippets verified at `faa353fb53`).

---

## General

### What is Sounio?

Sounio is a self-hosted scientific programming language whose compiler, **Madaros**, tracks measurement uncertainty (aleatory and Knightian), units, and effects in the type system (`self-hosted/compiler/main.sio`, `self-hosted/check/check.sio`).

### What is the maturity status?

**Status: research language (pre-1.0).** APIs may change; not recommended for production use (`docs/guide/LLM_PROGRAMMING_GUIDE.md:17`). Toolchain releases follow [ADR-018](decisions/adr-018-release-cycle-and-versioning.md) and `CHANGELOG.md` (`3.0.0`). Native prebuilt execution is Linux x86-64; Apple Silicon uses a separate source-built route ([`docs/compiler/MADAROS_MACOS_ARM64.md`](compiler/MADAROS_MACOS_ARM64.md)).

### How does Sounio differ from Rust?

| Concept | Sounio | Rust | Evidence |
|---|---|---|---|
| Mutable variable | `var x` | `let mut x` | `E040`, `self-hosted/parser/stmts.sio:302` (`E003` on reassigning immutable `let`) |
| Exclusive reference | `&!T` | `&mut T` | `E287`, `tests/compile-fail/diagnostic_e287_mut_ref.sio` |
| Macros | No Rust macros (`println(...)`, `assert(...)`) | `println!(...)`, `assert!(...)` | `E043`, `tests/compile-fail/parser_rust_macro.sio` |
| Epistemic values | Built-in `Knowledge<T>` + `epistemic::knowledge` | External libraries | `self-hosted/check/check.sio`, `stdlib/epistemic/knowledge.sio` |
| Effects | Algebraic effects (`with IO, Mut, Div, Panic, Epistemic`) | Traits / async | `E035`, `self-hosted/check/effects.sio` |
| Resource ownership | Linear and affine structs | Borrow checker | `E039`, `E040`, `E268` |

---

## Language Features

### Does Sounio have algebraic effect handlers?

Yes, within Madaros's current scalar `i64` handler backend (`tests/run-pass/fx2b_op_args.sio`, `docs/spec/S07_EFFECT_HANDLERS.md`). Handlers are deep with linear one-shot `resume` (`E290`–`E299`).

### Does Sounio support generics, traits, and payload enums?

- **Generic functions**: explicit turbofish calls (`first::<i64, i64>(...)`) are supported (`tests/run-pass/generics_multi_param.sio`, `docs/snippets/guide/generics_and_fn_refs.sio`).
- **Generic struct methods**: Madaros specializes inherent `impl S<T>` methods when the receiver's concrete instance type is known (`CHANGELOG.md`).
- **Payload enums**: non-generic payload enums (`docs/compiler/ENUM_PAYLOAD_LAYOUT.md`, `E277`–`E280`) and minimal single-parameter generic payload enums (`enum E<T> { Empty, Value(T) }`, instantiated concretely, `tests/run-pass/enum_generic_payload_basic.sio`) work on Madaros; multi-parameter, multi-variant, or nested generic enums are refused (`E264`, `E317`, `E318`, `docs/compiler/KNOWN_LIMITATIONS.md:463-475`).

### Does Sounio have a package manager?

Local package support is checked: `tools/sounio-pkg/sounio-pkg` can create, build, check, and test local packages, and `./bin/souc init <name>` creates a `sounio.toml` project (`bin/souc:130-166`). There is no launched public package registry yet.

---

## Epistemic Computing

### What is the difference between aleatory (`A`) and Knightian (`K`) uncertainty?

- **Aleatory (`A`)**: probabilistic measurement uncertainty created with `measure(val, uncertainty: sd)`. Propagates GUM first-order variance and satisfies precise bounds such as `Knowledge[f64, ε < 0.5]`.
- **Knightian (`K`)**: bounded unknown values with no probability distribution, created with `knight(name, lo, hi, identity: ...)`. Carries `ε = ⊥` and is refused by precise requirements with `E314` unless every Knightian term has a symbolic proved-zero coefficient (`Zd` or `Zc`, ADR-032 A1.3).

### Why must `knight(...)` specify `identity:`?

Under ADR-032 Amendment A1.4 (`self-hosted/check/check.sio:15844-15950`), `knight(name, lo, hi)` without `identity:` has no default and is refused with `E335`:

- `identity: quantity` names one unknown shared across calls and modules (`q1 - q2` cancels with `Zc` and releases `E314`).
- `identity: occurrence(author("label"))` names a distinct unknown per observation (never merges or cancels; `s - s` remains refused with `E314`).
- Non-`author` occurrence keys (such as `occurrence(42)`) are refused with `E337` until dataset `ObsKey` (`row.key`, ADR-036 S2) is implemented.

### Why did `x + x` or `k * s` fail on `Knowledge<f64>`?

- **`E230`**: adding, multiplying, or dividing two `Knowledge` values that share an underlying measurement noise source violates independence (`tests/compile-fail/ident_repeated_id_e230.sio`). Reusing the exact same identifier also requires `with Correlated` (`E236`).
- **`E313`**: mixing `Knowledge<f64>` with a runtime `f64` variable or parameter is refused because a plain `f64` carries no uncertainty metadata (`self-hosted/check/check.sio:11874-11917`). Only float literals, negated float literals, and unique unshadowed module-level `let`/`const` float literals are treated as exact constants.

### What is the difference between `Knowledge<T>` and `epistemic::knowledge::Epistemic`?

- `Knowledge<T>` (`measure`, `knight`, `Knowledge(...)`) is the compiler-checked epistemic type in `self-hosted/check/check.sio` that tracks `A` and `K` source sets, `E230`, `E313`, `E314`, `E335`, `E337`.
- `epistemic::knowledge::Epistemic` (`stdlib/epistemic/knowledge.sio`) is the standard-library record `{ val: f64, variance: f64, confidence: i64 }` with free functions `ep_measured`, `ep_add`, `ep_mul`, `ep_div`, `ep_merge`, `ep_is_credible`, and covariance-aware `ep_*_cov`.

### What is the status of Decision 22 and Decision 25?

- **On `main` since train 10 (`#3949`, `e787101ea2`)**: Decision 22 makes integer types inherit uncertainty, refuses implicit float-to-integer truncation and sourced integer division without a declared method (`E350`; wrap in `with_method(x, method: interval | monte_carlo)`, checked by `E353`, `tests/compile-fail/d22_cast_sourced_refused.sio`), adds `drop_uncertainty(x, reason: "...")` (`E351` without a non-empty string reason, `tests/compile-fail/d22_drop_without_reason_refused.sio`), and exposes `require_exact(x)` (`E352` refuses sourced, `Unknown`, or discarded values, `tests/compile-fail/d22_require_exact_after_drop_refused.sio`). Train 10 (`#3949`, `e787101ea2`) also assigns the Box-Kite CMS tier-axis/ellipticity refusal to `E354` (`self-hosted/check/check.sio:18534, 27615`).
- **Planned (not yet implemented)**: Decision 25 will refuse `measure(..., uncertainty: 0.0)` and require exactness to be written explicitly.

---

## Tooling and Building

### How do I install and run Sounio?

On **Linux x86-64**, start in a writable directory with Git, HTTPS CA certificates, Bash, gzip and GNU coreutils. Install Node.js for the launcher’s advisory checks. Stay in the repository root after `cd sounio`. Stop if a command fails.

```bash
git clone --depth 1 https://github.com/Sounio-lang/sounio.git &&
cd sounio &&
./bin/souc info &&
./bin/souc --version &&
cat > hello.sio <<'EOF' &&
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
EOF
./bin/souc check hello.sio &&
./bin/souc compile hello.sio -o hello.elf &&
./hello.elf &&
./bin/souc run hello.sio
```

Look for `check: OK`. `compile` writes the executable without running it. `./hello.elf` prints `Hello, Sounio` and exits with status 0. `run` builds a temporary executable and prints the same greeting after the compiler logs.

Use the checkout rather than copying `bin/souc` alone. See [installation](../INSTALL.md#linux-x86-64) for the checksum and advisory warnings.

### Where can I look up compiler error codes?

See [Compiler Diagnostics Reference](reference/diagnostics.md), generated directly from the compiler message tables, bespoke emitters, and error catalogs in this repository.
