<!-- docs:meta
topic_id: repo.frontdoor.readme
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: Demetrios Chiuratto Agourakis
source_of_truth: docs/governance/topic-registry.v1.json#repo.frontdoor.readme
-->

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/github/github-cover-mobile.png">
  <img src="docs/assets/github/github-cover.png" alt="Sounio — scientific computing with explicit uncertainty, units, and effects" width="1280">
</picture>

# Sounio

[English](README.md) · [Ελληνικά](README.el.md)

**Sounio** (formerly released as *Demetrios*) is a scientific and systems programming language created by **Demetrios Chiuratto Agourakis** for scientists and engineers who need honest numerics. Its compiler, **Madaros** (`self-hosted/compiler/main.sio`), is written in Sounio and emits native machine code directly on its default `native-v2` path (`self-hosted/compiler/main.sio:30856-30861`; the earlier Rust `v0.100.0` compiler and Cranelift JIT are retired).

> **Status: research language (pre-1.0).** APIs and semantics may change; not recommended for production use. Current guarantees: [`docs/STATUS.md`](docs/STATUS.md). Open defects and limits: [`docs/compiler/KNOWN_LIMITATIONS.md`](docs/compiler/KNOWN_LIMITATIONS.md).

## Why Sounio

Scientific software routinely erases measurement uncertainty, mixes statistical noise with bounded ignorance, drops physical dimensions, or hides correlation when reusing an estimate ([`FOUNDER_INTENT.md`](FOUNDER_INTENT.md)). Sounio keeps those facts in types and refuses operations that would silently fabricate precision.

## What Sounio guarantees today

Every item below is backed by code, fixtures, and ADRs in [`docs/STATUS.md`](docs/STATUS.md) (pinned against `origin/main` at `e787101ea200af73e9ba956537e55397a1a51a0b`):

- **Separate statistical uncertainty and bounded ignorance**: `Knowledge<f64>` tracks aleatory GUM variance (`measure(val, uncertainty: sd)`) separately from bounded Knightian intervals (`knight(name, lo, hi, identity: ...)`). Unannotated runtime `f64` values cannot enter `Knowledge<f64>` arithmetic (`E313`).
- **Declared source identity and anti-garbling**: Every Knightian source must declare `identity: quantity` (shared by name) or `identity: occurrence(author("label"))` (per observation); omitting `identity:` is refused with `E335`, and invalid `occurrence(...)` keys are refused with `E337`. Reusing correlated aleatory sources in independence-assuming arithmetic is refused with `E230`.
- **Precision bounds and symbolic proved-zero release**: Live Knightian uncertainty or conflicting bounds on a named source cannot satisfy a precise `Knowledge` bound (`E314`), unless symbolic rational normalization proves every Knightian coefficient is zero through literal `0` scaling (`Zd`, including on `occurrence(author(...))`, `tests/run-pass/a1_3_release_zd_author.sio`) or shared `quantity` cancellation (`Zc`; `author(...)` keys never merge or cancel, `tests/compile-fail/a1_3_refuse_author_same_binding.sio`).
- **Integer uncertainty inheritance and audited truncation**: On main since train 10 ([#3949](https://github.com/Sounio-lang/sounio/pull/3949), `e787101ea2`), integers derived from uncertain values inherit source provenance (`ADR-032` Decision 22): truncating a sourced value (`/` or `%`, float-to-integer casts, `floor`/`ceil`/`trunc`/`round`) is refused with `E350` unless `with_method(x, method: interval | monte_carlo)` (`E353`) or `drop_uncertainty(x, reason: "...")` (`E351`, refused by `require_exact` with `E352`) is declared, `Unknown`-source truncations fail closed via a runtime check (`self-hosted/check/check.sio:10973-11352,27611-27615`, `self-hosted/ir/lower.sio:49542-49605`), and Box-Kite CMS refusal is `E354`.
- **Mechanized core model**: [`formal/SCCore.lean`](formal/SCCore.lean) proves type soundness and `E230`/`E314` refusal soundness for the Sounio Core fragment without `sorry`, `native_decide`, or custom axioms (kernel axioms `⊆ {propext, Quot.sound}`; full repository axiom count in [`formal/AXIOM_INVENTORY.md`](formal/AXIOM_INVENTORY.md)).
- **Physical units, checked integer arithmetic, and declared effects**: Base and derived unit declarations (`unit velocity = m / s`, `f64<m>`, and bare `let d: m = 100.0`, `self-hosted/check/check.sio:7883-7910`, `tests/run-pass/unit_derived_let_binding_issue_2752.sio`) check dimensions across bindings, arithmetic, calls, and transcendental functions (`E001`, `E041`, `E285`, `E325`, `E301`). Integer constant overflow (`E300`) and constant zero divisors (`E056`, `E057`) are refused at compile time, and native integer overflow or division by zero traps at run time unless `wrapping_*` builtins are used (`ADR-031`). Functions declare side effects (`with IO, Mut, Div, Panic, Epistemic`).
- **Self-hosting fixed point and native targets**: Madaros compiles itself to a byte-identical fixed point (`gen2 == gen3`) on Linux `x86_64`, emits native binaries for Linux `x86_64`, Linux `aarch64`, macOS `arm64`, and cross-compiled Windows `x86_64` PE32+, and is accompanied by hand-written machine-code bootstrap roots (`bootstrap/roots/`).

## Get the toolchain and run a program

On **Linux `x86_64`**, `./bin/souc` materializes the committed prebuilt (`bin/madaros-linux-x86_64.gz`) automatically so `examples/hello.sio` runs immediately. Run `make build-madaros` (`Makefile:70`) to compile `artifacts/self-hosted/madaros` from current `self-hosted/` source, which `./bin/souc` then selects automatically and which is required for language changes landed after the last prebuilt refresh (such as ADR-032 A1.3/A1.4 `identity:`):

```sh
git clone https://github.com/Sounio-lang/sounio.git
cd sounio
./bin/souc run examples/hello.sio
make build-madaros
./bin/souc --version
./bin/souc check docs/snippets/front-door/first_program.sio
./bin/souc run docs/snippets/front-door/first_program.sio
```

[`docs/snippets/front-door/first_program.sio`](docs/snippets/front-door/first_program.sio):

```sio
//@ run-pass
//@ requires: madaros
//@ expect-stdout-contains: variance=0.250000 iv=[10.000000, 10.500000]

fn main() -> i64 with IO, Epistemic {
    let reading = measure(10.0, uncertainty: 0.5)
    let bias = knight("offset", 0.0, 0.5, identity: quantity)
    let total = reading + bias
    if total.variance != 0.25 { return 1 }
    if total.iv.0 != 10.0 || total.iv.1 != 10.5 { return 1 }
    print("variance=")
    print(total.variance)
    print(" iv=[")
    print(total.iv.0)
    print(", ")
    print(total.iv.1)
    println("]")
    0
}
```

On **Apple Silicon (`Darwin arm64`)**, build the native `arm64` Mach-O compiler via `scripts/ci/build_madaros_macos_arm64.sh` as documented in [`docs/compiler/MADAROS_MACOS_ARM64.md`](docs/compiler/MADAROS_MACOS_ARM64.md). When invoking `./bin/souc` outside the repository root, set `SOUNIO_STDLIB_PATH` to `/absolute/path/to/sounio/stdlib`.

## Where documentation, specification, and diagnostics live

- **Current guarantees & planned work**: [`docs/STATUS.md`](docs/STATUS.md)
- **Documentation index & user guides**: [`docs/README.md`](docs/README.md) · [`docs/guide/`](docs/guide/) · [`INSTALL.md`](INSTALL.md)
- **Language specification & ADRs**: [`docs/spec/LANGUAGE_SPECIFICATION.md`](docs/spec/LANGUAGE_SPECIFICATION.md) (October 2026 baseline; epistemic core updated by ADR-032 A1 and [`docs/compiler/SC_GRAMMAR_AND_TYPING.md`](docs/compiler/SC_GRAMMAR_AND_TYPING.md)) · [`docs/decisions/README.md`](docs/decisions/README.md)
- **Diagnostics catalog**: [`docs/llm-guide/error-catalog.md`](docs/llm-guide/error-catalog.md) · [`tools/mcp/sounio_mcp/errors_catalog.py`](tools/mcp/sounio_mcp/errors_catalog.py) · `print_error_message` in [`self-hosted/check/check.sio`](self-hosted/check/check.sio) (`line 27354`; full per-code reference `docs/reference/diagnostics.md` pending in [PR #3948](https://github.com/Sounio-lang/sounio/pull/3948))
- **Open compiler limitations**: [`docs/compiler/KNOWN_LIMITATIONS.md`](docs/compiler/KNOWN_LIMITATIONS.md)
- **LLM context map**: [`llms.txt`](llms.txt)
- **Founder intent & contribution guide**: [`FOUNDER_INTENT.md`](FOUNDER_INTENT.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

Created by **Demetrios Chiuratto Agourakis**. Research citation: [`CITATION.cff`](CITATION.cff) ([DOI 10.5281/zenodo.18190065](https://doi.org/10.5281/zenodo.18190065)). Licensed under [Apache-2.0](LICENSE).
