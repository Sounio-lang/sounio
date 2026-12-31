<!-- docs:meta
topic_id: repo.frontdoor.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.frontdoor.readme
-->

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/github/github-cover-mobile.png">
  <img src="docs/assets/github/github-cover.png" alt="Sounio — scientific meaning, control through compilation" width="1280">
</picture>

# Sounio

[English](README.md) · [Ελληνικά — ξεκινήστε εδώ](README.el.md)

**Sounio (formerly Demetrios).** Sounio was previously released as Demetrios, the former name of this language.

**Scientific computing with explicit uncertainty, units and effects — powered by a self-hosted compiler.**

> **Sounio 3.0 (pre-release)** is a research language. APIs may change. Avoid production use. Open limits: [KNOWN_LIMITATIONS.md](docs/compiler/KNOWN_LIMITATIONS.md).

Sounio is an epistemic systems language created by **Demetrios Chiuratto Agourakis**. Its scientific abstractions and compiler are developed together: measurements carry uncertainty, quantities carry dimensions, and computations declare effects. Explore the language, the compiler and a scientific library spanning eight research domains below.

[Explore the science](#a-scientific-library-across-disciplines) · [Language reference](docs/spec/LANGUAGE_SPECIFICATION.md) · [Explore the compiler](#architecture) · [Start here](#get-started)

## Epistemic refusals in Sounio 3.0

Suppose you keep a measurement only when it exceeds a threshold. That choice can bias the estimate. If you then combine it with a reading that shares its error source, Madaros can refuse the fusion at compile time with **E361**.

```sio
let chosen = if fx.cv.value > 15.0 { fx } else { fallback }
let bad = fuse_seq(chosen, fy)
```

In the [complete example](tests/compile-fail/adr040_e361_post_selection_unconditioned_fusion.sio), `fx` and `fy` share a source. One way to proceed is to use the screen only to decide when to collect two independent follow-up readings. The [passing example](tests/run-pass/adr040_native_selective_anytime_rung3.sio) also shows a selection-aware estimator for a supported threshold model. The compiler can check the dependencies represented in the program. Establishing independence in the experiment remains the researcher's responsibility.

[How to read and migrate a refusal](docs/RELEASE_POLICY.md#epistemic-refusals)

## Science expressed in the program

A measurement has a value and an uncertainty. A quantity has a dimension. A computation has effects. Sounio makes these distinctions part of the program so that scientific assumptions can be inspected alongside the calculation.

Explore the [scientific examples](https://github.com/Sounio-lang/sounio/tree/main/examples), the [standard library](https://github.com/Sounio-lang/sounio/tree/main/stdlib) and the [science hub](https://www.souniolang.org/science). For the language-level guide, read [units and uncertainty in Sounio](https://www.souniolang.org/learn/language/units-and-uncertainty/) — dimensional analysis and GUM uncertainty propagation. Each application should be assessed against executable evidence for the current source revision.

## A scientific library across disciplines

Sounio's standard library connects scientific domains with the language's uncertainty, units and effect systems. Explore the implementations and examples directly:

| Domain | What you can explore | Start here |
|---|---|---|
| **Ontology & biomedical terminology** | Typed terminology, queries, reasoning, closure, EL+ and temporal models; SNOMED, GO, HPO and LOINC adapters. | [Library](stdlib/ontology/) · [Query example](examples/ontology/query_demo.sio) |
| **PBPK & pharmacology** | Physiological models with 14/28 compartments, adaptive ODE simulation, tissue partitioning, drug interactions, fitting and uncertainty-aware workflows. | [Library](stdlib/darwin_pbpk/) · [Simulation](examples/darwin_pbpk/simulation_demo.sio) |
| **Particle physics** | Lorentz, spinor and gauge foundations; parameters, propagators, vertices, amplitudes, decay and cross-section tools. | [Library](stdlib/particle_physics/) · [Uncertainty example](examples/particle_physics/a_mu_gum_split.sio) |
| **Quantum computing** | Linear qubit interfaces, statevector/VQE, Born-shot uncertainty, QASM tape and CHSH experiments, with C++23 crosschecks. | [Library](stdlib/quantum/) · [H₂ VQE](demos/quantum/h2_vqe_2q.sio) · [Device runner](demos/quantum/tools/device_run.cpp) |
| **Chemistry & hydrogen** | Kinetics, thermochemistry, equilibrium, combustion, surfaces and catalysis, including independent-oracle sources. | [Library](stdlib/chemistry/) · [Hydrogen uncertainty](examples/chemistry/h2_ignition_uq_demo.sio) |
| **Scientific numerics & learning** | Linear algebra, ODEs, statistics, automatic differentiation, optimization, Bayesian methods and tensor/neural components. | [Linear algebra](stdlib/linalg/) · [ODEs](stdlib/ode/) · [Autodiff](stdlib/autodiff/) · [Tensors](stdlib/tensor/) |
| **Biomedical data & imaging** | Genomics, neuroimaging, PET receptor kinetics and terminology-linked research examples. | [Genomics](stdlib/genomics/) · [fMRI](stdlib/fmri/) · [PET examples](examples/neuroreceptor_pet/) |
| **Algebra & operator exploration** | Hypercomplex structures, EISA and scoped GPU/operator work through Pireus. | [Algebra](stdlib/algebra/) · [EISA](stdlib/eisa/) · [Pireus](tools/pireus/) |

This map describes implemented source areas. Execution evidence belongs to the named example, compiler and target; the library is a research platform with coverage that varies by route. See [tests](tests/), [current CI](https://github.com/Sounio-lang/sounio/actions) and each domain's documentation for reproducible evidence.

## Architecture

The compiler lives in this repository alongside the language. Follow the implementation from parsing and checking through intermediate representations, lowering and emission. Backend support is described by route and by tests of the current implementation.

| Explore | Source |
|---|---|
| Compiler implementation | [self-hosted/compiler](https://github.com/Sounio-lang/sounio/tree/main/self-hosted/compiler) |
| Scientific library | [stdlib](https://github.com/Sounio-lang/sounio/tree/main/stdlib) |
| Examples and experiments | [examples](https://github.com/Sounio-lang/sounio/tree/main/examples) |
| Regression evidence | [tests](https://github.com/Sounio-lang/sounio/tree/main/tests) |
| Architecture | [Compiler documentation](https://github.com/Sounio-lang/sounio/tree/main/docs/compiler) |
| Language specification | [Language reference and grammar](docs/spec/LANGUAGE_SPECIFICATION.md) |

### Repository map

- `self-hosted/` and `bootstrap/`: compiler and bootstrap paths.
- `stdlib/`, `tests/`, `examples/` and `demos/`: libraries, regression evidence, examples and guided demonstrations.
- `docs/` and `artifacts/research/`: technical documentation and research assets.
- `website/` and `site-next/`: separate website implementations; `ecosystem/` contains distributable templates.

## Get started

The default `bin/souc` route selects Madaros; its committed prebuilt compiler is Linux x86-64. Apple Silicon also has a separate current-source native ARM64 build and real Metal execution route integrated in [#2978](https://github.com/Sounio-lang/sounio/pull/2978); see the [macOS ARM64 guide](docs/compiler/MADAROS_MACOS_ARM64.md) for its setup and limits. A clean checkout still needs the documented native artifact before the launcher can use that route. Inspect the selected artifact before running examples.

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

See [installation notes](INSTALL.md#linux-x86-64) for the checksum and advisory warnings. For compiler selection, see [Madaros status](docs/MADAROS_STATUS.md) and the [launcher](bin/souc).

## Reversible FPGA kernels

On Linux x86-64 the bundled Madaros emits a complete Vitis HLS kernel for each direction.

```bash
./bin/souc compile examples/fpga/adr037_reversible_clinical_u250.sio -t fpga-u250-resident-fwd -o hr16_fwd.cpp
```

Use `fpga-u250-resident-inv` for the inverse. The [U250 guide](docs/evidence/hr-native/README.md) covers both widths, the memory layout and physical measurements. Each of the four example kernels issued one independent state per clock during the resident phase. Loading and draining the batch take additional cycles.

## Read the evidence

Source, distributed binaries, individual test lanes and remote CI are separate evidence. When reporting a result, identify the source revision, selected compiler and test route.

- [Current CI](https://github.com/Sounio-lang/sounio/actions)
- [Releases](https://github.com/Sounio-lang/sounio/releases)
- [Open issues](https://github.com/Sounio-lang/sounio/issues)

## Honest Status

| Capability | Current evidence |
|---|---|
| Native Apple execution | Native ARM64 build and real Metal execution integrated in [#2978](https://github.com/Sounio-lang/sounio/pull/2978); see the [macOS ARM64 guide](docs/compiler/MADAROS_MACOS_ARM64.md). Linux parity and self-hosting remain separate claims. |
| Madaros raw payload handling | Inline-array copies through raw mutable payloads are repaired in [#2995](https://github.com/Sounio-lang/sounio/pull/2995) and covered by a dedicated regression; this does not certify every payload shape or target. |
| Scientific values through calls | Direct and stored returned `Knowledge` values preserve variance in the tested paths integrated by [#2878](https://github.com/Sounio-lang/sounio/pull/2878). |
| Derived-unit numerical representation | Scientific parameter representation repairs integrated by [#2878](https://github.com/Sounio-lang/sounio/pull/2878). |
| Quantum circuits and experiments | Born-law, QASM tape and CHSH routes integrated by [#2880](https://github.com/Sounio-lang/sounio/pull/2880), with classical execution evidence. |
| Borrow and unit binding reconciliation | Integrated in [#2882](https://github.com/Sounio-lang/sounio/pull/2882); route-specific execution evidence remains separate from the merge state. |

GPU/Pireus execution has evidence on scoped Spark routes. The generic GPU CLI path and each other backend require their own status; support is recorded per engine, target and source revision.

This status snapshot was reconciled against `main` at `06f927dbca57` on 22 October 2026. Follow the linked changes and current CI for subsequent source, target and execution evidence.

## Compiler evolution note

The 2026 preprint ([doi:10.22541/au.177067589.93635741/v1](https://doi.org/10.22541/au.177067589.93635741/v1)) describes a Rust-based compiler (v0.100.0) with Cranelift and LLVM backends. That compiler is now retired. The current compiler is **Madaros**, self-hosted in Sounio, emitting native x86-64 ELF without LLVM. Cranelift and the v0.100.0 architecture are not part of the current codebase. Version numbering restarted at v0.1.0 for the self-hosted implementation; the preprint remains a historical design record, not a description of the current system.

## Research and design

The scientific programme connects uncertainty, order and non-associative structure with executable models. Explore [the founder’s intent](FOUNDER_INTENT.md), [the language tour](TOUR.md), [research notes](docs/research/) and [the octonion associator example](examples/octonion_168_associators.sio). Formal proof, numerical verification and empirical validation remain distinct forms of evidence.

## Notion MCP in Warp

Warp agents can read this workspace's Notion pages through Notion's hosted MCP server. The config is per user, not part of the compiler, and it survives a new terminal because it lives outside the repo.

1. Write `~/.warp/.mcp.json`:

```json
{
  "mcpServers": {
    "notion": {
      "url": "https://mcp.notion.com/mcp"
    }
  }
}
```

2. Warp detects that file without a restart. The server shows under **Settings → Agents → MCP servers**, labeled detected from Warp.
3. The first start opens a browser sign-in. After that, credentials stay on the machine and are reused.
4. Confirm persistence from a new shell: the same file is still there, and a Notion search still returns workspace pages. `oz mcp list` stays empty; that command lists account-shared servers, not this file.

Checked on 24 October 2026: Warp connected to Notion MCP 1.2.0 over Streamable HTTP. A new shell still read `~/.warp/.mcp.json`, and a second search for `Sounio` still returned workspace pages.

## Muse Code in Warp

Muse Code is Meta's terminal coding agent. A Muse Code subscription is billed only while `muse` is signed in with that Meta account. It is not a model in Warp Agent Mode, and it does not draw on Warp credits. A Model API key created separately is pay-as-you-go and takes priority over the browser session, so do not export `META_API_KEY` if the run should stay on the subscription.

Install and sign in from a normal terminal, not Agent Mode (`⌘I` toggles the mode):

```sh
curl -fsSL https://dev.meta.ai/install.sh | sh
muse --version
muse login
```

The installer puts `muse` in `~/.local/bin`. `muse login` opens a browser device-code page and stores the credential in `~/.config/muse/auth.json`. Reopen the same prompt with `/login` inside an interactive session. `muse usage` shows the plan tier and the current window. Interactive work is `muse` in the project directory. One headless prompt is `muse exec`. Recent Warp builds detect `muse` as a CLI agent; the plan still lives in the CLI login, not in Warp's model picker.

For a Sounio change, give Muse its own `warp/` worktree and claim the files with `bin/sounio-coord` before it edits. Do not point it at another agent's checkout. After the run, inspect the diff and run `./bin/souc` yourself. Muse must not commit unless asked.

Checked on 25 October 2026, Darwin arm64, Muse Code 1.4.13, plan **Muse Code Power Usage**:

1. `muse login` saved the credential and reported Model API access verified.
2. `muse exec --reasoning-effort minimal` returned `muse-ok`. `muse usage` then showed the Power Usage tier, with the 5-hour window still at 0%.
3. A bounded coding run on branch `warp/muse-workflow-validate` added `sign_i64` in `stdlib/cmp/lib.sio` and three assertions in `tests/stdlib/cmp/test_cmp_stdlib.sio`. The prompt allowed only those two files. Muse edited nothing else and did not commit. The window then read 1%.
4. `./bin/souc check` and `./bin/souc run` on that test exited 126. This checkout resolved `bin/madaros-linux-x86_64`, which cannot execute here, and `artifacts/self-hosted/madaros-arm64-macos` was absent. The committed `artifacts/self-hosted/souc-self-hosted-arm64-macos` is the old `mini_native` seed, not the Madaros launcher; after ad-hoc signing it started and then rejected lines that already existed, with confidence-gate errors. `CMP_STDLIB_OK` was not observed. A passing run still needs the native artifact in [Madaros on macOS arm64](docs/compiler/MADAROS_MACOS_ARM64.md), or a Linux x86-64 host.

## Develop with Sounio

Start with a reproducible issue, a focused example or a documented compiler limit. See [CONTRIBUTING.md](https://github.com/Sounio-lang/sounio/blob/main/CONTRIBUTING.md) for contribution guidance.

Created by **Demetrios Chiuratto Agourakis**. See the [project credits](https://www.souniolang.org/credits) for attribution and AI disclosure. For research citation, see [CITATION.cff](CITATION.cff) ([all-versions DOI](https://doi.org/10.5281/zenodo.18190065)). Licensed under [Apache-2.0](https://github.com/Sounio-lang/sounio/blob/main/LICENSE).
