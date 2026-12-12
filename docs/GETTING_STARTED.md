<!-- docs:meta
topic_id: repo.docs.getting-started
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.getting-started
-->

# Getting Started with Sounio

Sounio is a self-hosted scientific programming language whose compiler, **Madaros**, tracks measurement uncertainty (aleatory and Knightian), units, and effects.

This guide is verified against commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`. The older `QUICK_START_GUIDE.md` has been folded into this page and [`guide/tutorial.md`](guide/tutorial.md).

## 1. Prerequisites and Platform Support

- **Linux x86-64 (default prebuilt)**: the repository tracks the compressed Madaros prebuilt at `bin/madaros-linux-x86_64.gz` with its SHA-256 checksum at `bin/madaros-linux-x86_64.sha256` (`scripts/lib/materialize_madaros_prebuilt.sh`). No Rust or Cargo toolchain is required.
- **macOS Apple Silicon**: follow the native ARM64 build guide in [`docs/compiler/MADAROS_MACOS_ARM64.md`](compiler/MADAROS_MACOS_ARM64.md) (the Linux x86-64 ELF does not run on macOS).

## 2. Clone, Materialize, and Run Hello World

```bash
git clone https://github.com/Sounio-lang/sounio.git
cd sounio

# Materialize and SHA-256 verify bin/madaros-linux-x86_64 (also runs automatically on first ./bin/souc call)
bash scripts/lib/materialize_madaros_prebuilt.sh

./bin/souc --version
./bin/souc info
./bin/souc check examples/hello.sio
./bin/souc run examples/hello.sio
```

`./bin/souc run examples/hello.sio` prints `Hello, Sounio` (`examples/hello.sio`).

When invoking `./bin/souc` from outside the repository root, set `SOUNIO_STDLIB_PATH`:

```bash
export SOUNIO_STDLIB_PATH=/path/to/sounio/stdlib
```

Inside the repository root, `./bin/souc` resolves `stdlib/` automatically (`AGENTS.md`, `bin/souc`).

## 3. Your First Program and Project

Snippet [`docs/snippets/guide/hello.sio`](snippets/guide/hello.sio):

```sio
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
```

Common compiler CLI commands (`bin/souc:177-218`):

```bash
./bin/souc check file.sio              # parse, resolve, and typecheck
./bin/souc compile file.sio -o out.elf # compile to a native x86-64 ELF
./bin/souc run file.sio                # compile to a temporary ELF and execute
./bin/souc init my_project             # create a minimal sounio.toml project
./bin/souc fmt file.sio                # format source to stdout
```

To force the legacy single-file bootstrap seed (`bin/souc-lean-single-x86_64`), set `SOUNIO_SOUC_ENGINE=lean_single` (`bin/souc:431-443`).

## 4. Rebuilding the Compiler from Source (Optional or for Recent `self-hosted/` Features)

At commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`, the compressed prebuilt `bin/madaros-linux-x86_64.gz` (last refreshed at `c2990e5922`) lags recent `self-hosted/` compiler changes such as ADR-032 A1.3/A1.4 (`knight(..., identity: ...)`); `./bin/souc --version` prints a provenance notice on stderr when resolving the committed prebuilt (`bin/souc:530-532`). Building from source places `artifacts/self-hosted/madaros`, which `./bin/souc` resolves ahead of the prebuilt (`bin/souc:106-108`).

Rebuilding Madaros or running the full bootstrap fixed-point chain is resource-intensive (`Makefile:31-73`). On shared workstations, run heavy builds and full-suite checks through Slurm using [`scripts/slurm/checks.sbatch.in`](../scripts/slurm/checks.sbatch.in):

- `make build-madaros` — rebuilds Stage1 Madaros from `self-hosted/compiler/main.sio` into `artifacts/self-hosted/madaros` (`Makefile:70-72`).
- `make build` — runs the Stage0–Stage3 fixed-point bootstrap (`gen1.elf` -> `gen2.elf` -> `gen3.elf`, `Makefile:31-51`).
- `make test-madaros-identity` — verifies Madaros compiler identity (`Makefile:101-102`).

## 5. Next Steps

- [Language Tutorial](guide/tutorial.md) — Knowledge values (`A` and `K`), declared Knightian identity (`E335`, `E337`), proved-zero release (`E314`), `E230`, `E313`, effects, and stdlib APIs
- [Cookbook](COOKBOOK.md) — Verified task-oriented snippets
- [Compiler Diagnostics Reference](reference/diagnostics.md) — Every compiler diagnostic code and triggering fixture
- [FAQ](FAQ.md) · [Glossary](GLOSSARY.md)
