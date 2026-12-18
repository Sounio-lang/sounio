<!-- docs:meta
topic_id: repo.docs.guide.installation
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.installation
-->

# Sounio Installation Guide

Sounio is **self-hosted and prebuilt**. There is no Rust or Cargo build (`Cargo.toml` was removed in `79acc192e1`); `bin/` ships the compiler entrypoints and compressed prebuilt ELF.

## 1. Linux x86-64 Quick Setup

```bash
git clone https://github.com/Sounio-lang/sounio.git
cd sounio

# Decompress and SHA-256 verify bin/madaros-linux-x86_64
bash scripts/lib/materialize_madaros_prebuilt.sh

./bin/souc --version
./bin/souc info
./bin/souc check examples/hello.sio
./bin/souc run examples/hello.sio
```

When running `./bin/souc` from outside the repository root, export `SOUNIO_STDLIB_PATH`:

```bash
export SOUNIO_STDLIB_PATH=/path/to/sounio/stdlib
```

Optional user-local install target (`Makefile:247-250`):

```bash
make install   # installs bin/souc to ~/.local/bin/souc (keep SOUNIO_STDLIB_PATH set)
```

## 2. macOS Apple Silicon

The Linux x86-64 prebuilt in `bin/madaros-linux-x86_64.gz` does not execute on macOS. Follow [`docs/compiler/MADAROS_MACOS_ARM64.md`](../compiler/MADAROS_MACOS_ARM64.md) to build and install the native ARM64 artifact.

## 3. Rebuilding the Self-Hosted Compiler from Source

Needed when modifying `self-hosted/` compiler sources or when `self-hosted/` has landed features ahead of the last `bin/madaros-linux-x86_64.gz` prebuilt refresh (for example ADR-032 A1.3/A1.4 at `faa353fb53`). `./bin/souc` resolves `artifacts/self-hosted/madaros` ahead of the committed prebuilt (`bin/souc:106-108`). Heavy builds and full-suite runs should be executed on Slurm via [`scripts/slurm/checks.sbatch.in`](../../scripts/slurm/checks.sbatch.in):

- `make build-madaros` — compiles `self-hosted/compiler/main.sio` to `artifacts/self-hosted/madaros` (`Makefile:70-72`).
- `make build` — runs the Stage0–Stage3 fixed-point bootstrap (`bin/souc-lean-single-x86_64` -> `gen1.elf` -> `gen2.elf` -> `gen3.elf`, `Makefile:31-51`).
- `make test-madaros-identity` — verifies Madaros identity (`Makefile:101-102`).
- `bash scripts/run_sio_test_suite.sh` — runs the `.sio` test suite (`Makefile:61-63`).

## 4. Environment Variables

| Variable | Purpose | Source |
|---|---|---|
| `SOUNIO_STDLIB_PATH` | Standard library root when invoking outside repo root | `bin/souc`, `AGENTS.md` |
| `SOUNIO_SOUC_ENGINE` | Set to `lean_single` to force the legacy bootstrap seed | `bin/souc:431-443` |
| `MADAROS_RAW_BIN` / `SOUNIO_MADAROS_BIN` | Override the resolved Madaros raw ELF | `bin/souc:103-111` |
| `SOUNIO_REQUIRE_COMMITTED_MADAROS` | Set to `1` to refuse local builds and require committed prebuilt | `bin/souc:514-519` |

## 5. Next

- [Getting Started](../GETTING_STARTED.md)
- [Language Tutorial](tutorial.md)
- [Compiler Diagnostics Reference](../reference/diagnostics.md)
