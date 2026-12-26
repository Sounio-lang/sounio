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

An `E-SRB-000` warning with `mode=advisory verdict=UNKNOWN` means the science boundary could not be classified. It is separate from the type check and program output.

Keep the checkout: [`make install`](../../Makefile) copies only the launcher, not its supporting scripts or compiler. See [INSTALL.md](../../INSTALL.md#linux-x86-64) to verify the checksum. If you need to work elsewhere, save the root path before changing directories:

```bash
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
SOUNIO_ROOT="$PWD"
```

Then invoke `"$SOUNIO_ROOT/bin/souc"` instead of `./bin/souc`.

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
