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

For checksums and troubleshooting, see [INSTALL.md](../INSTALL.md#linux-x86-64).

## 1. Prerequisites and Platform Support

- **Linux x86-64 (default prebuilt)**: the repository tracks the compressed Madaros prebuilt at `bin/madaros-linux-x86_64.gz` with its SHA-256 checksum at `bin/madaros-linux-x86_64.sha256` (`scripts/lib/materialize_madaros_prebuilt.sh`). No Rust or Cargo toolchain is required.
- **macOS Apple Silicon**: follow the native ARM64 build guide in [`docs/compiler/MADAROS_MACOS_ARM64.md`](compiler/MADAROS_MACOS_ARM64.md) (the Linux x86-64 ELF does not run on macOS).

## 2. Set up the compiler

On **Linux x86-64**, start in a writable directory with Git, HTTPS CA certificates, Bash, gzip and GNU coreutils. Install Node.js for the launcher’s advisory checks. The first invocation unpacks and verifies the bundled Madaros compiler. Keep the checkout intact and run the remaining commands from its root.

```bash
git clone --depth 1 https://github.com/Sounio-lang/sounio.git
cd sounio
./bin/souc info
./bin/souc --version
```

## 3. Your First Program and Project

Save this program as `hello.sio` beside the `bin/` directory, not inside it. It matches the [Hello snippet](snippets/guide/hello.sio).

```sio
fn main() -> i32 with IO {
    println("Hello, Sounio")
    return 0
}
```

`main` is the entry point. `with IO` allows the call to `println`, and `return 0` signals success. Run these commands in order, stopping on failure:

```bash
./bin/souc check hello.sio
./bin/souc compile hello.sio -o hello.elf
./hello.elf
./bin/souc run hello.sio
```

Look for `check: OK`. `compile` writes the executable without running it. `./hello.elf` prints `Hello, Sounio` and exits with status 0. `run` builds a temporary executable and prints the same greeting after the compiler logs.

An `E-SRB-000` warning with `mode=advisory verdict=UNKNOWN` means the science boundary could not be classified. It is separate from the type check and program output.

To create a project, use `./bin/souc init my_project`. For work outside the checkout, see [installation](guide/installation.md).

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
