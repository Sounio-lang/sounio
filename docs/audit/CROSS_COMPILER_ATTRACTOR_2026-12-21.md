<!-- docs:meta
topic_id: repo.docs.audit.cross-compiler-attractor-2026-12-21
authority: repo_only
audience: users
last_validated: 2026-12-21
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.cross-compiler-attractor-2026-12-21
-->

# Cross-Compiler Attractor Audit (ADR-030 Layer 2), 2026-12-21

**Date (UTC):** `2026-12-22T01:41Z–01:45Z` (host local date `2026-12-21`)
**Host:** `sandbox` (`Linux 7.0.14-30-pve #1 SMP PREEMPT_DYNAMIC PMX 7.0.14-30 x86_64`), 64 cores, 186 GiB RAM (~100 GiB available), **0B swap**, `glibc 2.41`, `GNU bash 5.2.37(1)-release`
**Source snapshot:**
- `git` commit: unavailable inside sandbox (worktree `.git` target `/home/devsounio/.paradev/projects/sounio/.git/worktrees/quero-discutir-com-voce-3162cc69` is not mounted).
- `madaros_tree_key` (`self-hosted/` + `stdlib/` content SHA-256, 2,261 `.sio` files in `madaros_A.elf.sources`): `f93c5bbe895359b22210f284e5c4f5dc00cfcdac57bee94dd9d37682ed842df8`
- `self-hosted/compiler/lean_single.sio`: `c7421a39bfd7622d11816bc1829ac5c8c1d460ae6d50c7c453cb2e39305eb0ff` (`2,773,415` bytes, `54,996` lines)
- `self-hosted/compiler/main.sio`: `ef172554388272944e2375a90f1d053a7f1a3b51ffe37fde5cdaca3f5404f8ba` (`1,561,509` bytes)
- `examples/hello.sio`: `06c60c469705d70f331e595a04706d8e49b58c8e6a8f0a1c8a98641a519fd2cb` (`96` bytes)
- `scripts/ci/smdc_compat.tsv`: `3a76a41b64bf10c14f2621e8e8032c03a80365613c4670e32111fe82892196f4`
- `build_script_sha256` (`scripts/ci/build_modular_madaros.sh`): `97fec5cd6065ccafdb8431854d5c6efe22a513145c3b2a237bebdcaf669f29e7`
- `build_env_sha256`: `4bd5bb9c2cb7d64d795ddf7efa15a24b11c45e13112d0f1f941b06fdd871b608`
- SMDC v3 stamp (`madaros_A.elf.manifest` == `madaros_B.elf.manifest`): `SMDC_PRODUCER=739914325935002076`, `SMDC_CHECKER=412793205561581479`, `SMDC_LOWER=940813921351468468`

**Safety controls:** All outputs written exclusively to `WORK=/tmp/sounio-cross-attractor` (`bin/` and `artifacts/self-hosted/madaros` untouched). Heavy steps executed strictly sequentially under `timeout`, `/usr/bin/time -v`, and (for Madaros cross-compiles) `scripts/dev/souc-build-lock.sh` plus a 2-second `/proc/meminfo` watchdog aborting if `MemAvailable < 15,360 MiB`. Shared cache writes disabled via `SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE_READONLY=1`.

## Research Question (ADR-030 Layer 2)

From [`docs/decisions/adr-030-madaros-generation-chain.md`](../decisions/adr-030-madaros-generation-chain.md):

> "The route with real discriminating power is the cross route: each compiler compiling the other's source and then that source compiling itself, arriving at the same binary as the compiler's own chain. Whether Madaros can compile `lean_single.sio` is not known."

## Verdict

**CONVERGED (cross-route through `lean_single.sio` and closed `seed -> Madaros -> lean_single -> seed -> Madaros` loop).**

1. **Direct answer to ADR-030's open question:** **Yes**, Madaros compiles `self-hosted/compiler/lean_single.sio` natively (`rc=0`, ~33 s, 3.2–3.9 GiB Peak RSS) — both fresh current-source `madaros_A.elf` (`4866ac34…`, 9,142,728 bytes) and committed prebuilt `bin/madaros-linux-x86_64` (`1e3b666d…`, 9,875,912 bytes).
2. **One-step convergence:** Although `ls_from_madaros.elf` (9.14 MB, 5 program headers, entry `0x1089d23b`, `Merged IR: 1827 functions`) and `ls_from_committed.elf` (9.88 MB, 5 program headers, entry `0x10950ad5`, `Merged IR: 1827 functions`) have completely different binary layouts and codegen backends from `seed_A2.elf` (13.42 MB, 2 program headers, entry `0x10cd52a`, `fns=1079`), **each converges in a single generation** (`seed_B1.elf`, `seed_C1.elf`) to the exact byte-identical `lean_single` fixed point:
   `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` (`13,423,967` bytes).
3. **Closed round-trip:** Rebuilding Madaros from `seed_B1.elf` produces `madaros_B.elf`, byte-for-byte identical to `madaros_A.elf`:
   `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` (`146,968,238` bytes).
4. **Scope caveat (see NOT ESTABLISHED):** Full Madaros self-compilation (`madaros_A -> main.sio -> gen2 -> gen3`, ~50 min + ~2 h 06 min, peak ~56 GiB) was **not** executed here, and both `madaros_A.elf` and `bin/madaros-linux-x86_64` descend from the `lean_single` lineage rather than an independent origin.

## Measurements (ADR-030 Receipt Table)

### Committed Inputs (pre-existing, read-only)

| Label | Path | SHA-256 | Bytes | Notes |
|---|---|---|---:|---|
| `boot_ls` | `bin/souc-linux-x86_64` | `a63ca2c960183aafcdca56e57a0c2da88b5a2005db9df5c4f2dc6a6434b8a694` | 2,318,172 | Route A starting bootstrap ELF |
| `committed_ls` | `bin/souc-lean-single-x86_64` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | Committed `lean_single` fixed point (matches `seed_A2/A3/B1/B2/C1`) |
| `committed_madaros` | `bin/madaros-linux-x86_64` | `cc3afc78fd0f8533b2c7a674e571eb9d986b6850f48ba3c91b758bbdcab3eb71` | 141,788,473 | Committed Madaros prebuilt (matches `bin/madaros-linux-x86_64.sha256`); used for Route C |

### Executed Steps (strictly sequential)

| Route / Step | Producing Compiler | Producer SHA-256 | Target Source | Produced Artifact | Artifact SHA-256 | Bytes | Wall Time | User / Sys (s) | Peak RSS (KiB) | Exit | Min `MemAvailable` (MiB) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Route A: `seed_A1` | `bin/souc-linux-x86_64` | `a63ca2c960183aafcdca56e57a0c2da88b5a2005db9df5c4f2dc6a6434b8a694` | `lean_single.sio` | `$WORK/seed_A1.elf` | `a204eb102b33c4cb0d0517f9ace8d203d42bc294cdd24804bd0d49f5ab17b7b2` | 3,489,979 | `0:03.46` | 3.26 / 0.20 | 499,224 | 0 | n/a (pre: 102,450) |
| Route A: `seed_A2` | `seed_A1.elf` | `a204eb102b33c4cb0d0517f9ace8d203d42bc294cdd24804bd0d49f5ab17b7b2` | `lean_single.sio` | `$WORK/seed_A2.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | `0:02.14` | 1.79 / 0.35 | 952,852 | 0 | n/a (pre: 102,028) |
| Route A: `seed_A3` | `seed_A2.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | `lean_single.sio` | `$WORK/seed_A3.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | `0:02.22` | 2.18 / 0.04 | 109,624 | 0 | n/a (pre: 101,417) |
| Route A: `madaros_A` | `seed_A2.elf` (via `build_modular_madaros.sh`) | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | `main.sio` (+2,261-file tree) | `$WORK/madaros_A.elf` | `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` | 146,968,238 | `0:32.04` | 30.91 / 0.73 | 680,448 | 0 | n/a (pre: 101,168) |
| Route B: `madaros_A_check_ls` | `madaros_A.elf --check` | `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` | `lean_single.sio` | (check only) | — | — | `0:05.30` | 4.89 / 0.41 | 1,067,008 | 0 | n/a |
| Route B: `ls_from_madaros` | `madaros_A.elf build` | `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` | `lean_single.sio` | `$WORK/ls_from_madaros.elf` | `4866ac345028e1585b2e911a27ab8aac1580d996119a979f0bb73e8d22f7e941` | 9,142,728 | `0:33.25` | 31.33 / 1.74 | 3,375,140 | 0 | 96,082 (pre: 102,859) |
| Route B: `hello_probe` | `ls_from_madaros.elf` | `4866ac345028e1585b2e911a27ab8aac1580d996119a979f0bb73e8d22f7e941` | `examples/hello.sio` | `$WORK/hello_probe.elf` | `0fca464508c8da4301592e1c3483e8212d86dc79a701e79fede98f5c2a2ef02e` | 567,847 | `0:00.03` | 0.02 / 0.00 | 27,292 | 0 | n/a (run: `Hello, Sounio`, rc=0) |
| Route B: `seed_B1` | `ls_from_madaros.elf` | `4866ac345028e1585b2e911a27ab8aac1580d996119a979f0bb73e8d22f7e941` | `lean_single.sio` | `$WORK/seed_B1.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | `0:06.32` | 6.26 / 0.05 | 130,716 | 0 | n/a (pre: 102,229) |
| Route B: `seed_B2` | `seed_B1.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | `lean_single.sio` | `$WORK/seed_B2.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | `0:02.22` | 2.18 / 0.04 | 110,136 | 0 | n/a (pre: 102,375) |
| Route B: `madaros_B` | `seed_B1.elf` (via `build_modular_madaros.sh`) | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | `main.sio` (+2,261-file tree) | `$WORK/madaros_B.elf` | `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` | 146,968,238 | `0:31.79` | 30.71 / 0.69 | 680,448 | 0 | n/a (pre: 102,260) |
| Route C: `ls_from_committed` | `bin/madaros-linux-x86_64` | `cc3afc78fd0f8533b2c7a674e571eb9d986b6850f48ba3c91b758bbdcab3eb71` | `lean_single.sio` | `$WORK/ls_from_committed.elf` | `1e3b666d69a1cd48ae131286ff55be14181eb6c9ea403ec6e5e0626d807f8854` | 9,875,912 | `0:33.69` | 31.36 / 2.15 | 4,067,876 | 0 | 97,284 (pre: 100,993) |
| Route C: `seed_C1` | `ls_from_committed.elf` | `1e3b666d69a1cd48ae131286ff55be14181eb6c9ea403ec6e5e0626d807f8854` | `lean_single.sio` | `$WORK/seed_C1.elf` | `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` | 13,423,967 | `0:06.43` | 6.36 / 0.06 | 131,176 | 0 | n/a |

Invocation flags for Madaros compiles (Route B and Route C):
`ulimit -s unlimited; ulimit -v unlimited; SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_NV2_HANDLE_LOG2=28 SOUNIO_HOST_OS=Linux MADAROS_STACK_KB=0` and raw subcommand `<madaros> build self-hosted/compiler/lean_single.sio -o <out>` (Route B also exported `SOUNIO_NV2_SYMBOL_MAP=$WORK/ls_from_madaros.map`).

### Structural Distinctness of Intermediate Compilers (`readelf -l`)

| Binary | Bytes | Entry Point | Program Headers | Load Layout | Reported Functions |
|---|---:|---|---:|---|---|
| `seed_A2.elf` | 13,423,967 | `0x10cd52a` | 2 | `RX` @ `0x400000` (`0xccd55f`), `RW` BSS @ `0x10000000` (`0x39e1efc0`) | `fns=1079` (`patches=28705`) |
| `ls_from_madaros.elf` | 9,142,728 | `0x1089d23b` | 5 | `RX` @ `0x10001000` (`0x8a5388`), `R` @ `0x108a7000` (`0x103e1`), `RW` @ `0x108b8000` (`0x1c8`), `RW` BSS @ `0x20000000` (`0x39d1ea48`), `GNU_STACK` | `Merged IR: 1827 functions` |
| `ls_from_committed.elf` | 9,875,912 | `0x10950ad5` | 5 | `RX` @ `0x10001000` (`0x958c22`), `R` @ `0x1095a000` (`0x103e1`), `RW` @ `0x1096b000` (`0x1c8`), `RW` BSS @ `0x20000000` (`0x39d1ea48`), `GNU_STACK` | `Merged IR: 1827 functions` |

### Exact Byte Comparisons

- `cmp -s seed_A2.elf seed_A3.elf` → **equal** (`FIXED_POINT_A2_EQ_A3=YES`)
- `cmp -s seed_A2.elf bin/souc-lean-single-x86_64` → **equal** (matching SHA-256 `672847d6…`)
- `cmp -s seed_B1.elf seed_A2.elf` → **equal** (`CMP_B1_EQ_A2=YES`)
- `cmp -s seed_B2.elf seed_A2.elf` → **equal** (`CMP_B2_EQ_A2=YES`)
- `cmp -s seed_B1.elf seed_B2.elf` → **equal** (`CMP_B1_EQ_B2=YES`)
- `cmp -s madaros_A.elf madaros_B.elf` → **equal** (`CMP_MADAROS_A_EQ_B=YES`)
- `cmp -s seed_C1.elf seed_A2.elf` → **equal** (`CMP_C1_EQ_A2=YES`)
- `ls_from_madaros.elf` → `main.sio` → `madaros_direct.elf` (`9fb75ecdc24a98bd6a20cb745769409ee87d17d86f00f3ffdfd8e5a0136f9ebd`, `146,968,238` bytes, `2:11.13`, `851,100` KiB Peak RSS, rc=0 under `ulimit -s unlimited`): **146,968,174 of 146,968,238 bytes bit-identical** to `madaros_A.elf`; **exact 64 diff bytes across 8 × 8-byte words**, ALL exclusively `SMDC v3` producer-identity stamps (`SMDC_PRODUCER` `739914325935002076 → 212321629377584055`, `SMDC_CHECKER/TC_DOMAIN` `412793205561581479 → 210061234809618365`, `SMDC_LOWER/IR_DOMAIN` `940813921351468468 → 431554244861721504`). Under default `ulimit -s 8192`, `madaros_direct` SIGSEGVs (`rc=139`) because `fn#1460 gpu_emit_host_glue` uses a 4,260,464-byte stack frame. `madaros_direct.elf compile examples/hello.sio` prints `Hello, Sounio` (rc=0).

### Additional Context from Committed Receipt (not re-run here)

`bin/souc-lean-single-x86_64.SeedReceipt.json` records a prior Slurm chain (`job 45110`, commit `028721dc94bf48d9f6f271d49781493999046c17`) starting from a distinct `lean_single` seed `input_seed.elf` (`9907091067ac52e2c96d81d55281390fefe2e2e289f7723f37af023ac7ae104b`, `13,408,042` bytes) -> `g1` (`e02f59a1…`) -> `g2 == g3` (`672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830`).

## OBSERVED

- `bin/souc-linux-x86_64` compiled `lean_single.sio` to `seed_A1.elf` (`3,489,979` B, `fns=1028`, `0:03.46`, `499,224` KiB RSS, rc=0); `seed_A1.elf` compiled `lean_single.sio` to `seed_A2.elf` (`13,423,967` B, `fns=1079`, `0:02.14`, `952,852` KiB RSS, rc=0); `seed_A2.elf` reproduced `seed_A3.elf` identically (`0:02.22`, `109,624` KiB RSS, rc=0).
- `seed_A2.elf` built `madaros_A.elf` (`146,968,238` B, `fns=14568`, `0:32.04`, `680,448` KiB RSS, rc=0) via `scripts/ci/build_modular_madaros.sh` with cache bypassed and read-only.
- `madaros_A.elf --check self-hosted/compiler/lean_single.sio` exited 0 with `check: OK` (`0:05.30`, `1,067,008` KiB RSS).
- `madaros_A.elf build self-hosted/compiler/lean_single.sio -o $WORK/ls_from_madaros.elf` exited 0 (`0:33.25`, `3,375,140` KiB RSS, min `MemAvailable` `96,082` MiB), emitting a `9,142,728`-byte, 5-PHDR ELF (`Merged IR: 1827 functions`).
- `ls_from_madaros.elf --version` exited 1 printing `Usage: mini_native <source.sio> <output> ...` (expected `lean_single` behavior).
- `ls_from_madaros.elf` compiled `examples/hello.sio` to `hello_probe.elf` (`567,847` B, `0:00.03`, `27,292` KiB RSS, rc=0), which exited 0 and printed `Hello, Sounio`.
- `ls_from_madaros.elf` compiled `lean_single.sio` to `seed_B1.elf` (`13,423,967` B, `0:06.32`, `130,716` KiB RSS, rc=0), byte-identical to `seed_A2.elf` and `bin/souc-lean-single-x86_64`. `seed_B1.elf` compiled `lean_single.sio` to `seed_B2.elf` (`13,423,967` B, `0:02.22`, `110,136` KiB RSS, rc=0), also byte-identical.
- `seed_B1.elf` rebuilt `madaros_B.elf` (`146,968,238` B, `0:31.79`, `680,448` KiB RSS, rc=0), byte-identical to `madaros_A.elf`.
- Committed `bin/madaros-linux-x86_64` (`141,788,473` B, `cc3afc78…`) compiled `lean_single.sio` to `ls_from_committed.elf` (`9,875,912` B, `0:33.69`, `4,067,876` KiB RSS, min `MemAvailable` `97,284` MiB, rc=0), which compiled `lean_single.sio` to `seed_C1.elf` (`13,423,967` B, `0:06.43`, `131,176` KiB RSS, rc=0), byte-identical to `seed_A2.elf`.
- Minor diagnostic observation: `madaros_A` build printed 15 `assignment type mismatch` warnings in `self-hosted/gpu/spirv.sio` and 1 `match arm type does not match other arms` warning in `self-hosted/parser/exprs.sio:2391` (none fatal; identical in `madaros_B`).
- No RAM abort triggered; `MemAvailable` remained above `96,082` MiB throughout.

## ESTABLISHED

- **Madaros can compile `self-hosted/compiler/lean_single.sio` to a working native x86-64 ELF**, answering the open question in ADR-030 Layer 2 (`madaros_A.elf` and `bin/madaros-linux-x86_64` both succeed cleanly in ~33 s and ≤4 GiB RSS).
- **The cross-compiled `lean_single` (`ls_from_madaros.elf` and `ls_from_committed.elf`) reproduces the exact canonical `lean_single` fixed point** (`672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830`, `13,423,967` bytes) on the very first self-compile (`seed_B1.elf` and `seed_C1.elf`).
- **Four distinct compiler binaries measured directly in this session** — `seed_A1.elf` (3.49 MB, `lean_single` backend), `seed_A2.elf` (13.42 MB, `lean_single` backend), `ls_from_madaros.elf` (9.14 MB, Madaros backend), and `ls_from_committed.elf` (9.88 MB, older Madaros backend) — all compile `self-hosted/compiler/lean_single.sio` to the identical `13,423,967`-byte fixed point `672847d6…`.
- **The `seed_A2 -> madaros_A -> ls_from_madaros -> seed_B1 -> madaros_B` round-trip closes byte-for-byte** at both fixed nodes (`seed_B1 == seed_A2` and `madaros_B == madaros_A`), **and the direct mutual compile `ls_from_madaros -> main.sio -> madaros_direct` agrees with `madaros_A` on all 146,968,174 non-stamp bytes** (differing strictly in the 8 × 8-byte `SMDC v3` producer-identity words embedded by `smdc_v3_build.sh`).

## NOT ESTABLISHED

- **Full independence of origin (trusting-trust closure):** Both `madaros_A.elf` and committed `bin/madaros-linux-x86_64` are descendants of the `lean_single` lineage (`build_modular_madaros.sh` compiles `main.sio` with a `lean_single` seed). This measurement tests *distinct codegen backends and intermediate compiler binaries*, not an origin completely independent of `lean_single`.
- **Cross-route Madaros-self-compiled `gen2 == gen3`:** Compiling `self-hosted/compiler/main.sio` with `madaros_A.elf` or `madaros_B.elf` (`gen2`, ~50 min / ~22.7 GiB RSS per ADR-030) and then `gen3` (~2 h 06 min / ~56.4 GiB RSS) was **not** executed in this session. Because `madaros_A.elf == madaros_B.elf` byte-for-byte, identical downstream builds share identical compiler bytes, but a second non-`lean_single`-built Madaros producing the same `gen2/gen3` remains unmeasured.
- **Full compiler correctness/suite parity of `ls_from_madaros.elf`:** Only `--version`, `examples/hello.sio`, and self-compiling `lean_single.sio` were tested on `ls_from_madaros.elf`.
- **Environment-variation invariance (reprotest):** Build path, timestamp, locale, umask, CPU count, and ASLR were held fixed (tracked separately in ADR-030).
- **Per-module / per-function similarity (ADR-030 Layer 3):** Not measured here.
- **Exact `git` commit SHA:** Unavailable inside the sandbox worktree mount; source identity is pinned instead by `madaros_tree_key` and individual file SHA-256 digests above.

## Post-Rebase Verification on origin/main (2026-12-29)

- **UTC:** `2026-12-29T21:12:19Z` | **Host:** `t560-proxmox` (`Linux 7.0.14-30-pve`)
- **Commit:** `c43ae8a373798c263af06adbd94ce055b2afff42`
- **`tree_key`:** `6205f916023e3c49ff7976a5976d4747d1eba65ffdfce0988724d3d06f3c6daa`
- **Bootstrap seed note:** following `scripts/ci/build_modular_madaros.sh` on `origin/main`, `cross_compiler_attractor_probe.sh` now resolves `bin/souc-lean-single-x86_64` ahead of `bin/souc-linux-x86_64`.
- **Source inputs:** `lean_single.sio` (`b7b3bfb31e5937d124d180132ee6cd862d34feeedd5aed0bd55e42c3036063b2`, `3,003,215` B), `main.sio` (`35502fe51c664b059c40caf8b5684daabf667983bf4519e044953ad166e57b93`, `1,582,220` B), `examples/hello.sio` (`06c60c469705d70f331e595a04706d8e49b58c8e6a8f0a1c8a98641a519fd2cb`, `96` B).
- **Verdict:** **`CONVERGED`** (`CROSS_COMPILER_ATTRACTOR_FULL_OK`, `exit 0`, zero RAM aborts; `min_mem_avail_mib >= 25,974`).

| Step | Producer SHA-256 | Artifact SHA-256 | Bytes | Wall Time | Peak RSS (KiB) | Exit | Min `MemAvailable` (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `seed_A1` | `38b98f931ffdd037...` | `38b98f931ffdd037...` | 4,159,564 | `0:02.33` | 142,880 | 0 | 30,121 |
| `seed_A2` | `38b98f931ffdd037...` | `38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8` | 4,159,564 | `0:02.32` | 142,368 | 0 | 30,120 |
| `seed_A3` | `38b98f931ffdd037...` | `38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8` | 4,159,564 | `0:02.34` | 140,832 | 0 | 30,200 |
| `madaros_A` | `38b98f931ffdd037...` | `e9f3a9c81a2d3bb3e5a5a4a626773782ba17eb66aaf2f8fe0966bee900abdd7e` | 106,162,829 | `0:33.74` | 697,376 | 0 | 29,552 |
| `ls_from_madaros` | `e9f3a9c81a2d3bb3...` | `17253d94c74d3612802fb1cd7efcbf9c220665b4bd0321062ceda3108b657e0c` | 12,071,368 | `0:28.38` | 2,990,652 | 0 | 25,974 |
| `hello_probe` | `17253d94c74d3612...` | `0ab235cb1be2b5f1bf522a19dcd6ba33d5e7e5a0b51c1b51c209c36eba6b6932` | 37,510 | `0:00.04` | 65,036 | 0 | 30,040 |
| `seed_B1` | `17253d94c74d3612...` | `38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8` | 4,159,564 | `0:08.82` | 159,756 | 0 | 30,179 |
| `seed_B2` | `38b98f931ffdd037...` | `38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8` | 4,159,564 | `0:02.31` | 141,344 | 0 | 29,451 |
| `madaros_B` | `38b98f931ffdd037...` | `e9f3a9c81a2d3bb3e5a5a4a626773782ba17eb66aaf2f8fe0966bee900abdd7e` | 106,162,829 | `0:48.18` | 699,424 | 0 | 27,723 |
| `madaros_direct` | `17253d94c74d3612...` | `8158c6ea3595b705f7ba9df9305fc2c82a85389a0de0b245a9afdb196d8a8f05` | 106,162,829 | `2:47.23` | 844,288 | 0 | 28,588 |
| `ls_from_committed` | `e9f3a9c81a2d3bb3...` | `17253d94c74d3612802fb1cd7efcbf9c220665b4bd0321062ceda3108b657e0c` | 12,071,368 | `0:28.79` | 2,994,620 | 0 | 30,033 |
| `seed_C1` | `17253d94c74d3612...` | `38b98f931ffdd037f55894f5208e4090981f441677ebf2c2c9006089d9d1f5d8` | 4,159,564 | `0:08.70` | 160,780 | 0 | 33,314 |

- `madaros_direct` vs `madaros_A`: **`106,162,768 / 106,162,829` bytes bit-identical**; exact **61 differing bytes across 8 × 8-byte words**, ALL exclusively `SMDC v3` producer-identity stamps.
- `run_fast()` now exports `MADAROS_VMEM_LIMIT_KB=unlimited` (matching `run_full()`), because checking the 3.0 MB `lean_single.sio` under Linux Gen2 `2^28` handles exceeds `bin/madaros`'s default `64 GiB` virtual address cap.

## Reproducibility

```bash
# Fast smoke gate (<30s, self-contained, does not depend on /tmp state)
bash scripts/ci/cross_compiler_attractor_probe.sh --fast

# Full sequential Route A <-> Route B (+ madaros_direct + Route C) probe with ADR-030 receipts
# Cleans up WORK on exit unless KEEP_WORK=1 is set.
bash scripts/ci/cross_compiler_attractor_probe.sh --full --work /tmp/sounio-cross-attractor
```
