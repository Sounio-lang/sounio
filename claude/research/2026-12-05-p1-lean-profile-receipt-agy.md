# P1 Receipt: Sounio Lean Corpus Profile Under Independent Kernels (AGY)

Date: 2026-12-07. Lane: AGY (`BRIEF P1`, PQC line 10).
Pre-registered predictions: `claude/research/2026-12-05-p1-lean-profile-prediction-agy.md` (registered `2026-12-05T21:53:13Z` before any build, export, or kernel replay; unchanged `sha256`: `7fd76017b09621c3bc8cc839315c04dff69cb9fbbe633816b67803816252c59d`).

---

## 1. Provenance, Target Commit, and Pinned Tools

- **Target repository commit (`origin/main`, OBSERVED):** `6922263a096ff4387ee83646c3ed2e825e51c9fc` (`Tie the fixed-point alert to verified compiler preparation (#3224)`), checked out detached inside Slurm from staged git bundle `sounio-6922263a096ff4387ee83646c3ed2e825e51c9fc.bundle` (`sha256: 0cdf3de1bb531307e995a2536befc1207502c196a25d09f201187fa71b2cb9d6`).
- **Lean toolchain (OBSERVED):** `leanprover/lean4:v4.33.0` (`Lean (version 4.33.0, x86_64-unknown-linux-gnu, commit d8b18978322de05a8f3dba51ef03cf5461676c17, Release)`), staged at `/var/lib/cephfs-slurm/training/claude/n01-lean-4.33.0/lean-4.33.0-linux` (worker `/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux`, tree file-manifest `sha256: 411d83bd26672f2831064e294f000982d976c506247e6ee83e11f3e089414464`).
- **Build environment (`t560-proxmox`):** `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0 (f2d3ce0bd 2026-03-21)`. Third-party tools were compiled unmodified with their native toolchains (`lake` / `cargo`); `p1_k3_nonat` is a single-purpose ablation variant of `lean4lean` with `reduceNat` returning `none`. All custom harnesses were written strictly in Lean 4, C, and Bash/`awk`/`sed`.

| Role | Binary | Source Repository / Ref / Commit | Binary `sha256` | Max GLIBC |
|---|---|---|---|---|
| Official Lean compiler | `lean` | `leanprover/lean4` `v4.33.0` (`d8b18978322de05a8f3dba51ef03cf5461676c17`) | `e8baaa71855a616dc351028f3ad2200051b0671f423a1696a100e809302d5550` | — |
| Build manager | `lake` | `leanprover/lean4` `v4.33.0` (`d8b18978322de05a8f3dba51ef03cf5461676c17`) | `60330ab6f07dce20f3fa9ebb08e8b984ea9549eac172afeb15d9d2227060e2b3` | — |
| `.olean` replay checker (`k1` supp.) | `leanchecker` | `leanprover/lean4` `v4.33.0` (core `LeanChecker.lean`; standalone repo deprecated at `91a7f0e8e9dffe927089f5a6edcfeeb8a0e07709`) | `ed46f21c763051c26f89481096cbaaf5db9665d674d602e3daf3391613ba0e6a` | — |
| NDJSON exporter | `lean4export` | `https://github.com/leanprover/lean4export.git` `v4.33.0` (`15f6055e299ad5b89345e533cc2192f4cc00f659`) | `b96fdfe07615af1a4cb699a9c18688ab05a0b05fc7533af32a600c508b689280` | `GLIBC_2.17` |
| `k1` official replay (`Environment.replay`) | `p1_k1_replay` | Custom Lean 4 harness (`Export.Parse` `15f6055e` + Lean `v4.33.0` `Lean.Replay`) | `92cce7fb7bb42e29542a6f5654381e49aa83bb861ae12fffd267f1dd659089bf` | `GLIBC_2.17` |
| `k2` independent kernel (`v0.4.33`) | `nanoda_bin` | `https://github.com/ammkrn/nanoda_lib.git` `master` (`7aa17cf6d5aca6a298db935f5a317076db2d1e25`) | `d37f9903aa9817a48532b66d58991f4e9e182ef6d2b3a9c7d4ec7e2331db428c` | `GLIBC_2.34` |
| `k3` verified-in-Lean kernel | `lean4lean` | `https://github.com/digama0/lean4lean.git` `arena-v4.33.0` (`f38a4509971938efcad3474120b64c9b54dcde88`, `batteries` `4488d40d`) | `1e886e434ab727b8562d3ac1ed6edb0231307b6510bc78f88c7241e9a883300f` | `GLIBC_2.17` |
| `k3` per-decl profiler & axioms | `p1_k3_profile` | Custom Lean 4 driver linking `Export.Parse` + `Lean4Lean.Replay` (`f38a4509`) | `cf4ac05faa025e5ab2ea0e8f6c51b15f86ff5f85fa2b0ac039f705b5f41a940d` | `GLIBC_2.17` |
| `k3` P1.5 no-`reduceNat` ablation | `p1_k3_nonat` | `lean4lean` (`f38a4509`) with `reduceNat` returning `none` | `3753c64c3a244eb84e47114360d3fca958928ac15e62f15bcd41562c75c5e961` | `GLIBC_2.17` |
| Module shard partitioner | `p1_partition_modules` | Custom Lean 4 `.olean` inspector & `importModules` verifier | `00ccc45d374343bcb9f825b05be38ebe9f97fed178929916b793e1cfeeb0c6d9` | `GLIBC_2.17` |
| Export AST & dependency profiler | `p1_profile_export` | Custom Lean 4 NDJSON scanner & single-decl cone stripper | `007b6f79ca809ed5d73391efb00eb67074302b801280672fefdc95e5741615b4` | `GLIBC_2.17` |
| Monotonic + `wait4` `ru_maxrss` wrapper | `p1_rusage` | Custom C timing and `ru_maxrss` wrapper | `118162e84fd4592917875050787bb9d10435a5350eec3d7b9a8db6598dbd54d7` | `GLIBC_2.34` |

---

## 2. Corpus Buildability Audit on Unmodified `origin/main`

Across the 3 Lake packages and **177 declared `lean_lib` targets** under `formal/`:

1. **`formal/` (`sounio-formal`, `leanprover/lean4:v4.33.0`, 5 `lean_lib`s): 5 / 5 built (`elab_formal_rc=0` in Job 35049 and Job 35564).**
   - `Sounio`, `Bootstrap`, `BootstrapSeeds`, `BootstrapSporosVm`, and `BootstrapSporosStage1` (including all 10 explicit Stage-1 root modules) elaborated cleanly.
2. **`formal/lean4/` (`SounioFormal`, `leanprover/lean4:v4.33.0`, 171 `lean_lib`s): 156 / 171 built (`136 / 136` `@[default_target]` + `20 / 35` non-default).**
   - **`@[default_target]` (`136` libraries):** `lake build` exited `0` (`Build completed successfully (290 jobs)`).
   - **Non-default (`35` libraries):**
     - **20 succeeded (`rc=0`):** `SounioSedenionAutomorphism`, `SounioSedenionFano`, `SounioDeGreyUnitDistance`, `SounioDeGreyChi5Concrete`, `SounioSatK76`, `SounioSatG529`, `SounioDeGreyChi5Closed`, `SounioDeGreyChi5Transfer`, `SounioDeGreyChi5TransferWf`, `SounioSqrtFieldReal`, `SounioRealInverseImpl`, `SounioRealOrderAxiomsImpl`, `SounioNewtonSqrtImpl`, `SounioRootedFieldReal`, `SounioMultiquadIndep`, `SounioMultiquadParam`, `SounioMoserSpindleQ311`, `SounioMoserSpindleQ311Real`, `MadoreSpindleVitrine`, `SounioDeGreyChi5Real`.
     - **12 missing-source dangling `lakefile.lean` entries (`rc=1`, `source_exists=no`, `some modules have bad imports`):** `SounioSatK65Reflect`, `SounioDeGreyChi5Transfer3511`, `SounioDeGreyChi5Rooted3511`, `SounioDeGreyChi5Eval3511`, `ErdosVitrine`, `SounioFiniteUnitDistanceWitness`, `SounioFiniteUnitDistanceWitnessSmoke`, `SounioFiniteUnitDistanceEuclideanSmoke`, `SounioRealPlaneGeometry`, `SounioMoserSpindleQ311EuclideanGeometry`, `SounioDeGreyRadicalSupport`, `SounioDeGreyChi529Exact`.
     - **3 compile failures (`rc=1`, `source_exists=yes`):** `SounioMultiquadFaithful` fails on unmodified `origin/main` at `SounioMultiquadFaithful.lean:148:56` (`Tactic rewrite failed: Did not find an occurrence of the pattern`), blocking `SounioMultiquadFaithful` and its two downstream non-default importers `DeGreyChi5Vitrine` and `SounioDeGreyChi5Param` (its compiled upstream prerequisites `SounioMultiquadIndep` and `SounioMultiquadHom` succeeded and produced `.olean` files included in the 326-module export).
3. **`formal/omega_mathlib/` (`omega_mathlib`, `leanprover/lean4:v4.29.0-rc2`, 1 `lean_lib`: `OmegaMathlib`): 0 / 1 built (`rc=4`).**
   - Probed offline under the staged toolchain: `formal/omega_mathlib/lean-toolchain` pins `leanprover/lean4:v4.29.0-rc2`, `lake-manifest.json` is absent, and `lakefile.lean` specifies `require mathlib from git "https://github.com/leanprover-community/mathlib4.git"`; `lake build` attempted network git clone without elan and exited `4`.

**Export scope & module partitioning:** All **326** compiled `.olean` modules from the **161** buildable `lean_lib`s (`5` in `formal/` + `156` in `formal/lean4/`) were partitioned by `p1_partition_modules` into:
- **`batch_0` (`321` modules -> `corpus_shard0.ndjson`)**
- **5 spillover shards (`batch_1..5` -> `corpus_shard1..5.ndjson`)** isolating modules that define `_root_.main` and therefore cannot be co-imported into one `Environment`: `Bootstrap.TMRBurstCheck`, `Sporos.AsmMain`, `Sporos.Examples`, `Sporos.Main`, and `Bootstrap.SporosCheckDiff`.

Across those 326 `.olean`s, `p1_partition_modules` indexed **58,171** safe constants (`!isUnsafe && !isPartial`), of which **29,925** are user-named (`!Name.isInternal`). Every single user-named constant (`29,925 / 29,925`, 100%) is present in the export; the `4,839` difference between `.olean` safe internal names (`58,171`) and exported corpus constants (`53,332`) consists of unreferenced compiler-generated internal auxiliaries (`Name.isInternal`, e.g., unused match/equation helpers). Unreachable `.lean` executables/standalone scripts outside `lean_lib` targets (`GenProof.lean`, `AxiomReport.lean`, etc.) were not built.

---

## 3. Export Manifest (`corpus_shard0..5.ndjson`)

Staged on CephFS at `/var/lib/cephfs-slurm/training/claude/p1-agy/export/` (`export.sha256`):

| Shard | Root Module(s) | Size (Bytes) | Size (MiB) | NDJSON Lines | `partial` | `unsafe` | `sha256` |
|---|---|---:|---:|---:|---:|---:|---|
| `corpus_shard0.ndjson` | `batch_0` (321 modules) | 1,682,391,113 | 1,604.45 | 29,655,412 | 0 | 0 | `f98a732be98f9ab5b902551b710a7ec69cce86af50965d3b91c830df75a66621` |
| `corpus_shard1.ndjson` | `Bootstrap.TMRBurstCheck` | 28,734,871 | 27.40 | 564,811 | 0 | 0 | `25051a890dc12d78f1a65811f431dd70722dd203eefd7e73e867c471d8b8e02f` |
| `corpus_shard2.ndjson` | `Sporos.AsmMain` | 18,680,670 | 17.82 | 364,987 | 0 | 0 | `aa68c4832a999f1c1cabd436c12b8213eebca72b413b2edc3a998df076a30f72` |
| `corpus_shard3.ndjson` | `Sporos.Examples` | 18,197,961 | 17.36 | 356,552 | 0 | 0 | `ecd52d0c4962552295c18cbd602e263dd5a7d4e01ac73cf0620468b42bbf3f69` |
| `corpus_shard4.ndjson` | `Sporos.Main` | 24,497,482 | 23.36 | 483,388 | 0 | 0 | `59905d10c7f115eeb9aaa2bff7369d78ead63e12368cad4abba4ff08eca82cb5` |
| `corpus_shard5.ndjson` | `Bootstrap.SporosCheckDiff` | 18,459,645 | 17.60 | 360,864 | 0 | 0 | `baf3a595e45f39eb1e35d77b7c48f6c2800025ab146c60e91e0b4145cf7b379f` |
| **Total (6 shards)** | **326 `.olean` modules** | **1,790,961,742** | **1,707.99** | **31,786,014** | **0** | **0** | — |

Constant totals parsed across shards: **178,935** shard-local entries (**22,102** cross-shard transitive prelude duplicates), **156,833** unique global constants (**103,501** Lean/Std prelude + **53,332** corpus-defined safe constants).

---

## 4. Slurm Execution Ledger (`cpu-hpc`, `normal`)

All heavy builds and kernel checks executed via Slurm (`--partition=cpu-hpc`, `--qos=normal`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`, no `--nodelist`):

| Slurm JobID | Node | Alloc (CPUs / Mem) | Elapsed | State / Exit | Outcome & Purpose |
|---|---|---|---:|---|---|
| `34474` | `gpuorangefs-multi-r740-proxmox` | 24 / 88G | 00:00:27 | `FAILED 2:0` | Aborted at preflight `34474.1 r-abort-binsha_` (`grep -v '^/'` failed to skip `sha256sum` absolute-path lines); fixed to `grep -v '  /'`. |
| `35049` | `gpuorangefs-multi-r740-proxmox` | 32 / 90G | 01:59:11 | `FAILED 2:0` | Built `formal/` (`5/5`) and `formal/lean4/` defaults (`136/136`) + `20` non-default targets; exited `123` on the `15` missing/broken non-default `formal/lean4/` targets. |
| `35366` | `gpuorangefs-multi-r740-proxmox` | 64 / 92G | 02:30:39 | `CANCELLED+ 0:0` | Built & exported all 6 shards; cancelled manually after serial `p1-exec-k1` exceeded 48 min, showing sequential replay+profile exceeded `04:00:00` limit. |
| **`35564`** | `gpuorangefs-multi-r740-proxmox` | **64 / 92G** | **07:43:07** | **`COMPLETED 0:0`** | **Full end-to-end run** (`2026-12-06T17:43:22` to `2026-12-07T01:26:29`, `worst_rc=0`). |

### Job `35564` `sacct` Step Ledger

| Step | Step Name | Elapsed | `sacct` MaxRSS | `p1_rusage` SEC | `p1_rusage` MILLIS | `p1_rusage` MaxRSS (KiB) | Exit |
|---|---|---:|---:|---:|---:|---:|---|
| `35564.0` | `r-node-gpuorangefs-multi-r740-proxmox_-cpus64` | 00:00:00 | 1,472K | — | — | — | `0:0` |
| `35564.1` | `r-toolchain-Lean__version_4.33.0__...` | 00:00:00 | 1,476K | — | — | — | `0:0` |
| `35564.2` | `r-commit-6922263a096f-pin-leanprover_lean4:v4.33.0_` | 00:00:01 | 1,216K | — | — | — | `0:0` |
| `35564.3` | `r-p1-omega_mathlib-rc4` | 00:00:00 | 1,476K | — | — | — | `0:0` |
| `35564.4` | `p1-exec-elab` | 00:58:30 | 49,746,020K | 3,510 | 3,509,823 | 45,475,344 | `0:0` |
| `35564.5` | `r-p1-elab-rc0-s3510-rss45475344` | 00:00:00 | 1,452K | — | — | — | `0:0` |
| `35564.6` | `r-p1-lean4_nondef-ok20-fail15` | 00:00:00 | 1.50M | — | — | — | `0:0` |
| `35564.7` | `p1-exec-export` | 00:03:39 | 4,008,140K | 219 | 218,541 | 3,845,848 | `0:0` |
| `35564.8` | `r-p1-export-rc0-s219-rss3845848` | 00:00:00 | 1,528K | — | — | — | `0:0` |
| `35564.9` | `p1-exec-k1olean` (`leanchecker`, 64 CPUs) | 00:35:49 | 56,246,124K | 2,149 | 2,148,947 | 56,862,752 | `0:0` |
| `35564.10` | `r-p1-k1olean-rc0-s2149-rss56862752` | 00:00:00 | 1,484K | — | — | — | `0:0` |
| `35564.11` | `p1-exec-kernels` (7 concurrent 1-thread streams) | 02:05:44 | 38,006,972K | 7,544 | 7,543,799 | 6,764,444 (top child `wait4`) | `0:0` |
| `35564.12` | `r-p1-k1-rc0-s6034-rss6763868` | 00:00:00 | 1,460K | 6,034 | 6,034,437 | 6,763,868 | `0:0` |
| `35564.13` | `r-p1-k2-rc0-s5631-rss4406132` (`nanoda` `t=1`) | 00:00:00 | 1,456K | 5,631 | 5,630,509 | 4,406,132 | `0:0` |
| `35564.14` | `r-p1-k3-rc0-s7537-rss6716724` (`lean4lean` default fuel) | 00:00:01 | 1,528K | 7,537 | 7,536,659 | 6,716,724 | `0:0` |
| `35564.15` | `p1-exec-k2t4` (`nanoda` `t=4`) | 00:25:08 | 10,834,360K | 1,509 | 1,508,542 | 10,589,688 | `0:0` |
| `35564.16` | `r-p1-k2t4-rc0-s1509-rss10589688` | 00:00:00 | 1,476K | — | — | — | `0:0` |
| `35564.17` | `r-p1-p1_2-done` | 00:00:00 | 1.50M | — | — | — | `0:0` |
| `35564.18` | `r-p1-p1_5-timeouts4` | 00:00:00 | 1,456K | — | — | — | `0:0` |
| `35564.19` | `r-p1-profile-done` | 00:00:01 | 1,480K | — | — | — | `0:0` |
| `35564.20` | `r-worst-rc0` | 00:00:00 | 1,468K | — | — | — | `0:0` |
| — | `k1prof` (inside `35564.11`) | — | — | 6,035 | 6,034,939 | 6,764,444 | `0` |
| — | `k3prof` (inside `35564.11`) | — | — | 7,544 | 7,543,792 | 6,720,476 | `0` |

### Kernel Wall Time & Peak RSS Summary (`k1`, `k2`, `k3`)

| Kernel & Configuration | Exit `rc` | Wall (s) | Wall (ms) | Peak RSS (KiB) | Peak RSS (GiB) | Declarations Checked (Shard 0..5) |
|---|---:|---:|---:|---:|---:|---|
| **`k1`** (`p1_k1_replay`, 1 thread, serial shards) | `0` | 6,034 | 6,034,437 | 6,763,868 | 6.45 | `156635 + 5842 + 4035 + 3837 + 4627 + 3941 = 178,917` (3 Quot ctors added via `.quotDecl`) |
| **`k1` supp.** (`leanchecker` `.olean`, 64 CPUs) | `0` | 2,149 | 2,148,947 | 56,862,752 (`sstat` 56,246,124K) | 54.23 | All 326 `.olean` modules |
| **`k2`** (`nanoda_bin`, `num_threads=1`, stack 256 MiB) | `0` | 5,631 | 5,630,509 | 4,406,132 | 4.20 | `156638 + 5845 + 4038 + 3840 + 4630 + 3944 = 178,935` |
| **`k2` (`t=4`)** (`nanoda_bin`, `num_threads=4`, stack 256 MiB) | `0` | 1,509 | 1,508,542 | 10,589,688 (`sstat` 10,834,360K) | 10.10 | `178,935` (`3.73x` speedup over `t=1`) |
| **`k3`** (`lean4lean`, default `FuelConfig`, 1 thread) | `0` | 7,537 | 7,536,659 | 6,716,724 | 6.41 | `151490 + 5358 + 3646 + 3458 + 4169 + 3548 = 171,669` `Declaration` objects (inductive blocks counted once) |

---

## 5. Evaluation of Pre-Registered Predictions (`P1.1`–`P1.5`)

| Prediction | Pre-Registered Claim | Observed Result | Verdict |
|---|---|---|---|
| **Base Model (corpus & cost structure)** | 3 Lake packages (`omega_mathlib` incompatible offline, `_root_.main` shards needed); `BootstrapSporosStage1` dominates elaboration while `BootstrapSeeds` dominates replay; replay `<10–15 min` and `<20 GiB RSS`. | Buildability (`omega_mathlib` failed `rc=4`; 15 broken/missing non-default `formal/lean4` libs also found) and memory (`<=6.45 GiB` serial vs `45.5 GiB` elab) held; `BootstrapSeeds` accounted for **50.6%** of all `k1`/`k3` checking time (`2,952s` of `5,838s` in `k1`; `3,709s` of `7,332s` in `k3`). However, serial replay wall time was **93.8–125.6 min** (`k2`: `93.8m`, `k1`: `100.6m`, `k3`: `125.6m`), refuting the `<10–15 min` wall sub-estimate. (`Stage1` replay *did* cost less than elaboration: `22.5m` in `k1` vs `58.5m` total elab.) | **PARTIAL** (structural & memory model **HELD**; `<10–15 min` serial wall estimate **REFUTED**) |
| **P1.1 (Acceptance & Agreement)** | Every exported declaration accepted by `k1`, `k2`, `k3` with zero disagreements; any disagreement/timeout logged as `ANOMALY`. | `rc=0` in `k1`, `k2`, `k3` (default `FuelConfig`), `k2t4`, and `leanchecker` across all 6 shards (`178,935` entries / `156,833` unique constants). `anomalies.log` = **0 bytes**. | **HELD (ESTABLISHED)** |
| **P1.2 (Axiom Closure)** | Axiom closure of all 5 named theorems is **exactly** `[propext, Classical.choice, Quot.sound]` in `k1`, `k2`, and `k3`. | All 5 theorems yielded exact `{Classical.choice, Quot.sound, propext}` in `k1`, `k3`, `lake env lean` `#print axioms`, AND `k2` (`std3` `rc=0`, leave-one-out `rc=101` for propext, choice, and quot individually). | **HELD (ESTABLISHED)** |
| **P1.3 (Relative Wall Time)** | On single-threaded serial replay of identical shards: `k3/k1 ∈ [1.2, 2.0]` and `k2/k1 ∈ [0.5, 2.0]`. | `k3 / k1 = 7,536,659 / 6,034,437 = 1.2489` (`7537/6034 = 1.2491`); `k2 / k1 = 5,630,509 / 6,034,437 = 0.9331` (`5631/6034 = 0.9332`). Both fall inside their predicted intervals. | **HELD (ESTABLISHED)** |
| **P1.4 (Memory Ceiling)** | Peak memory (`MaxRSS`) of every kernel check `<= 96 GiB` (`100,663,296 KiB`). | Highest single-kernel `MaxRSS` was `56,862,752 KiB` (`54.23 GiB`, 64-CPU `leanchecker`); highest NDJSON kernel check was `10,589,688 KiB` (`10.10 GiB`, `k2` `t=4`), and `<= 6,763,868 KiB` (`6.45 GiB`) serially. Even all 7 concurrent streams in `35564.11` summed to `38,006,972K` (`36.25 GiB`). | **HELD (ESTABLISHED)** |
| **P1.5 (`Nat` Literal Acceleration)** | Disabling `Nat` literal acceleration causes `nanoda` to reject `natVal` and causes `>=1` seed proof in `lean4lean` (raised fuel) to exceed `120s`. | `nanoda` (`"nat_extension": false`) exited `1` at parse time on all 4 tested seed theorems; `p1_k3_nonat` (`reduceNat` disabled) timed out (`rc=124`, `>120,170 ms`) on **all 4 / 4** seed proofs (vs `6.2s–51.5s` with `reduceNat` enabled). | **HELD (ESTABLISHED)** |

### P1.2 Detailed Axiom Closure Table (OBSERVED)

| Theorem | `k1` Axioms | `k3` Axioms | `k2` `std3` (`rc`) | `k2` `-propext` (`rc`) | `k2` `-choice` (`rc`) | `k2` `-quot` (`rc`) | `lean` `#print axioms` |
|---|---|---|---:|---:|---:|---:|---|
| `SporosX1.stage1_oracle_exists_target` | `Classical.choice,Quot.sound,propext` | `Classical.choice,Quot.sound,propext` | `0` | `101` | `101` | `101` | `[propext, Classical.choice, Quot.sound]` |
| `SporosX1.stage1_final_target` | `Classical.choice,Quot.sound,propext` | `Classical.choice,Quot.sound,propext` | `0` | `101` | `101` | `101` | `[propext, Classical.choice, Quot.sound]` |
| `SporosX1.stage1_final_exit2_target` | `Classical.choice,Quot.sound,propext` | `Classical.choice,Quot.sound,propext` | `0` | `101` | `101` | `101` | `[propext, Classical.choice, Quot.sound]` |
| `Sporos.Labels.labels_sound` | `Classical.choice,Quot.sound,propext` | `Classical.choice,Quot.sound,propext` | `0` | `101` | `101` | `101` | `[propext, Classical.choice, Quot.sound]` |
| `Sporos.Labels.measured_sound` | `Classical.choice,Quot.sound,propext` | `Classical.choice,Quot.sound,propext` | `0` | `101` | `101` | `101` | `[propext, Classical.choice, Quot.sound]` |

### P1.5 `Nat` Literal Acceleration Ablation Table (OBSERVED, 120s Cap)

| Theorem | `k2` `nat_extension=false` `rc` | `k2` Message | `k3` Normal (`reduceNat`) `rc` / ms | `p1_k3_nonat` (`reduceNat=none`) `rc` / ms |
|---|---:|---|---:|---:|
| `X86Min.SeedA.load_eq` | `1` | `Error: Nat lit extension disallowed by checker execution config, but export file contains a nat literal "{\"ie\":1552,\"...` | `0` / 6,239 ms | **`124` (TIMEOUT)** / 120,183 ms |
| `X86Min.SeedA.iter_false_none` | `1` | `Error: Nat lit extension disallowed by checker execution config, but export file contains a nat literal "{\"ie\":630,\"n...` | `0` / 51,476 ms | **`124` (TIMEOUT)** / 120,172 ms |
| `X86Min.SeedB.load_eq` | `1` | `Error: Nat lit extension disallowed by checker execution config, but export file contains a nat literal "{\"ie\":1552,\"...` | `0` / 6,747 ms | **`124` (TIMEOUT)** / 120,192 ms |
| `X86Min.SeedB.iter_false_0` | `1` | `Error: Nat lit extension disallowed by checker execution config, but export file contains a nat literal "{\"ie\":630,\"n...` | `0` / 49,146 ms | **`124` (TIMEOUT)** / 120,171 ms |

---

## 6. Corpus Requirements Profile (Derived from the Export)

### 6.1 Declaration Counts by Kind

Measured by `p1_profile_export` over the union of `corpus_shard0..5.ndjson` (`156,833` unique exported constants):
- **Full Export:** Every constant in the 6 shards (`Init`/`Std`/`Lean` dependencies + corpus).
- **Corpus All Safe:** Exported constants defined in the 326 Sounio `.olean` modules (`!isUnsafe && !isPartial`, including compiler-generated internal auxiliaries like `._proof_*`, `._match_*`, `_private.*`, and `._native.native_decide.ax_*`).
- **Corpus User-Named:** Subset of Corpus All Safe with `!Name.isInternal`.

| Declaration Kind | Full Export | Corpus All Safe | Corpus User-Named | Init / Std / Lean Share |
|---|---:|---:|---:|---:|
| `defs` | 42,881 | 15,119 | 12,849 | 27,762 |
| `theorems` | 106,040 | 34,515 | 14,071 | 71,525 |
| `inductives` | 1,576 | 532 | 531 | 1,044 |
| `constructors` | 3,561 | 1,867 | 1,865 | 1,694 |
| `recursors` | 1,586 | 538 | 537 | 1,048 |
| `quotients` (`Quot`, `.mk`, `.lift`, `.ind`) | 4 | 0 | 0 | 4 |
| `opaque` | 430 | 13 | 13 | 417 |
| `axioms` | 755 | 748 | 59 | 7 |
| **Total** | **156,833** | **53,332** | **29,925** | **103,501** |

- **Axioms breakdown (OBSERVED):** The 7 non-corpus axioms in Full Export are the exact Lean 4 prelude axioms (`propext`, `Quot.sound`, `Classical.choice`, `Lean.trustCompiler`, `sorryAx`, `Lean.ofReduceBool`, `Lean.ofReduceNat`). Of the **748** corpus axioms, **689** are compiler-generated `native_decide` certificate axioms (`_native.native_decide.ax_*`) and **59** are explicit/user axioms (`Nat` / `Float` / `IEEE754` / `OctonionAlgebra` / `Erdos90` / `TypeCheckerSoundness` / etc.).

### 6.2 Mutual Inductives and Nested Inductives

- **Mutual inductive blocks (`4` blocks total, all in `CORPUS`):**
  1. `[Det.HasType, Det.HasTypeList]`
  2. `[Det.HasType.below, Det.HasTypeList.below]`
  3. `[Det.HasTypeNoImplicitFlow, Det.HasTypeNoImplicitFlowList]`
  4. `[Det.HasTypeNoImplicitFlow.below, Det.HasTypeNoImplicitFlowList.below]`
- **Nested inductives (`9` total: `6` `CORPUS`, `3` `INIT_STD`):**
  - `CORPUS`: `SounioFoRegistrationFragment.PureExpr` (`numNested=1`), `SounioFoEngineInstallFragment.PureExpr` (`numNested=1`), `Det.Term` (`numNested=1`), `SounioFoMultimodFragment.PureExpr` (`numNested=1`), `Sporos.Asm.SE` (`numNested=1`), `Sounio.TypeChecker.Ty` (`numNested=1`).
  - `INIT_STD`: `Lean.Syntax` (`numNested=2`), `Lean.Parser.Tactic.MRefinePat` (`numNested=1`), `Lean.Parser.Tactic.MCasesPat` (`numNested=1`).

### 6.3 Declarations Requiring `Nat` / `String` Literal Operations

| Metric | Full Export (`156,833`) | Corpus All Safe (`53,332`) | Corpus User-Named (`29,925`) |
|---|---:|---:|---:|
| Direct `natVal` literal (`nat_lit_direct`) | 68,905 (43.9%) | 35,278 (66.1%) | 15,270 (51.0%) |
| Direct `strVal` literal (`str_lit_direct`) | 2,903 (1.9%) | 298 (0.6%) | 249 (0.8%) |
| Direct `natVal` or `strVal` (`either_lit_direct`) | 70,092 (44.7%) | 35,348 (66.3%) | 15,319 (51.2%) |
| Direct `natVal` or `Nat.*` op with transitive `natVal` | 69,406 (44.3%) | 35,369 (66.3%) | 15,360 (51.3%) |
| **Transitive `natVal` reachable (`nat_lit_transitive`)** | **131,344 (83.7%)** | **46,809 (87.8%)** | **24,460 (81.7%)** |
| **Transitive `strVal` reachable (`str_lit_transitive`)** | **80,203 (51.1%)** | **26,296 (49.3%)** | **9,296 (31.1%)** |
| **Transitive `natVal` or `strVal` (`either_lit_transitive`)** | **131,344 (83.7%)** | **46,809 (87.8%)** | **24,460 (81.7%)** |

*(In Lean 4's prelude, `String` depends on `Nat`, so every `nat_lit_transitive` closure covers all `str_lit_transitive` constants; nearly 88% of safe corpus declarations transitively require `Nat` literal support.)*

### 6.4 20 Most Expensive Declarations — `k1` (Official Lean `v4.33.0` Replay)

Inline per-declaration `addDeclCore` wall time (`k1prof`, total profiled decls = `156,830`, sum = `5,837.8s`) plus isolated single-cone `MaxRSS` (`k1_thru` minus `k1_before`, from `k1_k3_isolated_rss.tsv`):

| Rank | Declaration | Kind | `k1prof` Time (ms) | `k1prof` Inline RSS Before→After (KiB) | Isolated Cone `k1` Time (`thru`/`bef`, ms) | Isolated Cone `k1` `MaxRSS` (`thru`/`bef`, KiB) |
|---:|---|---|---:|---|---:|---:|
| 1 | `X86Min.SeedA.iter_false_13._proof_1_1` | `thm` | 51,417.5 | 5,888,040 → 5,660,292 | 42,076 / 298 | 4,289,152 / 95,508 |
| 2 | `X86Min.SeedA.iter_false_1._proof_1_1` | `thm` | 49,805.1 | 5,845,780 → 5,761,364 | 42,538 / 297 | 4,289,232 / 95,176 |
| 3 | `X86Min.SeedA.iter_false_12._proof_1_1` | `thm` | 49,688.2 | 5,638,596 → 5,727,148 | 41,834 / 317 | 4,288,784 / 95,912 |
| 4 | `X86Min.SeedA.iter_false_0._proof_1_1` | `thm` | 49,655.7 | 5,797,396 → 5,804,948 | 42,389 / 310 | 4,289,616 / 94,900 |
| 5 | `X86Min.SeedA.iter_false_4._proof_1_1` | `thm` | 49,615.5 | 5,679,128 → 3,533,464 | 41,980 / 297 | 4,288,800 / 95,616 |
| 6 | `X86Min.SeedA.iter_false_3._proof_1_1` | `thm` | 49,575.5 | 5,660,300 → 5,701,604 | 42,448 / 299 | 4,289,628 / 94,972 |
| 7 | `X86Min.SeedA.iter_false_5._proof_1_1` | `thm` | 49,519.3 | 5,866,296 → 5,685,532 | 41,790 / 297 | 4,289,408 / 95,800 |
| 8 | `X86Min.SeedB.iter_2_31._proof_1_1` | `thm` | 49,419.1 | 5,624,744 → 5,669,512 | 40,463 / 315 | 4,113,048 / 95,760 |
| 9 | `X86Min.SeedA.iter_false_7._proof_1_1` | `thm` | 49,409.0 | 5,750,364 → 5,875,584 | 42,095 / 302 | 4,289,068 / 94,488 |
| 10 | `X86Min.SeedA.iter_false_9._proof_1_1` | `thm` | 49,246.6 | 5,934,308 → 5,874,068 | 42,057 / 294 | 4,289,280 / 95,376 |
| 11 | `X86Min.SeedA.iter_false_2._proof_1_1` | `thm` | 49,218.4 | 5,761,372 → 5,538,240 | 45,378 / 589 | 4,289,508 / 95,592 |
| 12 | `X86Min.SeedA.iter_false_15._proof_1_1` | `thm` | 49,108.9 | 5,874,068 → 5,779,180 | 45,644 / 515 | 4,289,408 / 94,868 |
| 13 | `X86Min.SeedA.iter_false_11._proof_1_1` | `thm` | 48,968.0 | 5,779,180 → 5,879,744 | 46,397 / 462 | 4,288,792 / 95,276 |
| 14 | `X86Min.SeedA.iter_false_10._proof_1_1` | `thm` | 48,892.2 | 5,929,560 → 5,785,452 | 44,690 / 378 | 4,288,808 / 96,280 |
| 15 | `X86Min.SeedA.iter_false_8._proof_1_1` | `thm` | 48,830.9 | 5,804,948 → 5,845,780 | 42,404 / 307 | 4,289,260 / 95,940 |
| 16 | `X86Min.SeedA.iter_false_6._proof_1_1` | `thm` | 48,769.7 | 5,538,240 → 5,829,076 | 42,473 / 322 | 4,289,636 / 95,768 |
| 17 | `X86Min.SeedB.iter_2_23._proof_1_1` | `thm` | 48,376.6 | 5,554,128 → 5,694,492 | 40,942 / 307 | 4,146,700 / 94,612 |
| 18 | `X86Min.SeedB.iter_2_6._proof_1_1` | `thm` | 48,161.7 | 5,682,104 → 5,795,300 | 40,411 / 310 | 4,113,176 / 94,120 |
| 19 | `X86Min.SeedB.iter_2_19._proof_1_1` | `thm` | 48,079.9 | 5,571,496 → 5,694,000 | 40,343 / 308 | 4,112,348 / 95,372 |
| 20 | `X86Min.SeedB.iter_2_2._proof_1_1` | `thm` | 47,984.5 | 5,694,000 → 5,690,864 | 39,702 / 294 | 4,113,204 / 95,152 |

### 6.5 20 Most Expensive Declarations — `k2` (`nanoda` `v0.4.33`, 1 Thread)

Measured by isolated cone differential (`cone_thru` minus `cone_before` via `p1_rusage`) over the top-52 candidate pool (`k1_top35 ∪ k3_top35 ∪ Seed/Stage1/Labels` targets):

| Rank | Declaration | Module | Cone Lines | `k2` Delta (ms) | `k2` `thru` / `bef` (ms) | `k2` `MaxRSS` `thru` / `bef` (KiB) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `X86Min.SeedA.iter_false_11._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 52,279 | 52,379 / 100 | 2,870,252 / 3,944 |
| 2 | `X86Min.SeedA.iter_false_8._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 51,656 | 51,756 / 100 | 2,869,992 / 3,304 |
| 3 | `X86Min.SeedA.iter_false_4._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 51,455 | 51,555 / 100 | 2,870,376 / 3,944 |
| 4 | `X86Min.SeedA.iter_false_0._proof_1_1` | `Bootstrap.SeedA` | 27,934 | 49,366 | 49,466 / 100 | 2,871,244 / 3,944 |
| 5 | `X86Min.SeedA.iter_false_3._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 49,100 | 49,200 / 100 | 2,868,608 / 3,944 |
| 6 | `X86Min.SeedB.iter_2_25._proof_1_1` | `Bootstrap.SeedB` | 27,984 | 46,814 | 46,913 / 99 | 2,741,256 / 3,944 |
| 7 | `X86Min.SeedA.iter_false_12._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,774 | 46,874 / 100 | 2,870,488 / 3,940 |
| 8 | `X86Min.SeedA.iter_false_6._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,553 | 46,653 / 100 | 2,870,208 / 3,944 |
| 9 | `X86Min.SeedA.iter_false_9._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,545 | 46,646 / 101 | 2,870,980 / 3,936 |
| 10 | `X86Min.SeedA.iter_false_15._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,288 | 46,388 / 100 | 2,870,768 / 3,944 |
| 11 | `X86Min.SeedA.iter_false_10._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,258 | 46,358 / 100 | 2,870,344 / 3,940 |
| 12 | `X86Min.SeedA.iter_false_7._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,187 | 46,288 / 101 | 2,869,720 / 3,944 |
| 13 | `X86Min.SeedB.iter_2_1._proof_1_1` | `Bootstrap.SeedB` | 27,984 | 46,121 | 46,221 / 100 | 2,740,972 / 3,944 |
| 14 | `X86Min.SeedA.iter_false_2._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 46,107 | 46,207 / 100 | 2,869,436 / 3,944 |
| 15 | `X86Min.SeedA.iter_false_14._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 45,905 | 46,005 / 100 | 2,870,136 / 3,944 |
| 16 | `X86Min.SeedA.iter_false_5._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 45,893 | 45,994 / 101 | 2,871,024 / 3,944 |
| 17 | `X86Min.SeedA.iter_false_1._proof_1_1` | `Bootstrap.SeedA` | 27,934 | 45,767 | 45,867 / 100 | 2,870,656 / 3,944 |
| 18 | `X86Min.SeedA.iter_false_13._proof_1_1` | `Bootstrap.SeedA` | 27,935 | 45,687 | 45,787 / 100 | 2,871,168 / 3,944 |
| 19 | `X86Min.SeedB.iter_2_19._proof_1_1` | `Bootstrap.SeedB` | 27,988 | 45,375 | 45,475 / 100 | 2,742,568 / 3,944 |
| 20 | `X86Min.SeedB.iter_2_14._proof_1_1` | `Bootstrap.SeedB` | 27,984 | 45,341 | 45,441 / 100 | 2,742,452 / 3,936 |

### 6.6 20 Most Expensive Declarations — `k3` (`lean4lean` `arena-v4.33.0`, Default `FuelConfig`)

Inline per-declaration `Lean4Lean.addDecl` wall time (`k3prof`, sum = `7,332.2s`) plus isolated single-cone `MaxRSS` from `k1_k3_isolated_rss.tsv`:

| Rank | Declaration | Kind | `k3prof` Time (ms) | `k3prof` Inline RSS Before→After (KiB) | Isolated Cone `k3` Time (`thru`/`bef`, ms) | Isolated Cone `k3` `MaxRSS` (`thru`/`bef`, KiB) |
|---:|---|---|---:|---|---:|---:|
| 1 | `X86Min.SeedA.iter_false_11._proof_1_1` | `thm` | 64,083.7 | 5,793,628 → 5,952,444 | 54,464 / 570 | 4,378,836 / 97,484 |
| 2 | `X86Min.SeedA.iter_false_8._proof_1_1` | `thm` | 63,753.6 | 6,027,308 → 5,784,328 | 52,619 / 354 | 4,379,540 / 97,448 |
| 3 | `X86Min.SeedB.iter_2_21._proof_1_1` | `thm` | 63,083.1 | 5,978,768 → 5,971,416 | 50,684 / 362 | 4,192,080 / 96,300 |
| 4 | `X86Min.SeedA.iter_false_9._proof_1_1` | `thm` | 62,765.4 | 6,044,536 → 5,866,184 | 53,613 / 513 | 4,379,140 / 97,200 |
| 5 | `X86Min.SeedA.iter_false_6._proof_1_1` | `thm` | 62,653.3 | 5,984,696 → 6,009,068 | 53,598 / 365 | 4,379,308 / 96,024 |
| 6 | `X86Min.SeedA.iter_false_2._proof_1_1` | `thm` | 62,582.7 | 5,887,612 → 5,984,696 | 56,158 / 638 | 4,378,364 / 97,084 |
| 7 | `X86Min.SeedA.iter_false_10._proof_1_1` | `thm` | 62,485.7 | 6,010,284 → 5,949,920 | 53,715 / 354 | 4,379,872 / 96,940 |
| 8 | `X86Min.SeedA.iter_false_3._proof_1_1` | `thm` | 62,431.8 | 5,951,716 → 5,849,268 | 53,173 / 356 | 4,379,760 / 96,924 |
| 9 | `X86Min.SeedA.iter_false_1._proof_1_1` | `thm` | 62,347.8 | 5,784,328 → 5,887,612 | 52,696 / 364 | 4,379,708 / 96,116 |
| 10 | `X86Min.SeedA.iter_false_12._proof_1_1` | `thm` | 62,326.2 | 5,941,728 → 5,824,848 | 53,943 / 347 | 4,378,952 / 96,120 |
| 11 | `X86Min.SeedA.iter_false_5._proof_1_1` | `thm` | 62,262.0 | 6,037,256 → 5,646,120 | 53,400 / 482 | 4,379,620 / 95,940 |
| 12 | `X86Min.SeedA.iter_false_0._proof_1_1` | `thm` | 62,190.4 | 5,903,960 → 6,027,308 | 53,792 / 343 | 4,378,408 / 96,064 |
| 13 | `X86Min.SeedA.iter_false_7._proof_1_1` | `thm` | 62,164.4 | 5,815,128 → 6,001,512 | 52,366 / 341 | 4,379,264 / 97,496 |
| 14 | `X86Min.SeedB.iter_2_6._proof_1_1` | `thm` | 61,961.3 | 5,959,812 → 5,822,888 | 50,967 / 355 | 4,192,624 / 96,392 |
| 15 | `X86Min.SeedB.iter_2_18._proof_1_1` | `thm` | 61,948.6 | 5,971,416 → 5,972,616 | 51,213 / 343 | 4,193,188 / 97,548 |
| 16 | `X86Min.SeedA.iter_false_13._proof_1_1` | `thm` | 61,921.9 | 6,079,292 → 5,951,716 | 53,084 / 342 | 4,378,892 / 96,932 |
| 17 | `X86Min.SeedA.iter_false_15._proof_1_1` | `thm` | 61,542.2 | 5,866,184 → 5,793,628 | 55,996 / 555 | 4,379,916 / 97,032 |
| 18 | `X86Min.SeedA.iter_false_4._proof_1_1` | `thm` | 61,410.5 | 5,929,820 → 5,971,128 | 53,019 / 361 | 4,378,224 / 96,164 |
| 19 | `X86Min.SeedA.iter_false_14._proof_1_1` | `thm` | 61,229.0 | 5,948,164 → 5,975,096 | 53,552 / 359 | 4,379,480 / 96,624 |
| 20 | `X86Min.SeedB.iter_2_14._proof_1_1` | `thm` | 60,655.6 | 6,047,372 → 5,850,332 | 49,702 / 363 | 4,193,220 / 96,748 |

*(Notice `SeedA.iter_false_*._proof_1_1` individually peak at ~`4.09 GiB` RSS in `k1`, ~`2.74 GiB` in `k2`, and ~`4.18 GiB` in `k3`, matching `decide +kernel` over the 34×256 state table; by comparison, `SporosX1.stage1_final_target` takes `0.56 ms` in `k1` / `0.70 ms` in `k3` after dependencies and `6.2s` differential / `418 MiB` RSS for its entire 4.26M-line cone in `k2`.)*

---

## 7. Anomalies & `NOT ESTABLISHED` List

- **Kernel disagreements / anomalies (`OBSERVED`):** **None (`0` anomalies).** `k1`, `k2`, and `k3` (under default `FuelConfig`) agreed on acceptance of every declaration across all 6 shards.
- **Explicit `NOT ESTABLISHED` list:**
  1. **Unbuildable `origin/main` packages/targets:** Kernel replay was not performed on `formal/omega_mathlib/` (`OmegaMathlib`, `rc=4` offline toolchain/manifest mismatch), the 12 missing-source non-default `lean_lib`s in `formal/lean4/lakefile.lean`, or the 3 non-default `formal/lean4/` libs blocked by `SounioMultiquadFaithful.lean:148:56` (`SounioMultiquadFaithful`, `DeGreyChi5Vitrine`, `SounioDeGreyChi5Param`).
  2. **Standalone `.lean` scripts outside `lean_lib` targets** (`GenProof.lean`, `AxiomReport.lean`, standalone executables/checks not listed under `lean_lib`) were outside `lean_lib` scope and not elaborated or exported.
  3. **Unsafe / partial compiler internals:** `lean4export` omits `unsafe` definitions (such as `_unsafe_rec` backing `partial def`, which appear safely as `opaque`), so unsafe VM-only definitions were not checked by any kernel (`partial=0`, `unsafe=0` in all shards).
  4. **Compiler-trust axioms (`Lean.ofReduceBool` / `Lean.ofReduceNat` / `native_decide`) & domain axioms:** Kernels verify well-typedness and track axiom dependencies (`689` `_native.native_decide.ax_*` + `59` corpus axioms); semantic soundness of `native_decide` evaluator results or postulated `Float`/`Octonion`/`Erdos90` axioms is not established by proof-term replay.
  5. **`k2` global top-20 completeness across minor non-top-35 `k1`/`k3` declarations:** `nanoda_bin` per-declaration timings were measured via isolated cones over the 52-declaration union of `k1` top-35, `k3` top-35, and P1.2/P1.5 targets rather than all `156,833` declarations one by one; every `k1`/`k3` top-20 declaration was covered (`X86Min.SeedA`/`SeedB` occupy all 20 ranks by a >4× margin over non-Seed proofs such as `AArch64Min.SeedC.iter_bits_7`).
