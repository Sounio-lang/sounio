<!-- docs:meta
topic_id: repo.docs.audit.sounio-year1-vertical-and-attractor-2026-12-21
authority: repo_only
audience: users
last_validated: 2026-12-21
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.sounio-year1-vertical-and-attractor-2026-12-21
-->

# Sounio Year-1 Anniversary Dossier: Silicon-to-Clinic Vertical Closure (Option I) & Cross-Compiler Eigenform (Option II)

**Date:** `2026-12-21` (updated `2026-12-22T02:35Z` after closing all loose ends)
**Master gate:** [`scripts/ci/sounio_year1_anniversary_gate.sh`](../../scripts/ci/sounio_year1_anniversary_gate.sh) → **`SOUNIO_YEAR1_ANNIVERSARY_GATE_OK`** (exit `0`, including `check_docs_registry.sh`, Lean 4.33.0 `sporos` + `SporosProvLen.lrun` + `x86run` + `tmr-bound-check`)
**Governance gates:** `bash scripts/ci/founder_intent_contract_gate.sh` (`PASS`) and `bash scripts/dev/check_docs_registry.sh` (`PASS`)
**Environment:** Linux x86-64, 64 cores, 186 GiB RAM, 0B swap, `g++ 14.2.0`, Madaros prebuilt `3.0.0 (madaros b4eb1172)` (`bin/madaros-linux-x86_64`, SHA-256 `cc3afc78fd0f8533b2c7a674e571eb9d986b6850f48ba3c91b758bbdcab3eb71`), **Lean 4.33.0** (`/home/devsounio/.elan/bin/lean`, commit `d8b18978322de05a8f3dba51ef03cf5461676c17`).

---

## Executive Summary

This dossier seals two executable Year-1 anniversary witnesses and closes every engineering gap identified in the initial run:

1. **Option I (`1 → 2 → 3` — Live End-to-End Silicon-to-Clinic Closure):** One clinical Vancomycin AUC₀₋₂₄ dosing decision (`[400, 600] mg·h/L`, exact model from [`papers/vancomycin-epistemic-tdm/paper.md`](../../papers/vancomycin-epistemic-tdm/paper.md) and [`examples/vancomycin_auc_epistemic.sio`](../../examples/vancomycin_auc_epistemic.sio)) crosses all three layers live with zero air-gaps:
   - **Layer 1 (Clinical PK + ADR-034 + `SoundEnclosure`):** compile-time refusals (`E009`, `E176`), runtime fusion refusals (`R2`, `R3`), four separated channels (`val`, `err`, `u`, `K`), C++23 twin parity **`max_diff = 4.523e-16`**, and live byte-identical emission of **both** `.cert` packets (for Layer 3) **and** `.scg` core obligations (for Layer 2).
   - **Layer 2 (Sounio Core `SCG` Lint + C++23 Twin):** two independent executable Generic Sounio Core (`SCG`) linters — native Sounio (`tools/sc_lint/sc_lint.sio`) and C++23 (`tests/oracles/sc_generic/sc_lint_twin.cpp`) — achieving **`102/102` exact byte-for-byte agreement** on `tests/sc_generic/*.scg` + clinical `C1–C5` + sabotage flip, **plus live verification** of Layer 1's emitted `patient_a_live.scg` (`refused E314`) and `patient_b_live.scg` (`typed num`).
   - **Layer 3 (Root-A Checkers + Lean 4.33.0 + `Sporos` `.spb` + `ptrace` Hardware x86-64 Audit + `TMR`):** `bootstrap/model/sporos_fast.cpp:357,361` fixed to compile cleanly under **`-Wall -Wextra -Werror`** (`sporos_vm_gate.sh --skip-lean --cases 50`: `162/162`, `0` disagreements); `seed-a` self-reproduction and `sporos_vm.hex == bootstrap/model/sporos_vm` (`12,945` B, kernel-checked by Lean `SporosVmCheckBytes`); Root-A hand-written `sporos-stage1.hex` (via Lean `x86run`) and standalone `spr1_check` both accept `pk_cert_verify.spb` and reject a header-flipped mutant; **4-way exact parity** with Lean 4.33.0 (`formal/.lake/build/bin/sporos` on all 4 non-`provget` paths and `SporosProvLen.lrun` via `demos/anniversary_year1/sporos_lrun_verify.lean` on both `provget` paths); exact unwrapped `Origin` set counts (`130/130` and `131/131` distinct `.cert` input bytes); **`ptrace(PTRACE_SINGLESTEP)` retired x86-64 instruction counts** (`1,011,114` and `1,039,741` instructions, `L_vm_vote` entries matching `SPOROS_STEPS` 1-to-1); and **`tmr_fault_gate.sh 20000 1`** (`2,752` exhaustive single-fault trials, `SDC=0`, Lean `tmr-bound-check` green).
2. **Option II (ADR-030 Layer 2 — Cross-Compiler Eigenform `Madaros ↔ lean_single`):** Madaros compiles `self-hosted/compiler/lean_single.sio` natively (`33.25s`, `3.22 GiB` RSS, `rc=0`), converging in one step onto `seed_A2` (`672847d6…`, `13,423,967` B), which reproduces `madaros_B == madaros_A` (`7eedf99b…`, `146,968,238` B). The **direct mutual cross-compile** `ls_from_madaros.elf → main.sio → madaros_direct.elf` (`9fb75ecd…`, `146,968,238` B, `2:11.13`, `851,100` KiB RSS under `ulimit -s unlimited`) matches `madaros_A.elf` on **`146,968,174 / 146,968,238` bytes**; all 64 differing bytes (8 × 8-byte words) are exclusively `SMDC v3` producer-identity stamps. Full receipt: [`docs/audit/CROSS_COMPILER_ATTRACTOR_2026-12-21.md`](CROSS_COMPILER_ATTRACTOR_2026-12-21.md).

---

## Option I — Layer 1: Clinical Vancomycin PK, ADR-034 Fusion & `SoundEnclosure`

**Locked PK formula** (`papers/vancomycin-epistemic-tdm/paper.md:87`, `examples/vancomycin_auc_epistemic.sio:52-57`, `examples/vancomycin_auc_affine.sio:38-41`):

- Cockcroft-Gault (male): $\mathrm{CrCl} = \frac{(140 - \mathrm{age}) \cdot \mathrm{weight}}{72 \cdot \mathrm{SCr}}$ [mL/min]
- Matzke clearance: $\mathrm{CL} = 0.695 \cdot (\mathrm{CrCl} \cdot 0.06) + 0.05 = \frac{417 \cdot \mathrm{CrCl} + 500}{10000}$ [L/h]
- Steady-state exposure: $\mathrm{AUC}_{0-24} = \mathrm{Dose}_{24} / \mathrm{CL}$ [mg·h/L]

| Check | Artifact | Result (`MEASURED` / `OBSERVED`) |
|---|---|---|
| Compile-fail `E009` | `demos/anniversary_year1/compile_fail/lie1_heuristic_cannot_authorize.sio` | Refused (`rc=1`, `error[E009]`: expected `SoundEnclosure`, found `HeuristicErr`) |
| Compile-fail `E176` | `demos/anniversary_year1/compile_fail/lie2_forged_safe_authorization.sio` | Refused (`rc=1`, `error[E176]`: `SafeAuthorization` constructor private) |
| Station 1 (ADR-034) | `vancomycin_vertical_closure.sio` | Naive partial-overlap `fuse_seq` refused `status=2` (`R2`, offending `103`); dependent-source correction refused `status=3` (`R3`); Chong–Mori and `fuse_joint3` agree (`mean=1.394669509594883`, `var=0.003070362473348`) |
| Patient A (mirage) | 65 yr, `70±1` kg, SCr `1.40±0.14`, `1000` mg/24h, `ep_k=15.0` | `AUC val=450.070323488045062`, `err=[450.070323488044437, 450.070323488045631]`, `u=44.440869105024667`, `al_95=87.104103445848352`, `K=15.0` → **`SE_ABSTAIN_BAND (3)`**, `se_fits_window=false` |
| Patient B (safe) | 65 yr, `70±0.25` kg, SCr `1.32±0.025`, `1200` mg/24h, `ep_k=5.0` | `AUC val=509.878083128797300`, `err=[509.878083128796789, 509.878083128797982]`, `u=9.618202430306489`, `al_95=18.851676763400718`, `K=5.0` → **`SE_DECIDED_ABOVE (1)`**, `SafeAuthorization` minted |
| C++23 Twin Parity | `tests/oracles/anniversary_vancomycin_vertical_twin.cpp` | **`TWIN_PASS max_diff=4.523e-16 tol=1.000e-12 cert_a_bytes=131 cert_b_bytes=130`** (exact byte parity on both `.cert` AND both live `.scg` files) |

**Live-emitted `.cert` payloads (verbatim, micro-units `S = 10^6`):**
- `demos/anniversary_year1/certificates/patient_a_unsafe.cert`:
  `65 70000000 1400000 1400000 1000000000 52083333 52083334 2221874 2221876 450070120 450070527 15000000 87104104 400000000 600000000`
- `demos/anniversary_year1/certificates/patient_b_safe.cert`:
  `65 70000000 1320000 1320000 1200000000 55239898 55239899 2353503 2353504 509878037 509878254 5000000 18851677 400000000 600000000`

---

## Option I — Layer 2: Generic Sounio Core (`SCG`) Lint & Live Layer-1 Obligations

- **Native Sounio:** [`tools/sc_lint/sc_lint.sio`](../../tools/sc_lint/sc_lint.sio) — flat parallel arenas, zero imports, signed arbitrary-precision `BigInt` (base `10^9`).
- **Independent C++23 Twin:** [`tests/oracles/sc_generic/sc_lint_twin.cpp`](../../tests/oracles/sc_generic/sc_lint_twin.cpp) — `std::variant`/`std::shared_ptr` AST, signed `BigInt` (base `2^30`), `-Wall -Wextra -Werror`.
- **Corpus gate:** [`scripts/ci/sc_generic_core_lint_gate.sh`](../../scripts/ci/sc_generic_core_lint_gate.sh) → **`SC_GENERIC_CORE_LINT_GATE_OK (102/102 matched)`** (`97/97` `tests/sc_generic/*.scg` + `5/5` clinical `C1–C5` + `C5` sabotage flip).
- **Live Layer-1 → Layer-2 handoff** (emitted dynamically by `vancomycin_vertical_closure.sio`, parameterized by `ep_k_u`):
  - `demos/anniversary_year1/certificates/patient_a_live.scg` → `sounio == cpp == 'refused E314'` (unreleased Knightian `ep_k_u = 15000000`)
  - `demos/anniversary_year1/certificates/patient_b_live.scg` → `sounio == cpp == 'typed num'` (paired calibrator cancellation `kcal - kcal` with `ep_k_u = 5000000` + `<T: Mul + Precise>` gate over `{q1, q2}`)

---

## Option I — Layer 3: Root-A Checkers, Lean 4.33.0, `ptrace` x86-64 Audit & `TMR`

### Defect Fixed & Root-A Checks

- **`bootstrap/model/sporos_fast.cpp:357,361` fixed:** `-Werror=misleading-indentation` resolved cleanly; compiles with `-std=c++23 -O2 -Wall -Wextra -Werror`. `bash bootstrap/model/sporos_vm_gate.sh --skip-lean --cases 50` passes (`total_runs=162 disagreements=0 tmr1_runs=200 tmr1_diffs=0 tmr3_exit3=50/50 m1..m5_caught=50/50 novote_caught=50/50`).
- **Lean 4.33.0 build (`formal/`):** `lake build sporos x86run tmr-bound-check SCCore Sporos.ShadowSub Bootstrap.SporosVmCheckBytes` completed `65/65` jobs; **`SporosVmCheckBytes: exact match (12945 bytes)`**.
- **Root-A admission chain on `pk_cert_verify.spb` (2,037 bytes, SHA-256 `ffea1e92559652c0cf01ba3c2b43b4ee177f4e42e3dcba2c4b990c8449657c7f`):**
  - `seed-a < seed-a.hex == seed-a` and `seed-a < sporos_vm.hex == bootstrap/model/sporos_vm` (`12,945` B).
  - Standalone `spr1_check`: accepts valid `.spb`, rejects header-flipped mutant (`main` byte `4`: `0x06 → 0xff >= nwords=7`).
  - Hand-written Root-A `sporos-stage1.hex` (via Lean `x86run`): valid → `exit 0` (`0x40091b`), header-flipped → `exit 1` (`0x40012a`).
- **Hardware TMR voter sweep (`bootstrap/model/tmr_fault_gate.sh 20000 1`):**
  - Exhaustive single-fault sweep: `trials=2752 corrected=2752 refusal=0 stuck=0 SDC=0`.
  - **`TMR_FAULT_GATE_OK: single-fault SDC=0, all 4 Mode A and 9 Mode B points satisfy 3*q^2 + 9*r_total`** (exact `Rat` verified by Lean `tmr-bound-check`).

### 4-Way Execution Parity & Exact Hardware x86-64 Silicon Bounds

Why `SporosProvLen.lrun` is used on `patient_b_safe` / `patient_a_unsafe`: `formal/Sporos/Dag.lean:28` expands `DNode.join a b` into an unmemoized `List Origin`. On `patient_b_safe.cert`, the binary provenance DAG represents $> 3.86 \times 10^{18}$ list entries (`prov_len mod 2^64 = 3,863,934,833,897,346,233`), so `formal/.lake/build/bin/sporos` cannot materialize it in RAM (`timeout 30` → `rc=124`). On all four non-`provget` sabotaged cases (`896`–`6,553` steps), `formal/.lake/build/bin/sporos` finishes in `0.051s`–`2.602s`. `demos/anniversary_year1/sporos_lrun_verify.lean` runs Lean 4.33.0's `SporosProvLen.lrun` (proved observationally bisimilar to `Sporos.run pr Sporos.noPhys` by `SporosProvLen.lrun_sim`) on the two `provget` cases.

| Certificate | Exit | Lean 4 Engine | 4-Way Match | `PROV_LEN_MOD64` | `DISTINCT_ORIGINS` | `DISTINCT_INPUT_BYTES` |
|---|---:|---|---|---:|---:|---:|
| `patient_b_safe.cert` | `0` | `SporosProvLen.lrun` | `4/4` (`lrun/vm/fast/audit`) | `3863934833897346233` | `5679` | `130/130` |
| `patient_a_unsafe.cert` | `2` | `SporosProvLen.lrun` | `4/4` (`lrun/vm/fast/audit`) | `11055918351879336093` | `5725` | `131/131` |
| `sab_auc_hi_minus1` | `1` | `Sporos.Main` (DAG) | `4/4` (`DAG/vm/fast/audit`) | — | — | — |
| `sab_cl_lo_tampered` | `1` | `Sporos.Main` (DAG) | `4/4` (`DAG/vm/fast/audit`) | — | — | — |
| `sab_crcl_hi_minus1` | `1` | `Sporos.Main` (DAG) | `4/4` (`DAG/vm/fast/audit`) | — | — | — |
| `sab_malformed` | `1` | `Sporos.Main` (DAG) | `4/4` (`DAG/vm/fast/audit`) | — | — | — |

**Exact retired x86-64 instructions (`ptrace(PTRACE_SINGLESTEP)` on `bootstrap/model/sporos_vm`, calibration `p7 = [1/20000000, 1/5000000] = [5e-8, 2e-7]`, `status=ASSUMED`):**

| Metric | `patient_b_safe.cert` | `patient_a_unsafe.cert` | Label |
|---|---:|---:|---|
| `SPOROS_STEPS` (bytecode) | `6,919` | `7,140` | `MEASURED` |
| `L_VM_VOTE_CALLS` (`rip=0x40024a`) | `6,919` | `7,140` | `MEASURED` (1-to-1) |
| `X86_TOTAL_STEPS` (`_start..exit`) | `1,011,114` | `1,039,741` | `MEASURED` |
| `X86_POST_FIRST_VOTE_STEPS` | `911,868` | `940,495` | `MEASURED` (loader = `99,246` both) |
| `X86_TOTAL_P_UNHARDENED_SINGLE` ($N \cdot q_{\max}$) | `505557/2500000` (`2.022228e-01`) | `1039741/5000000` (`2.079482e-01`) | `DERIVED` |
| `X86_TOTAL_P_UNHARDENED_X86INT_4PLACE` ($N \cdot 4 q_{\max}$) | `505557/625000` (`8.088912e-01`) | `1039741/1250000` (`8.317928e-01`) | `DERIVED` |
| `X86_TOTAL_P_TMR` ($N \cdot 3 q_{\max}^2$) | `1516671/12500000000000` (`1.213337e-07`) | `3119223/25000000000000` (`1.247689e-07`) | `DERIVED` |
| `X86_POST_FIRST_VOTE_P_TMR` | `683901/6250000000000` (`1.094242e-07`) | `564297/5000000000000` (`1.128594e-07`) | `DERIVED` |

---

## Option II — Cross-Compiler Attractor Summary (ADR-030 Layer 2)

Full receipt and `readelf -l` table: [`docs/audit/CROSS_COMPILER_ATTRACTOR_2026-12-21.md`](CROSS_COMPILER_ATTRACTOR_2026-12-21.md).

- `seed_A2 == seed_A3 == bin/souc-lean-single-x86_64 == seed_B1 == seed_B2 == seed_C1`: `672847d644dcbeafc109af67f8f6680b6ef9c10ef0eaf52479f70d8b72ecf830` (`13,423,967` B).
- `madaros_A == madaros_B`: `7eedf99be340f6e4dfd6d2ed3569886e1fcc92e81afdacb33c227fe003d14557` (`146,968,238` B).
- `ls_from_madaros.elf → main.sio → madaros_direct.elf` (`9fb75ecdc24a98bd6a20cb745769409ee87d17d86f00f3ffdfd8e5a0136f9ebd`, `146,968,238` B, `2:11.13`, `851,100` KiB RSS under `ulimit -s unlimited`): **`146,968,174` bytes bit-identical to `madaros_A.elf`**; all 64 differing bytes are 8 × 8-byte `SMDC v3` producer stamps (`gpu_emit_host_glue` stack frame `4,260,464` B SIGSEGVs under default `ulimit -s 8192`).

---

## Post-Rebase Update on `origin/main@c43ae8a373` (2026-12-29)

Rebased onto `origin/main@c43ae8a373798c263af06adbd94ce055b2afff42` (incorporating Lean P2 `#4005` `sc-core-check`, OCaml P3 `#4007` `tools/sc_lint_ml/`, and E13 negative proposal `#4058`):

1. **4-way `SCG` Core Lint closure (`ADR-033` Decision 9(3)):** [`scripts/ci/sc_generic_core_lint_gate.sh`](../../scripts/ci/sc_generic_core_lint_gate.sh) cross-validates **four independent implementations** — native Sounio (`tools/sc_lint/sc_lint.sio`), C++23 (`tests/oracles/sc_generic/sc_lint_twin.cpp`), OCaml (`tools/sc_lint_ml/`), and Lean 4 (`formal/.lake/build/bin/sc-core-check`) — across `97` `tests/sc_generic/*.scg` + `5` clinical `C1`–`C5` + `7` `tools/sc_lint_ml/selftest/` verdict witnesses (**`109/109` exact matches**), `unrepresentable_name` R2 (OCaml `exit 2`, arbitrary-precision engines agree on `typed K[{};{q99999999999999999999999};[q99999999999999999999999:1]]`), malformed-wire `exit 2` (Sounio/C++23/OCaml), and clinical `C5` sabotage (`typed num` → `refused E314`). CI enforces **mandatory 3-way** (`sounio,cpp23,ocaml`, `SC_LINT_REQUIRE_3WAY=1`) in `Fast Checks` and **mandatory 4-way** (`sounio,cpp23,ocaml,lean4`, `SC_LINT_REQUIRE_4WAY=1`) in `Bootstrap Proofs` via `sounio_year1_anniversary_gate.sh`.
2. **`E13` surface negative fixtures & native Sounio `AST → SCG` elaborator:**
   - Committed `N1` (`s3b_method_capture_bound_broken.sio`), `N2` (`s3b_borrowed_bound_broken.sio`), `N3` (`s3b_qual_bound_{helper,mid,main}.sio`), and `N4` explicit turbofish (`s3b_phantom_turbofish_bound_broken.sio`) into `tests/generic_body_check/` and wired [`scripts/ci/generic_body_check_gate.sh`](../../scripts/ci/generic_body_check_gate.sh) (`GENERIC_BODY_CHECK_GATE_OK`).
   - Added [`tools/sc_elaborate/sc_elaborate.sio`](../../tools/sc_elaborate/sc_elaborate.sio) (pure Sounio, buffered stdout, topological emission, lightweight `(A, K)` inference, shared implicit/explicit type-argument solving with return-type substitution for nested generic calls, method calls, generic struct literals, and field projections, plus `N4` unsolved-`?T` `refused E315` guard) and [`scripts/ci/sc_surface_elaborate_gate.sh`](../../scripts/ci/sc_surface_elaborate_gate.sh) (`SC_SURFACE_ELABORATE_GATE_OK`, **`15/15` cases** including `p1_nested_implicit_generic_infer.sio` and `demos/anniversary_year1/surface/patient_a_clinical_gate.sio` → `refused E314` / `patient_b_clinical_gate.sio` → `typed num`; **mandatory 3-way** in `Fast Checks` and **mandatory 4-way** in `Bootstrap Proofs`).
3. **Post-rebase `ADR-030` Layer 2 convergence:** [`scripts/ci/cross_compiler_attractor_probe.sh`](../../scripts/ci/cross_compiler_attractor_probe.sh) (`--full`) converged on `c43ae8a373`: `seed_A2 == seed_A3 == seed_B1 == seed_B2 == seed_C1` (`38b98f93…`, `4,159,564` B), `madaros_A == madaros_B == bin/madaros-linux-x86_64` (`e9f3a9c8…`, `106,162,829` B), and `madaros_direct` (`8158c6ea…`) matches `madaros_A` on **`106,162,768 / 106,162,829` bytes** (`61` diff bytes across `8` words, all `SMDC v3` producer stamps).

---

## Post-Commit Update on `train/2026-12-30-madaros-emit-scg-v4-human-verdict` (2026-12-30)

1. **Internal `self-hosted/` → `# G1` `SCG` bridge (`Ousadia A`):** Added [`self-hosted/check/scg_emit.sio`](../../self-hosted/check/scg_emit.sio) and scalar pointer accessors (`item_impl_def_ptr`, `item_trait_def_ptr`) in `self-hosted/parser/ast.sio`, wired into `self-hosted/compiler/main.sio` as `--emit-scg <src.sio> <out.scg>` and `check <src.sio> --emit-scg <out.scg>`. Rebuilt current-source Madaros via `lean_single` seed (`106,429,866` B) passes [`scripts/ci/madaros_emit_scg_4way_gate.sh`](../../scripts/ci/madaros_emit_scg_4way_gate.sh) → **`MADAROS_EMIT_SCG_4WAY_GATE_OK (16/16 cases; engines=sounio,cpp23,ocaml,lean4)`** (exact rational LCM clearing, `E314` coincidence, fail-closed loop refusal, and both Cleveland Clinic clinical gates).
2. **First pre-registered real public human cohort verdict (`Ousadia C`):** Froze [`demos/cleveland_human_verdict/PREREGISTRATION_2026-12-30.md`](../../demos/cleveland_human_verdict/PREREGISTRATION_2026-12-30.md) (`SHA-256 162caf143a68...`) before fitting/evaluating held-out `Study 202` (`N = 152` of `303` Cleveland Clinic patients, Detrano et al. 1989). [`scripts/ci/cleveland_human_verdict_gate.sh`](../../scripts/ci/cleveland_human_verdict_gate.sh) passes **`CLEVELAND_HUMAN_VERDICT_GATE_OK`**: `Err_decided = 26/147 (17.69%) < Err_naive = 28/152 (18.42%)` at `96.71%` coverage (`P1` held); naive mode-imputation false negative on censored Row `267` (`thal=?`, `y=1`) caught via `SE_ABSTAIN_BAND` (`P2` held); `#4091` V4 `.evd` `Study 101`/`202` round-trips + `cross-study (-1)` + `premise (-2)` + `tamper (-1)` (`P3` nuance documented verbatim in [`VERDICT_RECEIPT_2026-12-30.md`](../../demos/cleveland_human_verdict/VERDICT_RECEIPT_2026-12-30.md)); C++23 twin `max_diff=5.551e-16`, `cert_exact=2/2` (`P5` held); live Madaros `--emit-scg` 4-way (`P4` held); Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`), 4-way `Sporos` parity on `cad_cert_verify.spb` (`1,405` B), `366/366` and `381/381` `.cert` bytes in `Origin` set, `ptrace` `L_VM_VOTE_CALLS == SPOROS_STEPS` (`15,836` / `16,642`), and `X86_TOTAL_P_TMR <= 2.496e-07 / 2.619e-07` (`P6` held).
3. **Second pre-registered cohort (`WDBC`, `N = 569`), blind multi-specialty federation (`N = 872`), Lean 4 LCM invariance, and `26/26` multi-module `--emit-scg`:**
   - Fixed Slurm `62928` `r-build-gen1` overflow by raising `self-hosted/compiler/lean_single.sio` `SRC` / `SRC_CAP` from 16 MiB to 32 MiB (`SOUNIO_MADAROS_NOCACHE=1 bash scripts/ci/build_modular_madaros.sh` passes in `35s`, `fns=15509`).
   - Proved exact rational LCM denominator-clearing invariance in [`formal/SCCore.lean`](../../formal/SCCore.lean) (`normF_scaleF`, `live_scaleF_eq`, `lcm_scale_require_eq`, `w_decimal_lcm_cancel`; pure constructive axioms `[propext, Quot.sound]`, zero `sorry`).
   - Upgraded `self-hosted/check/scg_emit.sio` to multi-module `use` closures + `#3944` `drop`/`trunc`/`requireExact` surface: **`MADAROS_EMIT_SCG_4WAY_GATE_OK (26/26 cases; engines=sounio,cpp23,ocaml,lean4)`**.
   - Froze [`demos/wdbc_human_verdict/PREREGISTRATION_2026-12-30.md`](../../demos/wdbc_human_verdict/PREREGISTRATION_2026-12-30.md) (`SHA-256 2403001463a4...`) before evaluating held-out `Study 404` (`N = 285` of `569` WDBC FNA biopsies). [`scripts/ci/wdbc_federated_verdict_gate.sh`](../../scripts/ci/wdbc_federated_verdict_gate.sh) passes **`WDBC_FEDERATED_VERDICT_GATE_OK`**: `Err_decided = 5/263 (1.90%) < Err_naive = 11/285 (3.86%)` at `92.28%` coverage (`6/11` naive errors caught in `22` abstained biopsies, `0` straddles), blind `#4092` `discover_study` + `#4093` `route_study` federation across `4` cohorts / `2` specialties / `872` patients (`strace` verified), C++23 twin `max_diff=4.263e-14`, `cert_exact=2/2`, and Layer-3 `Sporos` `fna_cert_verify.spb` (`1,395` B, `388/388` `.cert` bytes in `Origin`, `16,922`/`17,077` `L_VM_VOTE_CALLS`, `X86_TOTAL_P_TMR <= 2.655e-07 / 2.678e-07`).

---

## Genuine Boundaries (`NOT ESTABLISHED`)

1. **Lineage root independence (`ADR-029`):** both `madaros_A` and `bin/madaros-linux-x86_64` descend from the `lean_single` lineage.
2. **Fresh Madaros self-compiled `gen2 == gen3`:** not re-run in this session (~50 min / 22.7 GiB + ~2 h 06 min / 56.4 GiB per ADR-030); required on Slurm before merging `train/2026-12-30-madaros-emit-scg-v4-human-verdict` into `main`.
3. **Clinical cohort validation:** the retrospective Cleveland Clinic `N = 303` observational split (`demos/cleveland_human_verdict/`) is now executed under a frozen pre-registration (`VERDICT_RECEIPT_2026-12-30.md`); prospective multi-center clinical trials and interventional outcomes remain `NOT ESTABLISHED`.
4. **Physical radiation-beam silicon measurement:** `p7 = [5e-8, 2e-7]` and `TMR.lean:22-30` voter assumptions (whole-state exact voter, independent copy faults, single-step fault model) remain `ASSUMED`; pre-triplication loader instructions execute before the first `L_vm_vote` boundary (`99,246` on Vancomycin `pk_cert_verify.spb`; `71,221` on Cleveland `cad_cert_verify.spb`).
5. **Internal `self-hosted/` AST → `SCG` lowering & embedded Core Lint:** the unspecialized epistemic + generic AST lowering pass (`self-hosted/check/scg_emit.sio`) and embedded `# G1 SCG` Core Lint (`self-hosted/check/scg_lint.sio`, `--scg-lint`, `--check-scg`, `check --scg`) now live directly inside Madaros with zero `E309` globals (`30/30` 5-way cases across Lean 4, OCaml, native Sounio, C++23, and embedded Madaros). `ADR-033` Obligation `(e)` path-renaming invariance is proved constructively in `formal/SCCore.lean` (`[propext, Quot.sound]`, zero `sorry`), and four pre-registered real human cohorts across 4 clinical specialties (`N = 1,208`: Cleveland Cardiology `303`, Wisconsin Oncology FNA `569`, PhysioNet EEGMMIDB raw 64-ch `.edf` `30` subjects / `119` intact + `1` fail-closed truncated `S018R03.edf` + `437,362`-pair 8D Octonion vs 16D Sedenion audit + `Sporos` Cayley-Dickson verifier, and Billings Hospital Haberman `306`) are blindly federated via `#4092` `discover_study` and `#4093` `route_study` (`scripts/ci/eeg_octonion_verdict_gate.sh --require-4way`).
