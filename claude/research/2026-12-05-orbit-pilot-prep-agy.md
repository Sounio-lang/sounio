# Madaros Bootstrap Orbit Pilot — Preparation Receipt (`agy`)

- **Date:** 2026-12-05
- **Agent ID:** `agy`
- **Branch / Worktree:** `wip/orbit-pilot-agy` (`/home/devsounio/.paradev/worktrees/Sounio/wip/orbit-pilot-agy`)
- **Pinned Base Commit:** `f97c1e5c0f78b8c35ae2059871039db2f9772acf`
- **Artifacts Directory (worktree):** `claude/research/orbit-pilot/agy/`
- **CephFS Mirror:** `/var/lib/cephfs-slurm/training/claude/orbit-agy/`
- **Execution Policy:** Preparation only; **no Slurm job submitted** (`sbatch --test-only` only); no Python, Rust, or Julia used.

---

## 1. Symbol Map Format (`SOUNIO_NV2_SYMBOL_MAP`) & Model / `P0` Findings

### Code-Verified Writer & Schema
- **Call site:** `compile_native_v2_preview_to_file` (`self-hosted/native/codegen_x86_linux.sio:18517-18525`) calls `native_v2_write_symbol_map` (`self-hosted/native/codegen_x86_linux.sio:18535-18575`) when `SOUNIO_NV2_SYMBOL_MAP` is non-empty.
- **Line format:** `<entry_vaddr_hex> <name>\n`
  - `entry_vaddr_hex`: lowercase hexadecimal virtual address without `0x` prefix (emitting nibbles `shift = 28..0`, stripping leading zeros, or `0`).
  - `name`: function/symbol name truncated at 384 bytes.
- **Fields provided:** **Start virtual address ONLY — NO size field.**

### Architectural Findings vs Prediction `P0`
Inspecting `compile_native_v2_preview_to_file` and function emission in `self-hosted/native/codegen_x86_linux.sio` establishes three code facts relevant to `P0`:
1. **Zero-size `IR_STRATEGY_BSS_GLOBAL` entries:** Module-level `var` globals occupy `IrFunction` slots (`compile_strategy == IR_STRATEGY_BSS_GLOBAL == 99`, `codegen_x86_linux.sio:14498-14502`). They record `NC_FN_OFFSETS[fi] = code.len` and emit `0` bytes, so `.map` contains `size == 0` entries sharing the virtual address of the subsequent symbol (e.g., `2` zero-size entries on `witness.elf`).
2. **Unmapped `_start` entry trampoline:** After all `IrModule` functions are emitted across `[text_vaddr, e_entry)`, `emit_entry_trampoline_with_global_inits_into` (`codegen_x86_linux.sio:18428, 16164, 17953`) appends `_start` across `[e_entry, text_vaddr + text_filesz)`. `_start` is **not** written to `SOUNIO_NV2_SYMBOL_MAP`. Bounding the last `.map` symbol at `Elf64_Ehdr.e_entry` (`offset 24`) instead of `text_end` avoids attributing the unmapped `_start` trampoline (764 bytes in `witness.elf`) to the last IR function.
3. **Zero inter-function padding:** No inter-function alignment NOP/INT3 padding is emitted between consecutive executable IR functions (`inter_function_gap_bytes=0`, `leading_gap_bytes=0`, `trailing_gap_bytes=0`, `overlap_count=0`, `p0_tiles_fn_region=1` verified on `witness.elf`).

---

## 2. Chosen Mutation Sites & Patch Digests (`M1..M4`)

Each patch was applied cleanly to `f97c1e5c0f78b8c35ae2059871039db2f9772acf`, verified with `./bin/souc check` (`check: OK`, `verdict=0`), restored (`git diff` empty on tracked files), and verified with `git apply --check`.

| Arm | Archetype | File & Lines (`self-hosted/`) | Change Summary | Patch File & SHA-256 |
|---|---|---|---|---|
| `M1` | Equivalent re-encoding of one IR op | `self-hosted/native/codegen_x86_linux.sio:13646-13647` (`IrOpcode::IrIntToFloat`) | Replaces equisized 10-byte encoding `cvtsi2sd xmm0, rax; movq rax, xmm0` (`F2 48 0F 2A C0 66 48 0F 7E C0`) with `cvtsi2sd xmm1, rax; movq rax, xmm1` (`F2 48 0F 2A C8 66 48 0F 7E C8`). Preserves semantics (`xmm0`/`xmm1` caller-saved, unpreserved across IR instructions) and exact 10-byte length (prevents `rel32`/`[rip+disp32]` layout ripple). | `claude/research/orbit-pilot/agy/M1.patch`<br>`1994e9e3533f8ddcc99fc3e5b40037c346ccd62e60111b7ecc46cc37fe322d8a` |
| `M2` | Semantic defect, $T_S = \emptyset$, $T_C \neq \emptyset$ | `self-hosted/native/codegen_x86_linux.sio:14168` (`IrOpcode::IrWideAdd`, `limbs == 2`) | Dispatches 2-limb (`i128`/`u128`) `+` to `nc_wide_sub_into` while leaving `limbs == 4` (`i256`/`u256`) and other limb widths intact. Verified directly on `tests/run-pass/lorenz_i128_ball_five_step.sio` (`rc=0` unmutated, `rc=4` under `M2`). | `claude/research/orbit-pilot/agy/M2.patch`<br>`66c84a4a8964c5d4a1fb7c652494ab81804d754e2d42bb040795b87c90ea308f` |
| `M3` | Semantic defect, $T_S \neq \emptyset$, $E = \emptyset$ | `self-hosted/native/codegen_x86_linux.sio:7215` (`emit_builtin_read_byte_into`, `builtin_id == 55`) | Replaces `jle +6` (`0x7e 0x06`) with `jmp +6` (`0xeb 0x06`), causing `read_byte()` to unconditionally return `-1` (EOF). | `claude/research/orbit-pilot/agy/M3.patch`<br>`2f9e4d211f5b65b91164e23b71561a6e8ea69d76b4449e617af68a3e7bfe02de` |
| `M4` | Semantic defect, $E \neq \emptyset$, $T_C = \emptyset$ | `self-hosted/native/codegen_x86_linux.sio:8496-8498` (`emit_builtin_read_file`, `builtin_id == 11`) | Writes `0x0a` (`'\n'`) at `buf[0]` and reads into `buf + 1` with `mmap_len - 2`. Seed (`lean_single`) emits healthy `read_file` into `gen1`; `gen2` embeds the defect along `E`, shifting embedded `SRCMAP` line numbers `+1` in `gen3` (`gen2 != gen3`) and truncating the closing `}` on `tests/run-pass/drift_gate_second_order_mean.sio` (verified empirically in small compiler probe). | `claude/research/orbit-pilot/agy/M4.patch`<br>`51f6113010fb5e52639537107eb002c94da5beac1fcbc58dc9b8f6ad9d8ae0c6` |

---

## 3. Static Set Measurements ($T_S$, $E$, $T_C$) & Rejected Site

### Seeded Corpus & Static Analyzer
- **Corpus seed:** `orbit-pilot-agy-seed-20261205` (200 standalone CPU-runnable `//@ run-pass` tests sampled deterministically from 2,770 candidates in `tests/run-pass/*.sio`).
- **`claude/research/orbit-pilot/agy/corpus_200.txt`** SHA-256: `3d33b8179d89011c49073d9dad112266528cf6d7f9478a1094e4d93a3422812e` (200 lines).
- **Analyzer:** `claude/research/orbit-pilot/agy/measure_sets.cpp` (SHA-256: `447cc748a62547f686d9c25e1ea9f55454025576d4807c5aee1446df4bf4bf9e`), compiled with `g++ -std=c++23 -O2 -Wall -Wextra -pedantic -Werror`.
- **Output transcript:** `claude/research/orbit-pilot/agy/measured_sets.txt` (SHA-256: `80779c6913b8607ac915299362a2e0a2598850324acf1571a73e99efd3bc904`).
- **Closure totals on `main` (`f97c1e5c0f78`):** `133` modules, `13,790` total functions, `9,999` `MM_DCE`-live functions, `5,885` functions reachable on compile/build path `E` (lexer, parser, checker, lowering, native_v2 codegen, ELF writer).

### Measured Sets (`measured_sets.txt`)

| Candidate | Trigger | $|T_S|_{\text{all}}$ | $|T_S|_{\text{live}}$ | $|E|$ | $|T_C|$ | Verdict |
|---|---|---|---|---|---|---|
| **`M1`** | `IrIntToFloat` (non-float-literal `as f64`/`as f32`) | `55` | `48` | `47` | `34` | Accepted (`M1`) — see note below on 3 `lower.sio` GUM helpers |
| **`M2_REJECTED`** | `UnaryOp::OpBitNot` (`~x`, `codegen_x86_linux.sio:13894`) | `0` | `0` | `0` | `0` | **Rejected** — contradicted archetype ($T_C$ empty on `corpus_200.txt`) |
| **`M2`** | `IrWideAdd` with `limbs == 2` (`i128`/`u128` `+`) | `0` | `0` | `0` | `1` | Accepted (`M2`): `tests/run-pass/lorenz_i128_ball_five_step.sio` |
| **`M3`** | `read_byte()` builtin call | `8` | `8` | `0` | `0` | Accepted (`M3`): 8 IPC fns in `self-hosted/interop/protocol.sio` (`--serve`) |
| **`M4`** | `read_file()` builtin call | `19` | `18` | `7` | `0` | Accepted (`M4`): 7 `E` fns across `main.sio`, `lexer/mod.sio`, `module_frontend.sio`, `lower.sio`, `io/env.sio`, `ontology_side_table_cache.sio` |

**`M1` lowering nuance:** By static inspection of `self-hosted/ir/lower.sio`, 3 functions emit `ir_int_to_float` instructions into target IR for `Knowledge` epistemic/uncertainty conversions without using `as f64` in their own source bodies; Madaros itself does not compile `Knowledge` epistemic ops in `main.sio`, so those helpers emit `IrIntToFloat` only for target programs that use that path (`P2` checks whether changed-vs-`M0` matches the `IrIntToFloat` op-user set).

---

## 4. Dual Slicer & Orbit Classifier Verification (`orbit_slice.sio` vs `orbit_slice.cpp`)

- **`claude/research/orbit-pilot/agy/orbit_slice.cpp`** (C++23, std only) SHA-256: `dc2af42296bcd35348bfc4ecfa50704cb17b5076b7198d1d3d471fa6d459db22`
- **`claude/research/orbit-pilot/agy/orbit_slice.sio`** (Sounio, compiled by Madaros) SHA-256: `eac3601be41dceafe8e241c5202cae4a6aa5f043205a4c453d562f117616fee4`
- **Evidence transcript:** `claude/research/orbit-pilot/agy/slicer_agreement.txt` (SHA-256: `f02496451ece13623f5f78160b222bbdf8661abf95f20cd427425b89bb766cee`)
- **Madaros Compiler Banner Verified:**
  `Madaros v0.80.0 -- the Sounio self-hosted compiler` (`SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile ...` -> `Merged IR: 103 functions`).
- **Witness Program Agreement (multi-function + BSS-global Sounio ELFs `witness.elf`, `witness_v2.elf`):**
  - Both implementations matched **0 bytes difference** (`cmp -s` exit `0`) across all 7 comparisons:
    - `slice witness.elf`: `e9aa37db66ea8b8793cbff55daf3305a07b33a1e540ed25d5475f301fee5f859` (18 functions, 4,335 bytes)
    - `slice witness_v2.elf`: `e9ff0ef165fd25265c2ed90d17fa972b0d72d7bab19c1afd5db59227f32fe34d`
    - `audit witness.elf`: `e710394432a3906af88da73f2f36b20c8630040c38bd96dd2ec33258630e232e` (`map_entries=20`, `bss_zero_size_entries=2`, `function_entries=18`, `inter_function_gap_bytes=0`, `overlap_count=0`, `unmapped_entry_trampoline_bytes=764`, `p0_tiles_fn_region=1`)
    - `diff(w1->w2)`: `b1d2b519e0d0a4bf201c8961e96b0072a00d675bdd0bab07f338a10e99b5dbfa`
    - `diff(w2->w1)`: `5dd5715965460bd9bf49d2bd363d447c495a7b4bffd9be1fbecd3299c1c986e2`
    - `classify` (6 synthetic gens exercising `FIXED_AT_GEN2`, `DELAYED_FIXED_AT_GEN3`, `PERIODIC_P2_AT_GEN2`, `UNSTABILIZED_THROUGH_GEN7`): `73ad9d74a89eac3f10e50881071f088eada4950008836fbffb011c3fab5ed26a`
    - `classify` (3 identical fixed gens): `7b660f949dea6748d2e2ea727cdf7f9361befac87895d6034f35fd3bdfdb7202`
  - **Independent `dd | sha256sum` verification:** `helper_add`, `helper_step`, and `main` matched `orbit_slice` SHA-256 outputs identically.

---

## 5. Slurm `.sbatch` Jobs & `--test-only` Admission

- All 5 scripts pin commit `f97c1e5c0f78b8c35ae2059871039db2f9772acf`, use `git fetch --depth 1` + detached checkout + `HEAD` assertion, node-local `/tmp/orbit-agy-M<k>-$SLURM_JOB_ID`, isolated `HOME`, `--partition=cpu-hpc`, `--qos=selfcompile`, `--exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox`, no `--nodelist`, `--mem=90G` (`<= 96G` and fits `dl380-dl380-proxmox` `96000M = 93.75 GiB` capacity), `--time=12:00:00`, separate `--output`/`--error` and separate per-step `.out`/`.err` logs, quoted heredocs with SHA-256 integrity checks, unmutated `$d/bin/madaros-linux-x86_64` to compile `orbit_slice.sio` cleanly even under `M4`, unique `CENSORED_TIMEOUT_<ARM>_J<JOB>_S<SEQ>` tokens on timeouts (never equal to each other), step names `r-<arm>-gen<k>-<64hex>`, `r-<arm>-fnchanged-gen<k>-<n>`, and `r-<arm>-corpus-<pass>-<fail>-<censored>`, and `exit "$worst_rc"`.
- Checked syntax (`bash -n`), inline payload unpack SHA-256 verification locally, and Slurm admission via **`sbatch --test-only` ONLY** (zero jobs submitted; `squeue --me` verified empty of `orbit-agy` jobs):

| Arm | File Path | SHA-256 | Verbatim `sbatch --test-only` Output |
|---|---|---|---|
| `M0` | `claude/research/orbit-pilot/agy/M0.sbatch` | `e45ad442a5b9d49217978f664d5cb74d84b9efdc7951153851fcaf75fffd4a17` | `sbatch: Job 34348 to start at 2026-12-05T21:40:54 a using 16 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc` (`rc=0`) |
| `M1` | `claude/research/orbit-pilot/agy/M1.sbatch` | `c2b5b028e807b23a19b7fcc99eeafe9adc1a5281c69e2f0f3c6de56acf38f8d0` | `sbatch: Job 34349 to start at 2026-12-05T21:40:54 a using 16 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc` (`rc=0`) |
| `M2` | `claude/research/orbit-pilot/agy/M2.sbatch` | `f79e0e8c0b86d59238e5965e5ad3bee33a9563e9f4f4a33c4a45b9a09c902529` | `sbatch: Job 34350 to start at 2026-12-05T21:40:54 a using 16 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc` (`rc=0`) |
| `M3` | `claude/research/orbit-pilot/agy/M3.sbatch` | `9abc2ecd7eb84414953f7eade98068034b834ec81b4c8b65e56e7271479f6bef` | `sbatch: Job 34351 to start at 2026-12-05T21:40:54 a using 16 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc` (`rc=0`) |
| `M4` | `claude/research/orbit-pilot/agy/M4.sbatch` | `a35432cd24cae33b0bb7be31e363c544abd20d55bc9b9fb9391aa24436fc5173` | `sbatch: Job 34352 to start at 2026-12-05T21:40:54 a using 16 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc` (`rc=0`) |

---

## 6. Anomalies & Repository Hygiene

1. **`scripts/ci/madaros_symbol_map_gate.sh` default wrapper mismatch:** Running the gate with default `MADAROS_BIN=bin/souc` fails (`unsupported option`) because `bin/souc` routes to Madaros requiring `-o OUT`, whereas `madaros_symbol_map_gate.sh` invokes `"$MADAROS_BIN" build <src> <out>`. Passing `MADAROS_BIN="$PWD/bin/madaros-linux-x86_64"` passes (`PASS`).
2. **Raw Madaros ELF mode `0644`:** `./bin/madaros-linux-x86_64 build SRC OUT` writes `OUT` with mode `0644`; callers must `chmod +x "$OUT"` before executing (`./bin/souc compile` already sets `+x`). `.sbatch` scripts handle this explicitly.
3. **`scripts/dev/madaros-cache.sh:242` stdout/stderr merge:** `madaros_cache_build_locked` merges `>"$build_log" 2>&1`. The `.sbatch` harnesses invoke `souc-linux-x86_64` and `gen_seed.elf` directly so every stdout and stderr stream stays strictly separate.
4. **Git commit policy:** `git config user.name` is unset (`Author identity unknown`) on this host rather than the founder (`Demetrios Chiuratto Agourakis`), so no local commit was created per the rule restricting local commits to the founder identity. Tracked files have zero uncommitted modifications (`git diff` empty).

---

## 7. NOT ESTABLISHED (Requires Submitting & Running `M0..M4` on Slurm)

- Actual `gen2..gen7` self-compilation orbits, hashes, and per-function classifications for `M0..M4` at commit `f97c1e5c0f78b8c35ae2059871039db2f9772acf`.
- Empirical verification of `P0` tiling across all ~15,032 functions of a full self-compiled Madaros binary (established in preparation only by code inspection of `codegen_x86_linux.sio` + witness ELFs).
- Empirical verification of `P1..P5` over all 200 programs in `corpus_200.txt` across `gen1` and `gen2` for `M0..M4`.
- Whether `M1` triggers any indirect relocation/RODATA/table coupling beyond the measured `IrIntToFloat` users during full self-compilation.
- Wall-clock durations and peak RSS measurements for `gen2..gen7` on `main` (`f97c1e5c0f78b8c35ae2059871039db2f9772acf`) under `--qos=selfcompile` (`MaxWall=12:00:00`).
