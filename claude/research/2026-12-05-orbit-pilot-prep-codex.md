# Madaros bootstrap orbit pilot · Codex preparation · 2026-12-05

**P0 is false on the small native fixture.** The 16 map entries account for 1,998 of 2,718 executable bytes. An unlabelled 720-byte entry trampoline occupies the rest. The Sounio and C++23 slicers agree byte for byte on all 16 rows and on a second, 21-entry fixture. All five final Slurm scripts passed admission. No job was submitted.

The source pin is `f97c1e5c0f78b8c35ae2059871039db2f9772acf`. Worktree HEAD, origin/main and the live remote main ref agreed at selection. During preparation main advanced to `5e4ca3309ebc5f657e023bd6b1008f7762a9931c` through website PR #3837. Git comparison confirmed identical compiler, stdlib, corpus, bin and CI inputs. I kept the original common pin. Paths below are relative to `claude/research/orbit-pilot/codex/` in the worktree or the root of the CephFS copy.

## Symbol map and ranges

In `self-hosted/native/codegen_x86_linux.sio`, `compile_native_v2_preview_to_file` reads `SOUNIO_NV2_SYMBOL_MAP` after a successful ELF write. At line 18535, `native_v2_write_symbol_map` walks IR indices up to the smaller function count, skips negative offsets and writes a lowercase hexadecimal VA, one space, up to 384 name bytes and LF. The VA is `nc_elf_base_addr() + 4096 + NC_FN_OFFSETS[fi]`. It supplies **start only**. Size, slot kind, source identity and an escaping convention for whitespace are absent. A missing map can coexist with compiler success.

Both slicers read the little-endian ELF64 program headers, locate the file-backed executable PT_LOAD, translate VAs to file offsets, and hash each interval up to the next mapped start. The last interval ends at `e_entry`. The writer emits runtime metadata into data and appends the startup trampoline after the functions. See `native_v2_emit_runtime_metadata_into`, `emit_entry_trampoline_mmap_into` and `native_v2_build_elf_image_into`. On hello the RX segment spans `[0x401000,0x401a9e)`, with entry at `0x4017ce`. Machine instructions in the tail are captured in `evidence/entry.disassembly`.

Map order is IR order. Both implementations check the nondecreasing addresses produced by this writer and allow ties. At equal starts, earlier slots receive width zero. Global slots A, B, C and D all had this width and VA `0x401000` in the second fixture. The BSS branch at line 14499 records the current offset without emitting code. The tables therefore describe mapped intervals. A map alone cannot separate internal padding, identify arbitrary aliases or attribute unlabelled bytes inside such intervals. Full-file SHA-256 includes the trampoline and data.

## Frozen corpus and source measurements

`sample.pl` ranks eligible `tests/run-pass/*.sio` paths by SHA-256 of ASCII seed **20261205**, one NUL byte, and the repo-relative path. It takes the first 200. The entry-point and ignore checks follow the repository corpus gate. Known failures and lean_single-annotated programs stay in the denominator. The complete ordered list is `corpus.txt`, SHA-256 `cd304b85a679077936e28bee348de339f617c4443ad1928f3d0b093cb56a579b`.

`measure.pl` tokenizes source while separating code, comments, strings and characters. It follows static imports across ancestor, stdlib, named-item, package and directory-module paths. It recorded 133 compiler source files and zero unresolved imports. `evidence/main-modules.txt`, `evidence/corpus-trigger-evidence.tsv` and the twelve `M*.T_S`, `M*.E` and `M*.T_C` files preserve membership. E is a static dispatch and call-site determination for the ordinary Linux x86-64 compile of main.sio. There was no dynamic self-compile tracing.

| Arm and site | T_S | E | T_C among 200 |
|---|---|---|---|
| M1 · `pireus_native_emit_hyper_mul_o_fano_ptr3` in native/codegen_x86_linux.sio | ∅ | ∅ | ∅ |
| M2 · `parse_prefix` in parser/exprs.sio | ∅ | ∅ | `tests/run-pass/prefix_bang_tilde_line_start_2249.sio` |
| M3 · `nc_rodata_add_ir_instr_name` in native/codegen_x86_linux.sio | `self-hosted/compiler/main.sio · run_version_json_mode` | ∅ | ∅ |
| M4 · `parse_int_literal` in parser/exprs.sio | `self-hosted/native/codegen_x86_linux.sio · emit_builtin_print_int_into` | the same function | ∅ |

- **M1** exchanges two independent RBP-relative loads into RDI and RSI for one IR operation, `IrHyperMulO`. Both read argument slots and preserve flags. Registers and sequence length agree at the first vector load. Its sole caller is the native opcode arm. The source lowerer emits the op for a checked octonion product with algebra tag 3. The compiler closure contains no such source product. The two corpus candidate closures declare an algebra without multiplying typed octonions or implement the product with scalar array elements. The scalar-import fixture compiled with zero traced emissions. The declaration-only fixture stopped at E015 before emission. **This arm has low power for measuring changes to op users.** P2 predicts an empty changed set. The edited emitter’s own compiled bytes can differ even with zero op users. The evaluator keeps that function in the comparison.
- **M2** changes the source parser’s tilde dispatch from `OpBitNot` to `OpNeg`. The sole witness complements 20 and declares `-21` as an expected output. Its unmutated prebuilt run printed `1, -21, 1, 2, PREFIX_BANG_TILDE_2249_OK` on separate lines. Bit-not IR synthesized later by an optimizer does not exercise this source-token defect.
- **M3** changes the emitted value of the 24-byte IR string `/tmp/sounio_version.json` to `/tmp/version.json`. The patch compares the slash separately and matches bytes 1–23 against a literal beginning with X. It introduces no fresh copy of the trigger. The only source holder runs from the `--version-json` dispatch at main.sio line 30574. The ordinary build path compiles its body without selecting that command.
- **M4** misparses decimal 45 after the tokens `( nc ,` as 43. The sole hit emits the ASCII minus sign in `nc_emit_mov_byte_mem_rsi_imm8(nc, 45)`. While compiling main.sio, the native dispatch invokes the signed printer emitter for builtin ID 1. Gen1 should therefore build a gen2 whose printer generator emits ASCII plus in place of minus. This can affect gen2 output programs that do not contain the source trigger. The sampled `i64_global_init_in_range.sio` printed four negative MIN values on the unmutated prebuilt. This is a candidate gen2 failure; its mutant outcome is unmeasured.

An earlier M2 candidate targeted the quoted success marker in `madaros_f64_array_from_locals.sio` and measured 0/0/1. The final candidate exercises a language operation independently of the oracle text. A preliminary M4 context `(18, 62` in the ELF machine-field write measured 1/1/0. Corrupting e_machine would prevent Linux from executing gen3. The signed-printer site keeps later generations accessible. Neither prototype was executed.

## Slicers and finite orbit classes

`verify.sh` checked `orbit_slice.sio` and compiled it using `SOUNIO_SOUC_ENGINE=madaros ./bin/souc compile SRC -o OUT`. Compile stdout begins `Madaros v0.80.0 -- the Sounio self-hosted compiler`. The public version wrapper separately prints `3.0.0 (madaros ec544e2e)`. The materialized prebuilt SHA-256 is `f0d1df244dee8e05fb51bd7d566356b8b17562e595eaa8fdc337a65fd8ff3347`. The wrapper identifies it as a committed ELF that was not rebuilt from the checkout. The small-program results apply to that binary. Advisory science-boundary UNKNOWN diagnostics are preserved separately.

`orbit_slice.cpp` builds with `g++ -std=c++23 -O2 -Wall -Wextra -pedantic` and the C++ standard library. Both executables take `ELF MAP` and print `name decimal-vaddr decimal-size lowercase-sha256`. The independent `classify G2 [G3 … G7]` implementations join by name and occurrence, compare digest sequences independently of address and report fixed, settled from a generation, period and onset, changing, membership change, insufficient or censored. Period detection requires at least two copies of the observed repeating suffix. A `-` input marks an unavailable observation and prevents an equality verdict. Map-order occurrence distinguishes repeated names; the map cannot recover source identity if homonymous bodies swap order.

| Executed comparison | Result |
|---|---|
| hello ELF, 16 rows | byte-identical table SHA-256 `51fb530c7b77f36cb14c1843056b7469f790bafbfee5c8063f48f9f5b6416505` |
| global-initializer ELF, 21 rows, four with width zero | byte-identical table SHA-256 `189e361d88fb36d097d96ddafa8df4b0037a983c37eaf21b0d873013d08e490f` |
| GNU dd/sha256sum reference | 16/16 hello rows matched, plus nine boundary sizes including zero |
| classifier controls | matched hand labels for fixed, settling, period two, changing, duplicate names, missing membership and consecutive censored generations |

The raw fixtures, maps, output tables, executables and separate streams are in `evidence/`. `test-harness.sh` exercised the actual worker functions locally with short stand-ins. It verified a real timeout, a voluntary exit 124, a marker appearing only on stderr, a failed compile, the worst return code, timeout comparisons and the five prediction evaluation paths.

## Slurm arms

Each script embeds its complete input list, trusted slicer ELF, comparison and prediction code, TLS CA bundle and the appropriate patch. It fetches the literal commit with depth one, checks out detached, checks HEAD, derives a source-tracking lean_single seed and builds gen1 from the arm’s source. Direct bootstrap invocations preserve both streams. Gen1 then compiles the same source into gen2, and the chain continues through gen7. Gen1 has a whole-file hash and corpus results. Function orbits begin at gen2. The supplied model and P0–P5 are in every header.

Every arm uses node-local scratch and HOME, cpu-hpc, selfcompile, 88 GiB, two CPUs, the two requested exclusions and no node pin. The named N-01 exemplar was absent from the worktree. Its archived copy under `/var/lib/cephfs-slurm/training/claude/n01-out-34252/` and its `/home/devsounio/jobs/` copy share SHA-256 `a9e792d214eefa4458f4a15c5ec1e4117cf930ee6fe3942bfc92020fbb74cd35`.

Each mutant takes the completed **Codex M0 job ID** as its argument. It verifies the reference commit, corpus and result digests before comparison. Outputs go to the worker’s `/orangefs/training/claude/orbit-codex/runs/<arm>-<jobid>`. The requested result step names carry full binary hashes, changed counts and corpus counts. M0 changed counts use M0 gen2 as reference. Mutants use the matched M0 generation. The job separately saves adjacent-generation deltas. Corpus accounting steps repeat at each observed generation; `corpus-counts.tsv` records the association. Comparisons include runtime stdout, stderr, status, and exit. Timeouts have dedicated monitor evidence and never compare equal. Each completed generation is checkpointed. Worker exit retains the largest recorded failure code.

P3 reports the literal absolute failure-set test and also saves paired new failures. P5 counts both absolute gen2 failures and paired losses from M0 passes. The baseline prebuilt already failed one sampled non-trigger fixture, illustrating the distinction.

### Patch and batch SHA-256


```text
5cd3cd898dc73740258960ce296fe9e32834b1c52f44aac4dceee6d5efe367a6  M1.patch
2a55c09dc3f7dd63f53cc2db1e92549713e922346dd0cf2fb75fa0d02744689f  M2.patch
fa6aa7cabeb2074f36429fe4456d60a8865d47d952930e2c44fea1bfe1e5449f  M3.patch
523974bc850dfbe2e8c8a0ae636cee249fce279772b9b4f6b966c04788e5d361  M4.patch
6a6309b4735fbdbfbd175a31b28afc2776fb3d29d4c8145ab7c8e8dcadeb9f2c  M0.sbatch
6388cab2b4f1093d3098cdb6ea9b01f5d1d3b5789c3f0bedf6cf2f9bf2fd7068  M1.sbatch
a754d021f18582bab13de8070cc8bf210186dd862193a91b690cd7858a0e9523  M2.sbatch
f572a9cf80403d1fa6e4121c4ab761712a6676c8e5b0841e9c8b0b743b2525e1  M3.sbatch
3e8507d0dd4ee48e8cd9c029d4fad99b9d8d3d5fdbae6ebea193f071cf52fa0c  M4.sbatch
```

### Admission evidence

The initial 23 h 50 min requests hit `QOSMaxWallDurationPerJobLimit`. The controller reports a 12-hour maximum. Each final script requests 12 hours, allows time for recording a censored deadline and passed `sbatch --test-only --chdir=/tmp - < Mx.sbatch`. The scheduler’s hypothetical numbers below are admission estimates.

```text
M0 rc=0
sbatch: Job 34333 to start at 2026-12-05T20:11:39 a using 2 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc
M1 rc=0
sbatch: Job 34334 to start at 2026-12-05T20:11:39 a using 2 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc
M2 rc=0
sbatch: Job 34335 to start at 2026-12-05T20:11:39 a using 2 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc
M3 rc=0
sbatch: Job 34336 to start at 2026-12-05T20:11:39 a using 2 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc
M4 rc=0
sbatch: Job 34337 to start at 2026-12-05T20:11:39 a using 2 processors on nodes gpuorangefs-multi-r740-proxmox in partition cpu-hpc
```

## What is not established

No self-compilation, mutant run or full 200-program execution was performed. P1–P5, full-size slice coverage, completion within 12 hours and agreement with the other provider remain unestablished. Observed finite classes do not prove an infinite orbit. No other agent’s directory was read.

All four patches passed `git apply --check`. All five scripts passed Bash syntax and embedded-payload readback. The compiler sources stayed clean. The founder’s Git identity was not configured, so the preparation files remain uncommitted. There was no issue, PR or push.
