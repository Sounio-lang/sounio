<!-- docs:meta
topic_id: repo.docs.superpowers.plans.2027-01-01-pharos-live-loss-ledger
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.superpowers.plans.2027-01-01-pharos-live-loss-ledger
-->

# Pharos Live Loss Ledger Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Madaros records, for each real compilation, what its passes did to the numerical meaning of the program, binds that record to the ELF it wrote, and refuses a compilation that exceeds a declared loss budget.

**Architecture:** One new compiler module, `self-hosted/ir/loss_ledger.sio`, holds per-compilation state. Rewrite sites call `ll_note_*`; the driver brackets each pass with an IR digest so a pass that changes the IR without noting becomes `unaccounted-silence`. The ledger is a deterministic sidecar file checked by the existing Pharos verifier (Sounio, C++23, Lean), which moves from a file-name table to pass ids.

**Tech Stack:** Sounio (`self-hosted/`), Bash gates under `scripts/ci/`, C++23 twin, Lean 4.33.0, Slurm for the fixed-point receipt.

**Spec:** `docs/superpowers/specs/2027-01-01-pharos-live-loss-ledger-design.md`

## Global Constraints

- Linux x86-64, Madaros only. Not `lean_single`, GPU, FPGA, AArch64 or macOS.
- With neither new flag given, the ELF emitted for a user program is byte-identical to what the base compiler emits.
- Nothing about the ledger enters the ELF. Ledger bytes are deterministic: two runs give identical files.
- Unmeasured never reads as `loss-free`. Capacity overflow refuses; it never truncates.
- No switch that makes the compiler miscompile.
- Every new line under `self-hosted/` must build through `scripts/ci/build_modular_madaros.sh` (the `lean_single` seed compiles it). Write in the dialect of `self-hosted/ir/opt_cleanup.sio`: `pub var` global arrays, `i64` arithmetic, helpers before callers, `var`, `&!`, no generics, no Rust macros.
- Any change under `self-hosted/` or `stdlib/` changes the gen2 receipt key. One Slurm receipt at the end (Task 10), not one per task.
- Grades and their order are the checker's: `loss-free`(0, bits 53), `rounding-shift`(1, 53), `reassociation`(2, 53), `precision-demotion`(3, bits 1..113), `provenance-collapse`(4, 0), `unaccounted-silence`(5, 0). Composition and order are `loss_compose` and `loss_le` at `tools/pharos/pharos_ledger.sio:121-138`.
- Refusals in gates go through `scripts/lib/classify_compile.sh`.
- Evidence labels `MEASURED`, `DERIVED`, `OBSERVED`, `NOT ESTABLISHED` on every claim in the dossier.
- Do not push and do not open a pull request. Commit locally on `feat/pharos-live-loss-ledger`.

## Commands used by every task

```bash
cd /data/devsounio/work/pharos-live-ledger
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
# Build the compiler from source. Measured on the base: 1 min 52 s, 0.7 GiB.
bash scripts/ci/build_modular_madaros.sh /tmp/pharos-live/madaros.new
# Invoke the raw compiler. The bin/madaros wrapper refuses options it does not list.
ulimit -S -s unlimited
/tmp/pharos-live/madaros.new build SRC.sio --target native -o OUT.elf [-O]
# Base compiler, built from ba87c0955b before any change:
/tmp/pharos-live/madaros.base
```

## Measured before any compiler change

These are inputs to the tasks, not claims of the feature.

- `./bin/souc compile X.sio -o Y -O` is refused by the wrapper: `error: madaros build: unsupported option: -O` (`bin/madaros:682`). On the public entry point no optimiser pass runs. The raw binary accepts `-O`.
- Twelve corpus programs in `tests/pharos_live/corpus/`, built by `/tmp/pharos-live/madaros.base` with and without `-O`: the ELFs differ, and the printed `f64` bits are identical in all twelve. `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1` changed no ELF of the twelve.
- The census is done: `docs/audit/PHAROS_ROUTE_CENSUS_2027-01-01.md` and `tests/pharos_live/route_census.tsv`. What it fixes for the tasks below:
  - Version 1 instruments routes R1 and R2 only (the `build` verb; `compile` is the same route). Their only optimiser entry is `opt_cleanup_module_inplace`. Passes 20, 21, 22 and 30 run only on the legacy route R5 and the thin-unit route and are **not instrumented**; the ledger flags are refused there.
  - Flags for `build` are parsed inline with `compiler_mode_*` helpers near `main.sio:3267`–`3310`. `CompilerOptions` serves only the verb-less form and is not changed.
  - Passes 2–13 are bit-exact on floats. Pass 1 reassociates and is the positive control: `scripts/ci/fixtures/sco_exact_integral_center/enforce.sio` prints `0.000000` without the research variable and `1.000000` with it.
  - Lowering has three event sites: an elided `as f32` (`lower_cast_expr_inner_ref`), a `Knowledge` binary operation whose result gets no provenance (`lower_knowledge_binary_arith_with_exprs`), a constructor whose `prov` is discarded (`lower_knowledge_ctor_call_ref`).
  - The ELF is streamed to disk in pieces (`codegen_x86_linux.sio:24921`–`25027`), or written whole by `write_file` at `:25197`. Rename and unlink are raw syscalls 82 and 87, as used at `:24814`.
  - Caches are off unless `SOUNIO_MODULE_IR_CACHE_DIR` or `SOUNIO_NATIVE_CODE_CACHE_DIR` is set; the consult points are `module_frontend.sio:7128`, `codegen_x86_linux.sio:25684`, `main.sio:3137`.
  - The parser's fold of module-level initialisers is wrong (`items_eval_global_init_word`, `parser/items.sio:619`). Measured on `main`: float expressions over earlier globals, and any initialiser that goes through a pure function with a local, a float parameter or a nested call, are computed by integer arithmetic on bit words; nested calls also bind arguments in the callee's half-built environment, which is wrong for integers too (`g(5)` stored as 2, 6 at run time). The fix is built on `fix/global-float-init-fold` and is cherry-picked into this branch before Task 5.
  - A type alias of `f64` is compiled as an integer: `type Real = f64; fn twice(x: Real) -> Real { x + x }` returns the integer sum of the bit words (`twice(1.5)` gives +inf). Measured on `main`, probes in `/tmp/gfi/v4`. The fix is built on `fix/f64-alias-arith` and is cherry-picked with the other.
  - The raw binary leaves small ELFs at mode 644 (measured: 8,648 bytes, 644; 16,840 bytes, 755). `bin/madaros:772` sets the bit on the public route. Gates that call the raw binary `chmod +x` the output; Task 6's rename must end at mode 755.

## Pass and stage identifiers

Fixed here; every task uses these numbers.

| id | name | where |
|---:|---|---|
| 1 | `integral_center` | `ocp_mfi_integral_center_pass` |
| 2 | `dedup_imm` | `ocp_mfi_dedup_imm` |
| 3 | `const_fold` | `ocp_mfi_const_fold` |
| 4 | `copy_prop` | `ocp_mfi_copy_prop` |
| 5 | `dse` | `ocp_mfi_dse` |
| 6 | `redundant_jump` | `ocp_mfi_redundant_jump` |
| 7 | `jump_to_return` | `ocp_mfi_jump_to_return` |
| 8 | `dead_after_jump` | `ocp_mfi_dead_after_jump` |
| 9 | `dead_label` | `ocp_mfi_dead_label` |
| 10 | `cse` | `ocp_mfi_cse` |
| 11 | `dce` | `ocp_mfi_dce_once` (all invocations) |
| 12 | `sccp` | `ocp_mfi_sccp` |
| 13 | `compact_nops` | `ocp_mfi_compact_nops` |
| 20 | `inline` | `inl_run_pass` — reserved, not instrumented |
| 21 | `loop_opt` | `lopt_optimize_module` — reserved, not instrumented |
| 22 | `tailcall` | `tco_run_pass` — reserved, not instrumented |
| 30 | `cleanup_by_value` | `opt_cleanup_module` on R5 — reserved, not instrumented |
| 111 | `f32_cast_elided` | `lower_cast_expr_inner_ref`; grade `rounding-shift` |
| 112 | `knowledge_binop_provenance_dropped` | `lower_knowledge_binary_arith_with_exprs`; grade `provenance-collapse` |
| 113 | `knowledge_ctor_prov_discarded` | `lower_knowledge_ctor_call_ref`; grade `provenance-collapse` |

Stages: `100 frontend`, `110 lowering`, `120 optimizer`, `130 codegen`. Basis: `0 none`, `1 census`, `2 event`. Events 111–113 belong to stage 110; events 1–13 to stage 120. A stage's grade is the composition of its events. Stage 120 has basis `event` and is written only when the optimiser ran (`optimize` is `1`); without `-O` the ledger has three stage lines and the verifier refuses a stage 120 line. Stages 100, 110 and 130 have basis `census`: lowering reports three kinds of event and is otherwise argued by the census. A `census` basis says the census found none of the listed transformations in that stage. It does not say the stage is correct: miscompiles were found in the front end and in lowering while this plan was executed (listed under "Measured before any compiler change").

## Sidecar format (schema 2)

Tab-separated, LF line ends, in this order. Events sorted by `fn_index`, then `pass_id`, then `site`.

```
pharos-ledger	2
compiler	<version string>
optimize	<0|1>
cache	bypassed
elf_sha256	<64 lowercase hex>
stage	<stage_id>	<name>	<none|census|event>	<grade>	<bits>
event	<pass_id>	<pass_name>	<fn_index>	<site>	<count>	<grade>	<bits>
literal	<inexact|undetermined>	<file>	<line>	<col>
literals	exact=<n>	inexact=<n>	undetermined=<n>	listed=<n>
verdict	<grade>	<bits>	basis=<none|census|event>	budget=<grade|none>	ADMITTED
```

`literal` lines are written for `inexact` and `undetermined` only, for every module parsed, up to 65,536 lines; the counts are always complete and `listed` says how many lines were written. A refused compilation writes no file.

## Review Focus

1. `--emit-loss-ledger` path is unwritable, or equals the output path: the compilation stops before code generation with a usage error and leaves no ELF. (Task 5)
2. `--max-loss` with a grade string the checker's `parse_grade` rejects: usage error, non-zero exit, nothing written. (Task 6)
3. A program with more rewrites than the event capacity: refusal with a diagnostic naming the capacity, no truncated ledger. (Task 3, Task 6)
4. A compilation where no optimiser pass runs (no `-O`): the ledger still has the three stage records and a verdict whose basis is not `event`. (Task 5)
5. A source with imports under `-O`: two consecutive runs give byte-identical ledgers, and a warm cache left by an earlier ordinary build does not empty the ledger. (Task 5)

---

### Task 1: Route census and its drift gate

**Files:**
- Create: `docs/audit/PHAROS_ROUTE_CENSUS_2027-01-01.md`
- Create: `tests/pharos_live/route_census.tsv`
- Create: `scripts/ci/pharos_route_census_gate.sh`

**Interfaces:**
- Produces: `tests/pharos_live/route_census.tsv`, columns `pass_id`, `function`, `call_site` (`file:line`), `guard`, `float_capable` (`yes|no`), `ceiling_grade`, `mutation_helpers` (comma list). One row per identifier in the table above, plus rows for lowering and codegen with `pass_id` 110 and 130 and their basis. Tasks 4 and 5 read it.

- [ ] **Step 1: Write the gate first.** `scripts/ci/pharos_route_census_gate.sh` fails when (a) a `call_site` in the TSV no longer contains its `function` name on that line, (b) `self-hosted/ir/opt_cleanup.sio` has an `ocp_mfi_*` call inside `opt_cleanup_function_mfi` that is not a TSV row, (c) `self-hosted/compiler/main.sio` or `module_frontend.sio` calls a function matching `(inl|lopt|tco|egraph|avec|cp|dce)_[a-z_]*(run_pass|optimize_module|optimize_function)` that is not a TSV row. It prints `PHAROS_ROUTE_CENSUS_GATE_OK rows=<n>`.
- [ ] **Step 2: Run it against an empty TSV.** Expected: FAIL listing every pass call as unlisted.
- [ ] **Step 3: Fill the TSV and write the census document** from the four census reports (route map, cleanup peels, inline/loop/tailcall, lowering and codegen). The document states, with `file:line`: each route and whether the CLI reaches it; the answers (a)–(e) of the spec for lowering and codegen, each "no" with the search that established it; which files graded by `ir_census_lookup` have no caller on a reachable route; and the two measurements in "Measured before any compiler change".
- [ ] **Step 4: Run the gate.** Expected: `PHAROS_ROUTE_CENSUS_GATE_OK`.
- [ ] **Step 5: Commit.** `git add docs/audit/PHAROS_ROUTE_CENSUS_2027-01-01.md tests/pharos_live/route_census.tsv scripts/ci/pharos_route_census_gate.sh && git commit -m "[pharos] Add measured route census and its drift gate"`

### Task 2: Differential corpus and gate

**Files:**
- Exists: `tests/pharos_live/corpus/c01_cancellation.sio` … `c12_signed_zero_nan.sio`
- Create: `scripts/ci/pharos_live_differential_gate.sh`

**Interfaces:**
- Produces: `pharos_live_differential_gate.sh [--madaros PATH]`, default `PATH` from `scripts/lib/resolve_madaros.sh`. For each corpus program it builds without `-O` and with `-O`, runs both, and compares stdout. Prints `PHAROS_LIVE_DIFFERENTIAL_GATE_OK programs=<n>`. Task 9 extends it to read ledgers.

- [ ] **Step 1: Write the gate** so that a program whose two outputs differ fails with the program name and the first differing line.
- [ ] **Step 2: Prove it can fail.** `--self-test` builds two programs that print the bits of `0.1 + 0.2` and of `0.3` and requires the comparison to see the one-ulp difference, then builds the first twice and requires identical output.
- [ ] **Step 3: Run on the base compiler.** `bash scripts/ci/pharos_live_differential_gate.sh --madaros /tmp/pharos-live/madaros.base`. Expected: `PHAROS_LIVE_DIFFERENTIAL_GATE_OK programs=12`.
- [ ] **Step 4: Commit.**

### Task 3: Ledger core

**Files:**
- Create: `self-hosted/ir/loss_ledger.sio`
- Create: `self-hosted/ir/loss_ledger_self_test_runner.sio`
- Modify: `tools/pharos/pharos_ledger.sio:142` and the same table in `tests/oracles/pharos/pharos_ledger_twin.cpp` — add the two new files with grade `(0, 53)`. Temporary; Task 8 deletes both tables.

**Interfaces:**
- Produces, all `pub fn` in `ir::loss_ledger`:
  - `ll_configure(emit_path: string, budget_rank: i64, budget_bits: i64)`; `budget_rank = -1` means no budget.
  - `ll_active() -> bool`; `ll_reset()`.
  - `ll_compose(ra: i64, ba: i64, rb: i64, bb: i64) -> (i64, i64)`; `ll_le(ra: i64, ba: i64, rb: i64, bb: i64) -> bool`; `ll_parse_grade(s: string) -> (i64, i64)` returning `(-1, 0)` when invalid; `ll_grade_name(rank: i64) -> string`.
  - `ll_fn_digest(module: &IrModule, fi: i64) -> i64`.
  - `ll_pass_begin(pass_id: i64, module: &IrModule, fi: i64)`; `ll_pass_end(pass_id: i64, module: &IrModule, fi: i64)`.
  - `ll_module_pass_begin(pass_id: i64, module: &IrModule)`; `ll_module_pass_end(pass_id: i64, module: &IrModule)`.
  - `ll_note_lossfree()`; `ll_note_lossy(site: i64, rank: i64, bits: i64)`.
  - `ll_stage_record(stage_id: i64, basis: i64, rank: i64, bits: i64)`.
  - `ll_event_count() -> i64`; `ll_overflowed() -> bool`; `ll_composed() -> (i64, i64)`; `ll_weakest_basis() -> i64`; `ll_over_budget() -> bool`.
  - `ll_set_silenced_pass(pass_id: i64)`; test-only, `0` means none.
  - `ll_render(elf_sha256_hex: string, optimize: bool, version: string) -> string`.
  - `ll_run_self_tests() -> i64`, the number of failures.
- Event capacity: 65,536. Summary events (`site = -1`) are merged per `(pass_id, fn_index)`.

- [ ] **Step 1: Write the self-test runner**, modelled on `self-hosted/ir/reach_self_test_runner.sio`, calling `ll_run_self_tests()` and printing `loss_ledger_self_test: ALL PASS`. The tests inside `loss_ledger.sio`:
  - `compose`: every pair over the six grades equals `loss_compose` in the checker; `precision-demotion` 24 with 53 gives 24.
  - `silence`: begin, change one instruction field, end with no note → one event `(pass, fn, -1, 0, 5, 0)`.
  - `lossfree_summary`: three `ll_note_lossfree()` and a changed digest → one event with `count = 3`, grade 0.
  - `lossy_itemised`: `ll_note_lossy(7, 2, 53)` → an event with `site = 7`, `count = 1`, grade 2.
  - `no_change`: begin and end with no change and no note → no event.
  - `silenced_reporter`: `ll_set_silenced_pass(3)`, notes from pass 3 are dropped, a changed digest gives `unaccounted-silence`.
  - `digest_covers`: for each `IR_A_*` array listed in the census TSV column `mutation_helpers` resolution (at least `IR_A_OP`, `IR_A_DST`, `IR_A_SRC1`, `IR_A_SRC2`, `IR_A_IMM_I64`, `IR_A_IMM_F64`, `IR_A_IMM_FLAGS`, `IR_A_BIN_OP`, `IR_A_UN_OP`, `IR_A_LABEL_ID`, `IR_A_FN_ID`), changing one element changes `ll_fn_digest`; changing `instr_count` changes it.
  - `overflow`: 65,537 itemised events → `ll_overflowed()` is true and `ll_event_count()` is 65,536.
  - `inactive`: with `ll_configure("", -1, 0)`, notes and brackets record nothing.
  - `render_deterministic`: the same events inserted in two different orders render to identical strings, in the order the format section fixes.
  - `budget`: composed `reassociation` against budget `rounding-shift` → `ll_over_budget()`; against `reassociation` → not.
- [ ] **Step 2: Build and run; expect failure.** `bash scripts/ci/build_modular_madaros.sh /tmp/pharos-live/madaros.new && /tmp/pharos-live/madaros.new build self-hosted/ir/loss_ledger_self_test_runner.sio --target native -o /tmp/pharos-live/ll_test && /tmp/pharos-live/ll_test`. Expected: compile error, `ll_run_self_tests` not defined.
- [ ] **Step 3: Implement `loss_ledger.sio`.** The digest is 64-bit FNV-1a over the function's `instr_count` and, per instruction slot from `ir_region_slot_r(region, i)`, every array in the `digest_covers` list; `f64` immediates enter through `f64_to_bits`.
- [ ] **Step 4: Build and run.** Expected: `loss_ledger_self_test: ALL PASS`, exit 0.
- [ ] **Step 5: Confirm nothing else moved.** `bash scripts/ci/pharos_live_differential_gate.sh --madaros /tmp/pharos-live/madaros.new` → OK; and for each corpus program the no-flag ELF from `madaros.new` equals the one from `madaros.base` (`cmp`).
- [ ] **Step 6: Commit.**

### Task 4: Brackets and notes in the optimiser

**Files:**
- Modify: `self-hosted/ir/opt_cleanup.sio` (`opt_cleanup_function_mfi` at `:10567` and each `ocp_mfi_*` peel)
- Modify: `self-hosted/compiler/module_frontend.sio` (after `opt_cleanup_module_inplace` at `:8797` and `:8931`)
- Test: `tests/pharos_live/ledger_events_gate_cases/` and `scripts/ci/pharos_live_events_gate.sh`

**Interfaces:**
- Consumes: Task 3's `ll_pass_begin/end`, `ll_module_pass_begin/end`, `ll_note_lossfree`, `ll_note_lossy`; Task 1's TSV.
- Produces: under `-O` with recording active, every pass on every function is bracketed with its id from the identifier table.

- [ ] **Step 1: Write the gate** `scripts/ci/pharos_live_events_gate.sh`. Until Task 5 gives the flag, it drives recording through the environment variable `SOUNIO_LOSS_LEDGER_DEBUG=<path>`, which Task 4 adds and Task 5 removes: when set, the compiler configures the ledger with that path and writes `ll_render("", optimize, "debug")` after the optimiser. Assertions, on corpus programs built with `-O`:
  - no `unaccounted-silence` event on any of the twelve;
  - events from at least three distinct pass ids across the corpus, all graded `loss-free`;
  - every event's `pass_id` is in the identifier table;
  - the fixture `scripts/ci/fixtures/sco_exact_integral_center/enforce.sio` built with `-O` has no pass-1 event; built with `-O` and `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1` it has exactly one event `pass_id = 1`, `count = 1`, grade `reassociation`, with `site >= 0`;
  - take the pass id `P` of the first event of `c04_div_const`'s ledger; with `SOUNIO_LOSS_LEDGER_SILENCE_PASS=P` the same build has an `unaccounted-silence` event for `P` in the same function and its ELF equals the unsilenced ELF.
- [ ] **Step 2: Run it.** Expected: FAIL, no ledger written.
- [ ] **Step 3: Bracket.** In `opt_cleanup_function_mfi`, wrap each peel call in `ll_pass_begin(id, module, fi)` / `ll_pass_end(id, module, fi)`. The `dce` loop is one bracket around the whole loop; the later single `dce_once` is a second bracket with the same id. `sccp` calls `const_fold` and `dead_after_jump` internally; their notes then belong to the open `sccp` bracket, which is intended.
- [ ] **Step 4: Note.** In passes 2–13, call `ll_note_lossfree()` after each IR write the peel makes (every `ir_arena_store` and direct `IR_A_*` assignment inside the peel and its helper `ocp_mfi_instr_move_fields`). At the two unconditional nop writes (`opt_cleanup.sio:9497`, `:10098`) note only when the slot was not already a nop. In pass 1, at the application (`:10559`–`10562`), call `ll_note_lossy(<instruction index of the outer add>, 2, 53)` once.
- [ ] **Step 5: Read `SOUNIO_LOSS_LEDGER_SILENCE_PASS`** once, memoised in the style of `module_frontend_rebracket_trace_enabled`, into `ll_set_silenced_pass`.
- [ ] **Step 6: Build, run the gate.** Expected: `PHAROS_LIVE_EVENTS_GATE_OK`. Run Task 3 Step 5 again; both must hold.
- [ ] **Step 7: Commit.**

### Task 5: Flags, cache bypass, emission and stage records

**Files:**
- Modify: `self-hosted/compiler/main.sio` (the `build` flag site near `:3267`–`3310`; `compiler_build_native_target` at `:3131`; the verb-less parser near `:3955` only to refuse the flags)
- Modify: `self-hosted/compiler/module_frontend.sio` (cache consult at `:7128`)
- Modify: `self-hosted/native/codegen_x86_linux.sio` (cache consult at `:25684`; the ELF writers at `:24921` and `:25197`)
- Modify: `self-hosted/ir/lower.sio` (the three event sites of ids 111–113)
- Modify: `self-hosted/ir/loss_ledger.sio` (adds `ll_stage_event`)
- Modify: `bin/madaros` (the `build` option list near `:640`)
- Test: `scripts/ci/pharos_live_emission_gate.sh`

**Interfaces:**
- Consumes: Task 3 API; Task 1 TSV rows 110 and 130 for the basis of lowering and codegen.
- Produces: `--emit-loss-ledger <path>` on the raw `build` verb and through `bin/souc compile|build`. The sidecar in the format section. `ll_stage_event(pass_id: i64, fn_index: i64, site: i64, rank: i64, bits: i64)` in `ir::loss_ledger`: appends an itemised event outside any bracket (`fn_index` and `site` are `-1` when the site has none). An ELF SHA-256 computed inside the compiler.

- [ ] **Step 1: Write the gate.** Assertions:
  - `madaros.new build c01 -o X --emit-loss-ledger L` exits 0; `L` line 1 is `pharos-ledger	2`; its `elf_sha256` equals `sha256sum X`.
  - the ELF `X` equals the ELF built without the flag (`cmp`).
  - without `-O`: three `stage` lines, no `event` line, verdict basis `census` or `none`, never `event`.
  - with `-O`: stage 120 has basis `event`.
  - two runs give identical `L` (`cmp`).
  - Review Focus 1: `--emit-loss-ledger /nonexistent-dir/l` and `--emit-loss-ledger X` (same as `-o X`) each exit non-zero and leave no `X`.
  - Review Focus 5: with `SOUNIO_MODULE_IR_CACHE_DIR` and `SOUNIO_NATIVE_CODE_CACHE_DIR` set to a scratch directory, build a two-module program once without the flag (warming caches), then with `-O --emit-loss-ledger`; the ledger has events and `cache	bypassed`.
  - `./bin/souc compile c01.sio -o X --emit-loss-ledger L` works through the wrapper.
  - a program with `let n: f32 = big as f32` has an event `111` graded `rounding-shift`, and stage 110 is `rounding-shift`.
  - a program that adds two `measure(...)` values has an event `112` graded `provenance-collapse`; one that uses `Knowledge(value: v ε: e prov: "x")` has an event `113`.
  - the verb-less form with `--emit-loss-ledger` exits non-zero with a message naming `build`.
- [ ] **Step 2: Decide the SHA-256 source by measurement.** Add `use crypto::sha256::*` to a scratch copy of `loss_ledger.sio` and run the build script. If the seed builds it, use it. If not, write a local SHA-256 in `loss_ledger.sio` and test it against the three FIPS 180-4 vectors (`""`, `"abc"`, the 448-bit message).
- [ ] **Step 3: Implement.** Parse the flag at the `build` site and call `ll_configure` once, before the source is parsed. AND `!ll_active()` into the three cache consult points. Call `ll_stage_event` at the three lowering sites. When the optimiser ran (`-O`), record stage 120 with basis `event`; without `-O` record no stage 120. Record stages 100, 110 and 130 with basis `census`; each stage's grade is the composition of its events. Hash the ELF by reading the finished file back: there are four writers (`codegen_x86_linux.sio:25092` streamed with mode 755, and `write_file` at `:25197`, `:26672`, `:27063`, which leave mode 644), so a hook in one writer would miss the others. Write the sidecar with `write_file` after the ELF is complete. Remove `SOUNIO_LOSS_LEDGER_DEBUG` and move Task 4's gate to the flag.
- [ ] **Step 4: Add the two options to `bin/madaros`**, forwarded through `native_extra`.
- [ ] **Step 5: Build, run this gate and the gates of Tasks 2, 3 and 4.** Expected: all OK.
- [ ] **Step 6: Commit.**

### Task 6: `--max-loss` refusal

**Files:**
- Modify: `self-hosted/compiler/main.sio`, `self-hosted/native/codegen_x86_linux.sio`, `bin/madaros`
- Modify: `docs/llm-guide/error-catalog.md` (new code `E448`; the plan first said `E446`, which with `E447` belongs to ADR-034)
- Create: `tests/compile-fail/pharos_live_max_loss_silence.sio`
- Test: `scripts/ci/pharos_live_refusal_gate.sh`

**Interfaces:**
- Consumes: `ll_over_budget`, `ll_overflowed`, `ll_parse_grade`.
- Produces: `--max-loss=<grade>` and `--max-loss <grade>`. Diagnostic `error[E448]: loss budget exceeded: composed <grade>, budget <grade>; first offending event pass=<name> fn=<index> site=<site>`. Exit code 1.

- [ ] **Step 1: Write the gate**, using `scripts/lib/classify_compile.sh` for every refusal:
  - `-O --max-loss=loss-free` on a corpus program that composes to `loss-free` is admitted; the ELF equals the ELF without the flag.
  - the same with `SOUNIO_LOSS_LEDGER_SILENCE_PASS=11` is refused with `E448`; afterwards neither the ELF nor the ledger path exists, including when a file already existed at the output path before the run (the old file must be gone or untouched — the gate requires untouched).
  - `--max-loss=unaccounted-silence` admits the silenced build.
  - Review Focus 2: `--max-loss=bogus` exits non-zero with a usage error before compiling.
  - Review Focus 3: a generated program with more than 65,536 lossy events is not needed if none can be produced; instead the self-test `overflow` of Task 3 covers the core, and this gate checks that `ll_overflowed()` maps to `E448` by setting `SOUNIO_LOSS_LEDGER_TEST_CAPACITY=1` (test-only, lowers the capacity) on an `-O` build with two or more events.
- [ ] **Step 2: Run.** Expected: FAIL, unknown option.
- [ ] **Step 3: Implement.** Code generation writes to `<out>.pharos-tmp`; on admission it is renamed to `<out>`; on refusal it is removed. If no rename primitive is available to compiler code (the route-map census says which exist), write to the temporary path, then copy and remove. The refusal is decided after the optimiser and before code generation when the budget is already exceeded, so the common refusal writes nothing at all.
- [ ] **Step 4: Build, run all gates.**
- [ ] **Step 5: Commit.**

### Task 7: Literal section

**Files:**
- Modify: `self-hosted/ir/loss_ledger.sio`; `self-hosted/parser/parser.sio` (`parser_parse_float_token` at `:2114`, which has `sig`, `dexp` and `sig_tail_nonzero`); `self-hosted/parser/exprs.sio` (`parse_float_literal` at `:539`, called once per literal)
- Test: self-tests in `loss_ledger.sio`; `scripts/ci/pharos_live_emission_gate.sh`

**Interfaces:**
- Produces: `ll_literal_class(mantissa: i64, exp10: i64, tail_nonzero: bool) -> i64` (`0` exact, `1` inexact, `2` undetermined; a nonzero tail is always `2`) and `ll_note_literal(class: i64, file: string, line: i64, col: i64)`. Literals do not enter the composed grade. `parser_parse_float_token` may run several times for one literal, so it only leaves its last `(sig, dexp, tail)` in module state; the note is made in `parse_float_literal`.

- [ ] **Step 1: Self-tests.** The value is `mantissa × 10^exp10`. Exact: `(5, -1)`, `(25, -2)`, `(1, 0)`, `(1, 22)`, `(9007199254740992, 0)`, `(0, -5)`. Inexact: `(1, -1)`, `(3, -1)`, `(9007199254740993, 0)`, `(1, 23)`. Undetermined: a mantissa that did not fit in `i64` is passed as `(-1, 0)` with class forced to 2 by the caller; `exp10` beyond ±400.
- [ ] **Step 2: Run; expect failure.**
- [ ] **Step 3: Implement.** Strip factors of ten from the mantissa. For `exp10 ≥ 0`, exact when `mantissa × 5^exp10` has an odd part below `2^53` and the binary exponent is in range. For `exp10 < 0`, exact when `5^(-exp10)` divides the mantissa and the quotient's odd part is below `2^53`. Any step that would overflow `i64` returns 2.
- [ ] **Step 4: Hook the conversion site** and add to the emission gate: `c02_literal_fold` reports `inexact` at the position of `0.1`; a program whose only float literals are `0.5` and `2.0` reports `inexact=0`.
- [ ] **Step 5: Build, run all gates, commit.**

### Task 8: Checker migration

**Files:**
- Modify: `tools/pharos/pharos_ledger.sio`, `tests/oracles/pharos/pharos_ledger_twin.cpp`, `formal/SCPharosLossLedger.lean`, `formal/AxiomReport.lean`
- Modify: `scripts/ci/pharos_loss_ledger_gate.sh`

**Interfaces:**
- Consumes: the sidecar format.
- Produces: `pharos_ledger verify-ledger <ledger> <elf> [budget]` in both executables, exit `0` admitted, `1` over budget, `2` silence or a `none` basis, `3` malformed or digest mismatch, with byte-identical stdout. The Lean model gains `Basis` with `weakest`, and `verdict_basis_is_weakest` and `census_is_not_event` as headline theorems with no `native_decide`, no `sorry`, no custom axiom.

- [ ] **Step 1: Rewrite the gate** to compile three corpus programs with `madaros.new`, with and without `-O`, and verify their ledgers with both executables; to tamper one byte of an ELF and expect exit 3 from both; to edit an event's grade upward and expect exit 1 under the old budget; to delete a `stage` line and expect exit 3. Remove the heredoc traces and the placeholder digest.
- [ ] **Step 2: Run.** Expected: FAIL, unknown subcommand.
- [ ] **Step 3: Implement in Sounio and C++23**; delete `ir_census_lookup` and `cmd_census` from both. The pass registry is the identifier table.
- [ ] **Step 4: Lean.** `lake build` the module and run `bash scripts/ci/lean_axiom_report.sh`. Expected: no new non-standard axiom.
- [ ] **Step 5: Run the gate and `scripts/ci/sounio_year2_four_pillars_gate.sh`.**
- [ ] **Step 6: Commit.**

### Task 9: Controls and the falsifier

**Files:**
- Modify: `scripts/ci/pharos_live_differential_gate.sh`
- Create: `scripts/ci/pharos_live_unchanged_bytes_gate.sh`
- Create: `scripts/ci/sounio_pharos_live_gate.sh` (runs every Pharos Live gate)

- [ ] **Step 1: Condition the differential on the ledger.** For each corpus program the gate reads the `-O` ledger; if the optimiser events compose to `loss-free` the two outputs must match, otherwise the program is reported as `GRADED <grade>` and its outputs are printed without failing. A mismatch with a `loss-free` ledger prints `PHAROS_LEDGER_FALSIFIED` and fails.
- [ ] **Step 2: Positive control.** Add `--research-center` to the gate: it builds `scripts/ci/fixtures/sco_exact_integral_center/enforce.sio` without `-O` and with `-O` under `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1`, and requires both that the outputs differ (`0.000000` against `1.000000`) and that the ledger grades the optimiser stage `reassociation`. A difference with a `loss-free` ledger is `PHAROS_LEDGER_FALSIFIED`; no difference is a failure of the control.
- [ ] **Step 3: Unchanged bytes.** `pharos_live_unchanged_bytes_gate.sh --base /tmp/pharos-live/madaros.base --new /tmp/pharos-live/madaros.new` builds the corpus and `examples/hello.sio`, `examples/epistemic_bmi.sio` with both, with and without `-O`, no ledger flags, and requires identical ELFs. If ELFs embed compiler identity (the census answers this), compare after masking exactly the bytes the census names, and say so in the output.
- [ ] **Step 4: Run the umbrella gate. Commit.**

### Task 10: Self-application, receipt, dossier

**Files:**
- Create: `claude/research/jobs/pharos-live-gen2.sbatch` (from the pattern of an existing receipt job under `claude/research/jobs/`)
- Create: `docs/evidence/gen2-fixpoint/<key>.md` (written from the job's output by the existing receipt tooling)
- Create: `docs/audit/PHAROS_LIVE_DOSSIER_2027-01-01.md`
- Create: `changelog.d/pharos-live-loss-ledger.added.md`
- Modify: `.github/workflows/ci.yml` (add the umbrella gate beside `sounio_year2_four_pillars_gate.sh`)
- Modify: `docs/superpowers/specs/2027-01-01-pharos-live-loss-ledger-design.md` (status line; an addendum with what the census changed)

- [ ] **Step 1: Self-compile ledger.** `/tmp/pharos-live/madaros.new build self-hosted/compiler/main.sio --target native -o /tmp/pharos-live/madaros.self --emit-loss-ledger /tmp/pharos-live/madaros.self.ledger` under the environment `build_modular_madaros.sh` uses. Record wall time, peak RSS, the verdict line, the `literals` line and the ledger's SHA-256. Check that `madaros.self` equals the ELF from the same build without the flag.
- [ ] **Step 2: Fixed-point receipt.** Commit everything, run `bash scripts/ci/gen2_receipt_gate.sh --pending-ok` for the key, submit the sbatch job on `cpu-hpc` with `--qos=selfcompile`, 64G, and wait. Expected in the job log: `gen2 == gen3` and `[madaros-ir-parity] PASS`. A failure is a result: record it, do not retry with a changed gate.
- [ ] **Step 3: Dossier.** One section per goal G1–G7 of the spec, each claim labelled, each with the command that reproduces it; the prediction and what happened to it; the `NOT ESTABLISHED` list of the spec, extended by anything the tasks found.
- [ ] **Step 4: Run `bash scripts/dev/check_docs_registry.sh` and the umbrella gate. Commit.**
