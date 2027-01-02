<!-- docs:meta
topic_id: repo.docs.audit.pharos-route-census-2027-01-01
authority: repo_only
audience: users
last_validated: 2027-01-01
validated_by: scripts/ci/pharos_route_census_gate.sh and the commands in this document
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.pharos-route-census-2027-01-01
-->

# Pharos route census: what can change a number on the way to an ELF

Date: 2027-01-01. Source revision: `ba87c0955b` (PR #4170 head; `self-hosted/` is
identical to `origin/main@9304ba4433` for the files cited, and
`self-hosted/parser/items.sio` is identical to `origin/main@717985a1f7`).

This census replaces the file-name table `ir_census_lookup`
(`tools/pharos/pharos_ledger.sio:142`) as the statement of which code can change the
numerical meaning of a program. The machine-readable form is
[`tests/pharos_live/route_census.tsv`](../../tests/pharos_live/route_census.tsv);
[`scripts/ci/pharos_route_census_gate.sh`](../../scripts/ci/pharos_route_census_gate.sh)
fails when the source drifts from it.

## Labels

- `MEASURED`: executed with `/tmp/pharos-live/madaros.base`, a Madaros built from
  this tree by `scripts/ci/build_modular_madaros.sh` (1 min 52 s, 0.7 GiB).
- `READ`: established by reading the source at the cited line. Four independent
  readings were made; a `READ` claim has not been executed.
- `NOT ESTABLISHED`: searched for and not settled. The search is stated.

The raw binary is invoked as
`madaros.base build SRC --target native -o OUT [-O]` with
`SOUNIO_STDLIB_PATH` set and `ulimit -S -s unlimited`.

## 1. Routes

| Route | Entry | Reached by | Optimiser calls |
|---|---|---|---|
| R1 single module | `module_frontend_compile_imported_to_file_target_impl` (`module_frontend.sio:8797`) | `souc compile`, `souc build` | `opt_cleanup_module_inplace`, under `-O` |
| R2 merged modules | `module_frontend_finalize_and_emit_multimod_box` (`module_frontend.sio:8931`) | the same, for a source with imports | `opt_cleanup_module_inplace`, under `-O` |
| R4 warm | `module_frontend.sio:8982` | R2 with `SOUNIO_MODULE_IR_CACHE_DIR` set and a prior record | ends in R2's finaliser |
| R5 legacy | `compile_after_multimodule_dispatch` (`main.sio:5617`–`5646`) | the verb-less form when `--emit-ast`, `--emit-tokens` or `--emit-lean-cert` is given | `inl_run_pass`, `opt_cleanup_module`, `lopt_optimize_module`, `opt_cleanup_module`, `tco_run_pass`, under `-O` |
| thin unit | `thin_build_compiled_unit` (`module_loader.sio:3076`–`3082`) | `NOT ESTABLISHED` (no CLI path to it was traced) | the same five calls as R5 |

`READ`, with the call sites confirmed mechanically: the census gate scans every
`self-hosted/compiler/*.sio` except `lean_single.sio` for calls to the five
module-level pass entry points outside test functions, and finds exactly the
twelve sites above.

- **`-O` is not reachable from `souc compile` or `souc build`.** `MEASURED`:
  `./bin/souc compile X.sio -o Y -O` prints
  `error: madaros build: unsupported option: -O` and exits 2 (`bin/madaros:682`).
  On the public entry point no optimiser pass runs. `-O` reaches R1 and R2 through
  the raw binary, or through the pass-through `souc --native-v2-compile … -O`.
- **`compile` and `build` are one route.** `READ`: both exec the raw `build` verb
  (`bin/madaros:754`, `:925`).
- **Self-compilation does not pass `-O`.** `MEASURED` by grep: none in
  `scripts/ci/build_modular_madaros.sh`, `scripts/ci/madaros_fixed_point_gate.sh`,
  `scripts/lib/souc_invoke.sh`.

## 2. The optimiser on R1 and R2

`opt_cleanup_module_inplace` runs `opt_cleanup_function_mfi`
(`opt_cleanup.sio:10567`) on every function that is not a BSS pseudo-function. It
calls a research pass and thirteen peels, in the order of rows 1–13 of the table.

`READ`, per peel:

| id | peel | touches float instructions | result can differ in bits |
|---:|---|---|---|
| 1 | `integral_center` | yes, floats only | **yes** — reassociates `(a+b)+c` to `a+(b+c)` |
| 2 | `dedup_imm` | yes (matches on the 64-bit immediate) | no |
| 3 | `const_fold` | no, by an incidental guard | no |
| 4 | `copy_prop` | yes | no |
| 5 | `dse` | yes | no |
| 6–7, 9 | jump and label cleanup | no | no |
| 8 | `dead_after_jump` | deletes unreachable code | no |
| 10 | `cse` | yes, treats float `+` and `*` as commutative | NaN payload only |
| 11 | `dce` | yes | no |
| 12 | `sccp` | no (same lattice as 3) | no |
| 13 | `compact_nops` | moves instructions verbatim | no |

Three things the ledger design depends on:

- **`const_fold` is float-safe by accident.** An `f64` literal is lowered as a load
  of its bits followed by a marker `IrNop` with the same destination
  (`lower.sio:20320`). The fold clears "is constant" on any instruction with a
  destination, markers included (`opt_cleanup.sio:9727`–`9733`). If markers leave
  the instruction stream, the same code folds IEEE bit patterns with integer
  arithmetic (`opt_cleanup.sio:9767`–`9835`). There is no explicit float guard
  except for negation (`:9917`).
- **`sccp` re-enters `const_fold` and `dead_after_jump`** (`opt_cleanup.sio:9939`,
  `:10010`), so a rewrite noted inside them belongs to whichever bracket is open.
- **Two writes are unconditional** (`opt_cleanup.sio:9497`, `:10098`): they store a
  nop over an existing nop. A note placed there counts rewrites that changed
  nothing.

### The research pass is a real positive control

`MEASURED` with `scripts/ci/fixtures/sco_exact_integral_center/enforce.sio`, whose
header says it had not been executed:

| Build | Prints |
|---|---|
| no `-O` | `0.000000` |
| `-O` | `0.000000` |
| `-O`, `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1` | `1.000000` |

The compiler log of the third build says
`RESEARCH_EXACT_CENTER applications=1 last_function=exact_integral_center`. This is
a rewrite already in the compiler, off by default, that changes a floating-point
result. The ledger must grade it `reassociation`, and the differential gate must
see the difference. No miscompile needs to be planted.

### The differential on the base compiler

`MEASURED`: `bash scripts/ci/pharos_live_differential_gate.sh --madaros /tmp/pharos-live/madaros.base`
→ `programs=12 same=12`. With `-O` the twelve ELFs differ from the non-`-O` ELFs
and print the same `f64` bits. The same holds with the research variable set: none
of the twelve triggers pass 1.

## 3. Before the IR: the front end

- **Float literals.** `READ`: converted in `parser_parse_float_token`
  (`parser/parser.sio:2114`) by Clinger's fast path, an extended path, and a bignum
  slow path with round-half-even; stored once per literal by `parse_float_literal`
  (`parser/exprs.sio:539`). The decimal significand and exponent are available as
  integers at the conversion site (`sig`, `dexp`, `sig_tail_nonzero`). There is no
  existing flag for "the conversion was exact". Correct rounding is by design and
  `NOT ESTABLISHED` by test here.
- **Module-level initialisers are folded by the parser, and the fold is wrong for
  floats.** `MEASURED`, `check: OK`, build exit 0, no diagnostic:

  | Source | Stored value | Expected |
  |---|---|---|
  | `let A: f64 = 1.0` then `let B: f64 = A + 2.0` | `+inf` (bits `0x7FF0000000000000`) | `3.0` |
  | `let C: f64 = 1.0 + 2.0 + 0.5` | about `1.35e305` | `3.5` |
  | `let N: f64 = -A` | `-4.0` | `-1.0` |
  | `let X: f64 = 3 as f64` | `1.5e-323` (bits `3`) | `3.0` |
  | `let I: i64 = 2.75 as i64` | `4613374868287651840` | `2` |
  | `let E: f64 = 1.5 + 2.5` | `4.0` | `4.0` |

  The same expressions inside `main` give the expected values. Cause, `READ`:
  `items_eval_global_init_word` (`parser/items.sio:619`) does float arithmetic only
  when both direct operands are float literals (`:938`); otherwise it adds,
  subtracts and negates the IEEE bit words as integers and treats a cast as the
  identity. This is a defect, not a loss grade. It is fixed separately on
  `fix/global-float-init-fold`, from `origin/main`.

## 4. Lowering

`READ`, from `self-hosted/ir/lower.sio`:

- **`f32` is carried as `f64`.** `lower_cast_expr_inner_ref` (`:53652`) returns the
  source register when the source is a float, so `as f32` emits nothing; the stated
  policy is at `:12888`. The x86-64 backend has no single-precision instruction
  (grep for `cvtsd2ss|cvtss2sd|movss|addss|mulss`: 0 hits). `MEASURED`:
  `(16777217.0 as f32) as f64` prints the bits of `16777217.0`, not `16777216.0`,
  and `1.0 / 3.0` in `f32` prints the `f64` quotient. A program that asks for
  binary32 rounding does not get it.
- **`Knowledge` provenance is dropped.** A `Knowledge` value is a heap record with
  value, variance, confidence and a provenance pointer
  (`ir_register_knowledge_layout`, `:5537`). `K op K`
  (`lower_knowledge_binary_arith_with_exprs`, `:46401`) computes first-order
  variance with no covariance term, takes the minimum confidence, and never writes
  provenance into the result. The constructor form (`lower_knowledge_ctor_call_ref`,
  `:46823`) discards `prov`. No accessor that reads provenance back was found, so
  this was not executed.
- **Defaults are synthesised.** `measure` without a confidence gets `1.0`
  (`:46667`); an exact constant combined with a `Knowledge` is wrapped as
  `{c, 0, 1}` (`:46278`).
- **No implicit narrowing or unwrap.** `MEASURED`: the checker refuses
  `f64 * i64` (`E004`), `let x: f64 = 1` (`E001`), a `Knowledge` passed to an `f64`
  parameter (`E009`) and assigned to an `f64` binding (`E001`).
- **No reassociation in lowering.** `grep -i "reassoc|commut|reciprocal|strength.reduc|swap.*operand"`
  in `lower.sio` finds no value-path rewrite. `self-hosted/check/const_eval.sio` was
  not examined: `NOT ESTABLISHED`.

## 5. Code generation, x86-64 Linux

`READ`, from `self-hosted/native/codegen_x86_linux.sio`:

- Scalar `f64` arithmetic is SSE2 (`addsd`, `subsd`, `mulsd`, `divsd`,
  `:13086`–`13101`). No scalar multiply-add contraction. `MEASURED`: corpus program
  `c06_muladd` prints the unfused result.
- No x87 opcode was found by name; the byte-level scan was not exhaustive:
  `NOT ESTABLISHED`.
- `vfmadd231pd` is emitted for `IrVecFmaF64` and for the octonion kernels
  (`:14312`); whether a CPU program reaches them is `NOT ESTABLISHED`.
- An integer operand of a float operation is converted by `cvtsi2sd`, chosen from
  IR markers, not from checker types (`:13519`).
- The ELF carries no compiler identity, version, build id or timestamp
  (`native/elf.sio`). It does carry the source path in overflow-trap stubs
  (`:3282`) and depends on several environment switches. Whether two different
  compiler binaries emit the same bytes for the same program is measured by
  `scripts/ci/pharos_live_unchanged_bytes_gate.sh`, not assumed.
- The ELF is streamed to disk in pieces by default (`:24921`–`25027`); no complete
  image exists in memory. Temporary-then-rename is already used by the cache code
  (`:24814`).

## 6. R5, the legacy route

`MEASURED`: `madaros.base -O --emit-tokens examples/hello.sio -o h.elf` exits 0 and
writes an 8,648-byte file with mode 644 that, once made executable, exits 0 and
prints nothing. Without `-O` the same command writes a 12,744-byte executable that
prints `Hello, Sounio`. On R1 the program prints `Hello, Sounio` with and without
`-O`. Which of the R5 passes is responsible is `NOT ESTABLISHED`.

`READ`, not reproduced: `inl_transform` binds only the first two arguments
(`ir/inline.sio:882`) and turns a return into a copy with no jump (`:925`);
`tco_run_pass` extracts only two arguments (`ir/tailcall.sio:368`); the loop pass
hoists an assignment out of a loop that may run zero times
(`ir/loop_opt.sio:4089`). Three programs written to trigger these print the correct
values on R1 and R2 with `-O`, because R1 and R2 do not run these passes.

R5 is outside version 1 of the ledger. The ledger flags are refused on it.

## 7. The file-name table against the route

`ir_census_lookup` grades these files above `loss-free`:

| File | Table grade | On a route that writes an ELF |
|---|---|---|
| `ir/auto_vectorize.sio` | `reassociation` | no caller anywhere in `self-hosted/` |
| `ir/egraph.sio` | `reassociation` | only `eg_isqrt` and `eg_quantize_unc`, inside pass 1; saturation is reached only from self-tests |
| `ir/loop_opt.sio` | `reassociation` | R5 only; only invariant hoisting is wired |
| `ir/opt_cleanup.sio` | `reassociation` | yes, R1 and R2; the only reassociation is pass 1 |
| `ir/const_prop.sio` | `rounding-shift` | no; called from the by-value spine, which only self-tests reach |
| `ir/constant_fold.sio` | `rounding-shift` | no importer |

And it grades `ir/lower.sio` `loss-free`, where provenance is dropped and `f32` is
widened. The parser's initialiser fold is outside `self-hosted/ir/` and so outside
the table altogether.

## 8. What the ledger takes from this

- Version 1 instruments R1 and R2: passes 1–13, each bracketed per function.
- Pass 1 notes `reassociation` at the rewritten instruction. Passes 2–13 note
  `loss-free`.
- Lowering reports three kinds of event: an elided `as f32` (`rounding-shift`), a
  `Knowledge` operation whose result has no provenance, and a constructor whose
  `prov` is discarded (both `provenance-collapse`). The rest of lowering, and code
  generation, are `census` basis.
- Float literals are reported from `parse_float_literal`.
- The initialiser fold is reported as basis `none` until the fix lands: the ledger
  says `unaccounted-silence` for a program that has a folded float initialiser.

## Not established

- NaN payload selection. CSE and commutative operand order can change which NaN
  payload propagates. The grades do not track it.
- Rounding-mode control. No `ldmxcsr`/`stmxcsr` was found; a program cannot change
  the mode through the language as far as this census saw.
- Anything about `lean_single`, AArch64, macOS, GPU or FPGA.
- Completeness below the granularity of a pass for R1 and R2, and everything about
  the thin-unit route.

## Update, same day: what changed after the census was written

The census above describes the base `ba87c0955b`. Three things changed on this branch afterwards; the text above is left as measured.

- **Table sites.** `tests/pharos_live/route_census.tsv` now keys a site by `file:enclosing_function`, not `file:line`. The line numbers quoted in the prose above are those of the base and have moved.
- **Section 3, the global-initialiser fold.** The defect is fixed on this branch (and proposed for `main` in #4182): the folder carries a value kind with every word, folds `f64` arithmetic with IEEE operations, evaluates call arguments in the caller's environment, and declines what it cannot reproduce. `MEASURED` on a compiler built from this branch: `tests/run-pass/global_float_init_fold.sio` and `tests/run-pass/global_init_pure_fn_fold.sio`, which compare each global with the run-time value of its initialiser, both exit 0; on a compiler built from `main` the first is refused and the second reports 11 mismatches. Row 102 of the table is therefore `loss-free` on a `census` basis instead of `unaccounted-silence` with no basis. What the fix does not establish is listed in that pull request.
- **Section 4, lowering.** A fourth finding, not in the census: the lowerer classifies a type as float by its spelling, so a parameter, return type, field or global typed by an alias of `f64`, or by an `f64` refinement, was compiled with integer arithmetic on the bit words (`type Real = f64; fn twice(x: Real) -> Real { x + x }` returned +inf for 1.5). This is a miscompile, not a loss the ledger grades. It is fixed for scalar, array and reference uses on this branch (and proposed for `main` in #4183); five cases remain wrong and are recorded as KL-24 in `docs/compiler/KNOWN_LIMITATIONS.md`.

A `census` basis on a stage means the census searched that stage for the listed transformations and found none. The two findings above show what it does not mean: that the stage is correct.
