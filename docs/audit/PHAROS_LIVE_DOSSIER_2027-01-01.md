<!-- docs:meta
topic_id: repo.docs.audit.pharos-live-dossier-2027-01-01
authority: repo_only
audience: users
last_validated: 2027-01-01
validated_by: scripts/ci/sounio_pharos_live_gate.sh and the commands in this document
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.pharos-live-dossier-2027-01-01
-->

# Pharos Live: audit dossier

Date: 2027-01-01. Branch `feat/pharos-live-loss-ledger`, stacked on PR #4170 with
`main` merged in. Design:
[`docs/superpowers/specs/2027-01-01-pharos-live-loss-ledger-design.md`](../superpowers/specs/2027-01-01-pharos-live-loss-ledger-design.md).
Census: [`PHAROS_ROUTE_CENSUS_2027-01-01.md`](PHAROS_ROUTE_CENSUS_2027-01-01.md).

## What this is

Pillar I of Year 2 shipped a checker for a "loss ledger": a record of what a
compiler's passes do to the numerical meaning of a program. The ledger it
checked was typed by hand. A table in the tool graded compiler *file names*, and
the gate verified traces written inside the gate under a placeholder digest. No
compilation produced any of it.

This work moves the ledger into the compiler. Madaros now records, during a real
compilation, which of its passes rewrote the program and how, binds that record
to the ELF it wrote, and refuses the compilation when the record exceeds a
declared budget. The checker then verifies a file the compiler emitted.

## Labels

- `MEASURED`: a command in this document produced the number on 2027-01-01.
- `DERIVED`: follows from reading the source, with the place named.
- `OBSERVED`: seen once, not turned into a gate.
- `NOT ESTABLISHED`: not known. Listed at the end.

Unless a section says otherwise, the compiler under test was built from commit
`466993fa30` with `bash scripts/ci/build_modular_madaros.sh` (`MEASURED`:
`total source: 16,550,226 bytes` of the seed's 16,777,216-byte buffer), and the
base compiler from `main` at `717985a1f7`. The raw binary is used where `-O` is
needed, because `bin/madaros` refuses `-O` (see G2).

## One command

```bash
bash scripts/ci/build_modular_madaros.sh /tmp/madaros.new
bash scripts/ci/sounio_pharos_live_gate.sh --madaros /tmp/madaros.new [--base /tmp/madaros.base]
```

`MEASURED`: `SOUNIO_PHAROS_LIVE_GATE_OK gates_passed=9 unchanged_bytes=run`.
Against the `main`-built compiler, which has no ledger, the same command fails at
the differential gate with `the -O build wrote no ledger`.

## G1. Route census

The file-name table is gone. `tests/pharos_live/route_census.tsv` has 34 rows, one
per function that can change numerical meaning on a compile route, keyed by
`file:enclosing_function`. `scripts/ci/pharos_route_census_gate.sh` reads the
source and fails when a driver calls an optimiser pass, or the per-function
cleanup calls a peel, that the table does not list.

- `MEASURED`: the gate passes on the table and reports 23 findings on an empty one.
- `MEASURED`: `build` and `compile` take one route (R1 for one module, R2 for
  several). Its only optimiser entry is `opt_cleanup_module_inplace`, which runs
  a research pass and thirteen peels per function. This is what version 1
  instruments.
- `MEASURED`: `inline`, `loop_opt`, `tailcall` and the by-value cleanup run only
  on the legacy route (the verb-less form with `--emit-ast`, `--emit-tokens` or
  `--emit-lean-cert`) and on the thin-unit route. They are not instrumented, and
  the ledger flags are refused there.
- `DERIVED`: e-graph saturation, `const_prop`, `auto_vectorize`,
  `constant_fold.sio`, the peephole and the register allocator have no caller on
  any ELF route. Pillar I's table graded them.

## G2. Emission

```bash
madaros build tests/pharos_live/corpus/c04_div_const.sio --target native -o c04 -O --emit-loss-ledger c04.ledger
```

`MEASURED` (28 event lines and 2 literal lines omitted):

```
pharos-ledger	2
compiler	Madaros v0.80.0 -- the Sounio self-hosted compiler
optimize	1
cache	bypassed
elf_sha256	3a4c1f2057092f7791e60685e1d00cc126976dd903aac9c23038b43a3154c363
stage	100	frontend	census	loss-free	53
stage	110	lowering	census	loss-free	53
stage	120	optimizer	event	loss-free	53
stage	130	codegen	census	loss-free	53
literals	exact=5	inexact=2	undetermined=0	listed=2
verdict	loss-free	53	basis=census	budget=none	ADMITTED
```

`sha256sum c04` prints the same digest. The compiler computes it by reading the
finished file back, so all four ELF writers are covered.

- `MEASURED` (`pharos_live_emission_gate.sh`): the ELF with the flag equals the
  ELF without it; two runs give byte-identical ledgers; with the module-IR and
  native-code caches warm the ledger is the same as without caches, because
  recording bypasses both; a ledger path that equals the output path, or cannot
  be created, is a usage error before anything is compiled.
- `MEASURED`: without `-O` the ledger has three stage lines and no optimiser
  stage. Nothing ran there, so nothing is claimed for it.
- `MEASURED`: the flags work through the public launcher when it resolves a
  compiler that has the ledger (`MADAROS_RAW_BIN=<new compiler> ./bin/souc
  compile X.sio -o X --emit-loss-ledger L`, exit 0). With the committed prebuilt,
  which predates the ledger, the launcher refuses the flag with exit 2 and says
  why (`that binary predates the loss ledger and would ignore the option`).
  Before the review (see "What an independent review found") it forwarded the
  flag to a binary that ignored it, and `--max-loss=loss-free` refused nothing.
  **Until the committed prebuilt is refreshed, the feature is reachable from
  `bin/souc` only with a compiler built from this tree.**
- `MEASURED`: `./bin/souc compile X.sio -o X -O` is refused by the launcher
  (`error: madaros build: unsupported option: -O`). **On the public entry point
  no optimiser pass runs.** The `-O` results in this document are for the raw
  binary. Whether `-O` should be reachable is a maintainer decision and is not
  changed here.
- `MEASURED`: the raw binary silently ignores options it does not know. For the
  ledger flags this is closed: any argument beginning `--emit-loss` or
  `--max-loss` that is not an exact supported form is a usage error (exit 2).

### What a stage line means

Each stage names its **basis**.

- `event`: the stage is instrumented and the grade is composed from what it
  reported in this compilation. Only the optimiser has this basis.
- `census`: the stage is not instrumented. The census searched it for the listed
  kinds of transformation and found none, apart from the events it does report.
  The front end, lowering and code generation have this basis.
- `none`: neither; such a stage is graded `unaccounted-silence`.

The verdict carries the weakest basis among the stages. In version 1 that is
always `census`. **A `census` basis is not a statement that the stage is
correct.** Two miscompiles were found in census-basis stages while this was
built (see "Defects found").

### Lowering events

Lowering reports three kinds of event: a value typed `f32` that the compiler
carries as `f64` and never rounds to binary32 (event 111, `rounding-shift`), a
`Knowledge` binary operation whose result gets no provenance, and a `Knowledge`
constructor whose provenance argument is discarded (both `provenance-collapse`).

- `MEASURED`: event 111 is raised where lowering classifies the type `f32` as a
  float, so a typed binding, a parameter, a struct field, an array element, a
  global, a reference, an `Option<f32>` and an `as f32` cast all report it, and
  `--max-loss=loss-free` refuses such a program. Programs with the two
  `Knowledge` shapes get events 112 and 113.
- `MEASURED`, a limit: a program whose only `f32` is a suffix literal with no
  `f32` type written anywhere (`let y = 16777217.0f32`) gets no event, and that
  literal is classified relative to binary64.
- `OBSERVED`, a limit: the count of a lowering event is the number of times the
  classifier ran, not the number of source constructs. The grade is unaffected.

### Literals

Decimal float literals that are not exactly a binary64 value are reported by
position, in their own section. By founder decision they are not composed into
the grade in version 1.

- `MEASURED`: `c02_literal_fold.sio` has 19 float literals; the ledger says
  `exact=8 inexact=11 undetermined=0` and lists the eleven, the first at line 12
  column 13, which is its first `0.1`.
- `MEASURED`: the classifier agrees with exact rational arithmetic on 1,641
  generated literals (310 exact, 878 inexact, 453 undetermined, 0 mismatches).
  It never calls an inexact literal exact on that set.
- `MEASURED`: a literal is counted wherever the parser converts one, including a
  refinement bound, a `Knowledge` epsilon, a property bound and a study or audit
  threshold (a 12-literal probe reports 12; the compiler before that change
  reported 0 of them).
- `DERIVED`, limits: a literal with more than 18 or 19 significant digits is
  `undetermined` even when it is exact; hex-floats are `undetermined`; the class
  is relative to binary64 whatever the literal's suffix.

## G3. Refusal

```bash
SOUNIO_LOSS_LEDGER_SILENCE_PASS=11 madaros build c04_div_const.sio --target native -o c04 -O --max-loss=loss-free --emit-loss-ledger c04.ledger
```

`MEASURED`: exit 1, neither `c04` nor `c04.ledger` exists afterwards (also when
both existed before the run), and

```
error[E448]: loss budget exceeded: composed unaccounted-silence, budget loss-free; first offending event pass=dce fn=0 site=-1
help: nothing was written; raise --max-loss to admit this loss, or remove its cause
```

- `MEASURED` (`pharos_live_refusal_gate.sh`): 15 admissions, 13 refusals, 13
  usage errors, each refusal classified by `scripts/lib/classify_compile.sh`.
  After a refusal, or any failed compilation with a ledger flag, nothing exists
  at the output path or the ledger path: an ELF and a ledger left by an earlier
  admitted run are removed (five cases). A usage error touches nothing.
  `--max-loss=unaccounted-silence` admits the silenced build.
- `MEASURED`: a ledger that overflowed its capacity is refused under every
  budget, also with no budget, with its own first line (`error[E448]: the loss
  ledger overflowed its capacity of <n> event(s); the ledger is incomplete and
  the compilation is refused`). `OBSERVED`: a generated program of about 14,000
  functions under `-O` reaches the 65,536-event capacity.
- `DERIVED`: the refusal is decided after the optimiser and before code
  generation when the budget is already exceeded. While recording, code
  generation writes to `<out>.pharos-tmp` and renames on admission.
- `MEASURED`: with a ledger flag, an existing output or ledger path must be a
  regular file (a symlink, a directory or a device is a usage error before
  compiling), the ledger path may not be the source file, and the final modes
  honour the process umask.
- The code is E448. The design said E446, which with E447 belongs to ADR-034.

## G4. Silence is detected

Each peel is bracketed per function: a digest of the function's IR before and
after. A changed digest with no note from the peel is recorded as
`unaccounted-silence` for that pass and function.

- `MEASURED` (`pharos_live_events_gate.sh`): on the thirteen corpus programs
  with `-O`, ten of the thirteen passes report rewrites and there is no
  `unaccounted-silence`. Every event is `loss-free` except three itemised `cse`
  events graded `rounding-shift` (one in `c07_common_subexpr`, two in
  `c13_nan_payload_commute`; see G6).
- `MEASURED`, the negative control: `SOUNIO_LOSS_LEDGER_SILENCE_PASS=<id>` drops
  one pass's notes and nothing else. The ELF is byte-identical, and the ledger
  has an `unaccounted-silence` event for that pass and function and no other
  event from it. The switch silences the report, never the pass; no switch makes
  the compiler miscompile.
- `MEASURED`: the digest covers the per-instruction fields, call arguments,
  instruction names and the function's metadata (`reg_count`, `param_count`,
  `returns_float`, `is_sret`, `param_regs`, `compile_strategy`); a self-test per
  field changes only that field between the brackets and requires
  `unaccounted-silence`. A bracket left open, or a note made outside any
  bracket, makes the ledger inconsistent and the compilation is refused.
- `MEASURED`: the compiler checks its own source with the feature in
  (`madaros check self-hosted/compiler/main.sio`, exit 0). The seed that builds
  the compiler accepts code that Madaros's effect checker refuses, so this is
  not implied by the build.

## G5. The checker verifies the compiler's ledger

`pharos_ledger verify-ledger <ledger> <elf> [budget]` in Sounio
(`tools/pharos/pharos_ledger.sio`) and in an independent C++23 twin
(`tests/oracles/pharos/pharos_ledger_twin.cpp`). Exit 0 admitted, 1 over budget,
2 silence or a `none` basis, 3 malformed or digest mismatch. It recomputes each
stage's grade from the events, the verdict from the stages, and the SHA-256 of
the ELF.

- `MEASURED` (`pharos_loss_ledger_gate.sh`): six ledgers emitted by the compiler
  (three programs, with and without `-O`) are accepted by both executables with
  byte-identical output. Five tampers are refused by both: one ELF byte flipped,
  an event's grade raised, a stage line deleted, a stage rewritten to basis
  `none`, and the three `census` stages with the verdict rewritten to `event`.
  The research fixture's real ledger is refused under budget `loss-free`
  (exit 1) and admitted under `reassociation`.
- `MEASURED`: the basis of each stage is pinned by the schema: stage 120 is
  `event` or `none`, stages 100, 110 and 130 are `census` or `none`. A
  well-formed version-1 ledger therefore never has a verdict basis of `event`.
- `MEASURED`: on 133 hand-written vectors, one or more per rule, the two
  executables return the same exit code and the same bytes (28 admitted, 6 over
  budget, 8 silence, 91 malformed). On 24,000 fuzzed ledgers, no disagreement,
  and no mismatch against an independent statement of the rules.
- `MEASURED`: `formal/SCPharosLossLedger.lean` gains `Basis`, `weakest`, a
  verdict over stage records, and the theorems `verdict_basis_is_weakest`,
  `census_is_not_event`, `verdict_basis_event_iff`,
  `none_basis_stage_is_silence`, `silence_never_admitted`. `lake build` passes;
  the axiom report lists `[propext]` for each, with no `sorry` and no
  `native_decide`.
- `DERIVED`: the Lean model states the lattice and the verdict rule. It does not
  model the file syntax, the pass table, the per-stage basis pin or the digest,
  and nothing mechanical links it to the two executables. It is more permissive
  than they are: it admits a list of stages that are all `event`, which the
  executables refuse as malformed.
- The `census`, `verify` and `diff` subcommands, which graded file names, are
  removed.

## G6. A falsifier that can fail, and did

If the optimiser stage of the `-O` build is `loss-free`, the `-O` binary and the
plain binary must print the same `f64` bits. One counterexample falsifies the
ledger.

**The falsifier fired.** An independent reviewer, who had not written the code,
built this program (now `tests/pharos_live/corpus/c13_nan_payload_commute.sio`):
two NaNs with different payloads, `let x = a + b` and `let y = b + a`, print `y`.
The `cse` peel canonicalises commutative operands and replaced `b + a` by a copy
of `a + b`. With two NaN operands x86 `addsd` returns the first operand's
payload, so the copy has the other NaN's bits.

`MEASURED` on the compiler at `e699b692d4`, before the fix:

```
without -O:  1 9221120237041090562
with    -O:  1 9221120237041090561
ledger:      event 10 cse 1 -1 1 loss-free 53 … verdict loss-free 53
```

The author had read exactly this behaviour during the census ("CSE commutes
float `+` and `*`, which can change only a NaN payload") and left the peel
graded `loss-free`. A change of bits is not `loss-free`. The census note was
right and the grade was wrong; the falsifier, run by someone else on a program
the corpus did not have, is what showed it.

The report is fixed, not the pass: the optimiser emits the same code, and `cse`
now notes the merge of a floating-point `+` or `*` with one whose operands are in
the other order as its own event.

`MEASURED` on the compiler at `466993fa30`:

```
stage	120	optimizer	event	rounding-shift	53
event	10	cse	1	15	1	rounding-shift	53
event	10	cse	2	31	1	rounding-shift	53
verdict	rounding-shift	53	basis=census	budget=none	ADMITTED
```

and `--max-loss=loss-free` refuses the program with `error[E448]: loss budget
exceeded: composed rounding-shift, budget loss-free; first offending event
pass=cse fn=1 site=15`. With no ledger flag its `-O` ELF equals the `main`
compiler's.

The grade is the author's call: `rounding-shift` is the least grade above
`loss-free`, and the value is the same while the bits may not be. The lattice has
no class for "same value, NaN payload may differ"; whether it should is a founder
decision.

- `MEASURED` (`pharos_live_differential_gate.sh --research-center`): thirteen
  programs; twelve print identical bits, each under an optimiser stage read from
  its own ledger; `c13` differs and is reported `GRADED` with `rounding-shift`.
  `c07_common_subexpr` also contains one such merge and its ledger is now
  `rounding-shift`, though its output does not differ. The gate fails if `c13`
  stops differing, or differs under a `loss-free` ledger. Its self-test shows
  that a one-ulp difference (`0.1 + 0.2` against `0.3`) is detected.
- `MEASURED`, the positive control: the compiler already contains a rewrite that
  changes float bits, the research pass that turns `(a+b)+c` into `a+(b+c)`
  behind `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER=1`. Nothing was planted. On its
  fixture the plain build prints `0.000000` and the `-O` build with the variable
  prints `1.000000`. The ledger grades the optimiser stage `reassociation` with
  one event from pass 1. With that pass's reporter silenced the output and the
  ELF are the same and the stage reads `unaccounted-silence`.
- `OBSERVED`: after finding the counterexample the reviewer ran 2,520 evaluations
  over six generated programs (signed zeros, infinities, NaN, subnormals, huge
  values, NaNs printed canonically) and found no second class of divergence.
- `DERIVED`: whether an operation is floating point is decided by replaying the
  backend's own decision. That the replica misses no float merge is argued from
  reading `native/machine_ir.sio` and tested on three programs, not exhaustively.

### The prediction

Written in the design before anything was built:

> With the research pass off, every optimiser rewrite under `-O` is lossless, so
> optimiser events compose to `loss-free` on the whole corpus and the `-O` and
> non-`-O` outputs agree bit for bit. With the research pass on, at least one
> corpus program shows a float difference and its ledger is above `loss-free`.
> The self-compile ledger has no stage above `rounding-shift`.

- First sentence: **false.** It held on the twelve programs the author wrote and
  fell to the thirteenth. `cse` is not bit-exact on floats. The author held this
  claim "with low confidence: the float behaviour of the folding peels has not
  been read", then read it, and still graded it wrong.
- Second sentence: **false as written.** The research variable changed no ELF of
  the twelve corpus programs. The difference appears on the pass's own fixture;
  the corpus has no program of the shape that pass rewrites.
- Third sentence: see G7.

What stands: on thirteen programs, every difference in output bits between `-O`
and no `-O` is now accompanied by an optimiser stage above `loss-free`, and a
lossy rewrite whose reporter is silenced reads `unaccounted-silence`. That is
evidence about thirteen programs and one reviewer's fuzzing. It is not a proof
that the ledger is complete, and the way this section was reached is the reason
to believe the next counterexample exists.

## The differential on the whole test corpus: `-O` miscompiles

Run on 2027-01-02, after the sections above were written, to decide whether `-O`
should be exposed on the public entry point. Every program in `tests/run-pass/`
was built twice by the raw compiler at `466993fa30`, without `-O` and with `-O
--emit-loss-ledger`, and both were run.

`MEASURED`, 3,117 programs:

| Result | Programs |
|---|---|
| same output and exit status | 3,057 (3,040 under a `loss-free` optimiser stage, 17 under `rounding-shift`) |
| neither build succeeds | 35 |
| `-O` build does not finish in 120 s (`lorenz_i256_*`), or fails | 9 |
| output or exit status differs, optimiser stage `loss-free` | 16 |

Of the 16, six are dynamic-link tests that cannot run here under either build
(exit 127 both ways) and one prints wall-clock timings. **Nine programs behave
differently under `-O`:**

| Program | Without `-O` | With `-O` | Skipping this peel restores it |
|---|---|---|---|
| `async_join`, `async_sleep`, `async_stress_nested` | PASS, exit 0 | no output, exit 125 | `dedup_imm` or `copy_prop` |
| `madaros_f64_deref_compound_assign` | expected output | different output | `dedup_imm` |
| `deref_byte_load` | `…:-5:5` | `…:5:-5` | no single peel |
| `let_cast_snapshot` | `-495:507:…` | `505:507:…` | no single peel |
| `adr037_declared_swap` | exit 0 | exit 1 | no single peel |
| `paren_deref_whole_store` | exit 0 | exit 1 | no single peel |
| `madaros_soir_ffi` | exit 0 | exit 2 | no single peel |

For the last five, the `-O` ELF equals the plain ELF when all thirteen peels are
skipped, so the cause is inside the peels and more than one of them breaks each
program. The `-O` ELFs of the programs re-checked by hand equal those of a
`main`-built compiler: these are defects of the optimiser on `main`, not of this
branch. They are not fixed here.

What this means for the ledger:

- In all nine the ledger says `loss-free`, because each peel notes its rewrites
  as `loss-free`. **A note is the pass's own claim.** The closure check
  guarantees that a rewrite is noted; it cannot know that a noted rewrite is
  wrong. A pass with a bug reports a miscompile as a lossless rewrite.
- One of the nine changes a floating-point result
  (`madaros_f64_deref_compound_assign`). By the letter of G6 that is a second
  falsification, of a different kind from `c13`: not a lossy transformation
  reported with the wrong grade, but an incorrect one.
- The ledger is therefore not evidence that the optimiser is correct. The
  differential is, on the programs it runs, and on this corpus it says the
  optimiser is not.
- **`-O` should not be exposed on `bin/souc` as it stands.** The launcher's
  refusal of `-O` is, measured, the right call.

The corpus gate keeps its thirteen programs; this sweep is recorded here, not
gated, because it takes several minutes and nine of its results are open
defects.

## G7. Self-application

### The compiler compiling itself, with the ledger

```bash
madaros build self-hosted/compiler/main.sio --target native -o madaros.self --emit-loss-ledger madaros.self.ledger
madaros build self-hosted/compiler/main.sio --target native -o madaros.plain
```

`MEASURED` at `466993fa30`, the two runs side by side on one machine:

| | with the ledger | without |
|---|---|---|
| exit | 0 | 0 |
| wall | 13 min 01.06 s | 13 min 00.44 s |
| peak RSS | 15,374,932 KiB | 15,366,448 KiB |
| ELF | 170,840,520 bytes | 170,840,520 bytes |

`cmp` finds no difference between the two ELFs (SHA-256
`69abddcdd460c01ff454c380e76fe3f8baebd9f1430919a623976b4c9fbc0b5d`, which is the
ledger's `elf_sha256`). The ledger is 6,119 bytes, SHA-256
`595adbc1ff1d54cd417677ec5e555ec5a6e58f0f8ce69b878a1ca490bb3ecf4d`:

```
optimize	0
stage	100	frontend	census	loss-free	53
stage	110	lowering	census	rounding-shift	53
stage	130	codegen	census	loss-free	53
event	111	f32_carried_as_f64	-1	-1	296	rounding-shift	53
literals	exact=1511	inexact=79	undetermined=2	listed=81
verdict	rounding-shift	53	basis=census	budget=none	ADMITTED
```

- The compiler's own source carries `f32` values as `f64`; the classifier ran
  296 times on an `f32` type. **Madaros compiling Madaros is not `loss-free`,
  and `--max-loss=loss-free` would refuse it.** Both verifiers admit this ledger
  against the 170 MB binary under budget `rounding-shift` and return exit 1
  (`REFUSED_BUDGET`) under `loss-free`, with identical output.
- Before the review fixed the `f32` report, the same measurement at `e699b692d4`
  gave three `loss-free` stages and no event. That ledger was wrong in the way
  this work exists to prevent.
- The self-compile passes no `-O`, so no optimiser pass runs and there is no
  optimiser stage. An `-O` self-compile was not run. The review measured about
  five events per function on generated programs and expects it to exceed the
  65,536-event capacity, in which case it would be refused.
- 79 inexact and 2 undetermined literals in the compiler's own sources, most of
  them in `stdlib/ssm/natr_sedenion.sio` (28), `self-hosted/compiler/main.sio`
  (13) and `self-hosted/ir/knight_ir.sio` (12). The two undetermined ones are
  `9223372036854775808.0` written twice at `self-hosted/parser/items.sio:760`,
  which is exactly 2^63 and beyond the classifier's 18-digit reach.
- The prediction's third sentence, "the self-compile ledger has no stage above
  `rounding-shift`", held: the highest stage is `rounding-shift`.

### The fixed point

`gen2 == gen3` is established by a Slurm job, not on this machine
(`claude/research/jobs/pharos-live-gen2.sbatch`; the prediction and its
falsifiers are written in that file before submission). The commit is read from
a one-commit clone on the shared filesystem, because the branch is not pushed.

- `MEASURED`, Slurm 65518 at the reviewed head `466993fa30`: `MADAROS_FIXED_POINT_OK:
  Madaros compiles Madaros to a fixed point: gen2 == gen3`, both
  `3fa6a261e72b8fccef4b5e8e725578b20c09e1831954d0d605e5b52e77036bf2`, and
  `[madaros-ir-parity] PASS: gen1 and gen2 lower 6 programs to identical IR`.
  Fixed-point step: 5,745 s, peak 35,979,528 KiB, on `gpuorangefs-5860-proxmox`.
  The prediction held. Receipt:
  `docs/evidence/gen2-fixpoint/01d17b206c5573291221aad8f26ce6bbbc46f9da3990ecd4a3c7e6a278bc2f7e.receipt`.
- `MEASURED`, Slurm 65416 at `e699b692d4` (before the review's fixes): also a
  fixed point, both `f50eeaced9b56d56ba845e3f7fe0b59815e679dc5e4cb5bc3f7c12d2538a031d`,
  6,666 s, peak 35,963,160 KiB. Its gen1 is byte-identical to the compiler
  built from that commit on the development machine, so the build reproduces
  across the two machines.
- The two fixes carried on this branch have their own receipts in #4182 (Slurm
  65469) and #4183 (Slurm 65470), both fixed points with IR parity.

The first job was submitted before the independent review, which then changed
the compiler. The order should have been the reverse; it cost one extra job.

## Unchanged bytes

`MEASURED` (`pharos_live_unchanged_bytes_gate.sh`): for sixteen programs (the
thirteen corpus programs, `examples/hello.sio`, `examples/epistemic_bmi.sio` and
the research fixture), with and without `-O` and with no ledger flag, 32 of 32
ELFs from this branch's compiler equal those of the `main`-built compiler. The
gate checks that two different programs give different ELFs and that `-O`
changes 15 of the 16, so that "identical" is not vacuous.

`MEASURED`: a program run with arguments after `--` that look like ledger flags
(`madaros run prog.sio -- --max-loss=3`) runs as on `main`. Before the review
the option scan did not stop at `--` and refused it.

This set contains no program that exercises either of the two fixes below; such
a program is expected to differ.

## What an independent review found

After the gates were green, a reviewer who had not written the code read the
branch at `e699b692d4` and reproduced ten findings with commands. All are fixed
in `7142c88dea`, `eb7935e919` and `466993fa30`; each fix has a check that fails
on the earlier compiler or launcher and passes now.

| Finding | What happened | Now |
|---|---|---|
| The falsifier fired | `cse` changed NaN bits under a `loss-free` ledger | reported as `rounding-shift`; G6 |
| The public entry point ignored both flags | `./bin/souc compile … --max-loss=loss-free` exited 0 on a prebuilt that predates the ledger | the launcher refuses the flag for a binary that lacks it |
| The `f32` loss was reported only for `as f32` | a typed `f32` binding, parameter, field or arithmetic kept `f64` bits with no event | event 111 at the type classifier |
| A refusal left files | an earlier ELF and ledger survived a refused run and still verified as admitted; a failed ledger rename destroyed the earlier ELF | nothing exists after a refusal or failure |
| A compilation that did not ask was refused | `run prog.sio -- --max-loss=3` | the scan stops at `--` |
| The ledger could overwrite the source | `--emit-loss-ledger c.sio` | usage error; symlink, directory and device paths too |
| Recording changed the file mode | `rwxr-xr-x` under `umask 077` | the umask is applied |
| Both verifiers admitted a basis swap | `census` edited to `event` gave `basis=event` | basis pinned per stage |
| Large `-O` programs overflow | refused with a misleading "budget exceeded … budget none" | same refusal, a first line that says what overflowed |
| Latent gaps in the core | an open bracket and a stray note were not flagged; the digest missed names and function metadata | flagged; covered, with a self-test per field |

The review also confirmed what held: the literal classifier on 3,400 generated
literals (no inexact literal called exact), unchanged bytes without the flags,
a note after every IR write in the thirteen peels, strict flag parsing on 25
edge cases, and deterministic ledgers.

It did not cover the ledger self-tests, the gate scripts, the Lean model, or
whether events 112 and 113 cover every lowering path that drops provenance.

## Defects found

Found while building this, each reproduced with a test that fails before and
passes after.

1. **Module-level initialisers folded by integer arithmetic on bit words**
   (`self-hosted/parser/items.sio`). `let A: f64 = 1.0` then
   `let B: f64 = A + 2.0` stored +inf. Through pure functions it affected
   integers too: with `fn f(a: i64, b: i64) -> i64 { a + b }` and
   `fn g(a: i64) -> i64 { let r = f(1, a); r }`, `let G: i64 = g(5)` stored 2.
   Fixed here and proposed for `main` in #4182.
2. **`f64` type aliases and refinements compiled as integers**
   (`self-hosted/ir/lower.sio`). `type Real = f64` with
   `fn twice(x: Real) -> Real { x + x }` returned +inf for 1.5. Fixed for scalar,
   array and reference uses here and in #4183. Five cases remain wrong and are
   recorded as KL-24, four of them with known-failure tests.
3. **The legacy route with `-O` emits a program that prints nothing.**
   `madaros -O --emit-tokens examples/hello.sio -o h.elf` exits 0 and writes an
   8,648-byte file that prints nothing; without `-O` the same command writes a
   working program. Not fixed: the route is outside version 1, is reached only
   with a debug flag, and which pass is responsible is `NOT ESTABLISHED`.
4. **`let a: f64 = 1e18446744073709551616` aborts the compiler** with
   `sounio: integer overflow (i64 *)` (the exponent accumulator in
   `parser_parse_float_token`). Loud, not silent. Not fixed: whether to diagnose
   or saturate is a maintainer choice.

A structural fact met on the way: the seed compiler reads the whole compiler
source into a 16,777,216-byte buffer. On the PR #4170 base the source was
16,754,525 bytes, 22,691 free, and the ledger could not be built there. `main`
had since dropped four modules from the import closure; this branch merges
`main` for that reason.

## What this does not establish

- That the instrumentation is complete. Closure holds at pass granularity for
  changes to the IR fields the digest covers. A pass that changed meaning
  without changing those fields would not be seen.
- That the front end, lowering or code generation are lossless. They are
  recorded on a census basis. Lowering reports three kinds of event; whatever
  else it does is argued by the census, which missed defect 2.
- That the optimiser's report is complete. Thirteen programs, and the thirteenth
  was found by a reviewer, not by the gates.
- Anything about the legacy route, the thin-unit route, `lean_single`, AArch64,
  GPU or FPGA targets. The flags are refused outside the x86-64 Linux `build`
  route.
- That every `f32` loss is graded. An `f32` suffix literal with no `f32` type
  written in the program produces no event.
- That the float test in `cse` misses no float merge (read and tested on three
  programs).
- Scalar floating point in code generation: SSE2, no scalar FMA and no x87 were
  found by reading. That search was not exhaustive.
- The failure branches after code generation (a failed rename, a failed ledger
  write, an unreadable ELF, a bind-mounted output): no test reaches them.
- A real overflow from a very large program; the gate lowers the capacity
  instead.
- Whether a kill during the ELF write leaves `<out>.pharos-tmp` behind, and the
  launcher's strict science-boundary mode combined with a ledger flag. Both were
  raised by the review and not reproduced.
- That an exact literal with more than 18 or 19 significant digits is reported
  as exact. It is reported as undetermined.
- A `Knowledge[T where { … }]` threshold literal: every such type is refused
  with E269 on this route, so no ledger could be produced for one.
- CI. The umbrella gate is wired into the job that builds a compiler from
  source; no CI run has exercised it.

## Decisions taken for the founder, and open ones

Approved on 2027-01-01 with the design: literals are reported, not graded; a
`census` stage may be admitted and is always labelled; the public surface is
`--emit-loss-ledger`, `--max-loss` and one diagnostic; the work is stacked on
#4170.

Taken by the author, for review:

- An `f32` value carried as `f64` is graded `rounding-shift`.
- A floating-point `cse` merge across swapped operands is graded
  `rounding-shift` (G6).
- After a refusal or a failed compilation with a ledger flag, a pre-existing
  output and ledger are removed.
- With a ledger flag the output and ledger paths must be regular files.
- `verify-ledger` exits 2 for silence regardless of the budget given to it,
  while the compiler admits silence under `--max-loss=unaccounted-silence`.
- Recording bypasses both caches instead of caching ledgers.

Open:

- Whether `-O` should be reachable from `bin/souc`. The whole-corpus differential argues no, until the nine programs above agree.
- Whether the raw binary should refuse every unknown option.
- Whether the lowerer should take types from the checker instead of classifying
  them by spelling (the cause of defect 2 and of KL-24).
