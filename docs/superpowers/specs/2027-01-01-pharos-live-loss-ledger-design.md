<!-- docs:meta
topic_id: repo.docs.superpowers.specs.2027-01-01-pharos-live-loss-ledger-design
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.superpowers.specs.2027-01-01-pharos-live-loss-ledger-design
-->

# Pharos Live: the compiler writes its own loss ledger

Status: approved by the founder on 2027-01-01 with the four author's
recommendations. The census (step 1) is done; see the addendum at the end.
Date: 2027-01-01
Base: stacked on PR #4170 (`feat/year2-four-pillars-pharos-ddc-unknown-silicon`), branch `feat/pharos-live-loss-ledger`.

## Intent

`FOUNDER_INTENT.md` names the erasure this targets: *"an optimizer suppressing the
structure it is supposed to study; a compiler or backend silently lowering away
scientific meaning"*, and states that *"the compiler is a scientific instrument
and part of the experiment"*.

Pillar I of Year 2 (PR #4170) built the **checker** for a loss ledger: a Lean
semilattice (`formal/SCPharosLossLedger.lean`), a Sounio verifier
(`tools/pharos/pharos_ledger.sio`) and a C++23 twin. The ledger it checks is not
written by the compiler. Measured on `ba87c0955b`:

- The "closed-world census of `self-hosted/ir/*.sio`" is `ir_census_lookup`, a
  table from **file name** to grade typed into the tool
  (`tools/pharos/pharos_ledger.sio:142`). It says nothing about which functions
  run during a compilation.
- The traces the gate verifies are heredoc TSVs written inside
  `scripts/ci/pharos_loss_ledger_gate.sh`, bound to the placeholder digest
  `0123456789abcdef…`. No trace comes from a compilation.
- `grep -rlE "max-loss|max_loss|loss_ledger|LossClass" self-hosted stdlib` returns
  nothing. The compiler has no `--max-loss`.

The wider pattern, measured with `git diff --numstat <merge-base> origin/<branch>`
over the four open PRs #4158, #4170, #4173 and #4177: 24 commits, about 28,000
added lines, twelve pillars plus the Year-1 vertical, and **no path under
`self-hosted/` or `stdlib/`**. Every pillar is a program written *in* Sounio
beside the compiler, with its own twin and its own Lean model. None changes what
`souc` does to a user's program, and so none has had to pay the fixed-point
receipt.

The daring step is therefore not a thirteenth pillar. It is to take one pillar
inside: **Madaros itself records, for each real compilation, what its passes did
to the numerical meaning of the program, and refuses when that exceeds a declared
budget.** The existing three-implementation checker then checks something real,
and the compiler is run on itself.

## Goals

- **G1. Route census (measured, not typed).** The set of functions that can change
  numerical meaning on the Madaros compile route, with and without `-O`, derived
  from call sites reachable from the compile entry points. It replaces the file-name
  table. It also lists every file Pillar I graded that has no caller on the route.
- **G2. Emission.** `souc compile <src> -o <elf> --emit-loss-ledger <path>` writes
  the events that occurred in *this* compilation, bound to the SHA-256 of the ELF
  bytes the compiler wrote.
- **G3. Refusal.** `--max-loss=<grade>` refuses a compilation whose composed grade
  exceeds the budget, with a new diagnostic code, leaving neither ELF nor ledger
  behind. This is new behaviour: `E420` refuses before compilation starts
  (`self-hosted/compiler/main.sio:3292`), whereas this refusal is known only after
  the passes ran, so the ELF is written to a temporary path and renamed on
  admission.
- **G4. Silence is detected, not assumed.** If a pass changes the IR and reports
  nothing, the ledger records `unaccounted-silence` for that pass. A stage that is
  not instrumented is named as such in the ledger. Neither can read as a measured
  `loss-free`.
- **G5. Verification by the existing checker.** The Sounio verifier, the C++23 twin
  and the Lean model accept compiler-emitted ledgers. The gate's heredoc traces are
  replaced by ledgers from real compilations.
- **G6. A falsifier that can fail.** On a corpus of floating-point programs: if the
  optimiser-stage events of the `-O` compilation compose to `loss-free`, the `-O`
  binary and the non-`-O` binary must print bit-identical results. The condition is
  on optimiser events only, because both binaries share lowering, code generation
  and literal conversion. One counterexample falsifies
  the ledger and is either a compiler defect or a missing instrument.
- **G7. Self-application.** The ledger of Madaros compiling
  `self-hosted/compiler/main.sio` is recorded as a measurement, and
  `gen2 == gen3` still holds with the feature compiled in.

## Non-goals

- New optimisation passes, or making an existing pass lossless.
- GPU, FPGA and AArch64 backends. Version 1 is Linux x86-64 native only.
- The `lean_single` engine.
- A proof that the instrumentation is complete. G4 gives closure at pass
  granularity for IR changes; G6 is evidence. Completeness stays `NOT ESTABLISHED`.
- Any change to the bytes emitted for a user program when neither flag is given.

## Anti-goals

These make the work a failure even if every gate is green:

- A ledger computed from names, tables or expectations instead of events.
- A default that prints `loss-free` when nothing was measured.
- Ledger bytes, digests or timestamps reaching the ELF, or any nondeterminism in
  the ledger.
- A test-only switch that makes the compiler miscompile in order to have a "crime"
  to catch.
- Delivering this as another standalone demo with a twin while `self-hosted/`
  stays untouched.
- Wording any result more broadly than its witness.

## Constraints

- **Fixed-point receipt.** Every path under `self-hosted/` and `stdlib/` is an
  input of the gen2 receipt (`scripts/ci/gen2_receipt_inputs.txt`). Each PR head
  needs its own Slurm receipt. Recorded costs: about 80 minutes and 33 GiB
  (receipt `da3a20b3`) up to 3 hours and 56 GiB (ADR-030). Plan compiler changes
  so that receipts are few.
- **Self-compilation does not pass `-O`.** Measured: no `-O` or `--optimize` in
  `scripts/ci/build_modular_madaros.sh`, `scripts/ci/madaros_fixed_point_gate.sh`
  or `scripts/lib/souc_invoke.sh`. `optimize` is opt-in
  (`self-hosted/compiler/main.sio:2217` and `:3309`). The self-compile therefore
  runs no optimiser pass, and its ledger consists of stage records only (see
  "Stages and basis"), unless G7 also runs an `-O` self-compile as a separate
  measurement.
- **The seed builds the compiler.** gen1 is built by the `lean_single` lineage
  (`scripts/ci/build_modular_madaros.sh:200`), so every new line under
  `self-hosted/` must be accepted by that seed. Nothing under `self-hosted/`
  imports `crypto::sha256` today; using it would be the compiler's first.
- **Caches.** The warm route loads cached lowered IR
  (`self-hosted/compiler/module_frontend.sio:8982`) and code generation has a
  native-code cache. A cached artefact has no events to report.
- Sounio rules: helpers before callers, `var`, `&!`, no Rust macros.
- Diagnostic codes come from the repository's registry; refusals in gates go
  through `scripts/lib/classify_compile.sh`.
- Evidence labels `MEASURED`, `DERIVED`, `OBSERVED`, `NOT ESTABLISHED` on every
  claim in the final dossier.

## Approaches

**A. Events at the rewrite site, with a digest closure check (chosen).** A function
that rewrites reports an event when it actually rewrites. Around each pass
invocation the driver takes a digest of the IR; a changed digest with zero reported
events becomes an `unaccounted-silence` event. The compiler already has the shape
of this: `OcpCleanupModuleReceipt` in `self-hosted/ir/opt_cleanup.sio` is a
per-compilation audit receipt, printed under a trace flag
(`module_frontend_print_rebracket_receipt`). It is a precedent for the shape only.
On the in-place route its counts are always zero, because the audit is not threaded
through the field-wise peels (`opt_cleanup.sio:10601`, by the code's own comment).
Cost: it touches passes and the driver, and pays the receipt.

**B. Translation validation: diff the IR before and after each pass and classify
the difference.** Complete for IR changes without touching passes. Rejected for
version 1: the classifier that decides whether a difference is a reassociation or
a rounding shift becomes a large new trusted component, it keeps two copies of the
IR in a compiler that already peaks at 56 GiB on itself, and it does not see
lowering or code generation. Its useful core, the before/after digest, is kept
inside A as the closure check.

**C. Convert the existing `[rebracket-native-v2]` trace text to the Pharos format
in a script.** No compiler change and no receipt. Rejected: that receipt covers
only exact-bitwise rebracketing, which is lossless by construction, so the ledger
would be trivially `loss-free` for every program, and the work would again sit
beside the compiler.

The founder delegated the choice; A is the author's pick.

## Design

### The ledger

A new module, `self-hosted/ir/loss_ledger.sio`, holds the state for one
compilation: an append-only list of events and a per-pass record of digests.

An event is `(pass_id, function_index, site, count, grade, bits)`:

- `pass_id`: a stable integer with one name table, defined once in the compiler and
  mirrored by the verifier. It identifies a rewriting function, not a file. The Lean
  registry is already keyed by `Nat` pass ids with a ceiling per pass
  (`formal/SCPharosLossLedger.lean:129`).
- `site` and `count`: a rewrite graded above `loss-free` is one event with its
  instruction index and `count = 1`. Rewrites graded `loss-free` (dead-code
  removal, copy propagation, jump cleanup and the like) are summarised as one event
  per pass and function, with `site = -1` and `count` the number of rewrites. The
  ledger is then bounded by passes × functions plus the lossy rewrites.
- `grade` and `bits`: the lattice Pillar I already defines, in rank order
  `loss-free`, `rounding-shift`, `reassociation`, `precision-demotion`,
  `provenance-collapse`, `unaccounted-silence`. Composition is `lossCompose` from
  `formal/SCPharosLossLedger.lean`; the compiler does not define its own.

Capacity overflow refuses the compilation. It never truncates.

Recording is active only when `--emit-loss-ledger` or `--max-loss` is present.
Recording bypasses the lowered-IR cache and the native-code cache, as
`--verify-claims` already does, and the ledger header says so. With
both absent the compile route must emit the same bytes as before for user programs;
a gate compares ELF digests of a fixed corpus before and after the change.

### Closure check

The unit of the check is the smallest pass the compiler itself distinguishes, per
function. Under `-O` the driver makes few calls, and one of them,
`opt_cleanup_function_mfi`, runs a research pass and thirteen peels per function
(`opt_cleanup.sio:10567`). Bracketing only the driver call would let one reported
event hide the silence of every other peel, so each peel is bracketed:
`digest_before → peel → digest_after` over that function's instructions. If the
digests differ and the peel reported nothing, the ledger gets
`(pass_id, function_index, -1, 0, unaccounted-silence, 0)`. Driver-level passes
(`inl_run_pass`, `lopt_optimize_module`, `tco_run_pass`) are bracketed the same
way. Digests are computed only when recording is active.

The negative control needs a new, test-only mask that suppresses a pass's
*reporting*. The existing skip mask cannot serve: its bits skip the peel itself.
With a reporter silenced the binary is unchanged, the ledger must say
`unaccounted-silence`, and `--max-loss` at any lower budget must refuse.

### Stages and basis

Without `-O` no optimiser pass runs, so an event list alone would be empty and
would compose to `loss-free` with nothing measured. The ledger therefore carries
one record per stage of the route (lowering, each optimiser pass, code generation),
and every record states its **basis**:

- `event`: the stage is instrumented; its grade is composed from what it reported
  in this compilation. `MEASURED`.
- `census`: the stage is not instrumented; G1 searched it for the transformations
  listed below and found none. The record cites the census revision. `DERIVED`.
- `none`: neither. The stage's grade is `unaccounted-silence`.

The verdict line carries the composed grade and the weakest basis among the
stages. Whether a `census` stage may be admitted by `--max-loss` is founder
decision 2.

### What reports events in version 1

G1 decides the list. The census is the first deliverable and needs no compiler
change. What is known before it:

- There is more than one `-O` route. The multi-module route calls
  `opt_cleanup_module_inplace` (`module_frontend.sio:8797`, `:8931`). The
  `compile()` fallthrough in `main.sio` calls `inl_run_pass`, `opt_cleanup_module`,
  `lopt_optimize_module` and `tco_run_pass` (around `main.sio:5617`–`5646`). A
  thin-link route also takes `optimize`. G1 states which route `souc compile` and
  `souc build` take on x86-64 Linux for one module and for several, and every
  route taken is instrumented.
- The peels include constant folding, SCCP, CSE and copy propagation
  (`ocp_mfi_const_fold`, `ocp_mfi_sccp`, `ocp_mfi_cse`, `ocp_mfi_copy_prop`).
  Whether any of them acts on floating-point operands, and with what rounding, is
  not yet read. `self-hosted/ir/const_prop.sio` has `cp_fold_binop_float`; whether
  it has a caller on a route is for G1.
- `ocp_mfi_integral_center_pass` runs first in every function under `-O`, behind
  `SOUNIO_RESEARCH_EXACT_INTEGRAL_CENTER`, and its banner says IEEE bit identity is
  not selected. It gets its own pass id. If it changes float bits, it is the
  positive control for G6: a real rewrite, already in the compiler, that the ledger
  must report and the differential must see. No miscompile is planted.
- No call to the e-graph or `auto_vectorize` was found on a route. That is a
  narrow search, not a census. If G1 confirms it, Pillar I's table grades files
  that are not on any route, and the dossier says so.
- Lowering and code generation are not yet examined. G1 must answer, with file and
  function, whether any step on the route (a) converts a float literal, (b) narrows
  a float implicitly, (c) contracts a multiply-add, (d) reorders float operations,
  or (e) drops a `Knowledge` channel (`val`, `err`, `u`, provenance) that the source
  did not ask to drop. Each "yes" is an event site. Each "no" is recorded as
  measured, with the search that established it.

### Prediction and falsifiers

Stated before building, in the repository's habit:

- **Prediction.** With the research pass off, every optimiser rewrite under `-O`
  is lossless, so optimiser events compose to `loss-free` on the whole corpus and
  the `-O` and non-`-O` outputs agree bit for bit. With the research pass on, at
  least one corpus program shows a float difference and its ledger is above
  `loss-free`. The self-compile ledger has no stage above `rounding-shift`. The
  author holds the first claim with low confidence: the float behaviour of the
  folding peels has not been read.
- **Falsifiers.** A corpus program whose `-O` and non-`-O` outputs differ in any
  bit while its ledger says `loss-free` (G6). A pass that changes the IR digest and
  reports nothing on a real compilation (G4). An event above `rounding-shift` in
  the self-compile ledger (G7). `gen2 != gen3`.
- If the prediction holds, the result is not "nothing happened". It is the first
  measured statement that this compiler performs no lossy rewrite on its route, and
  a mechanism that keeps the statement true when `egraph`, `loop_opt` or
  `auto_vectorize` are wired in.

### Emission and binding

The ledger is a sidecar file, deterministic, ordered by function index and then
site. It carries a schema version, the compiler version string, `optimize=0|1`, the
stage records with their basis, the events, the verdict line, `cache=bypassed`,
and the SHA-256 of the ELF. The digest is computed by the compiler, not by a
script, over exactly the bytes it wrote. The ELF is streamed to the output path
(`native/codegen_x86_linux.sio:25632`), so the digest hooks there or re-reads the
file. Which SHA-256 implementation the compiler uses is the builder's choice,
within the seed constraint above.

Nothing about the ledger is written into the ELF.

### Refusal

`--max-loss=<grade>` compares the composed grade with the budget using `lossLe`.
Over budget: a new diagnostic, exit code non-zero, and neither the ELF nor the
ledger exists afterwards (temporary path, renamed on admission). With `--max-loss`
absent nothing is refused. `build` and `compile` parse their flags in different
places (`main.sio:3268` and the options parser near `:3955`); both take the new
flags.

### Checker

The Sounio verifier and the C++23 twin change their registry from file names to
pass ids and read the compiler's sidecar format, including stage records and basis.
The Lean model is already keyed by pass id; it gains the basis and the rule for the
verdict line. The gate
compiles real programs and verifies their real ledgers. The heredoc traces and the
placeholder digest are removed.

### Self-application

Two measurements, each with a receipt:

1. Madaros compiling `self-hosted/compiler/main.sio` with `--emit-loss-ledger`,
   as the build does (no `-O`).
2. The fixed-point gate on the PR head: `gen2 == gen3`, IR parity pass.

An `-O` self-compile with its ledger is a separate, optional measurement. It is not
a fixed-point claim.

## Order of work

1. **Census (G1).** Script and document only. No receipt. This can be reviewed and
   can change the list in "What reports events" before any compiler change.
2. **Ledger core, closure check, emission flag.** First compiler change.
3. **Event sites** from the census.
4. **`--max-loss` refusal** and its compile-fail controls.
5. **Checker migration** to pass ids and real ledgers; gate rewrite.
6. **Differential corpus (G6)** and the silenced-reporter control (G4).
7. **Self-compile ledger and fixed-point receipt (G7)**; dossier with labels.

Steps 2 to 4 land as one compiler change where possible, so one receipt covers
them.

## Decisions that belong to the founder

1. **Does an inexact decimal literal count as a loss?** `0.1` is rounded by the
   compiler when it becomes binary64. Counting it is faithful to "numerical error
   is a fact" and makes `--max-loss=loss-free` mean "every literal is exactly
   representable". It also puts nearly every floating-point program, and nearly
   anything that imports `stdlib`, at `rounding-shift` or above. The conversion
   happens in the lexer and parser (`lexer/numparse.sio`, `parser/exprs.sio`), where
   there is no function index, so its site is a source position.
   Author's recommendation: in version 1 the ledger **reports** inexact literals in
   a section of their own, with source positions and a count, and does **not**
   compose them into the grade. Nothing is hidden and nothing is refused on their
   account; whether they enter the grade is decided after the numbers are seen.
2. **May a stage be admitted on a census basis?** Lowering and code generation are
   large, and version 1 will not instrument all of them. If only `event` stages may
   be admitted, `--max-loss` refuses every program until they are instrumented. If
   `census` stages may be admitted, a program can pass with part of its route
   argued by a static search instead of measured.
   Author's recommendation: admit, with the weakest basis printed in the verdict
   line and in every dossier, and never described as measured.
3. **Public surface.** The flag names `--emit-loss-ledger` and `--max-loss`, and
   the allocation of one new diagnostic code.
4. **Base.** This stacks on PR #4170 because the checker lives there. If #4170 is
   not going to merge, the three checker files are carried into this branch.

## Author's calls

Made without asking; correct any of them:

- Approach A with the digest closure check, bracketed per peel and per function.
- Lossless rewrites are summarised per pass and function; lossy ones are itemised.
- Recording bypasses both caches.
- G6 conditions on optimiser events only.
- The negative control silences a reporter, through a new test-only mask, instead
  of planting a miscompile. The positive control is the existing research pass, if
  the census finds that it changes float bits.
- Version 1 is x86-64 Linux, Madaros only.
- The ledger is a sidecar and never enters the ELF.
- The prediction above is written down before the census.
- The design lives in its own worktree, `/data/devsounio/work/pharos-live-ledger`,
  because another session is committing in the wave-3 worktree.

## Left to the builder

Event capacity and the overflow diagnostic text; pass-id numbering; the exact
sidecar syntax, provided the three checkers parse it identically; which digest
function the closure check uses (it is internal and need not be SHA-256); the
contents of the differential corpus, provided it exercises every pass on the `-O`
route and includes non-associative and cancellation-sensitive float expressions;
the diagnostic code number, per the registry; where the census script lives.

## What this does not establish

- That the instrumentation is complete below pass granularity.
- Anything about builds that take a cache: the ledger describes the uncached route.
- That a `census` stage is lossless. It says a stated search found no lossy
  transformation in it.
- Anything about backends other than x86-64 Linux native.
- That a `loss-free` ledger implies the program computes what its author meant.
  It says the compiler's rewrites did not change the numerical meaning the lowered
  IR had.

## Addendum, 2027-01-01: what the census changed

The census is `docs/audit/PHAROS_ROUTE_CENSUS_2027-01-01.md`. It changes this
design in these ways; the plan carries them.

- **Scope is routes R1 and R2**, the `build` verb. `souc compile` is the same
  route. The legacy route R5 and the thin-unit route, where `inl_run_pass`,
  `lopt_optimize_module` and `tco_run_pass` run, are not instrumented, and the
  ledger flags are refused on them.
- **`-O` is not reachable from `souc compile` or `souc build`**: the wrapper refuses
  it. The ledger flags are added to the wrapper; `-O` is not. Exposing `-O` is a
  separate decision.
- **Lowering is not silent.** It reports three kinds of event: an elided `as f32`
  (`rounding-shift`), a `Knowledge` operation whose result has no provenance, and a
  constructor whose `prov` is discarded (both `provenance-collapse`). A program
  that does epistemic arithmetic therefore composes to `provenance-collapse` today.
  That is what the compiler does, and the ledger says so.
- **A front-end stage (100) is added**, on a census basis, for literal conversion
  and the parser's fold of module-level initialisers.
- **The positive control exists.** The research pass changes a float result on an
  existing fixture, from `0.000000` to `1.000000`.

What happened to the prediction so far: on twelve programs, `-O` changes the ELF and
no `f64` bit (first part holds on that corpus); the research pass produces a real
difference (second part holds on one fixture). The third part and the fixed point
are not yet measured.

Two defects were found by the census and are not part of this design:

1. The parser folds float module-level initialisers with integer arithmetic on the
   bit patterns: `let A: f64 = 1.0` and `let B: f64 = A + 2.0` store `+inf` in `B`,
   with `check: OK`. Fixed on `fix/global-float-init-fold`, from `origin/main`.
2. The legacy route with `-O` writes a non-executable file that prints nothing for
   `examples/hello.sio`. Not fixed; the responsible pass is not established.

One more decision for the founder, with the author's call in the plan:

5. **How is "`f32` is carried as `f64`" graded?** The source asks for binary32
   rounding and does not get it. No bit is lost, but the numerical meaning changes.
   The author grades each elided `as f32` as `rounding-shift`.

## Addendum, 2027-01-01: what building it changed

The result is in [`docs/audit/PHAROS_LIVE_DOSSIER_2027-01-01.md`](../../audit/PHAROS_LIVE_DOSSIER_2027-01-01.md).
Where the built thing differs from this design:

- The refusal code is E448. E446 and E447 belong to ADR-034.
- The prediction was wrong in two of its three sentences. The first ("every
  optimiser rewrite under `-O` is lossless") was falsified by an independent
  reviewer's program: `cse` merges a floating-point `a + b` with `b + a`, which
  changes a NaN payload. It is now reported as `rounding-shift`. The second
  named "a corpus program" where the difference shows only on the research
  pass's own fixture.
- Lowering reports an `f32` value carried as `f64` wherever the type is
  classified, not only at an `as f32` cast. With that, the compiler's own
  self-compile ledger is `rounding-shift`, not `loss-free`.
- After a refusal nothing exists at the output or ledger path, including files
  left by an earlier run. The plan had said "untouched"; this section's
  "neither the ELF nor the ledger exists afterwards" is what is implemented.
- With a ledger flag the launcher refuses a compiler binary that predates the
  ledger, because such a binary ignores the flag.
- The verifier pins each stage's basis. A version-1 ledger never has a verdict
  basis of `event`.
- Two miscompiles were found in census-basis stages and fixed (#4182, #4183).
  A `census` basis is not a correctness claim.

