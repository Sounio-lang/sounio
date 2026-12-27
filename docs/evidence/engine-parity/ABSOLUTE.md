<!-- docs:meta
topic_id: repo.docs.evidence.engine-parity.absolute
authority: repo_only
audience: users
last_validated: 2026-12-27
validated_by: slurm-57822
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.engine-parity.absolute
-->

# Removing the historical engine parity baseline

## Acceptance

Start at d4d9e1b0c7409de28e4c006e92ae73c35923abcd. Preserve all 3,043
selected paths, including the 551 rows of tests/engine_parity_baseline.txt.
Cover later additions too. The original gate permits equal stdout with
different process status. Require two successful builds per engine, two
stable executions, identical stdout bytes and identical exit status.
A rejection, a missing artifact, a signal, a deadline or a failed repeat
cannot count as a running agreement. Keep the 120-second deadlines and
8,000,000 KiB build limit. Run each scientific oracle separately because
the same wrong answer can be reproduced by both engines.

## Work sequence

1. Build Madaros from the pinned checkout and retain separate observations
   for each engine and path. Run the original gate as a control. Slurm 56854
   recorded 1,102 engine observations. Of the lean_single compilations,
   519 failed. On Madaros 17 failed and six executables lacked fixture
   libraries. These are overlapping populations.
2. For E035, check the signatures transitively, including local helper
   functions. Keep each certificate calculation and expected fingerprint
   intact. Verify a missing or unrelated effect still fails. Run the
   closed-list accusation gate without raising its ceiling.
3. Isolate host dependencies. Build and load the existing dynamic-link
   fixtures for both engines. Test symbol resolution and alignment.
   Preserve CUDA diagnostics and the EL+ measurements on stderr, keep the
   time bounds and compare all deterministic outputs without filtering.
4. Exercise compiler features by family. Start with memory ownership,
   signed widths, arrays, generic calls, effects and closures. Check
   overflow, high limbs and sign extension separately. Keep fail-closed
   checks on operations outside each implemented domain. Validate math,
   GUM, noise symbols and Knowledge against their own oracles. Where two
   contracts disagree, preserve the original refusal test and its default
   diagnostics. Never disable a checker to obtain a runnable pair.
5. Regenerate the seed with the official script after founder authorization.
   Check independent bootstrap, fixed points, source-built Madaros, all
   negative controls and both suites. Retire rows only from a complete
   successful run. Recheck the empty reference on a clean checkout and
   through GitHub on the merged revision. Publish path-level evidence and
   distinguish execution agreement from diagnostic conformance.

## Paired validation, 2026-12-26

The original ledger stays fixed at 551 inputs. The regression baseline now
contains the 12 controls that still lack a running pair. Each has a separate
`tests/run-pass/parity_pair_*.sio` witness. The nightly verifies both groups
and prints separate counts. A partner cannot change the original verdict.

The first paired run (Slurm 57485) and the
[GitHub nightly](https://github.com/Sounio-lang/sounio/actions/runs/51989133953)
at `b0aff3a2bde74d64f41091c3be56bcb29b4534fa` both reported 3,045 agreements
across 3,057 paths. The 3,045 earlier verdicts were unchanged and all twelve
new partners agreed. No differences in output or status, timeouts, missing
paths or unstable repeats were recorded among the running pairs. All twelve
original contracts passed their independent checks. The raw absolute
criterion still fails on the twelve original controls.

The [pair checker](../../../scripts/ci/engine_parity_pairs.py) verifies the
original source hashes and the required diagnostics or successful execution
for each engine. It checks the partners against explicit output and zero
exit status. Six noise-set partners also require a Madaros trace with the
default checker. The source-cap witness reaches the last supported source,
while the original crosses that boundary and must trigger E178 and E230.

The MPFR partners test passage of 53 binary128 and 49 binary256 payloads
through a function and compare the returned limbs with the vector files.
They make no claim of native literal support. The binary256 arithmetic
partner uses four limbs and implements multiplication by three by exact
addition for the fixture values. The binary128 ABI partner uses typed
arguments and explicit limbs. The global initialization partner orders the
writes in main. The collection partner constructs a real Seq.

## Review regressions

The original fixture list omitted libkl14d_dl.so. Both engines printed
`FAIL open` and exited 1. The worker now requires a successful indirect
call and exact `kl14d_dlopen: PASS` output. The comparator suite includes
equal failure messages and equal nonzero exits as negative controls.

Before the repair, the scalar field check in `seq_uncertain_layout.sio`
returned 11 on Madaros and 0 on lean_single. Both now return 0. The test
also reads both ordinary struct elements and wrapped Knowledge elements.

For independent readings x and y of variance 1 and 4, lean_single used to
return 2 for the variance of `x + ((x))` and 10 for `x + x + x`. Both
engines now compute 4 for the first expression and reject the second
with E230. The nested overlap `x + (y + x)` is also refused. Adding y to
the doubled x in either order gives variance 8. These probes cover direct
additive expressions and do not establish general alias analysis.

The seed was regenerated by the official script in Slurm 57819. The
[separate Sporos receipt](sporos-ddc.json) records equality with generations
two through seven and 1,649 nonempty function intervals. The earlier
experimental run below predates this installation and the 12 partners.

## Validation after review

At `7d670e551c9612704f784ed33d8a68504aedad59`, Slurm 57610 and the
[GitHub dispatch](https://github.com/Sounio-lang/sounio/actions/runs/52005016632)
reported 3,047 execution agreements in 3,059 paths. All 3,057 prior
verdicts were preserved. Both new programs agreed. The absolute comparison
returned 1 with exactly twelve original nonagreements and no missing paths.
The independent control checks passed for all twelve originals and partners.
Slurm 57619 reran all four shards after a TaskProlog failure before shard 1
in 57609. The suite reported 2,410 passes, zero unexpected failures, 34
known failures, 43 unexpected passes, 28 tolerated vacuous annotations
and 2,540 skips. Ontology and observe fixtures passed.

## Composition with OP2

The tested compiler at `a46030b8d24dd668a0fe11528347832c185135bf`
includes main through `a6a76f03db9d79959bb5c63ca641acf5b4ed1274`
(live OP2 projections). Slurm 57649 reproduced the 57610 matrix byte
for byte. The [new nightly](https://github.com/Sounio-lang/sounio/actions/runs/52011749705)
also observed 3,047 agreements across 3,059 paths with zero divergent
executions, unstable results, timeouts or missing paths. It recorded
539 of 551 historical agreements, 12 of 12 original contracts and
12 of 12 executable partners. Slurm 57648 reproduced the suite counts
above and passed ontology, observe fixtures and the native fixed point.

The clean Madaros build matched Gen1 in Slurm 57647. Both engines passed
the sequence, loader, independent and repeated reading probes and rejected
the two overlapping sums. The Correlated and noise trace gates passed.
The robust_many kernel checked 36 plans. OP2 producer replay checked
55 packets (44 accepted and 11 E091 refusals) and Lean checked 497 trials.
The caller-relative replay accepted the original certificate and detected
the edited copy. These results cover the merged OP2 sources. They do not
cover changes in other branches to captured values or temporal precision.

## Cross-target validation

Revision `154647b2ccae443a3f58c2d5a1c6b0046dab50c3` adds AArch64
checking of additive overlaps and validates the model family, policy and
subject of a scalar Contest lift. Slurm 57823 ran 497 negative inputs on
the two lean_single targets. There were 465 matching refusals and 32
out-of-scope inputs with no new divergence, diagnostic drift or instrument
failure. The Linux runtime proof recorded 98 passes, one skip and zero
failures. The unmodified bridge chain returned 42. The grouping witness
also ran successfully under qemu-aarch64.

Slurm 57821 repeated the four suite shards with the same counts and passed
ontology, observe fixtures and the seed fixed point. Slurm 57822 and the
[hosted run](https://github.com/Sounio-lang/sounio/actions/runs/52025987145)
reported 3,047 agreements over 3,059 inputs. The 57822 matrix matches
57649 byte for byte. The two builds of Madaros in 57820 and 57822 matched.
The OP2 panel, kernel trials, path replay, Correlated gate, five noise
witnesses and robust_many kernel passed again with the rebuilt compiler.

The [path results](paired-run.tsv) use the worker verdict and source path
as tab-separated columns. The [summary](paired-run.json) binds the matrix
digest to the tested revision and both compiler digests.

## Temporal precision composition, 2026-12-27

The validation branch combines `3243f56fb2`, main through `ee2de284f4`
and temporal precision `a942f1c0f0`. This is a separate measurement on
`dbb2a8846c3066ed7845ce955069baa183e0111d`. The [fixed point](../gen2-fixpoint/582cef1c0490df6762d2dd72a816e55ac16170ac494c5dfb20f5b3d72cbfd51b.md)
applies only to its compiler input key. It does not replace the receipt
for the standalone parity changes.

Slurm 57933 matched the [published matrix](paired-run.tsv) byte for byte.
The [composition digests](temporal-composition.json) identify both binaries.
The [hosted run](https://github.com/Sounio-lang/sounio/actions/runs/52048018311)
agreed on all totals, including 539 historical execution agreements,
12 executable partners and 12 original contracts. Slurm 57932 passed
the four shards, ontology and observe fixtures with unchanged suite totals.
The temporal precision gate checked 36 plans, 144 histories and 11 controls.
The language gate verified E450, and filtration prefix, correlated readings,
noise traces, OP2 producer, 497 kernel trials and path replay all passed.

## Original experimental results, 2026-12-26

**Absolute parity failed.** The ordinary regression comparator passed on
the same observations. No path disappeared, timed out, changed between
repeats or produced a different stdout or exit code when both engines ran.
Of 3,045 paths, 3,033 agreed, five ran only on lean_single, one ran only on
Madaros and six ran on neither. The two new programs are
`f128_branch_literal_precision.sio` and `seq_uncertain_growth.sio`.
All four previously unlisted failures now agree.

| Historical verdict | Rows | Now agree | Still blocked |
| --- | ---: | ---: | ---: |
| MADAROS-ONLY | 512 | 511 | 1 |
| LEAN-ONLY | 15 | 10 | 5 |
| DIVERGE | 15 | 15 | 0 |
| NEITHER | 8 | 2 | 6 |
| NONDETERMINISTIC | 1 | 1 | 0 |
| Total | 551 | 539 | 12 |

The [historical ledger](absolute-historical.tsv) joins the repeated
job 57158 verdicts to the independent job 57164 observations by path.
Each build and exit column is a process status. NA means no execution.
A dash means there was no stdout to hash. Empty stdout from an execution
has the SHA-256 of zero bytes. The independently computed verdict matched
all 551 rows. SHA-256 of the complete sorted verdict TSV from 57158
was `53b9bef2575827f27af00c5b7d7d3d1e421cf9dbb78f9cba4e857014085a697d`.

## Validation on Linux x86-64

The pinned control (56851) reported 2,488 agreements out of 3,043,
the 551 historical rows and four additional Madaros-only programs.
The experimental compiler revision is `d6daedad54`. All 432 compiler,
gate and test inputs in the Slurm overlay were checked byte for byte
against the worktree. The blocked-thread
probe was tested separately. The workflow hook has not run on GitHub. Job 57173 includes the subsequent removal
of a stale parser tolerance in `945cad6c19`.

* Job 57158 built Madaros from source without a build cache. Starting at
  the committed lean_single seed, rounds two and three were identical.
  The candidate SHA-256 was
  `161e0c9c1665d9e3e64c0abd69665bd8837f60807a0c7e61d2afaf48271ce5f5`.
  The Madaros SHA-256 was
  `cbac1aad2116c27bcda2e2135b0a92b0c8115edb8ae8a671d97735405568cd9e`.
  Job 57160 separately ran the fixed-point gate with this candidate
  supplied as the experimental seed and checked the resulting ELF by
  byte comparison. No tracked bootstrap binary changed.
* Job 57164 independently recorded both engines on all 551 paths once.
  On all 409 transitive Mod repairs, both engines matched the original
  Madaros observation from job 56854, including exit status.
* Job 57160 measured 205 directed agreements and passed the effect
  closed-list gate at 2,569. Job 57161 recorded 5,176 build outcomes
  across 1,294 compile-fail sources, including fixtures and engine-specific
  tests. There were zero newly accepted inputs. The raw counts of accepted
  sources changed from 278 to 266 on lean_single and remained 36 on
  Madaros. This comparison does not verify every diagnostic string.
* Job 57162 passed the noise trace, anti-garbling, correlated effect and
  global initializer identity gates. Job 57163 passed nine wide-float
  stages. The BSS gate and both blocked-thread exit probes passed.
  Before exit_group the lean_single probe printed its handshake and
  timed out (124). The corrected probe returned 37 on both engines.
  These checks do not demonstrate a GPU kernel launch.
* The canonical suite partitions (57165, 57173, 57167, 57168) cover all
  5,039 inventory entries exactly once. The harness reported 2,394
  passes, zero unexpected failures, 34 known failures, 43 unexpected
  passes, 28 tolerated vacuous annotations and 2,540 skips.
  The parser pointer case passed after removal of its full-suite
  exception. No parity baseline entry was removed.
* The comparator and worker tests passed 13/13. The known-failure
  pin gate and the measure correspondence gate passed. No AArch64,
  macOS or GitHub run is certified by these Linux observations.

To reproduce the execution criterion, build Madaros with
`scripts/ci/build_modular_madaros.sh`, set `SOUNIO_PARITY_MADAROS`
and `SOUNIO_PARITY_LEAN` to the two fresh ELFs, and run
`bash scripts/ci/engine_parity_gate.sh --absolute` with the default
120-second timeout. This mode disallows a subset or a baseline update.

## Why the original execution target is still open

The following twelve original files were replayed with the default settings
in job 57162. The standalone control gates ran separately. A check-only
success never counts as a running pair. All paths below are relative to
`tests/run-pass/` and have suffix `.sio`.

| Witness | Required behavior or observed obstacle |
| --- | --- |
| `ns_call_projection_top_trace`, `ns_env_join_overflow_trace`, `ns_loop_widen_top_trace`, `ns_source_cap_unknown_trace`, `ns_unknown_absorb_trace` | `scripts/ci/ns_dataflow_trace_gate.sh` requires E230 on each original with the default checker. Its diagnostic-only trace with the refusal disabled cannot certify a default execution. |
| `ns_indirect_call_top_trace` | The indirect call intentionally loses provenance. Madaros reports E002 and E230. The witness allows fail-closed rejection. |
| `vec_new_nonexistent_type_eval_zero` | The test documents fabrication before the fix and requires a hard error after it. Madaros emits E266 and lean_single emits E200. |
| `madaros_global_zero_initializer_order` | The seed must run the effectful initializer in source order in `bss_zero_pages_gate.sh`. Madaros refuses effectful global calls with E309, also required by `tests/compile-fail/global_init_effect_call_refused.sio`. |
| `f128_lean_single_binary128_calls` | The seed implements mixed literals and casts. Madaros reports E004 and E248. The two `f128_cast_*_unimplemented` controls pin the cast refusal. |
| `f128_v0b_literal_smoke`, `f256_v0b_literal_forms` | V0-B checks generated MPFR literal probes. The generator pins the original sources. Madaros rejects non-exact binary128 literals during lowering. A Madaros executable for the binary256 identity probe does not establish binary256 support in lean_single. |
| `f256_v0e2_arith_check` | V0-E.2 permits checking the surface. V0-E.4.1 requires refusing unsupported binary256 arithmetic during lowering. Both engines refuse compilation. |

At least five rows require rejection and successful execution of the very
same input under the same defaults. A count of zero for these originals
would contradict the dataflow gate. The paired checks above retain these refusals and report executable partners separately.

## Correctness beyond equality

Both engines return 1 on
`solver_portfolio_lorenz_i256_cover_child1_obligation_seed_v168_imported.sio`.
The first receipt computes 391530755 while the test expects 455287687.
This is a pre-existing scientific oracle failure. The expected value,
calculation and status remain intact. Counting equal nonzero statuses
measures engine agreement only.
