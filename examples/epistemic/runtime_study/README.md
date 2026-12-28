<!-- docs:meta
topic_id: repo.examples.epistemic.runtime-study.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.epistemic.runtime-study.readme
-->

# Studies identified at acquisition time

The [writer](writer.sio) and [reader](reader.sio) use the byte length of
`study.dat` as a synthetic external study number. The two programs are
compiled independently. Run from the repository root with a source build
that includes runtime studies.

```sh
source scripts/lib/resolve_souc.sh
sounio_require_souc
work=$(mktemp -d)
src=examples/epistemic/runtime_study
for name in writer reader discover pair; do
    "$SOUC_BIN" build "$src/$name.sio" -o "$work/$name"
done
(
    cd "$work"
    printf '%42s' '' >study.dat
    ./writer
    ./reader
    printf x >>study.dat
    ./reader
    ./discover
    ./pair
)
# study 42 contrast -7
# study 42 contrast -7
# study 43 failure 1
# study 42 contrast -7
# 12 -1 42
```

## What the type guarantees

`EvidenceAttempt<FCausalEffect,RuntimeStudy>` carries a fixed family
and one study ID selected during execution. The checker distinguishes
this type from every statically indexed attempt, including S42. Two
values of the runtime type can have different IDs. When a calculation
requires the same study, compare their IDs as in [pair.sio](pair.sio).

* `try_study(id,"FCausalEffect",12,5)` checks the relation without file IO.
  Positive i64 IDs through 9223372036854775807 are accepted. Invalid IDs
  become domain failures.
* `try_record_study(id,"FCausalEffect",path,12,5)` and
  `replay_study(id,"FCausalEffect",path)` require Epistemic and IO.
  Each returns a linear attempt. The writer reports unconfirmed publication
  as failure 1, including when the name already exists. The reader checks
  the full requested ID and the local relation before delivering a witness.
  They use the same [V4 file format](../evidence_records/README.md) as
  the statically indexed operations.
* [`discover_study("FCausalEffect",path)`](discover.sio) requires Epistemic
  and IO. Use it when the family is known but the study ID is stored only
  in the record. The optional named `ceiling` follows the same rules as
  replay. The compiler reads the ID from the same buffer as the observations,
  requires a positive i64, matches the rest of the contract and recomputes
  the result. The attempt exposes the ID only on success. Both malformed
  records (failure 1) and false premises (failure 2) report ID zero.
  A different positive ID on an otherwise valid record is accepted as a
  different study. Use `replay_study` to enforce a known ID. Neither operation
  authenticates the issuer.
* `resolve_study(t,accepted,failed)` consumes the attempt once. The two
  [handlers](handlers.sio) take the i64 ID followed by a witness
  or a linear failure for the declared family. For operations with a requested
  ID, that ID is returned even when invalid. Discovery has no requested ID.
  `resolve_evidence` remains available for handlers that only need the packet.
* `study_id` projects the ID from a runtime witness or a frozen runtime
  payload. Static payloads use `seal_id` and `seal_family`.
  `runtime_payload` packs a static payload into a new runtime payload with
  the same family, metric, scalar and ID. It accepts no replacement ID.
  The original static value remains usable.

The pair example uses two equal charges. The join sums them only when both
IDs equal the expected maximum. It reports −1 for an adjacent ID. On an
invalid request the worker supplies a separately validated charge from
study 42. The join reports 42 so that this recovery is observable. This
is a policy chosen by the example. Applications must decide whether a
reserve is appropriate.

## Require independently supplied observations

Use `replay_study_inputs` when an independent manifest identifies the
acquisition that a file must describe. For example, observations 12 and
5 give the same signed contrast as 13 and 6. The following call can
accept the first pair only.

```sio
let attempt = replay_study_inputs(42,"FCausalEffect","contrast.evd",12,5)
print_int(report(attempt))
```

The arguments follow `try_record_study` including the optional final
`ceiling:` literal. Supply the full natural arity, in order, as i64
expressions. The checker requires IO and Epistemic and returns a linear
`EvidenceAttempt<Family,RuntimeStudy>`. The study, path and observations
are evaluated once in that order, even on a missing file or invalid ID.
The decoder compares the observations immediately after the V4 header
and local program. A mismatch returns failure 1 with the requested ID.
Only matching observations reach the normal computation, premise and
signed claim checks. The operation never publishes a file. Existing
`replay_study` continues to take observations from the record.

### Instrument and sample example

[acquire.sio](acquire.sio) and [verify.sio](verify.sio) compile separately.
They use [instrument.sio](instrument.sio) to read exactly 20 ASCII
digits from stable regular files. Each of five fields has four digits.
In order they give the study, device, sample, missed readings and
scheduled readings. IDs and the schedule must be positive. A successful
result is the missed count per thousand rounded down. The example
prints the negative failure code on rejection.

```bash
source scripts/lib/resolve_souc.sh
sounio_require_souc
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
work=$(mktemp -d)
for name in acquire verify;do
    "$SOUC_BIN" build "examples/epistemic/runtime_study/$name.sio" -o "$work/$name"
done
(
    cd "$work"
    printf 00420017002300030020 >observed.dat
    ./acquire
    printf 00420017002300030020 >expected.dat
    ./verify
    printf 00420017002300060040 >expected.dat
    ./verify
)
# 150
# 150
# -1
```

Both rates equal 150. The second manifest asks for different counts.
Changing just the device or sample also rejects the record. The
manifest must come from a trusted independent channel. Supplying both
files from the same untrusted source cannot establish origin. The device
and sample are explicit model inputs. The resulting witness retains
the family and study, without separate device or sample type indices.
This example provides neither physical device authentication nor
freshness. Keep files stable during size checks and reads.

Run `bash scripts/ci/runtime_study_gate.sh` with a rebuilt compiler.
The Lean model in `formal/BoundObservations.lean` proves exact vector
agreement given equal contract lengths, using the existing signed
delivery theorem. File IO, generated machine code and the provenance
of expected values are outside this proof.

## Check sample age and provenance at replay

Use the V6 operations when a record must match a particular acquisition
and the caller has a trusted reference tick. [window.sio](window.sio)
uses study 42, device 17, acquisition sequence 23 and capture tick 100.

```sio
let attempt = replay_sample_at(42,"FCausalEffect","sample.evd",
    17,23,100,110,10,12,5)
print_int(report(attempt))
```

* `try_record_sample(id,family,path,device,sequence,captured,inputs...)`
  publishes a V6 record. The ID, device and sequence are positive i64
  values. The capture tick is a nonnegative i64. Invalid stamps fail
  before publication.
* `replay_sample_at(id,family,path,device,sequence,captured,now,max_age,inputs...)`
  requires the exact same stamp, study, model contract and ordered
  observations. The caller sets the reference tick and age budget.
  Neither policy value comes from the file.
* Both calls require Epistemic and IO and return a linear
  `EvidenceAttempt<Family,RuntimeStudy>`. Built-in and source models
  accept their natural input count and an optional final `ceiling:`
  literal. The ceiling applies to observations only. Invalid time,
  mismatched identity or file errors use failure 1. A failed model
  premise uses failure 2 after the record and time checks.
* The validity interval includes both endpoints. The reader requires
  `0 <= captured <= now` and `now - captured <= max_age`. Zero age
  therefore permits only the capture tick. Negative age always fails.
  The compiler checks order before subtraction and never adds the budget
  to the capture tick.

V6 keeps the V4 decimal encoding. Word 1 (zero based) is 6. After the
last local instruction and before the first observation come three
additional words in order, device, sequence and capture tick. The signed
claim remains last. V4 readers cannot consume V6. The V6 reader rejects
other versions, including the V5 calibration format.

```bash
source scripts/lib/resolve_souc.sh
sounio_require_souc
work=$(mktemp -d)
"$SOUC_BIN" build examples/epistemic/runtime_study/window.sio -o "$work/window"
(cd "$work" && ./window)
# study 42 contrast -7
# study 42 contrast -7
# study 42 failure 1
# study 42 failure 1
```

The application must obtain the stamp independently, use a common
epoch and tick unit, and supply a trustworthy reference time. This is
an age check at the supplied instant. The witness retains the existing
runtime study type. It does not expire automatically after delivery.
The file format does not authenticate the instrument, guarantee
monotonic clocks, or prevent repeated reads inside the validity window.

`formal/SampleWindow.lean` proves the arithmetic and delivery conditions
for decoded words. `scripts/ci/runtime_study_gate.sh` compares native
and AArch64 output with 160 Lean rows including the i64 boundary and
cross-reads files from the other target. The proof assumes decoded
words and excludes device authenticity, IO and machine-code correctness.

### At most one delivery per receipt

Use `consume_sample_at(id,family,path,device,sequence,captured,now,max_age,receipt,inputs...)`
when multiple workers can compete to use an observation. It has the same
effects, result and validation rules as `replay_sample_at`. After checking
the stamp, time, observations, model premises and signed claim, the runtime
publishes a byte-identical V6 copy at the caller's receipt path. Linux
`linkat` publishes without replacement. Only a successful publisher with
confirmed directory sync receives the witness. An existing name or IO error
returns failure 1. Invalid records never compete for the name.

Run this after the `window` example in the same shell.

```bash
"$SOUC_BIN" build examples/epistemic/runtime_study/consume.sio -o "$work/consume"
(cd "$work" && ./consume && ./consume && cmp sample.evd 17-23.used)
# study 42 contrast -7
# study 42 failure 1
```

All consumers must use a stable shared receipt name per acquisition in a
trusted directory with atomic no-replace publication. Keep that name in
place. The example uses the device and sequence within one study. A
different name, deletion, filesystem rollback, or use of the read-only
replay API bypasses this policy. A receipt contains the observations and
needs the same access controls as the source. The check uses the supplied
time, even if publication takes longer.

A pre-link failure allows a retry. If directory sync fails after linking,
the caller sees failure 1 and the visible receipt prevents another
delivery while it remains present. A crash can also leave zero deliveries.
The receipt alone does not establish that a handler ran or committed a
downstream effect.

[SampleConsumption.lean](../../../formal/SampleConsumption.lean) connects
the V6 validation predicate to delivery and proves at most one delivery
over any list of attempts ordered by exclusive publication for one name.
It assumes the filesystem semantics above. The runtime gate exercises
competing Linux x86-64 and AArch64 processes, stale and corrupted records,
source models, all 49 built-in models and injected publication failures.

### One receipt per acquisition across studies and models

Use `consume_acquisition_at(id,family,path,device,sequence,captured,now,max_age,inputs...)`
when the policy is one delivery per acquisition across readers sharing a
working directory. This has the same signature and checks as
`replay_sample_at`, including the optional ceiling, IO and Epistemic
effects and the obligation to resolve the returned attempt. After
verification, the compiler derives the receipt name from the two
validated positive i64 fields and publishes the checked V6 bytes there.

```sio
let attempt = consume_acquisition_at(42,"FCausalEffect","sample.evd",
    17,23,100,110,10,12,5)
print_int(report(attempt))
```

The receipt for this example is
`acq-0000000000000000017-0000000000000000023.used`. Both fields have 19
decimal digits. For example, device 1 sequence 23 and device 12 sequence
3 occupy distinct names. A copy or rename, a different study, another
model, changed values or another capture tick cannot create a second
slot for the same pair. A conflicting valid record loses to the first
publisher. The operation does not decide which external account is true.

Run the following in the same shell after the window example. Use a
fresh work directory for each independent experiment.

```bash
"$SOUC_BIN" build examples/epistemic/runtime_study/consume_acquisition.sio -o "$work/claim"
(cd "$work" && ./claim && ./claim && cmp sample.evd acq-0000000000000000017-0000000000000000023.used)
# study 42 contrast -7
# study 42 failure 1
```

By default, use a common trusted working directory for all consumers. Preserve
receipts and reserve the `acq-*.used` names. Assign stable device IDs
and never reset a sequence within that namespace. Reused pairs will
be refused. A new directory is a separate namespace. Deletion, rollback,
untrusted device metadata and consumers using other APIs remain outside
this guarantee. The pre-link and post-link failure rules above apply.

[AcquisitionIdentity.lean](../../../formal/AcquisitionIdentity.lean)
proves round-trip decoding, unique keys, the 48-byte name plus terminator
and the per-key trace property under the same publication assumptions.
The runtime gate checks names against Lean, races copies across ABIs,
and exercises competing built-in and source-defined models.

### Sharing receipts across working directories

A launcher can open one trusted directory and pass it to all consumers.
Use the optional named `directory_fd` argument immediately after the age
budget, before the first observation. The sample path is still local to
the reader. Only the destination of the derived receipt changes.

```sio
let attempt = consume_acquisition_at(42,"FCausalEffect","sample.evd",
    17,23,100,110,10,directory_fd: 9,12,5)
print_int(report(attempt))
```

Here two processes have separate copies and working directories. The
directory is renamed after opening. Both processes retain the original
directory object.

```bash
source scripts/lib/resolve_souc.sh
sounio_require_souc
work=$(mktemp -d)
for program in window consume_shared;do
    "$SOUC_BIN" build "examples/epistemic/runtime_study/$program.sio" -o "$work/$program"
done
(
    cd "$work"
    mkdir first second receipts
    (cd first && ../window >/dev/null)
    cp first/sample.evd second/
    exec 9<receipts
    mv receipts pinned
    mkdir receipts
    (cd first && ../consume_shared)
    (cd second && ../consume_shared)
    cmp first/sample.evd pinned/acq-0000000000000000017-0000000000000000023.used
    test ! -e receipts/acq-0000000000000000017-0000000000000000023.used
)
# study 42 contrast -7
# study 42 failure 1
```

On Linux x86-64 and AArch64 the descriptor is borrowed. The compiler
accepts an i64, checks the range 0 through 2147483647 before the syscall
and opens a private directory reference with `openat(fd, ".")`. A closed
descriptor, non-directory, out-of-range value or parent open error yields
failure 1 for an otherwise valid sample. Passing −100 explicitly is
rejected. Omitting the argument retains working-directory semantics.
The descriptor is local policy and never enters the V6 file. A final
`ceiling:` still applies only to observations.

Use the same open directory object for every consumer. Descriptor numbers
can differ across processes. Keep the descriptor open and do not reassign
it while the call is running. The number alone does not establish directory
identity. Opening a replacement directory starts a separate namespace.
The no-replace publication, retention and failure assumptions above apply.

[AcquisitionDirectory.lean](../../../formal/AcquisitionDirectory.lean)
models descriptor resolution and proves rejection without fallback,
equivalence of aliases, isolation and at most one delivery per directory
and acquisition. The model assumes a stable descriptor table during
resolution and the same publication semantics as SampleConsumption.
The runtime tests exercise real file descriptors, a renamed directory,
mixed architectures and independent working directories.

## Reproduction and proof boundary

Run `bash scripts/ci/runtime_study_gate.sh` on x86-64 Linux with
qemu-aarch64 and Lean matching formal/lean-toolchain. The gate builds each
producer and consumer, compares static and runtime files, runs two worker
join modes, and exercises invalid contracts. [RuntimeStudy.lean](../../../formal/RuntimeStudy.lean)
proves the exact delivery criterion for a supplied relation result, rejection
of different IDs, round trips, disjoint type tags and preservation of the
study during packing. The discovery theorems characterize the pair
of ID and value and prove that the released ID is nonzero exactly when
replay at the recorded ID succeeds, given the computed relation result.
The gate changes every fixed word of a policy contract separately, checks
the two ID boundaries outside the domain and exercises both failure codes.
Tests exercise the IR, process transport and native
code. These IDs do not authenticate a physical instrument or establish
freshness, calibration or chain of custody.

Set `SOUNIO_TRACE_RECORDS=1` to inject file sync, link and directory sync
errors via strace. In all three cases the example reports failure 1 for
study 42. Only the last case leaves a visible record. The gate compares
its bytes and replays it before accepting the recovery behavior.

## Read a file whose family is unknown

A program can handle several kinds of evidence on the same input path.
The [reader](route.sio) below accepts a contrast or an acquisition policy.

```sio
let value = route_study("incoming.evd", rejected,
    FCausalEffect: accepted, FAcquisitionPolicy: policy)
```

Declare each supported family once. Labels can also refer to visible
[source models](../source_models/README.md). The optional final
`ceiling: 10000` sets one common observation ceiling. The path expression
runs once. The reader checks file size, then uses one buffer to compare
the complete V4 contract for each candidate of matching size. Family
labels select locally compiled relations. The file cannot add an arm.
A new call can observe a different file.

Each named receiver takes an i64 study ID and a
`FiniteEvidence<Family,RuntimeStudy>` for its label. Only the selected
receiver runs, after the ID, computation and signed claim pass validation.
If nothing qualifies, the fallback takes one i64 reason. Code 1 covers
unreadable input, unknown contracts, invalid domains and inconsistent
claims. Code 2 reports a failed premise of a matched model. Neither
failure supplies a witness or study ID.

The call requires IO, Epistemic and the effects of all receivers.
All functions must return i64 or the same exact evidence payload type.
The [payload example](route_payload.sio) uses a separately validated
reserve from study 42. It returns that reserve on failure even if the
rejected file names another study. This is an application recovery choice.

```sh
for name in route route_payload; do
    "$SOUC_BIN" build "$src/$name.sio" -o "$work/$name"
done
(
    cd "$work"
    cp contrast.evd incoming.evd
    ./route
    ./route_payload
)
# study 42 contrast -7
# 42 5
```

Run `SOUNIO_TRACE_RECORDS=1 bash scripts/ci/study_route_gate.sh` with
the same prerequisites plus strace. One generated reader covers all 49
built-in models. The gate compares the handler, ID and value for all four
writer/reader architecture combinations. It traces a last-arm match on
x86-64 and checks rejected signatures, effects and duplicate labels.

[StudyRoute.lean](../../../formal/StudyRoute.lean) proves that the encoded
V4 body uniquely determines a local contract, characterizes selection
and successful delivery, and proves invariance under reordering. These
proofs assume parsed fields and a supplied model evaluation. Native
tests exercise parsing, code generation and IO. The operation does not
verify instrument identity, calibration or freshness.

### Replay a sample against an ordered external clock

Build `window.sio` and `clock.sio` for Linux x86-64 or AArch64.
In a fresh working directory containing the supplied `start.dat` and
`now.dat`, run window first to create `sample.evd`, then clock.
The two status/tick pairs are `0 100` and `0 103`. The sample captured
at 100 passes the ten-tick window and prints `study 42 contrast -7`.

`evidence_clock(path)` requires IO and Epistemic. It returns an opaque
`EvidenceClock` that can cross function boundaries. Pass it directly as
the time reference of `replay_sample_at`, `consume_sample_at` or
`consume_acquisition_at`. Each checks that the stream still has that
successful tick before accepting the sample. Equal ticks are valid.
A later tick or a failed stream rejects the older reference with
study failure 1 before receipt creation. The Epistemic projections
`clock_status(t)` and `clock_tick(t)` describe the snapshot. Extracting
an integer and using the legacy integer overload loses the live check.
A failed projection reports tick zero, which is also a valid time.

Each stable regular file holds exactly one ASCII line ending in LF,
`00 00 0000 N 6 HHH LLL`. N starts at 1 and increments in execution
order, without leading zeros. HHH and LLL encode tick 1000 × HHH + LLL
in a caller-chosen epoch and unit. The first error persists across
calls, including calls from loops and helpers.

| Status | Meaning |
|---|---|
| 0 | Accepted |
| 2 | Missing or empty |
| 3 | Invalid length, digit or delimiter |
| 4 | Nonzero reserved field |
| 5 | Unexpected ordinal of the expected width |
| 6 | Wrong tag |
| 22 | Tick decreased |
| 23 | Clock history allocation or growth failed |

The stream is sequential and local to one process image. Restarting
resets it unless the program explicitly restores a checkpoint. Supply trusted files and a common time scale. There is no
authentication, wall-clock synchronization, protection against file
replacement during reads, or coordination across processes or threads.

Run `bash scripts/ci/evidence_clock_gate.sh` with the pinned Lean toolchain,
the rebuilt compiler and qemu-aarch64. The [Lean model](../../../formal/EvidenceClock.lean)
proves transition and sample eligibility properties given decoded inputs.
The gate compares 103 transitions on both architectures and separately
tests the decoder, type errors, loops and receipt creation. The proofs
do not cover the file parser, allocator or machine code.

### Capture and check the origin without extracting integers

Run `capture.sio` in a fresh directory containing the same two clock
files. The first call to `capture` writes `sample.evd` at tick 100.
At tick 103, `verify` can still read it under a ten-tick limit.
Trying to create `late.evd` with the earlier snapshot fails. Expected
output follows.

```text
study 42 contrast -7
study 42 contrast -7
study 42 failure 1
```

The capture argument of `try_record_sample` accepts an `EvidenceClock`.
Its successful tick must match the current stream after evaluation of
all arguments, even if a later argument performs IO. For replay and both
consumption operations, a typed capture requires a typed time reference.
The capture must match the stored tick. Only the reference has to be live.
Using the current tick in both positions cannot refresh an older sample.

The V6 bytes still store the capture tick alone. Equal ticks remain
interchangeable. There is no stored clock ordinal or origin authentication.
The typed guard constrains the time of publication, while the caller remains
responsible for associating the measurement with that tick. Integer-based
producers and readers continue to use their own time policy.

The same clock gate checks 18 origin/reference pairs against Lean,
compares typed and integer records byte for byte, and attempts to advance
time during argument evaluation. Each architecture also consumes a typed
sample from the other architecture with both receipt forms. The origin
theorem derives equality of device, sequence, inputs and tick from
successful delivery of the decoded V6 record under a common study and
model. It assumes the writer passed the publication guard and the reader
passed the live reference and nonnegative capture checks.

### Pin a publication event when successive readings share a tick

Run `event.sio` in a fresh directory containing `start.dat` and
`equal.dat`. Both clock frames report tick 100. Their ordinals are
1 and 2. Writing at ordinal 1 succeeds. Reusing ordinal 1 to create
another file at ordinal 2 fails. The original file cannot be read as
event 2. Reading it as event 1 succeeds.

```text
study 42 contrast -7
study 42 failure 1
study 42 failure 1
study 42 contrast -7
```

Use the named argument `event: n` immediately before the observations
to select V7. Supply it after the receipt path for `consume_sample_at`
or after any `directory_fd` for `consume_acquisition_at`. The number
is a positive i64 supplied by the local protocol. A typed capture is
mandatory and readers also need a typed reference. The writer checks
the expected ordinal against the live stream after argument evaluation.
The reader requires the expected ordinal to match the file and rejects
future events. For every ordinal, the capture tick must equal the tick
observed locally at that position, even if the age window would allow
another tick. This check also applies before either receipt is created.

The V7 prefix uses version 7 and inserts one 19-digit ordinal after the
capture tick. Omitting the label retains V6. A reader expects exactly
one version. The automatic receipt key remains (device, sequence) across
versions, so a change of tick, ordinal or version cannot create a second
automatic receipt in the same registry.

The ordinal identifies publication within a shared sequential protocol.
It does not identify the snapshot object. Earlier snapshots at the same
tick can still supply that tick to a new publication with the correct live
ordinal. Independent processes must agree on the stream and epoch out of
band. There is no instrument authentication or protection against a
rewritten stream and matching file.

Run `bash scripts/ci/publication_event_gate.sh` with the same tools as
the clock gate. [PublicationEvent.lean](../../../formal/PublicationEvent.lean)
models the decoded prefix and time policy. The native checks independently
construct the expected bytes from a V6 fixture, compare the decision grid
with Lean, and consume records between x86-64 and AArch64.
The gate also generates 54 cases for the 49 built-in models from
`BuiltinRecord.generate`, preserving model-specific inputs, ceilings
and result handlers. Both readers verify both writers' records against
Lean's expected values at the maximum signed study ID.

### Replay against the local clock history

Suppose the writer observed ticks 100 and 100, then published event 2.
A reader observing 100, 103 and 105 rejects that record even with a
ten-tick tolerance. It observed 103 at event 2. Event 1 with tick 100
remains eligible. Each reader must process the clock prefix in order.

Every successful clock read appends its tick, including reads before the
first use of a V7 record. Linux allocates a private 4096-byte mapping on
the first successful read. Capacity starts at 512 ticks and doubles with
`mremap` when full. The address stays internal to the compiler-generated
code. The in-memory log lives until process exit. It is never
shared across independent processes. A mapping failure latches status 23,
leaves the last successful ordinal unchanged and prevents further typed
publication or replay. The legacy integer-only V6 policy stays independent.

Run `SOUNIO_TRACE_RECORDS=1 bash scripts/ci/clock_history_gate.sh` with
strace, QEMU and the same tools as the clock gate. It exercises conflicting
writer/reader histories, receipt handling, and 1025 frames across two
expansions. The host test injects ENOMEM during growth.
[ClockHistory.lean](../../../formal/ClockHistory.lean) models appends and
lookup in a list, proves preservation and index bounds, and bounds the
doubling arithmetic. System calls and generated instructions are tested
by execution and are outside the Lean model.

The same gate compares two complete runs. The first uses literal paths.
[history.sio](history.sio) constructs paths from decimal digits inside a
loop using `str_slice` and `str_concat`. To run the example independently,
build it from this directory using the rebuilt compiler, then prepare an
empty working directory with the following Bash loop.

```bash
for i in {1..1025}; do
    printf '00 00 0000 %d 6 %03d %03d\n' "$i" "$((i/1000))" "$((i%1000))" >"$i.dat"
done
```

Run the executable there. It writes `first`, `boundary` and `grown`,
reports `0 1025` between two groups of three successful contrasts, and
leaves those files in place. Use a fresh directory for each run.
The files are alternate snapshots of one device and sequence, not
independent acquisitions. Run `bash scripts/ci/arm64_str_slice_gate.sh`
to check the suffix and range operations separately on both targets.

### Save and resume a clock across processes

Build [checkpoint.sio](checkpoint.sio) and [resume.sio](resume.sio) with
the same compiler. Run the first executable with `start.dat` and `now.dat`
in a fresh directory. It prints `0 103` and publishes `study.clock`. Copy
just that file to the second process's working directory. The second
executable prints `0 103` and `0 100`. Its next external frame must have
ordinal 3 and a tick at least 103.

| Expression | Successful result |
|---|---|
| `checkpoint_clock("study.clock",42,2)` | Publishes the two observed ticks under stream ID 42 and returns the current snapshot. The destination must be new. |
| `resume_clock("study.clock",42,2)` | Validates the entire image, installs it and returns the restored snapshot. |
| `clock_at(1)` | Returns the first local observation as an EvidenceClock, including after a restart. |

All three return `EvidenceClock` and require Epistemic. The first two
also require IO. Check `clock_status` before using a result. Both ID and
count are positive i64s supplied independently by the caller. The first
successful save or restore pins the stream ID for this process. The ID
is local to the clock protocol and does not replace a V7 device ID.
A save requires exactly the current count. A restore can extend a local
history or confirm it unchanged. It checks every overlapping tick, the
exact size, header, order and tick range before replacing the live map.
A clock with a latched error retains that error.

For these operations, status 24 covers invalid requests, failed size
checks (including missing files), malformed images, prefix conflicts and
out-of-range lookups. Status 23 reports a staging allocation failure.
Status 25 covers publication failure or failed open, read or close after
the size check. A rejected operation leaves the previous clock available
for retry. As with study receipts, an error after linking can leave a
complete destination visible. Inspect it before retrying.

SC1 contains little-endian signed 64-bit words. The header is
`[0x314353, stream_id, count]`, followed by exactly `count` ticks in
0 through 999999. The file uses the existing exclusive publication path.
The implementation stages a full copy and requires a complete single
read or write. Short transfers fail. Use stable regular files on a
filesystem supporting the same publication operations as V7. There is
no automatic persistence, shared live state or instrument authentication.
After a cold restart, a trusted external source must supply the intended
stream ID and count. A different valid history with the same ID and
count cannot be detected without independent evidence of those ticks.

Run `SOUNIO_TRACE_RECORDS=1 bash scripts/ci/clock_checkpoint_gate.sh`.
[ClockCheckpoint.lean](../../../formal/ClockCheckpoint.lean) proves
properties of the decoded, nonnegative word model and supplies reference
bytes. The gate separately tests decoding, cross-process V7 replay,
overlapping prefixes, mapping growth, and host cleanup after read failure.

### Require an external reference on cold restart

When two valid SC1 images have the same ID, count and final tick,
their intermediate ticks may still differ. To check every word against
a separately supplied reference, use the named fourth argument.

```sounio
let now = resume_clock("candidate.sc",42,3,reference_fd: 9)
```

Build [reference.sio](reference.sio) and supply a candidate and an
independently provisioned SC1 file for stream 42 with ticks 100, 103
and 105. In Bash, run `./reference 9<trusted.sc`. Expect `0 105`
then `0 103`. Changing just the middle tick of the candidate to 102
on a fresh process gives `24 0` twice. Always check the returned status.
A rejected operation leaves any previously installed history available.

The caller supplies a readable seekable descriptor in the range
0 through 2147483647. The compiler emits a positional read starting at
byte zero. It neither advances the caller's offset nor closes the
reference. A descriptor referring to the same device and inode as the
candidate, including a hard link, is rejected with status 24. A mismatch
at any word also returns 24. Descriptor IO errors and short or oversized
reference reads return 25. Matching images still undergo the original
SC1 checks, including prefix agreement and tick order. The checked path
stages both images in private memory.

After a successful checked resume the process requires a reference on
every further resume, including through a different function. The ordinary
three-argument form then returns 24. This requirement lasts until process
exit. It does not pin a particular descriptor or establish a trust source
for the next process. Pass a trusted reference from the first call
whenever external agreement is required.

Different files can contain the same incorrect data. The caller is
responsible for provenance, independence, immutability during the read,
and selection of the intended ID and count. The reference check provides
agreement with external bytes. It cannot authenticate a physical device.

[ClockReference.lean](../../../formal/ClockReference.lean) proves the
session rules for decoded images and a supplied file identity decision.
The checkpoint gate exercises both Linux targets, descriptor offsets,
conflicting middle ticks, alias rejection, checked multi-page recovery
and an injected reference read failure on the host.
