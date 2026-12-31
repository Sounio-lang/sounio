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

The compiler captures the study ID before it evaluates the remaining
arguments. In [identity.sio](identity.sio) the last observation changes
the caller’s ID from 42 to 43. Publication and replay still report study
42. A request made with ID 0 still fails if an observation sets it to 44.

The pair example uses two equal charges. The join sums them only when both
IDs equal the expected maximum. It reports −1 for an adjacent ID. On an
invalid request the worker supplies a separately validated charge from
study 42. The join reports 42 so that this recovery is observable. This
is a policy chosen by the example. Applications must decide whether a
reserve is appropriate.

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
runs once. The reader opens the file once and reads at most one byte
beyond the largest declared record to detect excess data. It closes the
descriptor before decoding and frees the buffer before calling either
handler. All candidates use the same bytes. The reader checks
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
writer/reader architecture combinations. It traces the descriptor and buffer on a last-arm match, a false
premise and a malformed signed claim on x86-64 and checks rejected signatures, effects and duplicate labels.

[StudyRoute.lean](../../../formal/StudyRoute.lean) proves that the encoded
V4 body uniquely determines a local contract, characterizes selection
and successful delivery, and proves invariance under reordering. These
proofs assume parsed fields and a supplied model evaluation. Native
tests exercise parsing, code generation and IO. The operation does not
verify instrument identity, calibration or freshness.
