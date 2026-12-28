<!-- docs:meta
topic_id: repo.examples.epistemic.open-study.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.epistemic.open-study.readme
-->

# Open runtime studies

A policy can change the model on each iteration. The owner of the outstanding
attempt still owes exactly one decision. See [open_study.sio](open_study.sio)
for a loop that consumes the previous result, refills the same variable with a
new attempt, and discharges the final attempt after the loop.

```sio
fn decide(t:EvidenceChoice<RuntimeStudy>) -> i64 with Epistemic, IO {
    dispatch_study(t,"FAcquisitionPlan",read_count,"FCondIndep",read_flag,abstain)
}
```

[study_policy.sio](study_policy.sio) uses `try_open_study` with the same ID,
family, inputs and optional ceiling as `try_study`. It chooses an acquisition
plan, switches to a contingency table after rejection, and switches to a
source-defined difference after a result of one. The last family is unknown
to the decision table. This exercises abstention even on successful acquisition.

The checker requires distinct selectors and visible monomorphic free functions.
Use a quoted built-in family or a bare source model. Each selected handler
takes exactly one `EvidenceAttempt<F,RuntimeStudy>` and returns `i64`.
It owns the attempt even when the model failed. All possible effects must
be available at the dispatch site. The mandatory last function takes three
`i64` arguments and returns `i64`. It receives the signed ID, family number
and reason (0 success, 1 domain including invalid ID, 2 premise). It cannot
read the measured payload. A table with just this function is legal.
Source family numbers are local to this compilation. Do not persist them
as stable external identifiers.

The packet retains the closed attempt prefix (ID, data, reason) and appends
the family. A hit transfers the original pointer. A miss reads only the
three metadata words. No user cast from an open choice is needed or allowed.
See [boundary.sio](boundary.sio) for a source receiver and fallback-only calls.

Run `bash scripts/ci/open_study_gate.sh` with the current compiler, the
repository Lean toolchain and qemu-aarch64. The gate compares Linux x86-64
and emulated Linux AArch64 with an independent 10,004-row Lean replay and
a single dispatch table for 49 built-in models (54 cases). It checks four
boundary rows per target and rejects 23 ill-typed mutations. OpenStudy.lean
proves selection, metadata independence, consumption and deterministic
refill traces in an abstract packet model. The assembly comparison is
experimental. The proofs assume well-formed packets and unique arms and do
not establish compiler refinement, physical provenance or external freshness.

## Pending attempts in arrival order

Use `EvidenceBatch<T>` to move a queue of attempts through a function. The
element is either an exact `EvidenceAttempt<F,S>` (including RuntimeStudy)
or `EvidenceChoice<RuntimeStudy>`. The checker compares the entire element
type. Opening a family requires choosing the open producer at acquisition.

```sio
let q = empty_evidence_batch::<EvidenceChoice<RuntimeStudy>>()
let pending = append_evidence(q,acquire(44,3,0))
let result = fold_evidence(pending,7,combine)
```

The constructor takes exactly one explicit type argument and no values.
Each append consumes the queue and the attempt and returns the updated
owner. Each fold consumes that owner. A visible monomorphic function
`(i64,T) -> i64` receives the running accumulator and the next attempt.
The step must discharge its item. The caller needs Epistemic and the step's
effects even for an empty queue, which returns its seed without calling
the step. At runtime the queue stores head and tail pointers. Each append
allocates one packet link and updates the tail in constant time. The fold
walks the links iteratively in insertion order. Storage grows with the
number of appends. The fold makes no guarantee of memory reclamation.

* [open_batch.sio](open_batch.sio) mixes built-in and source families,
  including invalid IDs and a fallback.
* [queue.sio](queue.sio) transfers an empty queue and then 4,097 attempts
  across a function boundary, printing each outcome to reveal order changes.
* [fixed_batch.sio](fixed_batch.sio) binds every attempt to study S44.

Run `bash scripts/ci/study_fold_gate.sh` for both Linux targets and 24
negative controls. StudyFold.lean proves that inserting a fresh node
preserves the chain, and that a walk with enough fuel agrees with the
ordered reduction. Unique delivery assumes distinct packet references.
These models assume valid storage and a step that returns. The gate checks
native outputs separately. Indexed extraction and concurrent mutation
are outside this interface.
