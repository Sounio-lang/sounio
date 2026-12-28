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
