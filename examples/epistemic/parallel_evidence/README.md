<!-- docs:meta
topic_id: repo.examples.epistemic.parallel-evidence.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.epistemic.parallel-evidence.readme
-->

# Checking a measurement and joining evidence in Sounio

The acquisition example in [main.sio](main.sio) uses the file size in bytes, including embedded zeros, of
`samples.dat` as an input. It skips one round, stops early, and keeps a
separate reference alive through the loop. With three bytes the first pair
costs 8 + 9. The next three exceed the first instrument's budget. The last
number is the charge on the reference. Run from the repository root with a
source build containing the evidence checker and native lowering.

```sh
source scripts/lib/resolve_souc.sh
sounio_require_souc
dir=$(mktemp -d)
"$SOUC_BIN" build examples/epistemic/parallel_evidence/main.sio -o "$dir/pair"
"$SOUC_BIN" build examples/epistemic/runtime_evidence/wide.sio -o "$dir/wide"
(cd "$dir" && printf aaa >samples.dat && ./pair && ./wide)
# 17 -1 -1 -1 2
# 6000000000 -2 -1
```

## Choose the failure contract

The checker and native lowering consume the same instruction stream in
[self-hosted/check/evidence_rules.sio](../../../self-hosted/check/evidence_rules.sio).
The [wire table](../../../tests/compiler/evidence_families.txt) has 96 names.
The [finite fixtures](../../../tests/compiler/finite_evidence.txt) cover the
49 executable relations in this subset. The study is a literal from 1 through
9999999 and the family is a literal name. The tag is 256 times the study plus
the family number. Use the relation's own arity or pad to four operands with
zeros. Inputs range from zero through the literal ceiling (default 10000).
Arithmetic guards use the symmetric signed range through 9223372036854775807.

* Use `finite_evidence` for literal proofs. A rejected premise prevents compilation.
* Use `checked_evidence` with Epistemic and Panic when failure should stop
  execution. [model.sio](../runtime_evidence/model.sio) demonstrates an
  imported boolean certificate. Three bytes `537` in `step.dat` produce
  `107 5` in [the caller](../runtime_evidence/main.sio). Input `536` stops
  before publication.
* Use `try_evidence` for recovery. [wide.sio](../runtime_evidence/wide.sio)
  uses a custom ceiling and a runtime count. The second quote exceeds the
  budget. The third overflows before it can establish a price.

Consume each EvidenceAttempt exactly once. `forward_evidence` and
`forward_evidence_pair` transfer ownership to named functions.
`resolve_evidence` calls the success handler with FiniteEvidence or the
failure handler with a linear EvidenceFailure. Consume the latter with
`failure_code` (1 for domain or overflow, 2 for premise failure).
`recover_evidence` splits the failure cases into DomainFailure and
PremiseFailure. [receipt.sio](receipt.sio) constructs a fresh valid proof
on each recovery path. These split reasons and FiniteEvidence do not impose
the attempt's consumption obligation.

`freeze_payload` preserves family, metric, scalar type and study in
`EvidencePayload<FAcquisitionPlan,AcquisitionCost,i64,S202>` for the
receipt. Inspect the identity with `seal_id` and `seal_family`. Extract
the value with the matching `payload_i64` or `payload_bool`. The checker
rejects casts across evidence representations (E466), repeated
consumption (E039), live obligations at exit (E040) and discarded attempts
(E470). The study index is a program declaration. Authenticating a physical
sample requires an external chain of custody.

### Casts through declared types

The cast checker follows the source and destination types through structural
members, named fields and variant payloads, including private fields imported
from another module. A queue visits each reachable declaration once. This
permits cycles with no evidence and rejects a cycle that leads to a witness.
The checker uses the resolved type tables at the cast site, including
specializations already installed there.

[EvidenceReach.lean](../../../formal/EvidenceReach.lean) proves reachability
for discovered vertices and completeness when the set contains the root
and is closed under edges. It also proves a formula for a four-vertex graph
with back edges. The gate compiles all 16 choices of its four optional edges
and compares the results with that formula. A separate test imports a receipt
with a private field. Its constructor and accessor return a cost of 6 while
an integer cast to the same receipt fails with E466.

## Evaluation and ownership

Each model input retains its value at the point of evaluation. Updating a
local in a later argument cannot change an earlier operand. When one arm
of an `if` returns early, only the surviving arm supplies the evidence.
Two returning arms must still agree on study and family.

A loop discards its body result. Consume each attempt before the end of
the iteration. Array reads can repeat, so storing strict linear values in
array literals or extracting them by index is rejected with E470. Use
separate bindings and pass them to the workers in order.

## Order, deadlines and cancellation

[Group](group.sio) passes four distinct attempt bindings, four corresponding
named workers and one ordered join to `parallel_evidence`. Even attempts
with the same study occupy separate slots. Use at least two slots and
concrete function signatures. Workers can return i64 or typed payloads.
The last worker runs locally and the others run in child processes.

[Deadline](deadline.sio) uses `parallel_evidence_until` with a shared
millisecond deadline, an initial stop flag and three zero-argument handlers.
It prints `1009 -1 -2 -3`. The program chooses these return values for
success, timeout, cancellation and unavailability. Timed groups run all
workers in children. [Watch](watch.sio) uses `parallel_evidence_poll`
with a caller-owned descriptor in place of the flag. Readiness or hangup
cancels the group without consuming the request. An invalid descriptor
selects unavailability. The initial poll precedes expiration even at zero
milliseconds. A quiet descriptor then selects timeout before worker launch.
Both forms require Async and Epistemic. Polling
also requires IO. Native worker support targets Linux x86-64 and AArch64.
The AArch64 gate uses QEMU user mode.

## Repeat the ADR-009 checks

Set LEAN_BIN to the Lean executable matching formal/lean-toolchain. For a
rebuilt Madaros ELF, set MADAROS_RAW_BIN and SOUNIO_MADAROS_BIN to its
absolute path and export SOUNIO_MADAROS_AVAILABLE=1 before running the
commands. The bootstrap binary remains unchanged.

```sh
bash scripts/ci/evidence_rules_gate.sh
SOUNIO_ARITHMETIC_ARM64=1 bash scripts/ci/evidence_rules_gate.sh
SOUNIO_TRACE_PARALLEL_EVIDENCE=1 bash scripts/ci/evidence_workers_gate.sh --native
bash scripts/ci/evidence_workers_gate.sh --arm64
```

The host trace needs strace fault injection. Live cancellation uses Linux
procfs to observe both children. Lean checks arithmetic guards, independent
finite relations, ownership states, group ordering and cancellation models.
The scripts compare generated programs with those models on bounded inputs.
This leaves the full compiler, arbitrary user-defined relations, the mapping
from compiler tables to graph edges and kernel scheduling outside the proof.

## Route a live attempt by metadata

[pattern.sio](pattern.sio) puts an actual `EvidenceAttempt<rate,S42>`
inside a sample inside a packet. Each invocation acquires once. Calling
`resolve_evidence` on the selected arm consumes that attempt, including
when the denominator is zero. The example prints `108 308 208 302`.

```sio
match p {
    Packet { sample:Sample { attempt:a, seq:2 }, ready:true } if allow =>
        100 + resolve_evidence(a,good,bad),
    Packet { ready:false, sample:Sample { seq:2, attempt:b } } =>
        200 + resolve_evidence(b,good,bad),
    Packet { sample:Sample { attempt:c, .. }, .. } =>
        300 + resolve_evidence(c,good,bad),
}
```

An attempt or failure can move to a new binding as a whole. Its internal
representation cannot be matched as a scalar, tuple or record. Resolve
the attempt first and use `failure_code` in the failure handler.

A field test that fails skips the guard. A false guard resumes matching
with every linear owner intact. A guard must be Boolean and cannot
consume an attempt. Field bindings belong to their arm. Omitting a
linear field, discarding it via a wildcard or using it twice is an
error. A missed arm also leaves resources from the enclosing scope live.

For a strict linear record the checker accepts an unguarded fallback
or two unguarded arms whose only tests are opposite Booleans on the
same field path. A guard between these tests can change the subject.
In that case or for more elaborate partitions include a fallback
(E477). Nested struct patterns support integer and Boolean literal
tests. Use `let Packet { sample:Sample { attempt:t, .. }, .. } = p`
for an unconditional transfer. A refutable record let is rejected
(E478). Use match when the field value affects the decision.
The coverage check also applies when matching a copyable record, tuple,
scalar or borrowed Boolean to produce a strict linear result. A guard
can change the tag of a mutable sum. Cover all tags in a contiguous
sequence of unguarded arms or add an unguarded fallback. A missing arm
cannot supply an acquisition. Field names bind locals even if they shadow a global
constant. A generic record can use its registered template name. A qualified
record name must resolve to its defining module through an import.
A field named with `field:_` still requires visibility and a valid field name.
An omitted field in `..` requires no read.
A nested record pattern uses the checked scalar and reference types of
its fields. Nested named enum variants are rejected with E478. Match
the enum in a separate step so its tag is tested before the payload.

The checker records the instantiated type of each generated projection,
whole-subject binder, field binder and match result. For example, if
`p.inner.values` has type `[[f64; 2]; 2]`, both routes below keep the
two dimensions when loading a scalar.

```sio
let Outer { inner:Inner { values:x } } = p
let y = match p { Outer { inner:Inner { values:a } } => a }
let total = x[0][0] + y[0][0]
```

This example uses a copyable record. A linear record must be transferred
once. A field binder exists only inside its arm. A checked result keeps
its own layout, signedness and reference status even if the name of an
outer local matches the binder. Tuple element masks track the first 32
positions. Generic instances have distinct pattern trees. When lowering
rebuilds an imported function, the compiler associates each checked arm
and projection with its source node and type arguments.

Extra references do not expose the representation of an opaque
attempt or failure. Scalar tests and tuple destructuring of such a
loan produce E478. Record patterns automatically follow one reference
to an owner. Dereference additional layers explicitly before matching.

Matching a shared reference to a linear record borrows its owned
fields. For a field binder `x` of type `&R`, both `x.n` and `(*x).n`
read the same field. The original owner remains available after the
loan. A field already declared as a reference keeps its existing depth.
Direct match operands also retain checked `u32` overflow behavior.

A field of type `Knowledge<i64>` keeps an integer `.value` through
destructuring and match results. For a measured `f64` whose uncertainty
is unknown at compile time, casting the selected `.value` to an integer
without a declared method checks the variance at runtime. Positive
variance stops execution. The subject runs once and unselected arms
do not trigger this check. The Lean theorems `check_selected` and
`refusal_stops` model this distinction between a miss and a refusal
for an abstract permission check. They assume the runtime supplies
the correct measurement and do not model floating-point arithmetic.

Run `bash scripts/ci/linear_pattern_gate.sh --native` and
`bash scripts/ci/linear_pattern_gate.sh --arm64` with the pinned Lean
toolchain and QEMU on x86-64. The [Lean model](../../../formal/LinearEvidencePattern.lean)
uses distinct positions for owners, even with identical family and study
types. It verifies the permutation criterion and the guard and coverage
rules. The theorem `guard_prefix_total` allows failed guards to change the
state arbitrarily before a contiguous segment of pure tests covering
every state. The gate compares all 27 three-use sequences with the compiler.
Tests exercise the parser and emitted branches. The model assumes a
faithful assignment of positions to fields.

## Consume individual fields across statements

[projection.sio](projection.sio) acquires two independent pairs of
instrument attempts. Each pair has the same static type. A field's
position within its local binding distinguishes the owners.

```sio
let left = if split {
    let backup = instrument_b(r.a.backup)
    instrument_a(r.a.primary)*10 + backup
} else { pair(r.a) }
let right = pair(r.b)
```

Both branches discharge the same pair. The checker stores moved paths
by field index in the lexical slot and collapses a finished subtree.
A transfer of a parent conflicts with any previous transfer below it.
Independent siblings can still move. At a strict branch join the set of
remaining obligations must agree. A loop back edge must preserve the
entering partial state. A whole-slot refill starts a new generation.
A closure that moves a descendant is itself subject to linear use.

Borrowing an intact field for a call does not discharge it. While the
loan is live, a move of the same field, a parent or a descendant fails.
The ordinary borrow table still limits concurrent tracked slots. Loans
use the existing dotted place names and fail if a full path cannot be
represented. For a closure that calls `inspect(&b.group.left)`, moving
`b.control` still permits the call. Moving `b.group.left` or `b.group`
invalidates it (E039), including through an enclosing closure.
Creating an unused nested closure keeps its field reads private. Calling
it from a wrapper carries the earlier creation time of the two closures.
The loop check uses this time to detect observations from a previous
generation of the owner. A read
of the entire owner requires the entire owner to remain intact. Dynamic indices and indirect pointer
dereferences do not identify independent fields.

Run `bash scripts/ci/linear_projection_gate.sh --native` and
`bash scripts/ci/linear_projection_gate.sh --arm64`. The
[Lean model](../../../formal/LinearEvidenceProjection.lean) treats paths
as lists of declaration indices. The gate covers all 36 ordered pairs
of first and second moves over four leaves and two parents. Valid
prefixes are completed with the unspent leaves and checked by execution.
Lean also proves that the reads of nested calls compose by conjunction
and that a move preserves a valid read set exactly when all reads are
disjoint from it. These lemmas concern path lists. The correspondence
of checker slots and program bindings is tested
by examples, including two identically typed pairs.
