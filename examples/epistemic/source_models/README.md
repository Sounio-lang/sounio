<!-- docs:meta
topic_id: repo.examples.epistemic.source-models.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.epistemic.source-models.readme
-->

# Certify a relation defined in Sounio

[models.sio](models.sio) defines the loss rate in parts per thousand and
a count of complete batches. The compiler translates the bodies into the
same checked instructions used for built-in evidence. The identifier in
the call selects the declaration. Quoted names remain reserved for built-ins.

```sio
pub fn loss(missing: i64, scheduled: i64) -> i64 {
    if scheduled > 0 && missing <= scheduled {
        let scaled = missing * 1000
        scaled / scheduled
    } else { -1 }
}
```

[snapshot.sio](snapshot.sio) starts with three missing observations. The
last argument changes that local variable to four and returns the scheduled
count of twenty. The model uses the original three, so both the writer
and the two independent read paths return 150 parts per thousand. The
record matches the literal-input writer byte for byte.

[main.sio](main.sio) imports both declarations. A literal proof
`finite_evidence(42,loss,1,20)` yields a `FiniteEvidence<loss,S42>`.
Freezing gives `EvidencePayload<loss,Result,i64,S42>`. A different model
with the same signature cannot consume the witness. Calling the function
as ordinary code returns an i64 and creates no proof.

## Executable fragment

Use an unambiguous, visible top-level function with one or more i64
parameters, i64 return type, no type parameters and no declared effects.
The certified fragment supports integer literals, parameters, immutable
local bindings, addition, subtraction, multiplication, division and
remainder. An optional final guard uses comparisons and left-to-right
short-circuit conjunction. The false branch must be `-1`. Guards may
nest in the success block. Names cannot shadow an earlier binding.
Calls to helpers, mutable state, loops and recursion are outside this
fragment. The compiler rejects unsupported bodies.

Supply the exact declared number of observations. [grid.sio](grid.sio)
includes a six-input rate. The default range is 0 through 10000 per
observation. Set a nonnegative literal upper bound with a final named
`ceiling`. Inputs are evaluated once in order. The range check precedes
model evaluation. Signed intermediate magnitudes must fit in positive
i64. An out-of-range input or overflow is a domain failure (1). A false
comparison, division or remainder by zero, or negative final result is a
premise failure (2). A rejected literal fails compilation. A rejected
`checked_evidence` stops execution. Use `try_evidence` or `try_study` for
a linear attempt that requires recovery.

## Independent programs

The [writer](writer.sio) publishes a V4 file. The [reader](reader.sio)
mentions batches first, which changes the local numbering. It checks
the study via discovery and through a two-family route. Local indices
stay within the compiler. The file includes the exact model name, arity,
ceiling, result slot and ordered program, followed by inputs and signed
result. The consumer uses its own compiled relation, never executable
code supplied by the file. Changing the scaling factor from 1000 to 1001
still produces 150 for 3 of 20. The reader rejects that change because
the expected instruction stream differs. An equivalent expression with
different instructions can also be rejected. File validity does not
establish who acquired the observations.

Run from the repository root with a source build containing source models.

```sh
source scripts/lib/resolve_souc.sh
sounio_require_souc
src=examples/epistemic/source_models
work=$(mktemp -d)
for name in main reader writer; do
    "$SOUC_BIN" build "$src/$name.sio" -o "$work/$name"
done
(cd "$work" && ./main && ./reader && ./writer && ./reader)
# 50 10 150 -2 -1
# -1 -1
# 150
# 150 150
```

## Reproduce the checks

Run `bash scripts/ci/source_models_gate.sh` and
`bash scripts/ci/source_models_gate.sh --arm64` with the Lean version
in `formal/lean-toolchain` and qemu-aarch64. The second invocation also
cross-reads files from both Linux targets. Both gates compare 16,273
results against independent Lean counts. They exercise 257 local models,
overflow, short circuiting, linear consumption, private functions, study
promotion, incompatible certificates and an unconfirmed second publication.

[SourceModels.lean](../../../formal/SourceModels.lean) checks guard
ordering, range precedence, slot separation and tag arithmetic.
[SourceRecord.lean](../../../formal/SourceRecord.lean) specifies a V4
fixture for the loss example and proves that changing the scaling
literal forces rejection even if the reported number agrees. The gate
compares the complete native record with the Lean bytes. The proofs
cover these models and invariants. Compiler translation and system calls
are tested by execution.

Built-in family tags retain the low-word encoding. A source model uses
a compilation-local high word and the study in the low word. Static IDs
run from 1 through 9999999. The zero study field marks a runtime type.
A runtime packet carries the full positive i64 ID. Use `seal_id` on a
static payload or `study_id` on a runtime payload. The stable built-in
`seal_family` projection is unavailable for local indices.

## Model bodies and compilation

Negative integer constants in a model use subtraction from zero in the V4
instruction stream. Observations still have to be nonnegative. The ontology
checker shares the current compilation’s model registry during validation.

An imported formula can change without changing its signature. For programs
using evidence operations, the compiler includes the module graph’s bodies
in the shared type-checking and IR cache keys. This can rebuild unrelated
consumers in the same graph. Ordinary programs retain signature-based
invalidation. The gate changes the imported scale from 1000 to 2000 and
checks that an unchanged caller moves from 150 to 300 on the same cache.
