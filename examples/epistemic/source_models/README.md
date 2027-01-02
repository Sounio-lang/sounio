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
remainder. You can also use unary minus, bitwise AND, OR and XOR,
nested conditional expressions and direct calls to pure integer helpers.
A module import such as `use rules` permits `rules::recover(x,y)` when
the target exports that function. Each helper uses its own imports.
A matching name in a different module cannot satisfy the qualifier.
Comparisons support short-circuit conjunction and disjunction. A terminal
guard with an explicit `-1` alternative preserves the original instruction
encoding. Other alternatives compute ordinary integers. Names cannot
shadow an earlier binding. Mutable state, loops, recursion, indirect
calls, generic helpers and labeled helper arguments are outside this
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

## Compose a model from functions

[The rules](rules.sio) calculate a batch rate when division is exact
and use a fallback for incomplete batches. A negative helper result
is an ordinary intermediate that a caller can recover from.

```sio
pub fn per_batch(x:i64,y:i64) -> i64 {
    if y > 0 && x % y == 0 { x / y } else { -1 }
}

pub fn recover(x:i64,y:i64) -> i64 {
    let q = per_batch(x,y)
    if q < 0 { x + y } else { q }
}
```

[The client](composed.sio) imports `adapt`, which calls both helpers
through nested branches. With inputs 7 and 0 the result is 7. The
inactive remainder and division cannot fail. Arguments of a selected
call run in source order even when a helper ignores a parameter. A zero
divisor in such an argument still rejects the model. Only the root
receives the input range checks and final nonnegative result obligation.

The compiler translates the selected declaration and its transitive
helper bodies into one checked instruction stream. At replay a change
to the instructions of an inactive branch also invalidates the record.
Helper names alone are not part of the serialized identity.

[Repeated calls](diamond.sio) and [overlapping arguments](split.sio)
can expand exponentially. The compiler first tries ordinary expansion.
If repeated work exhausts its allowance it retries with completed call
reuse, then with instruction reuse. It checks the target, branch and
ordered argument slots before sharing a completed call. Distinct
instructions sharing a hash are compared by their full keys. The
expression traversal limit is 256 levels. Repeated work has a separate
allowance starting at 256, credited for first visits and, in the compact
pass, distinct callees. Excess expansion fails during checking.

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

For composition run `bash scripts/ci/model_composition_gate.sh` and
`bash scripts/ci/model_composition_gate.sh --arm64`. The latter uses
GNU od, readelf and QEMU. It checks the executable segment of a
44-level model for expanded conditional jumps beyond the signed 19-bit
range and compares its output with Lean. The AArch64 emitter uses the
IR register capacity (65,536 slots) and selects the large ELF writer
when the estimated layout exceeds 1 MiB. A floating-point regression
exercises register kinds above the old 16,384-slot ceiling. The checker and the two Linux emitters are tested using native
programs. [ModelComposition.lean](../../../formal/ModelComposition.lean)
models branch selection, argument failure, value reuse, lookup and
expansion accounting. [Arm64LabelFixups.lean](../../../formal/Arm64LabelFixups.lean)
covers scratch layout, aligned displacement arithmetic and the bound on
ELF metadata after the page-aligned payload. The theorems
do not establish full compiler correctness.

## Large programs on Linux AArch64

Linux AArch64 ELF writers separate load segments at 64 KiB boundaries.
The inline writer keeps its first text mapping at offset 4096. The large
writer maps its headers separately and starts text at offset 65536.
The extra padding counts toward the file limit. ADRP instructions still
use 4 KiB units. The gate checks page separation for 4, 16 and 64 KiB
using the emitted program headers. These layout checks do not require
a kernel configured for each of the three page sizes.

Calls, function references, string addresses and global offset table
loads are recorded in pages of 256 relocations. Each entry names its
kind, instruction offset and target. The backend resolves the entries
after it knows function and segment addresses. It checks the instruction
span, alignment, target and representable displacement before writing.
The pages live for the compilation. Code and data buffers, the 64-entry
dynamic symbol table and the instruction set still impose limits.

For an end-to-end check, run the following with a source build selected
through the repository resolver. On an x86-64 host the prefix must contain
the AArch64 Linux loader, libc and libm.

```sh
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu bash scripts/ci/arm64_relocations_gate.sh
```

Install clang and lld for the hosted client. It calls an exported function
that invokes a private helper. Both the relocatable object and the shared
library must return 42 for input 39. On Linux AArch64 omit the prefix. The gate compares output for 16,640
calls, 8,320 string references, 4,160 function references and a mixed
case. It also checks dynamic imports with readelf and executes both a
direct power calculation and explicit C declarations of pow and tgamma.
Direct and imported calls to the builtins `tan`, `atan`, `asin`, `acos`,
`tanh` and `atan2` use the same Linux AArch64 target capability.
Use the builtins directly. Declaring these six as C externs is outside
this interface. They require f64 arguments and the two arguments to
`atan2` must have matching units. The gate checks arity and type errors.

The floating-point bridge moves the argument bits from integer registers
to d0 and, for binary operations, d1. It moves the result back from d0.

Run the composition gate above for the Lean audit. The page and slot
proofs assume fresh allocation. The reverse-order patch theorem assumes
disjoint writes. It does not prove that the emitter always generates
disjoint sites. Mach-O preview applies only the call fixups and has
separate layout rules.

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
