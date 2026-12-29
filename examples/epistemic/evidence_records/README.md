<!-- docs:meta
topic_id: repo.examples.epistemic.evidence-records.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.examples.epistemic.evidence-records.readme
-->

# Replaying built-in evidence across independent compilations

[The writer](contrast_writer.sio) observes 12 and 5 for study 42.
The signed contrast is −7. [The reader](contrast_reader.sio) knows the
study and family and must recompute the contrast before exposing a witness.

Run from the repository root with a compiler built from this revision.

```sh
source scripts/lib/resolve_souc.sh
sounio_require_souc
work=$(mktemp -d)
src=examples/epistemic/evidence_records
"$SOUC_BIN" build "$src/contrast_writer.sio" -o "$work/writer"
"$SOUC_BIN" build "$src/contrast_reader.sio" -o "$work/reader"
(cd "$work" && ./reader && ./writer && ./reader)
# failure 1
# -7
# contrast -7
```

The writer creates `contrast.evd` in the working directory. Choose a new
file for each acquisition. Use `--target aarch64-linux` on either build
and run the corresponding executable with qemu-aarch64 to mix architectures.

## Contracts

* `record_evidence(42,"FCausalEffect","contrast.evd",12,5)` requires
  Epistemic, IO and Panic. It checks the model before publishing and returns
  `FiniteEvidence<FCausalEffect,S42>` only after confirmation. A failed
  check or unconfirmed write stops the program.
* `replay_evidence(42,"FCausalEffect","contrast.evd")` requires Epistemic
  and IO. Consume its linear `EvidenceAttempt<FCausalEffect,S42>` once.
  A missing file, malformed encoding, incompatible contract, domain error,
  overflow or inconsistent claim selects failure 1. A false model premise
  selects failure 2. The reader can make another attempt on the same file.
* Both calls require a literal study from 1 through 9999999 and one of
  the [49 built-in relations](../../../tests/compiler/finite_evidence.txt).
  Use the natural input count when recording. Observation values are
  nonnegative i64. The optional final `ceiling: 10000` shows the default.
  The reader must specify the same ceiling even when every actual input
  fits both limits.

## V4 wire format

Each word consists of 19 ASCII decimal digits with leading zeros, bounded
by 9223372036854775807. There are no separators or trailing newlines.

| Segment | Words in order |
| --- | --- |
| Header | 83697879, 4, study, ceiling, arity, result register, instruction count, family name length |
| Family | One unsigned byte per word |
| Local program | Four words per instruction in destination order. Opcode, first operand or literal, second operand, check class |
| Observations | One word per input in argument order |
| Result | Sign (0 or 1), magnitude. Zero has sign 0 |

Check classes 0, 1 and 2 denote computation, premise and domain. Opcode
0 denotes a literal. The arithmetic and comparison codes are specified in
`record_opcode` in [lower.sio](../../../self-hosted/ir/lower.sio).
The reader compares the complete header and program with its own compiled
constants. Only the locally compiled relation is executed.

## Publication and trust

Linux x86-64 and AArch64 writers stage an unnamed file in the destination
directory, sync it, link it into the same directory without replacement,
then sync the directory and close the descriptors. The filesystem must
support O_TMPFILE and linkat. If the initial AT_EMPTY_PATH link returns
ENOENT or EPERM, the writer retries through `/proc/self/fd/<fd>` with
AT_SYMLINK_FOLLOW. This needs procfs. Both paths keep the original file
and directory open and refuse to replace an existing name. A failure before linking leaves the name
unpublished. A failure after linking can leave a complete record with an
unconfirmed write. Inspect it with a reader before deciding how to recover.

Use stable regular files in a controlled directory. The reader opens once,
reads at most the expected size plus one byte and requires exact length
and EOF. It closes the descriptor and releases the temporary buffer on
success or rejection. It validates the signed claim before testing a
model premise, so a malformed claim always selects failure 1. Concurrent external replacement,
physical instrument identity, time of collection, freshness and calibration
are outside this contract. A consistent replacement of inputs and result
can pass recomputation. The sign word encodes an integer's sign and supplies
no authentication.

## ADR-009 checks

```sh
SOUNIO_TRACE_RECORDS=1 bash scripts/ci/evidence_records_gate.sh
```

Run on x86-64 Linux with QEMU user mode, strace and the Lean version from
formal/lean-toolchain. LEAN_BIN can name the pinned executable. Omit
SOUNIO_TRACE_RECORDS for the suite without fault injection.
The [repeat client](repeat.sio) runs 64 attempts per file. On x86-64 the
trace pairs buffer mappings and releases by address for valid, malformed
and false-premise inputs. This checks temporary file buffers only. Both
targets exercise injected link errors, including a second writer that
must leave the first record in place.

[BuiltinRecord](../../../formal/BuiltinRecord.lean) proves checked digit
accumulation, canonical sign and magnitude, and agreement on the local
contract and claim. [AtomicRecord](../../../formal/AtomicRecord.lean)
models complete publication, unconfirmed outcomes and competing writers
without external unlink. The executable gate compares independently built
readers and writers across both targets. The proofs assume the specified
file operations and do not verify the native instruction encoders or kernel.

### Argument evaluation

[The snapshot example](snapshot.sio) passes a mutable destination path and
a first reading of 12. Evaluating the second reading changes both local
variables and yields 5. The writer still publishes to `contrast.evd` and
returns −7. The reader recomputes 5 − 12 from the same record. The gate
checks both results and verifies that no `later.evd` was published.
