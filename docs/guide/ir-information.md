<!-- docs:meta
topic_id: repo.docs.guide.ir-information
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.ir-information
-->

# HR11.1 · Information in a Madaros IR slice

See [information recovery](information-recovery.md) to choose between
aggregate removal, IR analysis and a generated inverse.

Which slice-entry words must be retained to distinguish values of one
selected register from the final destination? This opt-in diagnostic
consumes actual `NV2_IR` records. It does not change code generation.
See [HR11.0](../evidence/hr110.md) for the separate service-level laws.

## Run one observation

Use the rebuilt Madaros ELF, Python 3.10+, Bash and the pinned Lean toolchain.
From the repository root, give the source, function, inclusive first and last
instruction indices (zero-based), input register and a fresh output directory.

```bash
export MADAROS_RAW_BIN=/absolute/path/to/gen2/madaros
bash tools/ir/analyze.sh --word64 tests/fixtures/hr111/words.sio translate 1 1 0 /tmp/translate-hr111
```

The [launcher](../../tools/ir/analyze.sh) compiles the source without
executing the user program. It saves the filtered trace (`program.tr`),
logs, input hashes and `report.json`. For a classified slice it also
generates `Claim.lean` and checks it with Lean. An `Unknown` report
has no certificate and can still exit successfully. Read `classification`
before using a result.

In the HR-C.3 gen2 trace, `translate` at instruction 1 computes `s + x`.
For input r0 the report gives `Conditional` and `"retain": [1]`. The
pairs (0, 0) and (1, 2⁶⁴ − 1) both give zero. Compare the first XOR
of `mix` with both XORs using the same trace.

```bash
D=/tmp/translate-hr111
python3 -B tools/ir/hr111.py "$D/info" "$D/program.tr" mix 1 1 0 --word64
python3 -B tools/ir/hr111.py "$D/info" "$D/program.tr" mix 1 2 0 --word64
```

The first report is `Conditional` with r1 retained. The second is
`Preserved` with an empty list because the second XOR cancels r1.
Check `program.tr` when changing compiler revisions. Instruction numbers
and register IDs can change.

The [Python adapter](../../tools/ir/hr111.py) validates framing, selects
a contiguous slice and maps its registers to dense indices.
The [Sounio engine](../../tools/ir/information.sio)
propagates coefficients backward through definitions. It removes the new
destination before adding source contributions, including repeated registers
and in-place assignments. The adapter restores the original register IDs,
constructs collision witnesses and writes Lean obligations on request
(`--lean NEW_FILE`). The two direct calls above only print JSON.

## Contract

The observable is the destination of the last instruction. Inputs are
independent arbitrary 64-bit patterns at slice entry. The explicit
`--word64` assumption gives addition and subtraction modulo 2⁶⁴. The trace
does not establish integer types, absence of checked overflow, path
reachability, or independence of actual arguments. A collision here may
be unreachable in the source program. Other live registers, control
effects and memory are outside this observation.

| Result | Meaning | Example |
|---|---|---|
| Preserved | Output distinguishes the selected word without other entry registers | (s XOR x) XOR x |
| Conditional | Fixing the listed registers restores injectivity. Hiding one can yield a collision | s + x |
| Erased | Two distinct selected words give the same output even with all other inputs fixed | s + s |
| Unknown | No classification in this fragment | s × x, stores, mixed dependent XOR and addition |

Erased means some distinctions are lost. Doubling merges 0 and 2⁶³,
while tripling is invertible modulo 2⁶⁴. Neither example describes
unbounded integer arithmetic. An output independent of the chosen input
has coefficient zero. This includes a register that is never read.
A constant offset may be unknown because NV2 omits immediate values.
Holding it fixed suffices to compare outputs.

For affine slices the normalized expression is a·s + Σ bᵢ·xᵢ + k.
Odd a has a modular inverse. For even a, adding 2⁶³ to s leaves the
output unchanged. For a nonzero side coefficient b, (0, 0) and (b, −a)
collide when the side register is hidden. XOR instead tracks parity of
each dependency and cancels duplicate operands. JSON witnesses omit
zero-valued words. The coefficient map includes the selected word.
The retained list is sufficient and concerns entry registers only.

The limit is 32 instructions with at most 97 dense register slots.
Integer coefficient magnitudes are bounded by 2³². Supported operations
are add, sub, bitxor, same-register bitand/bitor and fixed immediate loads.
Unsupported flags, opaque operations, calls, memory, floating return metadata
and overlong slices yield Unknown. Broken trace structure, missing or
ambiguous functions and invalid intervals fail the command.

## Evidence and scope

Run `bash scripts/ci/hr111_ir_gate.sh` with MADAROS_RAW_BIN set.
The gate compiles the [fixture](../../tests/fixtures/hr111/words.sio)
and the HR10 accumulator with its two-stream driver. The
[HR-C.3 gen2 replay](../evidence/hr-c3/replay.txt) passed this gate.
The [test driver](../../scripts/ci/hr111_ir_test.py) checks 14 reports
on real traces. In `hr9`, instruction
28 computes r21 from r9 and r20 and yields Conditional for r9 at that
boundary. Instruction 147 has flags 6 and instruction 14 writes an array.
Both yield Unknown. No whole-function inference follows.

The independent forward evaluator checks basis vectors and concrete
64-bit collisions. It also enumerates 100,864 three-bit inputs over 197
synthetic slices, accounting for coefficients that vanish at reduced width.
The [six Lean lemmas](../../formal/SCWordInformation.lean) check normalized
expressions. The gate evaluates 238 generated proof obligations and rejects
an intentionally false doubling witness. The trace parser and backward
normalization remain tested software outside the proof boundary.
No energy estimate, physical erasure or thermodynamic bound follows.

## From a slice to recovery

Use [information contracts](information-contracts.md) for source-level
checks and generated inverses. A slice report alone cannot authorize
an inverse or choose storage. For example, the
[HR12 frame](../../examples/fpga/hr120_recover.sio) uses explicit
wrapping operations and a separate recoverability contract.
At fixed x, its output has 512 possible original words per reachable
value. A nine-bit tag distinguishes them. Recovery also requires the
matching side word, output order and live frame on the same compute unit.
The [HR-C.1 audit](../evidence/hr-c1/README.md) shows how changing x
can return a different word with status zero. The
[HR-C.3 bootstrap](../evidence/hr-c3/README.md) checks compiler
reproducibility. The strict science check on that frame
remains unresolved (`E-SRB-000`).
