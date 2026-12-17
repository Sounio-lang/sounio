# HR11.1 · Information in a Madaros IR slice

Which slice-entry words must be retained to distinguish values of one
selected register from the final destination? This opt-in diagnostic
consumes actual NV2_IR records. It does not change code generation.
See [HR11.0](../evidence/hr110.md) for the separate service-level laws.

## Run one observation

Use the rebuilt Madaros ELF, Python 3.10+, Bash and the pinned Lean toolchain.
From the repository root, give the source, function, inclusive first and last
instruction numbers, input register and a fresh output directory.

```bash
export MADAROS_RAW_BIN=/absolute/path/to/gen2/madaros
bash tools/ir/analyze.sh --word64 tests/fixtures/hr111/words.sio translate 1 1 0 /tmp/translate-hr111
```

The launcher saves the raw trace, compilation logs, hashes and report.
The source is compiled without executing the resulting user program.
Inspect program.tr to choose new indices. Trace numbers can change with
compiler revisions. For further slices of the same trace, reuse the analyzer.

```bash
D=/tmp/translate-hr111
python3 -B tools/ir/hr111.py "$D/info" "$D/program.tr" mix 1 2 0 --word64
```

The Python adapter validates framing, selects a contiguous slice and maps
its registers to dense indices. The [Sounio engine](../../tools/ir/information.sio)
propagates coefficients backward through definitions. It removes the new
destination before adding source contributions, including repeated registers
and in-place assignments. The adapter restores the original register IDs,
constructs collision witnesses and emits Lean obligations. Only the launcher
and CI gate also run Lean. Unknown produces no claim.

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
and the HR10 accumulator with its two-stream driver. On the HR10.5 gen1
and gen2 ELFs the 14 JSON reports were identical. In hr9, instruction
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

See [HR11.2](information-contracts.md) for compiler-checked bitwise function contracts.
