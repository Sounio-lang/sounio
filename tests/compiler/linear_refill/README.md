# Linear refills across loop edges

A mutable linear binding can be consumed and replaced. See [pair.sio](pair.sio)
for two simultaneous replacements. A jump before either replacement would let a
later iteration read the old serial again.

The checker records the available slots of the enclosing borrow environment at
loop entry. The snapshot precedes a repeated while condition and follows a
one-shot for iterator. Nested loops save and restore the enclosing snapshot.

* A continue or fallthrough must preserve each outer linear slot. The false
  condition and break of a while or for also meet a zero-iteration path.
* Losing an available slot reports E039. Filling a previously consumed strict
  slot on only one path reports E040. An affine slot may be discarded.
* At a jump, live strict locals beyond the entry prefix report E040, even
  when a later statement in the block would have discharged them.
* A loop with no zero-iteration path may transfer an outer value via break.
  The jump check follows evaluation of the payload. See [payload.sio](payload.sio).

## Reproduction

Run from the repository root with the compiler selected through the standard
resolver. Set LEAN_BIN to the Lean executable pinned by formal if needed.

```sh
ROBUST_ARM64=1 bash scripts/ci/linear_refill_gate.sh --kernel
bash scripts/ci/linear_refill_gate.sh --language
```

The first command compiles the borrow module with its AST dependencies and
[kernel.sio](kernel.sio). It compares 256 rows with [LinearRefill.lean](../../../formal/LinearRefill.lean)
on the host and under QEMU AArch64. Each row varies two outer slots, affinity
of the second, presence and affinity of a live local, and the exit kind.
The proofs characterize acceptance for arbitrary lists under stable slot
indices and a complete suffix of locals. They do not prove the compiler's
construction of those lists, branch reachability, or agreement of multiple
value-carrying breaks. The finite comparison checks diagnostic priority too.

The second command needs a compiler rebuilt with this checker. It executes
three valid programs and requires E039 or E040 and no executable for eight
negative programs. A stock compiler at eb7058dde5 accepts the invalid
[break](break.sio), [continue](continue.sio), [guard](guard.sio), and
[local](local.sio) cases. The first two print the same serial 10 twice.
