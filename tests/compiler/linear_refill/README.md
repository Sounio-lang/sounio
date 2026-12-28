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
  Every break must leave the same strict slots available. An affine slot
  remains available only if every exit preserves it.
* Each conditional saves its own entry snapshot in its checker call frame.
  Only arms that fall through contribute to the state after the conditional.
  A terminating arm already contributed to its jump target. This separates
  two mutually exclusive transfers in [exits.sio](exits.sio) and also detects
  the inconsistent refill in [lost.sio](lost.sio). The old 16-level snapshot
  storage remains reserved for layout compatibility during bootstrap.

## Pattern matching

The scrutinee runs once. Each arm starts with the resulting ownership state,
checks its pattern bindings in a local scope and contributes only if it can
reach the next statement. Arms ending in break contribute to the enclosing
loop instead. A guard must preserve availability because it may fail and
resume matching. A wildcard may drop an affine value. It cannot silently
discard a strict linear value.

Integer, Boolean and string matches include the unchanged input state when
coverage is unproven. An unguarded wildcard or binding covers all values.
Two unguarded Boolean literals also cover a Boolean. This check is conservative
for combined patterns, shadowed global constants and finite integer domains.
The separate user-enum exhaustiveness check remains in place. These rules
do not establish coverage for every possible nested payload pattern.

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
The proofs characterize acceptance for arbitrary lists under stable slot indices and a complete suffix of locals.
A second table compares 512 combinations of three candidate exits. It varies
reachability and the consumption flags of one strict slot and one affine slot
independently. The third table has 1,024 cases that vary three pattern
classes per arm plus a catch-all, their guards, and the scalar domain.
The Lean statements characterize strict agreement and affine
availability over arbitrarily many exits. The comparison checks the actual
Sounio accumulator and diagnostic priority. It does not establish that the
compiler identifies every reachable path or constructs every slot correctly.

The second command needs a compiler rebuilt with this checker. It executes
ten valid programs, including a generated conditional nested 19 levels deep,
and requires the expected diagnostic (E039 or E040) and no executable for
fourteen negative programs. The consuming guard requires E039 and may also
leave a strict slot unconsumed (E040). It runs all cases before reporting
failures.

At eb7058dde5 the stock compiler passed five cases. It rejected the valid
two-exit program, the deep conditional and four valid matches. It accepted
thirteen invalid programs including [a missed integer arm](match_miss.sio)
and [a guard that consumes its input](match_guard.sio).
The [break](break.sio) and [continue](continue.sio) cases printed serial 10
twice. This is a baseline measurement. Acceptance of the revision requires
all 24 cases on the rebuilt compiler.
