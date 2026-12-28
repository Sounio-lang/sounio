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

## Tuples and named fields

Ownership is computed over by-value components. A strict component makes
the tuple strict. Otherwise an affine component makes it affine. A reference
does not transfer its referent. Structure collection repeats this calculation
until the modes stop changing, including forward declarations. A generic
field parameter is excluded from lookup by name during that pass.

A split move transfers every strict component exactly once and an affine
component at most once. This applies to direct value projections, structure
patterns and the projections emitted for destructuring lets. In
[nested_product.sio](nested_product.sio) the outer and inner field zero
are separate transfers. Each parser temporary has its own identity. Source
identifiers such as [__tup0](temp.sio) must obey the usual rules. The
parser generates names beginning with `$tup`, which the source lexer
rejects. A missing destination reports E040, while duplicate moves report
E039 for linear values and E268 for affine values.

This covers concrete tuple components and named structures known to the
checker. The calculation does not infer an arbitrary generic parameter's
ownership before substitution or provide partial moves across separate
statements. Enum payloads and borrowed projections have separate rules.

## Ownership through sums

An enum value has the strongest ownership mode of its possible payloads.
The checker iterates the enum and structure tables together, so a forward
reference can carry an obligation through several alternating products and
sums. A tag with no payload introduces no local obligation when matched.
For a payload variant the pattern must account for the actual positional
or named fields of that variant. [enum.sio](enum.sio) consumes a single
reading. [enumreuse.sio](enumreuse.sio) attempts the transfer twice.

The built-in constructors Some, Ok and Err consume their argument and retain
its type. Option and Result with owned contents require full tag coverage.
Guarded arms do not by themselves cover a tag. [opalias.sio](opalias.sio)
exercises the original binding after the move. [optiondrop.sio](optiondrop.sio)
constructs the payload inline so an unrelated unconsumed source variable
cannot make the test pass.

The lowerer keeps the scalar Result encoding when both descriptors fit three
bits. For a named structure it stores an interned name until layout lookup,
using two 20-bit fields and a marker at bit 40 in compiler metadata. The
runtime tag and data words are unchanged. Unresolvable layouts are refused.
This does not provide generic layout inference for arbitrary nested sums.
The existing limitations on tuple and wide numeric enum payloads still apply.

## Borrowed observations

Reading a scalar through a shared or exclusive reference leaves the owner
available. [refexplicit.sio](refexplicit.sio) reads `(*e).serial` and then
consumes the original. Moving `*e` out of a reference reports E038. A field
base, method receiver or match scrutinee may inspect a dereference at the immediate child
depth. The previous projection depth is restored after checking the child.
In [refnested.sio](refnested.sio), the argument to `relay` is deeper and
still requires ownership.

A borrowed structure field or pattern binding with an affine or strict
payload is a shared view. Passing that view to a consuming function reports
E009. The owner retains the obligation. Compare [readenum.sio](readenum.sio)
with [refenum.sio](refenum.sio). Coverage of borrowed Option and Result
uses the underlying sum type. These checks do not model reference lifetimes
or establish the absence of aliasing through raw pointers.

The same rule applies to tuple slots. For `p: &(Evidence, i64)`,
[readtuple.sio](readtuple.sio) observes `p.0.serial` and
[readtag.sio](readtag.sio) copies `p.1`. The original tuple can subsequently
transfer its first slot. In [reftuple.sio](reftuple.sio), passing `p.0`
directly to an owner parameter must fail. A missing slot or a nondecimal
selector reports E047. The checker, split validator and IR lowerer use
`ast_tuple_index` on the whole selector. It checks storage length and signed
overflow before arithmetic. A syntactically valid index still has to denote
a slot in the type. The decoder does not enlarge backend tuple layouts.

## Method receivers

The signature table keeps the declared mode of `self` separately from the
ordinary parameter list. This preserves argument numbering. Both checker
paths defer ownership of a direct identifier until method resolution.
Calls nested in the receiver are evaluated with the ordinary move rules.
The same lookup handles an instantiated receiver whose method is recorded
against the origin of its template.

| Declaration | Rule for a named linear or affine receiver |
| --- | --- |
| `self: Evidence` | Move before checking arguments. A reference cannot supply an owner. |
| `self: &Evidence` | Hold a shared loan while checking the arguments. |
| `self: &!Evidence` | Require a mutable binding or exclusive reference. Refuse a shared reference. |

A reference returned from the call retains the receiver loan. A direct
explicit borrow such as `(&e).inspect()` releases its temporary loan after
a scalar observation. Calling an observing method on a strict temporary
would discard it. [methodtemp.sio](methodtemp.sio) requires E040, while
[methodchain.sio](methodchain.sio) transfers that temporary to a consuming
method. [methodalias.sio](methodalias.sio) requires E038 because the receiver
is still borrowed when an argument tries to move it. E040 can accompany
that refusal when the original owner reaches the scope exit.

This covers resolved named receivers. Abstract trait bounds without a
resolved receiver signature, arbitrary references nested in return values
and subsequent lifetime inference remain outside this check.

## Reproduction

Run from the repository root with the compiler selected through the standard
resolver. Set LEAN_BIN to the Lean executable pinned by formal if needed.

```sh
ROBUST_ARM64=1 bash scripts/ci/linear_refill_gate.sh --kernel
bash scripts/ci/linear_refill_gate.sh --language
bash scripts/ci/linear_refill_gate.sh --language-arm64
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

The fourth table adds 108 combinations of three component modes and zero
through three destinations. Another 169 rows test Result descriptor pairs
near encoding boundaries. The next 120 rows vary reference status, ownership
mode, expression depth and projection depth including the unset sentinel.
Another 60 rows compare decimal selectors around the signed 64-bit
boundary with an unbounded Lean calculation. These include invalid bytes
immediately before and after the decimal digits. Lean proves that the
pre-multiplication check accepts precisely the representable steps for
natural prefixes and decimal digits. It also proves that the recursive
projection model applies the view only to the indexed element, returning
none outside the list. The last 72 rows cover all combinations of three
ownership modes, four declarations, three reference states and two receiver
shapes. The Lean model characterizes exactly when dispatch moves a named
owner, rejects a shared-to-exclusive upgrade and rejects discarding a
strict temporary through a borrowing method. There are 2,321 rows per
architecture. Lean characterizes the view decision
and proves that any positive extra depth denies a borrowed move. Lean proves
the sum mode is the least upper bound, descriptor round trips for all pairs
of 20-bit natural numbers and the signed 64-bit size bound. The latter
proofs concern the mathematical encoding. They do not verify the full
lowerer, machine code or memory representation.

The gate also checks 120 temporary names and decimal projection indices.
It compiles [projections.sio](projections.sio) with the actual AST declarations,
parser split emitters, type tables, interner, layout lookup and transfer checks
extracted from the source. Its 88 checks use constructed ASTs and tables.
An existing slot with a prior type error must not create a spurious E047.
The checks exercise the actual signature table across a 512-entry chunk
boundary, lookup by template origin, successful and conflicting loans, and
the consumed state of strict and affine receivers.
The two structure names are interned in the reverse of layout order to make
a mistaken index substitution observable.

Both language commands require a rebuilt compiler to validate the revision.
Each executes 37 valid programs (native or AArch64 under QEMU)
and requires the expected diagnostic (E003, E009, E038, E039, E040, E047, E268 or E280) and no
executable for 54 negative programs. The consuming guard requires E039 and
may also leave a strict slot unconsumed (E040). The gate reports all cases.

At eb7058dde5 the stock compiler passed the same 25 cases on both targets. It rejected 14 valid
programs and accepted 48 invalid programs. Four rejections had unexpected
diagnostics. The optionreuse and refmiss cases had E040 instead of E039 and
E280 respectively. The refoption case had E009 plus E040. The badtuplename
case reached IR lowering without E047. The invalid index in badtupleidx
printed 042 and reftuple printed 4242. The [break](break.sio) and
[continue](continue.sio) cases printed serial 10 twice. Both the enum reuse
and Option alias programs printed 4242. This is a baseline measurement.
The same baseline rejected a single consuming method call with E040 but
accepted a second use of its owner. The alias case printed 84.
Acceptance requires all 91 cases per target on the rebuilt compiler.
