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

Before transferring a payload the checker validates the pattern's enum
and tag, including for borrowed subjects and named fields. An unrelated
owner or missing tag receives E478 even with a wildcard fallback. This
applies to ordinary functions as well as wrappers. An invalid pattern
recovers the local names for diagnostics without granting ownership
of the declared payload. [forwardsumowner.sio](forwardsumowner.sio)
therefore reports E478 on the pattern and E009 at the linear closure
call without a spurious unbound-variable diagnostic.

A specialized enum can name its registered template, as exercised by
[enum_generic_payload_basic.sio](../../run-pass/enum_generic_payload_basic.sio).
An integer discriminant can match a qualified declared unit variant
without bindings, as in [native_enum_basic.sio](../../run-pass/native_enum_basic.sio).
An integer cannot supply variant payloads. For a qualified constructor
the checker reads the segment immediately before the tag. This comparison
does not distinguish unrelated modules with identically named enums.

[VariantOwners.lean](../../../formal/VariantOwners.lean) models qualifier
resolution, tag membership, the registered template and the restriction
on integer discriminants. It assumes faithful declaration and origin
tables. The linear pattern gate checks the two-owner, three-tag grid
from Lean plus borrowed, named, generic, built-in and integer controls.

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
uses the underlying sum type.

When a borrowed product contains an owned linear component, an explicit
borrow supplies the reference at the immediate projection. For example,
`read(&p.item)` receives one shared reference. With `p: &!Packet`,
`edit(&!p.item)` can update the original field. With `p: &Packet`, that
write is rejected with E267. Ordinary `p.item` still denotes a shared
view, including through an exclusive parent. It cannot satisfy a consuming
argument. The same rules apply to `p.0`. A field declared as a reference
retains its declared type before the explicit operator is applied.

[LinearReborrow.lean](../../../formal/LinearReborrow.lean) models these
access transitions for arbitrary sequences of projections. An exclusive
result requires an exclusive starting point and exclusive steps throughout.
The proof assumes that the checker supplies the actual parent permission
and projection depth. The [projection gate](../../../scripts/ci/linear_projection_gate.sh)
checks 16 record and tuple combinations against Lean, verifies the owner
after each successful call, and runs both phonon factor regressions.

An Option slot holds zero for None or a handle to a payload cell for Some.
When matching a reference parameter, the compiler reads the slot before
testing the tag. [readoptzero.sio](readoptzero.sio) distinguishes Some(42),
Some(0) and None by printing 42099. [readoption.sio](readoption.sio) checks
that the observed structure and the subsequently consumed owner both have
serial 42. These checks do not model reference lifetimes
or establish the absence of aliasing through raw pointers.

For a direct borrow in an unguarded match whose arms only project scalar
values or return literals, the temporary loan ends after a successful
match. [matchloan.sio](matchloan.sio) takes an exclusive loan after a
shared one. [matchalias.sio](matchalias.sio) keeps a separate loan active
and [matchescape.sio](matchescape.sio) returns a reference. Both require
E038. Guards, calls, blocks and aggregate results retain conservative
loan tracking.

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
a scalar observation. Method lookup uses the underlying structure name
for both [shared](methodborrow.sio) and [exclusive](methodmutborrow.sio)
explicit borrows. Both programs print 4242. Calling an observing method on a strict temporary
would discard it. [methodtemp.sio](methodtemp.sio) requires E040, while
[methodchain.sio](methodchain.sio) transfers that temporary to a consuming
method. [methodalias.sio](methodalias.sio) requires E038 because the receiver
is still borrowed when an argument tries to move it. E040 can accompany
that refusal when the original owner reaches the scope exit.

This covers resolved named receivers. Abstract trait bounds without a
resolved receiver signature, arbitrary references nested in return values
and subsequent lifetime inference remain outside this check.

## Function arguments and captured owners

[fnarg.sio](fnarg.sio) transfers the argument to a function pointer.
[fnargreuse.sio](fnargreuse.sio) attempts a second transfer and requires
E039. A separate obligation arises when the *function itself* owns evidence.
The signature stores a fact inferred from the declaration body. The
first parameter must be a callback. Every normal path must invoke it
once and use each remaining parameter exactly once. The prefix
may rename the callback or its arguments through unannotated immutable
bindings of bare identifiers. An
explicit return is allowed. This includes [once.sio](once.sio) with no
additional arguments and [forward.sio](forward.sio) with one argument.

The checker uses this fact before passing a closure with linear captures
to a reusable function parameter. Failure to establish the forward reports
E009. A successful transfer consumes the closure binding, as exercised
by [forwardreuse.sio](forwardreuse.sio). [freecb.sio](freecb.sio) calls
a capture-free callback twice. Both lowering scans use the same AST rule.
Preregistration compares the full interned name on hash hits. The older
IR fallback for already lowered multi-parameter functions remains available.

For example, [forwardchain.sio](forwardchain.sio) returns 79 for the
captured value 42 and ordered arguments 3 and 7. The forwarder is

```sio
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    let g = f
    let h = g
    h(x,y)
}
```

[forwardorder.sio](forwardorder.sio) uses `f(y,x)` instead. Its result
is 115 because the closure computes `42 + 7 * 10 + 3`. The call site
evaluates its arguments once in source order. For direct closure
specialization the lowerer records one-based source positions in reverse
callback order during preregistration. It prepends the corresponding
evaluated registers, then prepends the captures. The gate checks all
six permutations of three arguments, a literal closure, a local alias
and a runtime choice between two different orders. An observable
argument probe prints 3 then 7 before the callback prints 115.

When static specialization needs a common order, alternatives must
agree or lowering reports an error. Ordinary dynamic dispatch can
execute different bodies with different orders. The existing registry
capacity and module name resolution rules still apply.

Each parameter has one current name. The checker follows these names
individually, rejects overwriting a live name and counts how many bindings
it traversed. Distinct initial names and fresh destinations ensure a
binding can affect at most one path. All bindings must be accounted for.
This prevents the optimizer from eliding extra work in a callback wrapper.
[forwardfield.sio](forwardfield.sio) transfers an owned argument while
the callback reads a sibling. The gate also transfers the observed field
instead and requires E039 after argument evaluation.

Run `bash scripts/ci/linear_forward_alias_gate.sh --native` or use
`--arm64`. [LinearForwardAlias.lean](../../../formal/LinearForwardAlias.lean)
updates the ordered list of names one statement at a time and proves
preservation of distinctness, length and position across arbitrary valid
sequences. The gate compares 60 generated programs with this reference
and accepts six of them, three for each order. Four more theorems
cover reverse traversal, preservation of the values as a permutation,
single use of distinct positions and the capture prefix. The kernel
gate extracts the production order registry and register placement
helpers and checks both orders including explicit return. The correspondence
between AST names and Lean identifiers is tested on these examples.

### One invocation with a computed argument or result

```sio
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    f(y + 1, x * 2)
}
```

With the same capture and inputs, [forwardtransform.sio](forwardtransform.sio)
prints 128. The checker proves one invocation using
`checker_invokes_callback_once`. The stricter `ast_forwards_callback_once`
predicate fails, so the ordinary call executes the arithmetic.
[forwardmixed.sio](forwardmixed.sio) chooses between this wrapper and
an identity forwarder at runtime. Its two calls print 128 and 79.

The checker counts each live name separately. It also counts all
identifier leaves to exclude free names and stale aliases. A callback may appear as
the direct callee or move to a fresh immutable alias. Sequential subexpressions
add their counts. An `if` requires equal counts in both branches and
includes the guard once, as in [forwardbranch.sio](forwardbranch.sio).
The right operand of a short circuit may be skipped, so its count must
be zero. The supported expressions include numeric and Boolean literals,
strict binary operators, negation, blocks with immutable locals, an
explicit outer return and immutable renamings. Labelled calls, arbitrary callees,
loops in the wrapper and escaping callbacks have no such proof.

[CallbackPaths.lean](../../../formal/CallbackPaths.lean) proves agreement
between the abstract count and each normal path, exact use for count
one, and refusal when two paths disagree. These theorems assume correct
leaf counts. They do not prove AST extraction, termination, exception
safety or execution of the emitted machine code. The alias gate tests
18 combinations of branch counts and Boolean inputs plus eight controls.
The kernel gate separately verifies that a computed result qualifies
for a one-call contract and fails both transparency checks.

### Computed local bindings

[forwardlocals.sio](forwardlocals.sio) produces the same 128 as the inline
expression. Each intermediate can have a type annotation.

```sio
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    let z = y + 1
    let w = x * 2
    f(z,w)
}
```

The checker reads each initializer in the preceding scope and counts
the new binding in the remaining statements. Each local must occur
exactly once on every normal path through its scope. A local declared
inside an arm is checked there. A callback result can itself be bound
and transformed before returning. Only an unannotated direct move
transfers the right to invoke the callback to another name.

For the total count, each verified local accounts for one internal
read. Subtracting those reads leaves the number of external reads.
The checker compares it with the distinct parameter count and verifies
each parameter individually. In [forwardlocalsunused.sio](forwardlocalsunused.sio),
`f(z,x)` ignores `w` and reads `x` twice across the function, so passing
a linear closure receives E009. Mutable bindings and name collisions remain outside
this inference rule.

[CallbackLocals.lean](../../../formal/CallbackLocals.lean) models a path
as initializer reads followed by the remaining reads. Four theorems
establish preservation of outer counts, removal of exactly one internal
read, separation of an outer use between initializer and suffix, and
exclusion of extra names under the total and per-name checks. They
assume fresh, resolved identifiers. The alias gate compiles 16 argument
choices and ten further controls per target. The suffix checks reuse
the AST without substitution and can take quadratic time in a flat
sequence of bindings.

### Tuple patterns in a one-shot wrapper

[forwardtuple.sio](forwardtuple.sio) prints 128 with the same captured
evidence and inputs as the local binding example.

```sio
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    let (z,w) = (y+1,x*2)
    f(z,w)
}
```

The parser evaluates the initializer once and introduces a temporary
with a width marker. For each temporary, the contract checker requires
the projections in parser order from index zero through width minus one.
A nested split has its own owner. Interleaved reads of that owner do
not count toward the parent. The checker also verifies the number of
reads in the suffix and subtracts the width from the total internal
reads. Each user binding must still be consumed once. Omitting an index
with a wildcard or repeating a binder in the call fails certification.
This rule does not authorize eliding the computations or arbitrary
partial field reads.

[CallbackTuples.lean](../../../formal/CallbackTuples.lean) models an
ordered trace of owner and index pairs. Its five results cover isolation
of nested projections, unique coverage, bounds, internal read accounting
and missing components. They assume the trace describes the parsed
pattern. The kernel gate exercises parser emission and a duplicate-zero
trace with two reads. The alias gate checks all 27 choices of three
arguments for both flat and nested splits plus eight controls on each
target. Run the same linear refill and forward alias gates as above.

### Named record patterns in a one-shot wrapper

[forwardrecord.sio](forwardrecord.sio) prints 128. The captured evidence
contributes 42. For inputs 3 and 7, the callback receives 8 and 6.

```sio
struct Pair { left:i64, right:i64 }
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    let Pair { right:w, left:z } = Pair { left:y+1, right:x*2 }
    f(z,w)
}
```

The checker scans the full item list for a unique structure with the
pattern name, including later declarations. Missing or ambiguous names
cannot establish this contract. A field selector must occur exactly once
for its owner. Renaming, reordering and nested patterns are allowed.
The suffix must read the temporary exactly as often as the declaration
has fields. Every user binding still needs one use on each normal path.
A record initializer contributes the reads of all field expressions.
[forwardrecordskip.sio](forwardrecordskip.sio) omits the right field and
receives E009 at the call with a linear capture. Ordinary field access
through a user binding cannot justify a split. The wrapper executes its
body, including the arithmetic.

[CallbackRecords.lean](../../../formal/CallbackRecords.lean) proves that
for distinct declared names the counts and length characterize exactly
the permutations. It also proves uniqueness, coverage and isolation of
other owners. These results assume faithful projection traces and resolved
names. They do not verify parsing, module resolution or machine code.
The forward alias gate compares all 27 ordered triples of selectors with
Lean and checks seven additional clients, including a later declaration,
a stored value and nested patterns with overlapping names.

### Match inside a wrapper with a linear callback

[forwardmatch.sio](forwardmatch.sio) executes a callback that consumes
captured evidence. The subject is evaluated once. Each selected arm
must account for the same number of uses of each outer name.

```sio
fn invoke(f: fn(i64,i64) -> i64, x:i64, y:i64) -> i64 {
    match x { 3 => f(y+1,6), n => f(y,n) }
}
```

The first arm contributes one use each of `f` and `y`. The second has
one extra read, discharged by the fresh binder `n`. The subject consumes
`x`. The compiler rejects [forwardmatchskip.sio](forwardmatchskip.sio)
with E009 even when a particular input selects the valid arm.

A guard can read fresh pattern bindings. Its failure must preserve every
outer use for later arms. For example, `n if n > 0 => f(y,6)` uses the
binding in the guard. An unguarded fallback must still cover the other
values. The checker also recognizes opposite unguarded Boolean tests
at the same field path. Incompatible literal or product patterns on
known scalar subjects receive E478. This contract conservatively excludes mutable,
repeated and shadowing binders and or-patterns. Bindings that might designate
a global constant cannot witness a fresh local.

[CallbackMatch.lean](../../../formal/CallbackMatch.lean) models a selected
arm, a pattern miss and a failed guard. The path theorem assumes the
checker has established the per-arm counts and a body is reached. The
compiler checks coverage separately. The forward alias gate compares
zero, one and two calls in each arm for both subject choices and exercises
additional guards, tuples, Boolean coverage and a callback in the subject.

### Module ownership of enum variants

Two modules can export `Packet` with different variant orders. Qualify
both the parameter and the pattern when importing both with globs.

```sio
use alpha::*
use beta::*
fn read_a(x:alpha::Packet) -> i64 {
    match x { alpha::Packet::Sample(n) => n, _ => 0 }
}
```

The module identity pass indexes enum declarations before merging the
programs. For colliding names it appends an internal module suffix to
declarations, imports, types, constructor paths and patterns.

A colliding symbol uses the enum name followed by `$e` and the resolved
file path. For a file under the entry directory, the path is relative to
that directory. Other files retain the loader's resolved spelling.
ASCII letters and digits pass through. Each other byte becomes an
underscore and two uppercase hex digits. For example, `sensor/raw.sio`
and `sensor_2Fraw.sio` yield distinct keys ending in `sensor_2Fraw_2Esio`
and `sensor_5F2Fraw_2Esio`. This stabilizes keys across import order and
relocation of the entire entry directory with its local dependencies.
Changing the entry root or the set of colliding names can still change
an internal symbol. It carries no claim about external evidence identity.

Unqualified references prefer the defining module, then a unique visible
import. Unresolved qualified owners and ambiguous imports produce
`module_enum_identity`. A pattern resolved to the other enum produces
E478. The index holds 4096 declarations. The full internal name must
fit the 384-byte name buffer. Overflow produces `module_enum_identity`.

Run `bash scripts/ci/linear_pattern_gate.sh --native` or use `--arm64`
with QEMU. The module tests exchange import order, combine payloads 3
and 9 into 39 and exercise glob, named and braced imports. The four
theorems in `formal/ModuleEnumOwners.lean` cover lookup under distinct
resolved keys. The four in `formal/EnumModuleKey.lean` prove the digit
inverse, path round trip, injectivity and distinctness for a common enum
name. The tests compare the concrete owner keys emitted by `check` and
`build` in each import order. Loader resolution, root selection and the
compiled implementation remain outside those proofs.

### Forward references to generic enum templates

A client signature can now mention `Packet<i64>` when the template
`enum Packet<T> { Sample(T), Empty }` is declared later or imported.
The checker collects generic enum templates first. Ordinary collection
skips those same declarations, so constructors are registered once.
Merged function specializations retain each declaration's module stamp
in both passes. Payload shape restrictions still apply, including E264
for unsupported generic enum definitions.

The template cases in `linear_pattern_gate.sh` exercise both import
orders, a single provider, a specialized function call and a local
forward declaration. Cross-module values and wrong type arguments
receive E009. A pattern naming the wrong enum receives E478.
`formal/EnumTemplateOrder.lean` proves that scheduling preserves the
multiset of stamped declarations and places each template before each
ordinary item. It assumes correct classification and stamping.

### Exhaustive sum parameters

[forwardsum.sio](forwardsum.sio) calls a closure that consumes evidence
with serial 42. For `Packet::Sample(3)` and `y = 7` it prints 115.

```sio
enum Packet { Sample(i64), Empty }
fn invoke(f: fn(i64,i64) -> i64, x:Packet, y:i64) -> i64 {
    match x {
        Packet::Sample(n) => f(y,n),
        Packet::Empty => f(y,0)
    }
}
```

When a wrapper matches a sum parameter directly, the checker uses its
declared type to look up the variants in the full list of items. A single
unqualified enum type name must identify a unique declaration. The
built-in alternatives are `Some` and `None` for `Option`, and `Ok` and
`Err` for `Result`. A qualified pattern such as `Other::Sample(n)` cannot
provide the contract for `Packet`, even if both enums use the same
variant names. [forwardsumowner.sio](forwardsumowner.sio) receives E009
when the caller passes its linear closure.

Each variant needs an unguarded arm covering the entire payload or an
unconditional fallback. A literal test or a guard can precede such an
arm. Positional payloads require the declared arity. Named variants
require each field once. Every arm, including a guarded one, must preserve
the same outer counts. Local aliases of the scrutinee, module-qualified
parameter types and proofs by combining several partial payload tests
are outside this declaration-based rule.

[CallbackSums.lean](../../../formal/CallbackSums.lean) treats a tag as
the pair of owner and constructor. Given the declared tags, faithful
pattern classification and the use counts from CallbackMatch, coverage
ensures that the first matching arm exists and the subject and body
together invoke the callback exactly once. The guard and partial payload
outcomes may vary. This proof does not establish compiler extraction or
code generation. The alias gate compares all nine combinations of full,
guarded and literal arms for both Result constructors against Lean. It
also checks Option, three-way enums, named and positional payloads,
a declaration after the wrapper and mismatched owners.

An indirect callee cannot borrow the
forwarding proof of a previous function held in a mutable variable.
The name comparison alone does not establish cross-module declaration identity.

## Calling a forwarder through a local name

[calleealias.sio](calleealias.sio) passes a callback that consumes a
captured resource to a local alias of the forwarding declaration.

```sio
let relay = invoke
print_int(relay(callback, 3, 7))
```

The result is 79. The checker resolves the initializer before binding
the new name. A bare reference to a verified declaration or another
immutable alias carries the forwarding guarantee. An explicit compatible
function type annotation is permitted. A bare function parameter or an enclosing mutable variable cannot supply the guarantee.
Conditional initializers follow the rule below. The checker
uses the nearest lexical binding and verifies captured observations after
checking the remaining arguments. Reusing a transferred callback or
moving the field it observes fails with E039.

IR lowering records the property in each local slot and clears it when
the slot is reused. A call through a proven alias uses the same captured
environment as a call through the original forwarder. For other targets,
ordinary callbacks use the actual function value. This distinction is
exercised by a parameter named like a global forwarder whose actual
target calls the callback twice.

[LinearCalleeAlias.lean](../../../formal/LinearCalleeAlias.lean) models
a binding with a runtime target and an optional witness of its identity.
Under a sound initial environment, arbitrary sequences of immutable
copies and mutable writes preserve the validity of every retained
witness. This result assumes the original forwarding declarations are
correct. The compiler stores a forwarding flag and resolves the function
through its lexical binding. The Lean model does not verify the parser,
the actual scope stack or generated machine code. The alias gate above
compares 24 generated programs with Lean and checks 13 additional cases
including typed aliases, shadowing, reassignment and field transfers.

## Choosing between forwarders

[calleechoice.sio](calleechoice.sio) selects a function before giving
it a closure that consumes evidence.

```sio
let via = other
let relay = if flag { forward } else { via }
let cb = |i:i64| -> i64 { consume(e) + i }
relay(cb, 7)
```

The two destinations can have different identities. Each must satisfy
the single-call contract. The AST walk collects all identifier results of
nested `if`, `match` and blocks with local declarations. The checker resolves
every name before binding the destination. IR lowering checks each
target in its own lexical context. A branch that calls the callback twice
invalidates the choice even if the program supplies a constant condition.
For a callback with a linear capture, a missing guarantee gives E009.

[guardforward.sio](guardforward.sio) selects the destination using
a pattern binding that shadows an outer function name.

```sio
let via = other
let relay = match flag { via if via => other, _ => via }
```

The guard sees the boolean. In the second arm, `via` denotes the outer
function again. IR lowering restores the local table at each arm boundary,
so a failed guard cannot leave a stale register for the next arm. The
[scalar regression](../../run-pass/match_guard_restores_shadow.sio)
also checks the binding visible after the match.
The [numeric audit](../../run-pass/f64_expression_class_audit.sio) checks
integer and floating-point division when a binding, optional payload,
record field or tuple element shadows a name of the opposite scalar class.
The result classifier uses temporary locals for each arm before emitting IR.

Within each arm, start at the result expression and follow local names
backwards to their initializers. Resolve all uses of the same local
together. A later shadowing declaration cannot change an earlier alias.
An unrelated declaration does not affect the target set. The ordinary
compiler still checks and executes the statements in source order.
When the result depends on a pattern binding, resolve its origin in the
subject's environment. A binding can use a directly selected function,
a tuple element, a named record field, or an argument of a matching
`Some`, `Ok` or `Err` constructor. This applies recursively to supported
nested patterns. Name collisions between the pattern and outer functions
do not change which source each sibling sees. For example, in
[forwardorigin.sio](forwardorigin.sio) the binding spelled `twice` holds
the function from `run`, and the binding spelled `via` holds the unsafe
function from `bad`. Returning the latter triggers E009 for a linear
capture. Returning both as alternatives also triggers E009.

A visible constructor may be stored in an immutable local, including
through a chain of aliases. [forwardstored.sio](forwardstored.sio) saves
a record and then shadows the function that initialized its safe field.
The checker keeps each pending pattern selection attached to its subject
until it finds the constructor. Every initializer is interpreted with the
environment cut off just before that declaration. A later shadow cannot
either invalidate a safe initializer or authorize an unsafe one. When two
paths select different fields of one record, each selection must pass.
Nested matches compose their selections in subject order.

Run `bash scripts/ci/linear_forward_alias_gate.sh --native` and repeat
with `--arm64`. The stored cases replay all 54 direct tuple and record
comparisons after two bindings, then exercise shadowing in both directions,
mutable storage, Option payloads, nested tuples, block-local aliases and
nested matches. The stored subset expects 37 executions printing `4920`
and 28 E009 refusals with no executable. In LinearForwardOrigin the
theorems `stored`, `stored_selected` and `nested` relate lexical prefixes
and composed projections to the forward semantics. They assume faithful
extraction of source lists and environment slots.

Product projections require a recoverable constructor. Unknown
producers, unmatched constructors, mutable binders, ambiguous paths and
or-patterns supply no proof for their bound names. A local declaration
can shadow the pattern and establish its own proof. Nested callback
signatures in function fields are compared structurally, including
effect compatibility. A plain field cannot discharge a linear closure's
obligation. Those initializers receive E016.

[LinearForwardOrigin.lean](../../../formal/LinearForwardOrigin.lean)
relates simultaneous substitution of source lists to a forward pattern
environment. It proves safety for a choice from any nonempty selected
origin given valid outer targets. This assumes correct projection by
position or field name. The alias gate checks 54 generated tuple and
record cases against Lean, 14 further origin cases, three field refusals,
an ordinary closure environment and the actual destinations of six
[noncapturing calls](../../run-pass/forward_pattern_values.sio).

[Passing a callable Result](../../run-pass/forward_result_values.sio)
checks the active function signature when a direct constructor supplies
the value. Once stored, both arms must meet the receiver's contract,
including the arm not used by the initializer. The gate checks both
directions, incompatible parameter types and incompatible effects.
The Lean theorem `active_signature` characterizes the obligation given
the payload compatibility relation. The type alone does not establish
single-use forwarding for an unknown function supplied by a caller.

[LinearForwardScope.lean](../../../formal/LinearForwardScope.lean)
relates backwards substitution to extending an abstract environment in
source order for arbitrary lists of immutable bindings. The alias gate
checks 36 generated programs against that forward model and 12 further
controls. The proof assumes the compiler extracted the right pattern
names and result dependencies. It does not cover runtime register
allocation or arbitrary function-valued payloads.

### Local assignments and snapshots

A choice can now use the current value of a local function variable.

```sio
let relay = if flag {
    var slot = twice
    slot = forward
    let saved = slot
    slot = twice
    saved
} else { other }
```

Here `forward` and `other` each call the callback once. Returning `slot`
instead of `saved` makes the first arm unsafe for a linear capture.
Each direct assignment to a block-local slot introduces a new definition.
Its right side reads the previous definitions. Substitution follows only
definitions that reach the result, including all alternatives of a choice.

From the first `var` through the tail, tracked reads are identifiers,
single-expression blocks and conditional choices with an identifier
condition. Calls, borrows, hidden writes, compound assignments and writes
outside these slots disable mutable substitution for that block. Immutable
dependencies still use the ordinary lexical rules. Direct calls through
an enclosing mutable binding remain outside this contract.

[LinearForwardUpdate.lean](../../../formal/LinearForwardUpdate.lean)
proves preservation for arbitrary sequences of reads and writes given a
sound initial environment and a source selected from each recorded set.
The alias gate compares 150 programs with a separate forward execution
and checks six additional choices. [The ordinary callback test](../../run-pass/forward_slot_snapshot.sio)
distinguishes the function saved before a write from the current value
and checks that a stateful initializer runs once. Variance replay can
rebuild safe local declarations and direct local assignments. When a
write cannot be replayed safely it stops inferring the remaining tail.

[The variance regression](../../run-pass/variance_slot_snapshot.sio)
uses one measured source X with variance 0.09. After saving S = X and
writing C = 2X, S must retain variance 0.09, C must have variance 0.36,
and the shared source implies Var(S - X) = 0 and Var(S + C) = 0.81.
The Lean identity for one source uses exact signed integer coefficients
and a scaled nonnegative variance. It does not prove floating-point
rounding or the correspondence of IR registers to physical sources.
The [curvature test](../../run-pass/hessian_slot_snapshot.sio) also checks
that saving X² before assigning 3X² keeps the two Hessians at 2 and 6.

[LinearCalleeChoice.lean](../../../formal/LinearCalleeChoice.lean)
proves that every selected target of a certified nonempty list satisfies
the contract, including after a sequence of copies and writes in the
abstract environment. Correct target collection and name resolution are
assumptions. The alias gate compares all 25 ordered pairs of five sources
in both forms, then checks nesting, shadowing, callback reuse and effects.

[matchticket.sio](matchticket.sio) consumes one linear selector and a
separate captured ticket. Its trace is `842` (selector 8, sample 42).
The variance walk reuses the value walk's saved decision for supported
matches in the same function. The first 4096 registers occupy the inline
table and later entries go to a linked list. The gate tests 4200 entries
and slot reuse. Inline variance expansion without a recorded value
decision retains its existing fallback. The
[numerical regression](../../run-pass/match_expr_subject_evaluated_once.sio)
checks the call count, selected values and both variances.

## Observations captured by a closure

A temporary loan inside a closure body can end before the closure is called.
For linear and affine bindings, successful shared and exclusive loans advance
separate counters. The difference across the body identifies which outer
bindings it observed. Consumed captures remain governed by the move rule.
Each observed binding contributes a slot, its generation and the required
access mode to the closure signature.

Calling the closure checks all these dependencies after evaluating arguments.
A successful call also records observations for an enclosing closure. The
same validation runs after the last argument to a proven direct forward.
An incompatible active loan reports E037 or E038. A moved owner reports
E039 (E268 for affine ownership). Replacement advances the generation, as
does reusing a slot after scope exit. A closure defined before replacement
cannot read the replacement. Compare [cbrefill.sio](cbrefill.sio) and
[cbfresh.sio](cbfresh.sio). Repeated reads are legal before transfer, as
[cbrepeat.sio](cbrepeat.sio) demonstrates.

### Branches and repeated observations

Sibling arms start with the same owner generation. The join retains the
maximum generation of the reachable exits. A previous capture becomes stale
if any reaching arm replaces its owner. Compare [cbflow.sio](cbflow.sio)
and [cbjoin.sio](cbjoin.sio).

Each loop records the logical clock at entry. A validation records the
creation and use of the observation. A closure created outside the loop and
called inside it may run again after a back edge. Fallthrough and continue
therefore record the latest generation carried into another iteration. A
larger generation at any such edge invalidates that use. Break contributes
to the generation after the loop without creating a back edge. See
[cbcontinue.sio](cbcontinue.sio), [cbbreak.sio](cbbreak.sio) and
[cbbreakafter.sio](cbbreakafter.sio). Each nested loop has its own entry
clock. A new closure created on each trip [can read the current
owner](cblocal.sio).

The analysis is conservative about which combinations of paths and loop
iterations are possible. It does not prove trip counts or correlations
between guards. It applies to resolved closure signatures and tracked
lexical slots. Escaped references remain outside this model.

### Selecting a callable

Both checker paths join the observations of compatible function values
at if and match expressions. Each observation keeps its creation clock,
slot, generation and access mode. Only identical entries coalesce, so a
second selection cannot erase an earlier dependency. Either branch can
require a single call. The capture count is the larger branch count.
A synthesized signature has no declaration name or direct forwarding proof.
It keeps the larger of two comparable effect rows. Construction must leave
both input signatures intact, including the observation lists.

The Lean model proves membership in the union and equivalence between
validation of the union and validation of both lists for any observation
function. It does not model signature storage or closure environments.
The projection test exercises actual table insertion, reversal, repeated
joins, a moved second owner, effects and preservation of the original.

The named alternatives in selectfn and matchfn are executable. In selectread
and matchread the second alternative observes b. Moving b before calling
the selected function must produce E039. The published compiler instead
rejects these programs during lowering because the closures escape.
On native environment targets a closure bound by let or var now uses the
same representation as a closure literal in value position. Direct
consumers with explicit capture injection retain their existing path.
selectlive and matchlive exercise both choices with the owners still live.
Calling the result after a move must instead fail in the checker. Neither
the branch model nor the tests infer arbitrary correlations between
assignments and predicates.

Returning a closure through an ordinary function signature cannot preserve
a dependency on the callee's lexical slots. Both checker paths reject that
conversion for explicit and implicit returns (E008). retobsenv exercises
a block wrapping the closure literal. retplain returns an unrestricted
scalar capture and calls it twice. This rule covers resolved function
values. It does not establish escape safety through arbitrary containers.

### Reassigning a callback

A mutable local function has a current signature index in its lexical
borrow slot. Type annotations check the initial signature structurally and
retain the initializer's capture information. A subsequent store requires
mutual signature compatibility, including the effect rows, and preserves
the distinction between reusable and once-only bindings. A successful
store replaces the current index. A previously bound alias still sees
the old index.

* [repl.sio](repl.sio) replaces a reader of a with a reader of b. Moving
  a before calling f is now valid. [replbad.sio](replbad.sio) moves b
  instead and requires E039.
* [replalias.sio](replalias.sio) keeps the old reader alive. The alias
  still depends on a. Calling it after moving a requires E039.
* [replif.sio](replif.sio) and [replmatch.sio](replmatch.sio) require
  the union of dependencies at a join. [replboth.sio](replboth.sio)
  overwrites the old reader on both arms, so a is free to move.
* [replann.sio](replann.sio) and [retobsann.sio](retobsann.sio) exercise
  explicit function types. The latter requires E008 at the return.
  [repllinear.sio](repllinear.sio) requires E002 for a consuming closure
  stored in a reusable slot.

The checker rejects captured stores to untracked projections and stores
from a nested callable into an outer slot. An observed owner must outlive
the destination scope.

Lean models replacement at one slot, preservation of other slots and
validation after one or both arms assign. The executable kernel uses the
actual signature compatibility, store and exit routines on constructed
slots. It tests scope and effect failures, restoration, joining, and both
sides of a move. The proof does not specify the implementation of signature
tables or the correspondence between lexical names and borrow slots.

### Mutable callbacks across iterations

An outer callback can change its captured dependencies in a loop. Every store
records its clock time. At an arm join the earliest last write represents
what all reaching arms guarantee. A read after a definite store in this
iteration uses the new signature. Reading the previous value on the right
of an assignment still counts. The destination itself is a place.

Fallthrough and continue accumulate candidate signatures for re-entry.
For a read without a definite store, the checker compares those candidates
with the signature at the read. Every carried observation must already be
covered for its slot, generation and required access mode.
A newer generation on any back edge also invalidates a carried observation.
Checking a read includes saving an alias, even if that alias is never
called. The creation clocks determine which outer loops can replay it.

An empty iterator or false guard contributes an exit before the body.
The guard's own assignments are included. A value loop exits only via
break. If every exit definitely wrote the slot, only those writes reach
the following statement. Otherwise, the join also includes values carried
by preceding iterations. A nested loop takes its own clock cut.

* [cbdom.sio](cbdom.sio) and [cbdomarms.sio](cbdomarms.sio) move the old
  owner first. Each trip replaces the reader before calling it.
* [cbexitwrite.sio](cbexitwrite.sio) overwrites before break.
  [cbcarrybreak.sio](cbcarrybreak.sio) breaks before a possible overwrite.
* [cbbackread.sio](cbbackread.sio) reads before continue brings a reader
  of a consumed owner into the next iteration. [cbbackexit.sio](cbbackexit.sio)
  tests the corresponding read after the loop.
* [cbpartial.sio](cbpartial.sio) and [cbzero.sio](cbzero.sio) keep an old
  dependency on a path without a store.

Lean proves the minimum-clock criterion, coverage under a union of back
edges, preservation of validation for covered observations, refusal of stale
generations and the exit validation rule. A further 256 rows per architecture
compare the checker with Lean for all subsets of two observations at the
read and back edge, all combinations of generation advances, a definite
write or no write, and a read or no read. These finite comparisons use
constructed states and do not prove that the AST traversal records every
edge or that a particular loop executes.

### Replaying observations created at different times

A join keeps distinct capture keys. Replaying a callback has a different
question. Did a previous validation cover the access required on the next
iteration? The slot and generation must agree. An exclusive validation
also covers a shared read of that owner. A shared validation cannot
authorize an exclusive access. The earliest creation time among sufficient
checks is the witness. A missing witness rejects the replay.

Consider [cblater.sio](cblater.sio) and [cbearlier.sio](cbearlier.sio).
Both callbacks observe the same live owner, but the second adds one.
Both declaration orders should print 424342. If the carried reader is
older than every sufficient witness, the checker records the older use
for enclosing loops. This preserves the earliest relevant time without
changing the identity of either closure.

* In [cbnestedfresh.sio](cbnestedfresh.sio) both readers are recreated
  after every outer iteration starts. The expected output is 4342444344.
* In [cbnestedstale.sio](cbnestedstale.sio) the carried reader predates
  the outer loop. Replacing the owner invalidates the next use (E039).
  Omitting propagation of the older clock fails kernel check 227.

Lean proves that a covering clock exists exactly when a sufficient
witness exists, that eligibility preserves validation and generation
bounds, and that recording an older use has the same replay verdict
as taking the minimum creation time. The previous exact-key rule is
a sufficient special case. The access proof assumes that availability,
loan state and consumption refer to the same slot and generation.

The 864 additional rows per target vary both creation times, access modes,
slot and generation equality, the enclosing clock cut and generation
advance. They exercise the inner callback check and the outer generation
check. The independent expected results are 96 successful cases, 702
missing witnesses and 66 rejections at the outer boundary. The fixture
reuses loop entry snapshots with an invariant lexical prefix to stay
within the AArch64 runtime heap.

### Linux AArch64 indirect calls

A plain callable is an aligned code address. An odd callable is a tagged
descriptor. Removing bit zero gives the object passed in x0. Its code
pointer is at byte offset 32, followed by the captured words. Each explicit
argument moves up one position when x0 carries the environment. Positions
0 through 7 use integer registers. Remaining words start at SP and the
outgoing area is rounded up to 16 bytes. x86-64 Linux retains the sign-bit
tag for managed handles.

The ARM gate builds the actual Sounio emitter with a one-instruction arena,
then embeds its bytes in a separate assembly caller and callee using Clang
and LLD. QEMU checks both tag forms for 0, 1, 7, 8, 9, 16 and 40 arguments.
It checks every argument, the hidden pointer and capture, the result,
alignment and restoration of SP. Lean proves distinct locations, reservation
of x0, bounds on spilled words and frame alignment for the integer model.
The proof does not cover instruction encoding, memory management, floating
point or aggregate ABI rules. The gate does not run the full lowerer.

## Reproduction

Run from the repository root with the compiler selected through the standard
resolver. Set LEAN_BIN to the Lean executable pinned by formal if needed.

```sh
ROBUST_ARM64=1 bash scripts/ci/linear_refill_gate.sh --kernel
bash scripts/ci/linear_refill_gate.sh --language
bash scripts/ci/linear_refill_gate.sh --language-arm64
bash scripts/ci/native_v2_capturing_closure_unsupported_gate.sh --environments
```

The last command requires all twelve native x86-64 closure fixtures to build
and exit with 42 or 43 as specified. The historical refusal checks remain
available under --legacy. The published binary passed five of twelve with
the environment contract. Seven bound closures failed to build.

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
none outside the list. Another 72 rows cover all combinations of three
ownership modes, four declarations, three reference states and two receiver
shapes. The Lean model characterizes exactly when dispatch moves a named
owner, rejects a shared-to-exclusive upgrade and rejects discarding a
strict temporary through a borrowing method. Another 96 rows compare observation checks across
presence, generation agreement, consumption, affinity, active loan and
requested access. Lean proves acceptance exactly when all observations
are valid, and invalidation after any positive number of replacements
in the natural-number model. The last 243 rows vary the three logical times
and the captured and repeated generations. The proofs characterize the
maximum over arbitrary lists of generations, the existence of an invalidating
back edge and the exemption for a new closure created within the loop.
There are 2,660 rows per architecture. Lean characterizes the view decision
and proves that any positive extra depth denies a borrowed move. Lean proves
the sum mode is the least upper bound, descriptor round trips for all pairs
of 20-bit natural numbers and the signed 64-bit size bound. The latter
proofs concern the mathematical encoding. They do not verify the full
lowerer, machine code or memory representation.

The gate also checks 120 temporary names and decimal projection indices.
It compiles [projections.sio](projections.sio) with the actual AST declarations,
parser split emitters, type tables, interner, layout lookup and transfer checks
extracted from the source. Its 237 numbered checks use constructed ASTs and tables.
An existing slot with a prior type error must not create a spurious E047.
The checks exercise the actual signature table across a 512-entry chunk
boundary, lookup by template origin, successful and conflicting loans, and
the consumed state of strict and affine receivers.
The two structure names are interned in the reverse of layout order to make
a mistaken index substitution observable. A regression uses two different
names with equal hashes to test the registration lookup. A further 288
comparisons vary callback type, callee, arities, argument order, explicit
return and a repeated statement. The two Lean lemmas characterize permutation
forwarding and arity for arbitrary lists. The finite comparisons check the
AST recognizer, both IR scans and the decision for a captured owner.

### Growing borrow storage

Both checker entry points use the same lexical indices. The first 128
borrow entries live inline. Later entries live in a persistent binary
tree keyed by the slot index minus 127. Branch and loop summaries use
a separate tree keyed by the index plus one. Each write replaces the
path from the root to one key. A snapshot keeps the previous root.
Closure reads retain the original generation, observation counts and
move state. Reusing a slot after scope exit increments its generation.

[BorrowSlots.lean](../../../formal/BorrowSlots.lean) proves that decoding
recovers every positive key and that a write affects just the selected
key, including both index translations. The proof assumes faithful storage
of nodes, positive representable keys and successful allocation. The
kernel gate compares 300 reads of 25 versions with Lean on each requested
architecture. [slot_storage.sio](slot_storage.sio) also checks 513 live
bindings, branch restoration, loop replay, conflicting loans, stale
captures and slot reuse using the compiler's borrow module.

The language gate executes the 129th affine binding and requires E268 on
reuse. It checks captures and branch decisions after 256 ordinary locals
and executes a long chain of stored aliases. E275 still protects a loan
whose complete projected path exceeds the 384-byte name representation.
A shorter path using the same program must compile. The type environment
and machine resources still have independent limits.

Both language commands require a rebuilt compiler to validate the revision.
Each executes 85 valid programs (native or AArch64 under QEMU)
and requires the expected diagnostic (E002, E003, E008, E009, E038, E039, E040, E047, E268, E275 or E280) and no
executable for 102 negative programs. The consuming guard requires E039 and
may also leave a strict slot unconsumed (E040). The gate reports all cases.

[replisolated.sio](replisolated.sio) requires only E002 for assigning a
consuming closure to a reusable callback. [repllinear.sio](repllinear.sio)
requires both E002 and E039. The rejected assignment leaves the original
callback in place and the program consumes its owner before calling it.

The Lean theorem `borrowed_option_exact` characterizes a read through a
slot for arbitrary memory and payloads. `borrowed_option_frame` permits
updates to memory that preserve the slot and its live cell. The kernel
regenerates [65 oracle rows](optionrows.expected) for None and Some(0)
through Some(63). [optionrows.sio](optionrows.sio) compares four ways of
reading those values, using shared and exclusive parameters and explicit
borrows. This models valid cell contents. It assumes the slot is readable
and does not prove allocation safety or lifetime inference.

The original 158 cases produced this baseline at eb7058dde5.

| Target | Passed | Valid rejected | Wrong output | Invalid accepted | Wrong rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| x86-64 | 45 | 29 | 0 | 62 | 22 |
| AArch64 via QEMU | 43 | 30 | 1 | 60 | 24 |

In [stackcall.sio](stackcall.sio) AArch64 printed 3642 instead of 4542.
The plain call dropped the ninth argument. The native x86-64 compiler
also printed 42 for [retobsenv.sio](retobsenv.sio) after consuming the
observed owner. AArch64 rejected the environment at lowering.

Two other differences involve inline closures. Native execution of
[forwardlit.sio](forwardlit.sio) printed 42. Native execution of
[forwardlittwice.sio](forwardlittwice.sio) incorrectly printed 84. ARM64
lowering rejected both without the expected ownership decision. Both
targets rejected [once.sio](once.sio) and [forwardreturn.sio](forwardreturn.sio)
at lowering. Both accepted the second consumption through a method and
printed 042 for the invalid tuple index. The loop break and continue cases
both printed serial 10 twice. Both accepted all twelve invalid observation cases.
[cbargs.sio](cbargs.sio) and [cbforward.sio](cbforward.sio) printed 84
on x86-64. The published compiler printed 424344 for both cbloop and
cblocal. Only the second program creates a fresh closure per iteration.

## Rebuilt compiler results

At 802fa0978d both targets passed 155 of the original 158 cases.
The borrowed Option printed 042, the explicit receiver reached a missing
method body and the assignment control reported the additional E039.
At ecf534e079 both targets passed the expanded set of 161 cases.
A separate check then exposed a problem with an explicit borrow directly
in the match subject. [readoptinline.sio](readoptinline.sio) exercises both
shared and exclusive borrows and expects 42994299.

At fdba2f2daf the [artifact-only build](https://github.com/Sounio-lang/sounio/actions/runs/52217428665)
produced a stage 1 Madaros executable with SHA-256
`d21e3a42ada7e588c951deb07472f0adf5bc9c81cd98d959ca4c17a7937edad9`.
The resolver used this ELF for all 166 cases on each target. All 73
valid programs produced their expected output and all 93 invalid
programs failed with the required diagnostics and no executable on
each target. The kernel gate checked 55 Lean axiom reports and regenerated the oracle.
Both language gates compared
the four reads on the same mutable slot in every oracle row. The
closure environment gate passed all twelve native fixtures.

The stage 1 results do not establish the Gen2 fixed point. The merge
gate requires a separate Slurm receipt for the exact compiler inputs.

The same hosted workflow ran the full, enum, loop, multimodule,
self-parse and source-to-ELF checks before the artifact-only job ended.
The [job log](https://github.com/Sounio-lang/sounio/actions/runs/52217428665/job/161475207137)
records the final source-to-ELF pass. The kernel extraction list includes
the shared helper `checker_explicit_loan_name` used by the receiver checks.

## Deep lexical scopes and numerical bindings

Type, loan and integer-constant environments now link each scope to its
own saved prefix. Previously entry beyond the 64-element stack could
lose the outer binding on exit. The capacity probe binds the same name
in 257 nested scopes and checks each restored type, including the root.
Live type entries remain bounded. Parsing and lowering still need
machine stack.

For a plain block initializing a local, lowering captures the variance
and sensitivities of the tail while its locals are visible. Replaying the
initializer to recover them used to visit 257 blocks at depth eight in
the generated example. There are now ten visits, including the two
function bodies. When a declaration shadows a numerical local, its
initializer can still read the old binding. Block exit restores the
hidden sensitivity, Hessian and residual metadata and retains writes to
other outer variables. The 64 source channels remain finite.

Run from the root with a rebuilt Madaros and Lean 4 (set LEAN_BIN as needed).

```sh
bash scripts/ci/lexical_scopes_gate.sh --native
bash scripts/ci/lexical_scopes_gate.sh --arm64
```

The second command runs AArch64 Linux code under qemu-aarch64 on x86.
Each command checks ten visit counts up to depth 96, shadowing, a side
effect executed once, E039, E040, E042 and its positive control, plus five
numerical examples. With input variances 4 and 9, doubling the outer x
in a new x initializer yields 16, the original x retains 4, and subtracting
the same doubled source cancels its variance. The curvature test also
checks the second-order contribution.

`formal/LexicalScopes.lean` proves restoration for a list of prefix
marks, the visit recurrence and the semantics of restoring a hidden row
while exporting the inner result. The gate compares Lean-generated
counts with the compiler trace. These are model proofs with executable
checks, not a proof of the IR implementation or floating-point arithmetic.

## Integer refinements and assignment histories

Both checker paths store immutable entries with a full Sounio Name and
the position of the original declaration. The previous table reused slot
127 on overflow and compared only 128 bytes per name. An unrelated binding
could erase the inner zero and expose a positive outer constant again.
An unknown local also masks a file constant. Only absence permits fallback.

```sio
fn positive(x:{ n:i64 | n > 0 }) -> i64 { x }
fn main() -> i64 with IO, Mut {
    var limit:i64 = 5
    let z = { limit = 0 var limit:i64 = 3 limit = 7 1 }
    print_int(positive(limit))
    0
}
```

The call must receive E042. The first assignment reaches the outer
declaration. The inner declaration and the write of 7 leave scope
together. Sequential blocks replay outer writes in source order.
For an if expression, both arms start with the same binding prefix.
An arm typed as never contributes no continuation. Two continuing arms
retain a known integer only when both agree. A missing else uses the
entry state. A loop body or match arm can invalidate a prior constant
when its writes disagree with the incoming fact. Such a disagreement
produces an unknown integer. The loop analysis below also accounts for writes from earlier iterations.
It does not infer iteration counts or values on every match path.
An unknown fact is insufficient to claim a statically proven violation.

Run both gates with the same compiler and Lean setup as above.

```sh
bash scripts/ci/const_history_gate.sh --native
bash scripts/ci/const_history_gate.sh --arm64
```

The gate compares 22 Lean-generated results through 513 intervening
declarations and 32 branch combinations. It also checks two long names,
seven sequential mutations and thirteen control-flow examples. The last
case compiles the production table helpers with a controlled global
lookup. These 77 cases execute every accepted program. A refused
program must emit exactly the expected E042 or E056 with no executable.
The model in `formal/ConstHistory.lean` proves lookup, restoration, replay
order and agreement on reachable arms. It assumes correct declaration
positions and reachability classification. The table uses heap space
per record and linear lookup. Neither allocation nor compiler extraction
is verified by these theorems.

### Integer facts through mutable references

Run the same two `const_history_gate.sh` commands for this extension.
The first 77 cases now also probe the extracted production arithmetic
helpers at signed overflow, division and remainder boundaries. There are
64 further programs for named mutable references and assignments.

```sio
fn set_three(dst:&!i64) with Mut { *dst = 3 }
fn main() -> i64 with Mut, IO, Panic, Div {
    var value:i64 = 0
    let r = &!value
    set_three(r)
    print_int(12 / value)
    0
}
```

This prints 4. A call that receives a mutable reference can invalidate
the previously known zero. No callee summary is required to discard
that fact. A subsequent direct store through the named reference can
establish a new fact. Replacing the call with `*r = 0` makes the division
a static E056 error, including when the denominator is written as `*r`.

The checker records the declaration position of a directly named
mutable referent. A binding copied from that reference retains the
position. Looking up a name finds its nearest declaration and then the
latest write to that declaration. This keeps a write through an existing
reference distinct from a younger local with the same name. The block
replay and if merge use those positions too. Mutable exposure invalidates
an affected integer, while loading through a named dereference leaves
the fact available. Narrow or unknown compound operands lose the exact
result. For signed i64 the checker folds addition, subtraction,
multiplication, division, remainder and bitwise xor. It checks overflow
and zero divisors before evaluating the host operation.

The matrix in `formal/MutableFacts.lean` supplies 14 cases for both direct
and indirect updates. Its 13 theorems concern stores, distinct
declarations, shadowing, invalidation, recovery, signed range and zero
divisors, reference chains, redirection and lexical lifetime. The xor examples have nonnegative inputs. The model assumes
that a resolved reference identifies the right live declaration.
There is no general points-to analysis for mutable references returned
by opaque callees, unresolved dynamic targets, aggregate fields
or indexed storage. Unknown values can still require a runtime check.

A named chain such as `**rr` follows one declaration link per dereference.
Reassigning `r = &!second` or copying a named reference records the new
destination. A sequential block can retain a target outside the block.
A join keeps a definitive link only when the continuing paths agree.
If the paths disagree, the checker keeps the union of possible targets.
For a named reference with a known destination, E091 rejects a change
that would let the reference survive the destination's scope. This also
covers a reference copied from a local that points into that scope.
A temporary reference to a longer-lived local may still be copied out.
The scope proof assumes that every active scope contributes its mark.

### References with several possible targets

```sio
fn divide(flag:bool) -> i64 with Mut, Div, Panic {
    var x:i64 = 3
    var y:i64 = 6
    var r = &!x
    let q = &!y
    if flag { r = q }
    *r = 0
    12 / *r
}
```

The final division receives E056. Only one variable is written at runtime.
The checker can prove that the next read through the same reference
returns zero. It cannot conclude that both x and y are zero.

The checker unions the possible declaration positions of continuing
branches. A missing target on one path adds an unresolved alternative,
preventing an unjustified single-target update. Every level of a named
dereference follows the union of its possible destinations. For one
definite destination, an assignment replaces the old fact. For several
destinations, each scalar retains only information shared by its old
and possibly written values. A read through the same reference value
can also use the conditional value attached to that identity. Overwriting the scalar or replacing the reference prevents a
stale conditional value from being used. Passing a reference to opaque
code invalidates facts reachable through the possible targets. An
assignment that may retain a shorter-lived local receives E091.

The two commands in the integer refinement section run 349 cases
per target. The initial 48 possible-target cases include 16 rows from
`formal/PossibleTargets.lean`, each checked with two programs, plus 16
controls for calls, alias copies, arithmetic, lifetime, nested references,
three-way choices and shadowing. The first six theorems cover weak updates,
reads through the selected reference, separation, membership and unknown
alternatives. They assume a correct set of live declaration positions.
Production helper probes check the selected-value stamp and invalidation.

### Reference identity across scopes

A fresh reference receives a witness from a counter independent of
the declaration stack. A copy retains the witness. Sequential replay
preserves both the witness and any selected value. Popping a block or
rewinding a branch never rewinds the counter. For example, after the
conditional choice above, `let a = r` followed by `*r = 0` makes
`12 / *a` an E056 error. Two independent choices can have the same
possible targets and still select opposite variables.

An indirect read such as `**rr` uses a conditional fact only when every
possible intermediate owner carries the same witness. Otherwise it
requires agreement of the scalar facts. Conditional replay and merging
different paths may discard identity information.

The gate adds four programs per Lean row and ten controls covering
retargeting, calls, overwrite, independent choices, replacement, triple indirection and compound updates.
The extracted checker probe tests freshness across pop and rewind.
Four more Lean theorems prove selected reads under identity agreement,
indirect reads under unanimous agreement, preservation under extension
and freshness under a monotone supply. They assume witnesses denote
their actual targets and model the counter as unbounded. They do not
prove the whole checker or its machine arithmetic.

The linked sets have no fixed target count. Union uses linear membership
tests and can take quadratic time. The analysis does not resolve arbitrary
fields, indices or opaque return values.

### Integer facts at loop entry

```sio
var d:i64 = 0
let r = &!d
var i:i64 = 0
while i < 2 {
    if i > 0 { print_int(12 / *r) }
    *r = 3
    i += 1
}
```

This prints 4. The initial zero cannot justify E056 in the second
iteration. Replacing the assignment with `*r = 0` keeps zero invariant.

Before checking a `while`, `loop` or `for` body, the checker scans the
body for writes, including the repeated guard for `while`. The iterator
expression is checked once. The iteration variable shadows any outer
constant with the same name. A temporary scope models local bindings and
replays changes to outer declarations. The scan leaves the type, borrow,
linear obligation and diagnostic machinery to the ordinary checker.

A conflicting integer write drops the incoming fact. A matching literal
assignment can retain it. Reference assignment adds possible destinations
and retires the previous identity. Passing a named or dereferenced mutable reference to
a call can invalidate reachable facts. A new edge may expose an earlier
store on a subsequent iteration, so the scan repeats until no outer row
is added. For this abstraction, destinations only grow within a finite
set of outer declarations plus the unresolved marker, known facts can
only disappear, and each old identity is retired at most once. Local
declaration rows are popped before the convergence test.

This is a fixed point over possible writes, without path conditions or
trip counts. It can lose precision even when a branch is unreachable,
a borrow is read-only in practice, or a compound update preserves the
value. Unknown denominators retain the runtime check. The analysis is
limited to the named places and dereferences described above. It does
not prove alias coverage for arbitrary aggregate projections or calls.

`formal/LoopFacts.lean` proves six results about entry, stores, stability,
iteration invariants, conditional literal writes and transitive closure
of copy edges. The last theorem assumes closure of the computed relation.
These results do not prove that the AST walk finds every effect. The
gate runs 36 Lean rows with direct and indirect writes, eleven dedicated
controls and three generated chains of 1, 4 and 9 copies. The chain
writes before copying, forcing information to travel across iterations.
Run `bash scripts/ci/const_history_gate.sh --native` and
`bash scripts/ci/const_history_gate.sh --arm64` with the rebuilt compiler.

### Bootstrap source capacity for the integrated checker

The source-tracking compiler in `self-hosted/compiler/lean_single.sio`
holds the main file, imports, prelude and appended renaming tokens in one
24 MiB source buffer. Its file-marker index has one entry per complete
256-byte block plus the starting boundary. Appending an extern stub name
must leave one byte free and set the overflow flag on an incomplete copy.
This limit is independent of the modular lexer's per-file byte limit.
The production helper test runs the marker oracle and checks the exact
fit, full buffer and partial copy cases with the bootstrap seed.

```sh
node scripts/ci/source_marker_index_contract.mjs . --selftest --compiler bin/souc-lean-single-x86_64
```
