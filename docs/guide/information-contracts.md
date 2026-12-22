<!-- docs:meta
topic_id: repo.docs.guide.information-contracts
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.information-contracts
-->

# Information contracts and frame recovery

See [information recovery](information-recovery.md) to choose between
aggregate removal, IR analysis and a generated inverse.

Start by deciding what the caller will still have when it needs to
reconstruct the original state. Each example below is a separate program
or declaration. The HR numbers identify the stages that introduced the
features.

| What the caller retains | Contract or interface | Example |
| --- | --- | --- |
| Output alone | `@information_preserving` | [Bitwise inverse](../../tests/fixtures/hr113/inverse.sio) |
| Output and a fixed side word | `@information_preserving(given = x)` | [Odd affine multiplier](../../tests/fixtures/hr114/affine.sio) |
| Output, a record and any required side word | `@information_recoverable` | [Recovery pipeline](../../tests/fixtures/hr116/pipeline.sio) |
| A frame of outputs in order, its side word and live tags on the same compute unit | `@storage(auto, records = 16385, operation = recover)` on a recoverable function | [U250 frame recovery](../../examples/fpga/hr120_recover.sio) |

These contracts concern exact reconstruction of 64-bit words. For a
function that loses information, a record can preserve the missing bits.
An `@information_erasing` annotation alone generates no such record.

## HR11.2 · Information contracts on i64 functions

The first parameter is the state to recover. The sole observable is the
return value. A second parameter, when present, ranges independently over
all words. Retaining it changes the question the compiler must answer.

```sio
@information_preserving
fn restore(s: i64, x: i64) -> i64 { (s ^ x) ^ x }

@information_preserving(given = pad)
fn mask(s: i64, pad: i64) -> i64 { s ^ pad }

@information_erasing
fn clear(s: i64) -> i64 { s ^ s }
```

| Contract | Obligation on f |
| --- | --- |
| preserving | Equal outputs imply equal states even when the side words differ. |
| preserving given x | For every fixed x, equal outputs imply equal states. |
| erasing | Some fixed x and two distinct states give equal outputs. |

For a unary function, omit x. Erasing describes loss of **at least one**
distinction. For example, `s & x` loses all state bits at x = 0 and preserves
all of them at x = −1. The contract says nothing about secure deletion,
other copies, energy dissipation or physical reversibility.

### Compiler behavior for bitwise expressions

Place one contract on an ordinary top-level function. Use one or two
distinct parameters and an explicit return type, all spelled `i64`.
The bitwise fragment accepts one expression of depth at most 32 (root
at zero) built from those parameters, integer literals, parentheses,
`^`, `&` and `|`. A generic declaration or an explicit effect list is unsupported.
The parser checks the declaration before dead-code elimination, including
in imported modules. The original function retains its ABI.
An inverse is generated only on explicit request (HR11.3 below). Normal type checking still applies.

| Diagnostic | Meaning |
| --- | --- |
| E429 | Invalid signature, attribute or side name. Incomplete syntax can fail earlier in preflight. |
| E430 | Outside the supported expression fragment. No information verdict. |
| E431 | Different states collide with the same side word. |
| E432 | Erasure claimed for a function injective at every fixed side word. |
| E433 | Recovery needs the second word. |

For example, removing `(given = pad)` from `mask` yields E433. The compiler
prints `collision (state,side)=(0,0) and (-1,-1) -> 0`. For unary functions
the displayed side is a dummy zero. Diagnostics use signed decimal words.

### Why four evaluations suffice for the bitwise fragment

Each output bit depends only on the corresponding input bits and the bit
of each literal at that position. The checker applies the expression at
all four combinations of zero and all ones. For each uniform side x,
`~(f(0,x) ^ f(-1,x))` selects exactly the lanes that ignore the state.
A nonzero mask itself collides with state zero. If both masks vanish,
the function is XOR with the zero image for each fixed side. The state
can be recovered from the output alone exactly when both zero images
coincide. Otherwise their XOR supplies a collision across side words.

The [Lean proof](../../formal/SCInformationContract.lean) establishes these
claims for an abstract expression tree with 64-bit literals. Parsing, name
binding and machine-code generation remain outside that proof. The
[HR11.1 trace analyzer](ir-information.md) remains available separately.
Its modular arithmetic assumption does not justify accepting checked
signed arithmetic in a declaration.

### Reproduce the bitwise checks

Run from the repository root in Bash. Set `MADAROS_RAW_BIN` to a rebuilt
Madaros ELF, then resolve the CLI once in the same shell. Later sections
reuse these settings. Use the repository Lean toolchain.

```bash
export MADAROS_RAW_BIN=/absolute/path/to/madaros
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
sounio_require_souc
bash scripts/ci/hr112_contracts_gate.sh
```

The gate checks the [example](../../tests/fixtures/hr112/contracts.sio)
through the resolver and exercises check, compile, --native-v2-compile and
build directly. It executes positive binaries, checks that failed compiles
produce no binary, replays collision witnesses, compares 16 expression
families with exhaustive three-bit enumeration and audits six Lean theorems.

## HR11.3 · Request a callable inverse

Add `inverse = name` as the last argument. The compiler creates an ordinary
function in the same module, with the visibility of the original.

```sio
@information_preserving(inverse = recover)
fn cancel(s: i64, x: i64) -> i64 { (s ^ x) ^ x }

@information_preserving(given = x, inverse = undo_mix)
fn mix(state: i64, x: i64) -> i64 { (state ^ (x & 85)) ^ 42 }

fn main() -> i32 {
    if recover(cancel(33, 57)) != 33 { return 1 }
    if undo_mix(mix(99, 55), 55) != 99 { return 2 }
    0
}
```

The first inverse takes only the output, even though `cancel` takes two
arguments. The second requires the same side word used in the forward
call. The compiler checks arity (E010). The caller must retain the correct
value. Use a fresh module-local name. E434 rejects reserved mangling names
and conflicts with another local declaration or generated inverse.
Ordinary import and shadowing rules apply. Erasing contracts cannot
request inverses.

For bitwise expressions let a = f(0, 0) and b = f(0, −1). With a side word the generated body is
`y ^ (a ^ (x & (a ^ b)))`. Without one it is `y ^ a`. The two masks
are constants computed by the parser. Synthesis needs neither a runtime
history nor an external prover. It leaves the separate ADR-037 reversible
function path intact.

### Produce a checked certificate

Use the HR11.2 shell environment, a fresh output path and Python 3.10
or newer. The certificate commands launch Lean through the adapter.

```bash
python3 -B tools/ir/certify_inverse.py tests/fixtures/hr113/inverse.sio /tmp/Example.lean
bash scripts/ci/hr113_inverse_gate.sh
```

The [adapter](../../tools/ir/certify_inverse.py) asks Madaros to check
the source with `SOUNIO_INFO_CERT=1`. Only a successful check can publish
a certificate. Each `SIO_INFO_V1` record contains the two names, inverse
arity, original prefix tree, an equals sign and generated prefix tree.
Here `s` and `x` mean first and second argument. Signed decimal constants
are converted to 64-bit words. The adapter renders closed terms, checks
the generated Lean file and prints its theorem dependencies.

The [proof](../../formal/SCInformationInverse.lean) requires both zero
loss masks, side independence when requested, and definitional equality
of the inverse tree to the specified synthesis. For every 64-bit state
and side word it proves both compositions give the identity. For unary
recovery the theorem even allows an arbitrary unused side argument.
The root source hash is provenance metadata. The theorem covers the
serialized expression pair. It assumes faithful parsing, serialization
and binding. It does not verify imported file hashes, the generated
machine code or physical reversibility. The [native tests](../../scripts/ci/hr113_inverse.py)
exercise code generation and imports separately.

## HR11.4 · Explicit wrapping affine functions

```sio
@information_preserving(given = x, inverse = decode)
pub fn encode(s: i64, x: i64) -> i64 {
    wrapping_add(wrapping_mul(3, s), wrapping_add(wrapping_mul(x, 5), 7))
}

fn main() -> i32 {
    if encode(11, 13) != 105 { return 1 }
    if decode(105, 13) != 11 { return 2 }
    0
}
```

The wrapping builtins operate on 64-bit words modulo 2⁶⁴. For example,
`wrapping_add(9223372036854775807, 1)` returns the bit pattern for the
minimum signed integer. The same annotations work with one state, an
optional side word and an optional inverse name. Without `given`, the
generated inverse takes one parameter even when the source has two.

Use a tree of two-argument `wrapping_add`, `wrapping_sub` and
`wrapping_mul` calls with positional arguments. At least one operand of
each multiplication must be an integer literal. The other leaves are
integer literals and parameters. Ordinary arithmetic, shifts, other calls,
products of variables, and mixing bitwise and affine operators in a single
tree give E430. Separate functions in one program may use either fragment.
The depth limit remains 32. E435 guards against shadowing. The compiler
conservatively rejects a top-level declaration named after any of the
three wrapping builtins in the parsed module closure when an affine
contract is present. It also rejects those names as parameters of that
contract. This matters because a user function can override a builtin.

### Decision and reconstruction

The compiler reduces the tree to `a*s + b*x + c` using wrapping arithmetic.

| Condition | Outcome |
| --- | --- |
| a is even | States 0 and 2⁶³ collide at x = 0. Erasure holds. Preservation gives E431. |
| a is odd | Every fixed-side function is bijective. Erasure gives E432. |
| a is odd and b is nonzero | Without the side word, (0, 0) and (b, −a) collide at c. Unconditional preservation gives E433. |
| a is odd and b is zero | The output alone determines the state. |

The inverse coefficient starts at k = 1. Six iterations of
`k ← k * (2 − a*k)` square the residual `1 − k*a` six times. For odd a,
it starts divisible by two and ends divisible by 2⁶⁴. The generated
function computes `k * (y − (b*x + c))` or `k * (y − c)` using wrapping
calls. Only the compiler performs the iterations.

### Check the certificate

With the environment from HR11.2, run the following from the repository root.

```bash
python3 -B tools/ir/certify_inverse.py tests/fixtures/hr114/affine.sio /tmp/Affine.lean
bash scripts/ci/hr114_affine_gate.sh
```

The [Lean development](../../formal/SCInformationAffine.lean) proves
normalization, the six-step identity for odd multipliers, collision laws
and both round trips. For each `SIO_AFFINE_V1` record, Lean computes the
coefficients from the forward tree, checks the generated multiplier
directly against a, checks side independence for unary recovery and
compares the generated tree with the canonical formula. Prefix tokens
`+`, `-` and `*` in this record stand for the three wrapping builtins.
Negative decimal words are encoded by their unsigned residues.

The [example certificate](../../tests/fixtures/hr114/Certificate.lean)
contains three inverse pairs. The native gate compares machine results
with independent integer arithmetic on x86-64 Linux. The HR11.3 trust
boundary still applies. The proof assumes the serialized calls denote
the wrapping builtins. No hardware or floating-point claim follows.

## HR11.5 · Recover an affine state with a minimal record

Doubling loses the high bit. In the following example, 5 and 2⁶³ + 5
both give 10. The compiler generates `save` and `restore` so the caller can
distinguish the two original states.

```sio
@information_recoverable(record = save, inverse = restore)
fn double(s: i64) -> i64 { wrapping_add(s, s) }

fn main() -> i32 {
    let s = 0x8000000000000005
    let t = save(s)
    let y = double(s)
    if t != 1 || y != 10 { return 1 }
    if restore(y, t) != s { return 2 }
    0
}
```

Use the same explicit wrapping grammar as HR11.4. Both generated names
are required, must be fresh and inherit the source visibility. The
parameter name `__sio_saved` is reserved in these contracts. For a nonzero
side coefficient, put `given = x` before `record` and retain that same
second word. E436 reports missing record or inverse names, or a missing
side declaration. A cancelled side coefficient permits unary recovery
without the side. Ordinary preserving and erasing contracts keep their
existing meaning.

```sio
@information_recoverable(given = x, record = save_mix, inverse = undo_mix)
fn mix(s: i64, x: i64) -> i64 {
    wrapping_add(wrapping_mul(12, s), wrapping_sub(x, 7))
}
```

Here `save_mix(s)` returns the top two bits as a number from 0 through 3.
Call `undo_mix(mix(s, x), x, save_mix(s))` with the matching values.
The compiler checks argument count. The caller is responsible for keeping
the record paired with the observation and retaining it before discarding s.

| Multiplier a modulo 2⁶⁴ | Loss d | Record | Recovery arguments without given |
| --- | ---: | --- | --- |
| Odd | 0 | Constant zero, no storage needed | y |
| 2 | 1 | High bit | y, record |
| 12 | 2 | High two bits | y, record |
| 256 | 8 | High byte | y, record |
| 0 | 64 | Original word | y, record |

With `given`, insert x immediately after y. All generated parameters and
results are `i64`. Width measures the minimum number of **information bits**
in a fixed-size auxiliary channel. The native ABI still passes a full word
when d is positive. Physical packing, storage and a history buffer are
outside this contract.

### Why the width is exact

For a nonzero coefficient a, d counts its trailing zero bits. For a = 0
take d = 64. Let L = 2^(64−d). Save the unsigned quotient floor(s/L).
For intermediate widths the compiler multiplies the offset-corrected
observation by k satisfying k·a = 2^d modulo 2⁶⁴. A logical right shift
by d then yields the low 64−d bits. Adding L times the record restores s.
The endpoint cases avoid shifting by 64.

For any fixed side x, all states j·L for 0 ≤ j < 2^d have the same output
because a·L = 0 modulo 2⁶⁴. A correct auxiliary encoder must distinguish
all of them. The [Lean proof](../../formal/SCInformationRecovery.lean)
counts this injection into an arbitrary finite alphabet, proves the tag
range and verifies reconstruction for every 64-bit state. It assumes
the full input domain and a known side when requested. The bound concerns
worst-case fixed width, independent of the distribution of inputs.

### Reproduce the width and recovery checks

Use the HR11.2 environment and a fresh certificate path.

```bash
python3 -B tools/ir/certify_inverse.py tests/fixtures/hr115/recovery.sio /tmp/Recovery.lean
bash scripts/ci/hr115_recovery_gate.sh
```

The compiler emits a `SIO_RECOVERY_V1` record under `SOUNIO_INFO_CERT=1`.
It names the original, recorder and decoder, then gives the base arity
(1 or 2 before appending the record), d and three prefix expression trees
separated by equals signs. The generated trees use `t` for the saved word
and `>` for logical shift. The adapter reports the widths after Lean
checks the file. Each [certificate](../../tests/fixtures/hr115/Certificate.lean)
binds both generated trees to the proof and checks both arithmetic
identities for the actual normalized source. The HR11.3 trust boundary
applies. Native behavior is tested separately on x86-64 Linux.

## HR11.6 · One record for a pipeline

Use `@information_recoverable` on the whole pipeline. The named stages
are ordinary functions. The compiler generates one recorder and one
decoder for the annotated function.

```sio
@information_recoverable(record = checkpoint, inverse = restore)
pub fn pipeline(s: i64) -> i64 {
    let a = stage_one(s)
    let b = stage_two(a)
    stage_three(b)
}

fn stage_one(s: i64) -> i64 { wrapping_mul(4, s) }
fn stage_two(s: i64) -> i64 { wrapping_mul(s, 8) }
fn stage_three(s: i64) -> i64 { wrapping_mul(3, s) }

fn main() -> i32 {
    let s = 0xf800000000000005
    let t = checkpoint(s)
    let y = pipeline(s)
    if t != 31 || y != 480 { return 1 }
    if restore(y, t) != s { return 2 }
    0
}
```

All 32 possible high-bit patterns on this low word give 480. The five
bits returned by `checkpoint` distinguish them. The forward function still
executes its ordinary calls. The synthesized decoder uses the composite
coefficients directly and requires no intermediate results.

### Accepted pipelines

* Call between one and 64 named affine stages from the same source
  module. Later declarations work. Public pipelines and their generated
  functions can be imported by other modules.
* A stage is a unique, nongeneric, effect-free `i64` function with one
  HR11.4 affine expression. Use wrapping arithmetic. A stage may take
  the pipeline side word as its second argument.
* Pass the previous result as the first argument. Use nested calls or
  immutable `let` bindings, optionally annotated `i64`. Return the final
  call or the last bound result. Each chain begins at the state parameter.
* E437 rejects unresolved or duplicate stages, non-affine
  stage bodies and breaks in the chain. Branches are unsupported.
  A stage cannot itself call a
  user function. These restrictions keep the proof within a sequence of
  known expressions. E436 requires `given` when a side coefficient
  survives composition.

As in HR11.5, retain the original side value when using `given`. For
example, `start(s,x) = 3s+x` followed by `finish(v,x) = v−x` has composite
coefficient zero on x. Its unary inverse needs neither x nor a record.
Following start by multiplication by four instead gives `12s+4x`.
That pipeline needs x and a two-bit record. Both cases are in the
[runnable fixture](../../tests/fixtures/hr116/pipeline.sio).

### Global width

Appending a stage with coefficients (p, q, r) to a prefix (a, b, c)
gives (p·a, p·b + q, p·c + r) modulo 2⁶⁴. For a fixed side, if the
individual loss widths are d₁, …, dₙ, the composed width is
min(64, d₁ + … + dₙ). Below saturation, storing separate minimal records
would cost the same number of information bits. At saturation, two
multiplications by 2⁴⁰ give zero for every input. A separate full-domain
budget assigns 40 bits to each stage. The global budget needs only the
64-bit original state. This comparison concerns information capacity.
It does not measure allocated memory or hardware traffic.

The [Lean development](../../formal/SCInformationPipeline.lean) proves
ordered composition, saturation of the width sum, reconstruction and
the lower bound against arbitrary fixed-width auxiliary encoders. For
each pipeline, the compiler emits `SIO_PIPELINE_V1` with the ordered
stage names and prefix trees, followed by the global record and decoder
trees. Lean recomputes the composite from those stage trees and checks
the width and both generated trees. The [example certificate](../../tests/fixtures/hr116/Certificate.lean)
covers the four cases above. Names and the root digest are provenance.
Correct source binding, extraction and native lowering remain outside
the proof. The native regression compares against independent sequential
integer evaluation.

Use the HR11.2 environment and a fresh output path.

```bash
python3 -B tools/ir/certify_inverse.py tests/fixtures/hr116/pipeline.sio /tmp/Pipeline.lean
bash scripts/ci/hr116_pipeline_gate.sh
```

## HR11.7 · Storing minimal recovery records

Add both names after the inverse to request pure accessors. The same
syntax works with `given = x` and on an HR11.6 pipeline.

```sio
@information_recoverable(record = save, inverse = undo, pack = put, unpack = get)
fn scale(s: i64) -> i64 { wrapping_mul(s, 32) }

fn main() -> i32 {
    let s = 0xf800000000000005
    let pair = put(0, 0, 60, save(s))
    let tag = get(pair.0, pair.1, 60)
    if undo(scale(s), tag) != s { return 1 }
    0
}
```

Here `put(lo, hi, offset, tag)` returns two i64 words and
`get(lo, hi, offset)` returns an i64. Only the low six offset bits
and the low d tag bits participate. In the example, 4 bits land in
the top of the first word and 1 in the bottom of the next. At d = 0,
put preserves both words, get returns zero and the inverse omits the
tag parameter. At d = 64, all tag bits survive even at nonzero offsets.
Older declarations generate no packing helpers. E438 reports an
incomplete pair of names and E434 reports collisions.

The caller owns memory. For zero-based index i below N, compute
`j = (i*d) >> 6` and `o = (i*d) & 63`. Allocate ceil(N*d/64)
words and initialize them to zero. Skip memory at d = 0. Otherwise
read word j, using word j+1 only if o+d > 64 and zero for the
unused high input. Commit the returned low word and only a crossing
high word. Concurrent writers to overlapping words require coordination.

The [layout tool](../../tools/ir/packed_layout.py) emits depths or a
sequential Sounio reference for even and odd word banks. A crossing
access uses distinct banks with row index j >> 1 per word. Before a
BRAM or URAM pipeline can accept successive writes to the same word,
forward pending updates or stall until visible. The model assumes
in-range indices and i64-safe positions. It establishes no initiation
interval, physical memory usage or timing.

`SIO_PACK_V1` carries two write expressions and a read expression.
The [certificate](../../tests/fixtures/hr117/Certificate.lean) checks
those terms against the [Lean definitions](../../formal/SCInformationPacked.lean)
by definitional equality and composes recovery with the preceding
optimality theorem. The frame theorem preserves every bit outside
the field. This covers word operations. Source binding, extraction,
memory scheduling and executable correctness remain outside the proof.

Use the HR11.2 environment and a fresh output path. For native builds
on Linux x86-64, the benchmark compares serialized bytes to an independent
integer stream and checks recovery for every state. Timings exclude
serialization and validation. They include state generation and save
on write, and a checksum on read. Each sample starts a fresh process,
so initial page faults can affect writes.

```bash
python3 -B tools/ir/certify_inverse.py tests/fixtures/hr117/packed.sio /tmp/Packed.lean
bash scripts/ci/hr117_packed_gate.sh
python3 -B tools/ir/packed_layout.py 5 1048576
python3 -B tools/ir/packed_layout.py 5 131 --sounio
python3 -B tools/ir/bench_packed.py
```

## HR11.8 · Sequential recovery storage on the U250

The [HLS lowering](../../tools/ir/packed_hls.py) consumes one named
`SIO_PACK_V1` channel from a successful Madaros check and Lean audit.
It derives d from the checked header. The user supplies only the function
name and frame length (1 through 2^24). This is an external consumer of
Madaros certificates. The existing `souc compile -t fpga-u250` path is
unchanged.

The top `records(in, out)` accepts one 64-bit carrier per record and
returns each low d-bit field in a 64-bit carrier. Feed it the tags
produced by the recorder. It implements storage between save and undo.
It writes one complete frame in increasing order, then reads that
frame in increasing order. Separate input and output buffers must
each hold N words. The AXI traffic stays at one input and one output
word per record. Only the internal organization changes.

* The conventional control uses one element per tag. HLS may infer a
  narrower memory because it can see the mask.
* The packed variant forwards an unfinished word in a register. Bits
  above the cursor are zero, so OR inserts the next masked tag. A full
  word commits once. Any spill becomes the next prefix. The last partial
  word commits after the loop. The reader fetches adjacent words from
  opposite banks and substitutes zero beyond the final word.
* The [Lean proof](../../formal/SCInformationForward.lean) shows the
  empty prefix, inductive prefix invariant, local equivalence to the
  certified writer, immediate decoding and separation of adjacent banks.
  The proof assumes sequential writes to fresh storage. It does not cover
  arbitrary updates, the full array schedule, C++ emission or RTL.

Use the HR11.2 environment with a rebuilt HR11.7-capable Madaros.
The first command runs the local checks. For the reference experiment,
choose a fresh destination and run the generated scripts on a Vitis
2025.1 host. Mapping performs out-of-context synthesis only.

```bash
bash scripts/ci/hr118_gate.sh
python3 -B tools/ir/packed_hls.py tests/fixtures/hr117/packed.sio pipeline 16387 /tmp/hr118
(cd /tmp/hr118 && bash run.sh && bash map.sh)
bash scripts/ci/hr118_gate.sh /tmp/hr118
```

The last command compares regenerated inputs with the experiment,
checks II for both loops and compares every serialized RTL output
against an independent oracle. Each iteration operates on one tag.
The two phases are sequential, so one tag per cycle in each loop
corresponds to at most half that rate for a complete write/read pair.

## HR11.9 · Native U250 selection for recovery channels

The U250 backend now emits the HR11.8 sequential storage top directly.
The HR11.8 external emitter remains an independent comparison path.

```sio
@information_recoverable(record = save, inverse = undo, pack = put, unpack = get)
@storage(auto, records = 16385)
@pipeline(ii = 1)
pub fn scale(s: i64) -> i64 { wrapping_mul(s, 512) }
```

Place the attributes in this order. The frame length defaults to 16,387
for `@storage(auto)`, matching the HR11.8 reference. Specify it explicitly
when sizing buffers. Use `@storage(auto, records = 16385, memory = uram)`
or `memory = bram` to restrict the family. The compiler still chooses
between dense and packed layouts within that family. Frame lengths are
literal counts from 1 to 16,777,216. Only II=1 is supported. E439
diagnoses malformed requests. E440 refuses emission when no candidate
fits the modeled capacity or the output cannot be written.

The parser attaches the derived width, frame length and family to the
generated writer. The checker passes one root storage service to the
backend after typechecking. It cannot coexist with another selected
storage top or a persistent service. Ordinary HR11.7 declarations need
no changes. On CPU the same source retains its normal pure helpers.

The generated C++ entry is `records(in, out)` with the frame semantics
above. The caller supplies the output of save in each input carrier.
The backend does not emit the surrounding affine computation, inverse,
or a host allocator. The plan printed as `SIO_FPGA_STORAGE_V1` describes
the requested loop II and record banks only. For a zero-width channel
there is no internal array and the output is zero.

### Decision rule

For each allowed family, try one d-bit array and two 64-bit banks
containing the even and odd words of the packed stream. Reject candidates
above the device budget. Minimize the fraction of that family's blocks
used by the record store. The U250 profile allows 2,687 RAMB36 and
1,280 URAM288 after reserving one common RAMB36 for the AXI interfaces.
These are out-of-context budgets. A particular platform shell may
leave fewer resources. The compiler compares fractions by integer cross
multiplication.

* `model=hr118` applies only to 16,387 five-bit tags. The four measured
  choices all achieved II=1. Use the mapped block counts and break ties
  by measured LUT count. The automatic choice is dense BRAM. Restricting
  the family to URAM chooses packed storage.
* `model=geometry` estimates each bank independently. URAM uses 4096 × 72.
  BRAM tries uniform modes from 512 × 72 to 32768 × 1 and minimizes the
  product of rounded depth and width. Prefer dense storage on a tie to
  avoid packing logic. A remaining tie favors BRAM. The estimate assumes
  that HLS narrows dense elements to d bits. It does not predict timing,
  arbitrary mixed primitive modes or shell placement.

The II directive is a target. Validate each new geometry before relying
on its schedule. Normal compilation runs the Madaros checker. Run the
separate Lean gate for the certificate. The proof boundary remains the
HR11.7 accessor and HR11.8 forwarding semantics.

```bash
"$SOUC_BIN" compile examples/fpga/hr119_records.sio -t fpga-u250 -o /tmp/records.cpp
bash scripts/ci/hr119_storage_gate.sh
bash scripts/ci/hr119_holdout.sh /tmp/hr119
(cd /tmp/hr119 && bash run.sh && bash map.sh)
bash scripts/ci/hr119_holdout.sh /tmp/hr119-replay /tmp/hr119
```

Use fresh directories for preparation and replay, and the HR11.2
environment with a rebuilt HR11.9 Madaros. The holdout script verifies
the native output against the independent emitter before running the
comparison. On replay it checks all four variants including the C and
RTL payloads and the mapped primitive counts.

## HR12.0 · Recover a frame on one U250 compute unit

[hr120_recover.sio](../../examples/fpga/hr120_recover.sio) composes two
wrapping operations into `y = 1536*s + 512*x + 7` modulo 2^64. For fixed
`x`, each reachable result has 512 possible inputs. The original high
nine bits select one of them. For 16,385 inputs that means 147,465
information bits. The selected packed layout uses 2,305 words of 64 bits,
including 55 padding bits, split between two URAM banks. Physical RAM
capacity and a separate live flag are outside that information bound.

Add `operation = recover` to the HR11.9 storage annotation to generate
`recover_frame(in, out, op, side)`. Omitting it retains the storage interface.
Use separate 64-bit buffers with N input and N+1 output words. Submit
commands serially on the same exclusive CU.

| op | Required state | Input | Output on success | Next state |
|---|---|---|---|---|
| 0 | empty | s | y | live |
| 1 | live | y | s | empty |

Read status at `out[N]`. A wrong state or unknown opcode writes one,
leaves `out[0..N)` untouched and preserves any pending frame. A reset
loses that frame. Status zero acknowledges the command. An accepted
inverse consumes the pending frame even if its inputs were wrong.

Keep the entire output frame in its original order and supply the same
side word for every element in both commands. Each stored tag belongs to
one index. Neither the observation nor its association with the tag is
authenticated. For example, `s = 5` and `x = 17` give `y = 16391`. The
[frame probe](../evidence/hr-c1/frame.cpp) used that output with
`x = 20` and recovered 4 with status zero. It also demonstrated that
the inverse accepts an unreachable output and that reordering outputs
leaves the tags at their original indices. The host must enforce these
associations before issuing the inverse. No secure erasure is provided.

For a rebuilt HR12 compiler, use the HR11.2 environment and a fresh
build directory. The Vitis commands assume the lab's 2025.1 installation.

```bash
bash scripts/ci/hr120_gate.sh
build=$(mktemp -d)
cp scripts/ci/hr120/* "$build/"
"$SOUC_BIN" compile examples/fpga/hr120_recover.sio -t fpga-u250 -o "$build/recover_frame.cpp"
(cd "$build" && sha256sum *.cpp *.tcl *.sh >input.sha256 && bash hls.sh)
python3 -B scripts/ci/hr120_audit.py "$build" "$build/recover_frame.cpp"
(cd "$build" && bash link.sh >link.log 2>&1)
python3 -B scripts/ci/hr120_audit.py "$build" "$build/recover_frame.cpp" --route
```

The [Lean gate](../../scripts/ci/hr120_gate.sh) checks the example's
coefficient literals, word identity and abstract frame protocol. Code
generation, physical bank accesses, scheduling and device behavior are
tested separately. In the [physical HR12 run](../evidence/hr120.md)
HLS reported II=1 for both loops. The routed compute unit met the
250 MHz timing constraint. XSIM measured 16,629
cycles for forward and 16,636 for inverse. These are simulated command
latencies. Board throughput was not measured.

### Which evidence applies to this example?

* [HR-C.0](../evidence/hr-c0/README.md) identifies the frozen HR12 source
  and archived hardware measurements.
* [HR-C.1](../evidence/hr-c1/README.md) records the association tests and
  a mutation that preserved all coefficient literals but changed the
  inverse at `x = 0`. The additional frame witness caught that mutation.
* [HR-C.2](../evidence/hr-c2/README.md) records the integration with the
  frozen main revision and the correction for declared `swap` functions.
* [HR-C.3](../evidence/hr-c3/README.md) documents the integrated compiler
  fixed point. The [gen2 replay](../evidence/hr-c3/replay.txt) exercised
  65 widths over 260 frames and reproduced the archived HR12 C++ byte
  for byte. It reused the hardware evidence. The strict science-boundary
  check on this revision still returned `UNKNOWN` with `E-SRB-000` on
  `edge_capacity`. Successful compilation and Lean checks provide no
  scientific clearance.
