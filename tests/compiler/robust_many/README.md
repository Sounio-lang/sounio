# Robust precision integration

Run `bash scripts/ci/robust_many_gate.sh` from the repository root.
It resolves the repository compiler and uses the Lean version in
`formal/lean-toolchain`. Set `LEAN_BIN` to an absolute path for a local
installation and `ROBUST_ARM64=1` to also execute under qemu-aarch64.

The solver takes a symmetric Hessian in row-major order for a homogeneous
quadratic on the source coordinates. Diagonal entries are twice the
square coefficients. The two axis rows give the signed coefficients
of the policy coordinates whose covariance is requested. Intermediate
constraints consist of n signed weights followed by their absolute
ceiling. All vectors are internal handles allocated by `rp_vector`.
Supply a separate output vector of n+6 words. Input and output vectors remain caller-owned. The solver releases
its private workspace before returning, including on failure. On Linux
x86-64 set `ROBUST_TRACE=1` to compare outstanding mappings under
strace after one and 4096 successful/infeasible solve pairs.

Source intervals are closed. Price and ceiling inputs use integer
milli-units as in the temporal contract. With two type arguments the unknown correlation is
shared by every pair. Its endpoints are in thousandths. The solver
checks 1000+(n−1)·low ≥ 0 and high ≤ 1000 before planning. It minimizes
the sum of ceil(price/(1+budget)) and prefers lexicographically larger
budgets on ties. The output holds n budgets, total cost, RMS and
absolute bounds, the rounded linear variance and two covariance bounds.
Status 450 means malformed or unrepresentable input. Status 451 means
no feasible plan. Enumeration can take exponential time.

The Lean oracle enumerates integer budgets and deviations for 36
three-source contracts. The gate compares every field. Larger diagonal
cases use a known optimum. The Lean proofs address mathematical rules,
including the PSD boundary and corner selection. They do not verify
arena access or native code generation.

Changes to the solver, gate, fixtures or Lean file select the Lean Proofs
job. It runs the kernel gate with the committed compiler and records
the compiler provenance, Lean version and input digests in the job log.

## Front-end acceptance

`bash scripts/ci/robust_many_gate.sh --language` also builds the original
`temporal_robust_many.sio` with its imported helpers, compares the output
on four input streams, and requires E450 for a correlation below −0.500.
The same gate expands the contract table into 36 Sounio programs and
executes each on four histories. Lean regenerates the contract descriptions
and expected output in temporal.expected. The current-source CI job uses the
descriptions as compiler inputs and compares the results with those rows.
The checked-in bootstrap alone cannot compile these temporal operations.

## Availability and precision

`available_by(prefix, value, ceiling)` associates an expression with its
declared prefix and a nonnegative ceiling in milli-units. Projection with
`require_available(prefix, binding)` requires that prefix or a descendant.
An unrelated prefix at the same depth fails with E476. For example,
`available_by(h1,100+bit,10)` describes the interval [100,101] when
bit comes from filtration_last(h1). Two primitive declarations are distinct
coordinates even if they observe the same bit. Reusing one declaration
preserves its identity. This is a modeling choice about uncertainty sources,
independent of whether the observed numerical values coincide.

The checked fragment includes integer literals, last-bit observations,
projections, addition, subtraction, multiplication up to degree two and
direct calls to pure i64 helpers with immutable locals. Interval arithmetic
rejects unrepresentable intermediates. Linear intermediate certificates
retain their own ceilings after expansion to the primitive axes. The final
policy must be homogeneous quadratic in its direct axes. The solver expands
the signed rows into a symmetric Hessian and computes the field at compile
time. The nominal policy value still executes on the acquired observations.

`robust_precision_milli::<RhoP250,RhoP750>(policy,left,right,extra,1000,500000,300000,200000,0)`
uses the shared correlation interval [0.250,0.750]. After the policy come
n distinct primitive declarations, one RMS ceiling, n positive prices and a
zero-based field. Covariance uses the first two direct axes in declaration
order. A negative endpoint uses RhoN. General control flow through helpers and higher-order strategy calls are outside
this frontend. E450 rejects malformed plans and E451 reports infeasibility.

## Independent intervals for each pair

See [temporal_robust_box.sio](temporal_robust_box.sio). For three sources
the six arguments `RhoN400,RhoP200,RhoP100,RhoP500,RhoN100,RhoP300`
specify intervals [−0.4,0.2], [0.1,0.5] and [−0.1,0.3] in order
(left,right), (left,extra), (right,extra). For n sources use n(n−1)
arguments, two per strict upper triangle entry in row order. The numeric
entry point `robust_solve_box` takes two additional caller-owned n×n
vectors with this same upper triangle in thousandths. The diagonal is
implicitly 1000. Passing two null handles selects the shared parameter.

Every matrix in the Cartesian product must be positive semidefinite.
For example, three copies of [0,0.9] pass as one shared parameter.
The independent box fails E450 because (0,0.9,0.9) has determinant −0.62.
The checker first tests diagonal dominance. Otherwise it minimizes the
quadratic form for each sign pattern, ignoring a simultaneous sign flip.
It tests those matrices by fraction-free elimination with signed base-65536
digits. A zero pivot is admissible only with a zero remaining row. For the
worst variance it maximizes each pair contribution using the sign of the
product of the two scaled gradients. Runtime can grow exponentially with
the number of varying sources.

The example returns budgets (5,3,2), cost 225001, RMS bound 934, absolute
bound 1218, variance 869272 and covariance interval [−6,3]. The absolute
ceiling is independent of the RMS limit of 80000000. The checker reserves
the largest signed i64 for detecting exhausted intermediate ceilings.
Source caps remain bounded by 4096.

`bash scripts/ci/temporal_precision_gate.sh --box` uses the rebuilt
compiler. Lean regenerates box.expected and box.filters with a separate
three-source oracle that checks all principal minors at all eight corners.
The gate compares 125 classifications and executes 36 contracts plus five
permutation or higher-dimensional cases. The largest uses 12 sources.
RobustBox.lean proves endpoint and pivot rules over integers. Limb storage,
loop refinement and native lowering remain outside those proofs.

## Sequential acquisition with a rebuilt compiler

Run the following from the repository root. The compiler build should run
on a build worker. The committed seed predates these intrinsics.

```sh
ulimit -s 524288
work=$(mktemp -d)
bash scripts/ci/build_modular_madaros.sh "$work/madaros"
export MADAROS_RAW_BIN="$work/madaros" SOUNIO_MADAROS_BIN="$work/madaros"
export SOUNIO_MADAROS_AVAILABLE=1
bash scripts/ci/filtration_prefix_gate.sh --proof
ROBUST_ARM64=1 bash scripts/ci/filtration_prefix_gate.sh
ROBUST_ARM64=1 bash scripts/ci/temporal_precision_gate.sh --box
```

Omit ROBUST_ARM64 when qemu-aarch64 is unavailable. Lean Proofs regenerates
the shared expected rows. The current-source build runs the native client
and the rejected programs. The checker recognizes direct immutable bindings
in a single block with Epistemic, plus IO for open_filtration. A declared
function of the same name takes precedence. E475 diagnoses an invalid
test_martingale literal contract. Its null rate is in 1..999 and the
initial, after-hit and after-miss stakes are in 0..1000.

A prefix can have several predictions. reveal_next seals one against that
exact prefix. Only advance_filtration on the same prefix, stake binding
and unused seal exposes the successor. Consumption prevents a second
reveal or close. Old prefixes remain readable through projections.
close_filtration produces a receipt with status, count and successes.
E476 reports protocol violations, including discarded live prefixes,
escaped handles and explicit early exits with an outstanding obligation.
A return must discharge every acquisition in the current callable.
A closure or spawn body starts its own obligation scope. Its return
cannot discharge the enclosing function's obligations. A closure cannot
break out of its caller's loop. An annotated closure checks its explicit
returns against its own result type. In an unannotated closure the first
explicit return constrains later returns and the tail. See filtration_nested.sio.

See [filtration_flow.sio](filtration_flow.sio). On entry to a while,
loop or for body, the checker saves the outstanding count. A break or
continue must have exactly that count. Each body can only resolve local
protocol bindings, so inherited identities cannot be silently replaced.
The enclosing count is restored after nested loops. Opening adds one,
revealing and advancing preserve it, and closing removes one. In the
example a pending outer seal survives several iterations and an inner
acquisition survives an inner loop. Returning early or skipping the
inner close fails with E476. The model in FiltrationPrefix.lean proves
that a balanced trace of local actions leaves the inherited list intact.
This relies on lexical isolation. Transferring a mutable prefix across
iterations or capturing its ownership in a closure remains unsupported.

Run `bash scripts/ci/filtration_prefix_gate.sh` with the rebuilt compiler.
The flow test covers both bit values on Linux x86-64 and optionally QEMU
AArch64. The spawn variant runs on Linux x86-64. The fourteen rejection
controls require an appropriate diagnostic and no output executable.

Run `bash scripts/ci/filtration_prefix_gate.sh --edges` for the exit
matrix alone. The proof gate regenerates filtration_edges.expected from
an identity-based Lean specification. For each exit, zero to two outer
and zero to two local acquisitions give nine configurations. The gate
instantiates each in while, loop and for bodies, yielding 81 programs.
Fallthrough closes all handles. The intended edge either returns a
marker, breaks on iteration one or continues through iteration two.
Twenty-one accepted programs execute. The remaining sixty must report
E476 without another error code or executable. The correspondence
theorem relates the count test to the identity specification for any
local trace in the model. The 81 programs check the implementation
on finite cases.

The file starts with seven ASCII decimal study digits followed by at most
19,998 binary digits. Alpha is in millionths (1..999999), study ID in
1..1000000. An exhausted stream retains its last prefix. Status 1 indicates
threshold crossing, 0 an uncrossed prefix, -2 an absent or empty stream,
-3 malformed data or a length violation, and -4 a study mismatch. A
numeric study tag alone cannot authenticate an external instrument.

FiltrationPrefix.lean proves exact binding checks and rejection of replay
in a seal model. PredictableEvidence.lean and TestMartingales.lean establish
the mathematical history and wealth rules. The executable comparison covers
all two-bit histories for one adaptive strategy. It does not prove compiler
refinement. The additional Lean lemmas cover prefix transport,
exclusion of future histories, mixed differences and cancellation.
