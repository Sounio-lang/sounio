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
milli-units as in the temporal contract. The unknown correlation is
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
The fixture comes from codex/darwin-map. The main branch at e1830fdee0
lacks the temporal operations starting with test_martingale. This mode
must fail there until the checker and lowering are connected. A passing
kernel check alone does not establish front-end support.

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
This implementation conservatively rejects break and continue while
any prefix is live. It does not transport handles between blocks or functions.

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
refinement. The next unresolved call in the full temporal fixture is
available_by, followed by require_available and robust_precision_milli.
