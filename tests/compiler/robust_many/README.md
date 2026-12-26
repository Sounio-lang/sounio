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
