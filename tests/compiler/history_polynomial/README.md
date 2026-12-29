# Temporal polynomials and robust precision

[The example](cancel.sio) reads two observations and computes a policy
using three source certificates. Its imported [helper](powers.sio) adds

```
(x + y) * z * x - (z * x) * x - y * (x * z)
```

Each summand is cubic. Distribution and collection by source identity
give zero. The remaining policy is x² − xy + z². The checker passes its
quadratic form to the existing robust solver. The value and all nine
precision fields agree with the first plan in
[temporal.expected](../robust_many/temporal.expected).

Run from the repository root with a compiler built from this revision.

```sh
source scripts/lib/resolve_souc.sh
sounio_require_souc
dir=$(mktemp -d)
"$SOUC_BIN" build tests/compiler/history_polynomial/cancel.sio -o "$dir/policy"
(cd "$dir" && printf 012345601 >bits.dat && ./policy)
# 2 10101 5 3 2 225001 857 1218 732376 0 12
```

## Contract

* For the integer expressions understood by the history checker,
  `available_by` tracks a sparse sum of monomials through addition,
  subtraction, multiplication, immutable locals and pure helper calls.
  Each monomial stores positive exponents ordered by source binding.
  A sum collects identical powers in fresh storage so previously computed
  values remain reusable. A product merges exponent lists and accumulates
  the resulting coefficients.
* Two projections from one certificate refer to the same variable.
  Two certificates with identical readings have different identities.
  The example deliberately acquires y and z from the same bit. Replacing
  the imported helper by x²y − x²z must still fail at the solver boundary.
* Precision obligations are collected independently from coefficients.
  For example, if a projected sum of x and y has ceiling zero, including
  its square and subtracting the same square leaves both budgets at zero.
  This also applies through linear intermediates. A referenced source
  remains eligible for the query even if its entire contribution cancels.
  Signed subtraction checks the final difference, so MIN minus MIN can
  produce zero while zero minus MIN remains invalid.
* The checker validates reads and interval arithmetic before accepting the
  simplified result. Cancellation cannot legalize a future read, erase a
  mixture of raw and projected reads, or rescue an overflowing intermediate.
  Coefficients and exponents also use checked signed 64-bit arithmetic.
  The interval calculation can conservatively reject correlated expressions.
  Polynomial expansion can consume substantial memory for dense products.
* `require_available` can project higher-degree results. The current
  `robust_precision_milli` contract requires a homogeneous quadratic in
  the direct axes with linear intermediate substitutions. A surviving
  higher-degree term in the final query is rejected with E476. This
  implementation does not approximate higher moments from covariance.

## ADR-009 replay

```sh
bash scripts/ci/history_polynomial_gate.sh --native
bash scripts/ci/history_polynomial_gate.sh --arm64
```

Use Lean from formal/lean-toolchain or set LEAN_BIN to the matching binary.
The second command runs Linux AArch64 programs under qemu-aarch64.
[HistoryPolynomial.lean](../../../formal/HistoryPolynomial.lean) proves
evaluation identities for merging powers, accumulating a coefficient, one
product row, a complete product, cancellation and distinct variables over
mathematical integers. These are relational proofs. The mapping to compiler
memory, checked arithmetic and code generation is exercised by tests.
The gate compares four histories at degrees 3, 4, 7, 16, 31 and 62, checks
both cubic and quartic cancellation against the robust plan, and exercises
overflow with zero and unit values on both sides of the representable boundary.

The direct, transitive and source-reachability controls compare all plan
fields against four histories each from the pre-polynomial compiler at
`a36a68bd93`. The Lean proofs `union_mem` and `ceilings_preserved` model
the union of projected bindings and preservation of their constraints.
`subtraction_guard` proves the range test for subtraction of signed 64-bit
coefficients. The tests check the implementation of those operations.
