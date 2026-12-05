# Joint GLS for ADR-034

This Lean 4.33.0 package uses Mathlib over finite real matrices. From this
directory, run `lake build`. Each main theorem prints its axiom dependencies.
The results concern exact arithmetic and symmetric positive definite covariance.

| Claim | Checked statement |
| --- | --- |
| J1 | `joint_optimal` and `joint_variance` give the unique minimum over all unbiased weights for any finite nonempty observation index. `excess_variance` gives the exact gap. |
| J2 | `joint_partition`, `joint_assoc`, `joint_comm` and `joint_reindex` preserve weights when the joint retains its observations. For scalar summaries with linearly independent, unbiased columns in a matrix B, `scalar_regroup_iff` proves equality exactly when the flat optimum belongs to the column space of B. The second stage uses the full covariance BᵀΣB. |
| J3 | `laminar_joint` covers any finite tree whose children have disjoint or nested **observation identities**, with a constant off-diagonal covariance and strictly positive private variances. Independent readings are the case with zero common covariance. Nested subsets and repeated readings are allowed. |
| J4 | `chong_mori_blocks` recovers flat precision, score, estimate and variance for finite Gaussian blocks whose private innovations are conditionally independent given the common block and the unknown mean. `separator_squares` derives the scalar marginal quadratic forms by completing squares. `chong_mori` applies the correction and carries the shared coordinate as a declaration. These theorems use likelihood information and exclude a duplicated prior. |
| J5 | `adr_flat_and_scalar` gives both binary evaluations and flat GLS in the real model. `nonlaminar_exact` supplies a counterexample to the proposed universal converse for three distinct leaves. |

## Counterexamples

For the ADR covariance with rows `(1,1,0)`, `(1,3,1)`, `(0,1,1)`, the block
AB gives B weight zero. Carrying its exact cross-covariance to the next node
still gives B weight zero. Both binary orders have weights `(1/2,0,1/2)`
and variance `1/2`. The joint gives `(2/3,-1/3,2/3)` and variance `1/3`.

Independent unit-variance errors U, V and T realize those readings as U,
U+V+T and V. Their **error-source supports** are nested or disjoint.
This disproves J3 under its original support hypothesis. A second loading
matrix in `adr034_partial_overlap` realizes the same covariance with partially
overlapping supports, so this covariance also admits a nonlaminar witness.

Conversely, give each of three readings a common unit-variance error and a
distinct private unit-variance error. Its error-source supports overlap
without containment, while every binary tree using each reading once gives
flat GLS. Error-source laminarity alone determines neither conclusion.
