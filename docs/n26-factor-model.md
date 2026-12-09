<!-- docs:meta
topic_id: repo.docs.n26-factor-model
authority: repo_only
audience: users
title: N-26 exact correlation factor model
status: proposed
last_validated: 2026-12-09
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.n26-factor-model
validated_by: Slurm job 36669 with Lean 4.33.0
-->

# N-26 exact correlation factor model

The formal model in `formal/N26FactorModel.lean` carries exact `Rat` centers,
factor coefficients, and non-negative private variance. `Source` records an
identifier, site, and `instance`/`window`/`program` scope. A finite-support
`Finsupp Source Rat` is used for coefficients; covariance is the dot product
of factor coefficients, with private variance included only on the diagonal.

The model proves linear propagation for a two-input finite linear combination,
the `x - x` zero corollary, Chan-style scoped collapse under a uniqueness
predicate, and the three-valued boundary refusal rules. The declared
independence decision is explicit: independence is a scoped assertion listed
in the decide certificate, not an unstated default.

The design follows Chan, “Static Analysis for Efficient Affine Arithmetic on
GPUs,” University of Waterloo, 2008,
<https://hdl.handle.net/10012/3571>, and the exact uncertainty-propagation
perspective of Giordano, *Measurements.jl*, arXiv:1610.08716. These references
motivate factor sharing, private residuals, and refusal of an unproved boundary
independence claim; they are not empirical validation of this small Lean
model.

## Approaches

The module is deliberately self-contained and core-only. Reusing the existing
integer statistical layer would not express scoped sources or exact finite
factor collapse; adding a Mathlib dependency would violate the package's
current formal build shape. The selected design keeps the carrier, operations,
theorems, witnesses, and axiom report in one Lean 4.33 module.

## Witness predictions

- W1: `x - x` has variance `0` and every coefficient is `0`.
- W2: two tacrolimus-like patient values share exactly the program factor;
  collapsing each instance scope preserves their cross-patient covariance.
- W3: two undeclared boundary inputs return `none`; declaring the assertion
  makes the combination succeed.
