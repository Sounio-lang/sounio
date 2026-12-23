# Prediction — 2026-12-22 compensated Householder products

This prediction is committed before measuring this revision.

The remaining hard-family failures are attributed to numerical error in the
Householder products and in the residual used for refinement, not to input
conditioning.  Compensated reductions plus a dimension-derived `n+1` residual
refinement passes should reduce the mean error to the binary64 backward-error
scale of the explicit contrast solve.  I predict zero joint2/joint3/joint4
rows above `0.01` of the exact fused `u` in all eight near-identical cells and
zero hard-family rows above the eight-perturbation sensitivity bound.  I
predict the fused-uncertainty relative error remains below `1e-12` in the
near-identical panel and below `1e-6` in every hard-family cell.  `fuse_seq`
will not worsen in any cell.

This is a prediction, not a result.  The final hard-family acceptance remains
per-case: the mean error must not exceed the maximum exact mean change from at
least eight random one-ulp primary-input perturbations of that same case.
