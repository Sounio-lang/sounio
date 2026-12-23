# Prediction — 2026-12-22 simplest passing QR path

This prediction is committed before measuring the simplified solver.

The per-case MPFR/ulp table shows that `f4ab608a` already satisfies the hard
acceptance with no iterative refinement or compensated Householder products:
zero hard cases fail, and its largest observed error/effect ratio is below
`1.4e-3`.  I therefore predict that retaining that simpler direct-edge QR
path, correcting the rank-bound expression, and suppressing only residuals
inside the derived forward-error bound will preserve zero hard-family failures,
zero near-identical rows above one percent of fused `u`, and fused-`u` relative
error below `1e-6`.  The shared-source test will report exactly zero residual
variance.  The rank-bound test will accept both a full-rank contrast just above
the bound and a valid rank-deficient contrast below it.

This prediction is based on the completed sensitivity table; the final
acceptance measurement remains the deciding result.
