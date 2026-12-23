# Prediction 7 — Householder QR on explicit differences

Date: 2026-12-22

The edge solve now uses the source-amplitude and observation-residual rows
directly and column-pivoted Householder QR.  It does not form `D'D`; the QR
tail norm is used for the fused uncertainty, with only a nonnegative residual
correction after representable source amplitudes are reconstructed.

The eight near-identical cells are predicted to remain at zero cases above
1% of exact fused `u`, with mean and fused-`u` errors at binary64 roundoff
scale.  The hard-family mean error is predicted to be no larger than the
measured per-case 1-ulp primary-input sensitivity, and relative fused-`u`
error is predicted below `1e-6` in every case.  QR rank deficiency is
predicted to preserve exact ties and zero-variance witnesses without a
separate numerical threshold; equal splitting remains only for an exactly
zero edge, where the variance objective does not determine the coefficient.
The covariance Jacobi routine remains validation-only, with a derived
backward-error bound replacing its fixed eigenvalue floor.  `fuse_seq` is
predicted not to worsen in any eight-cell row.
