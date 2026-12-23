# Prediction 11 — QR iterative refinement

Date: 2026-12-22

The explicit QR solve gives the correct uncertainty norm, but mixed-scale
value differences amplify a small edge-coefficient error in the mean.  The
next revision performs two ordinary iterative-refinement steps: it evaluates
the explicit row residual in binary64, solves that residual with the same
column-equilibrated Householder QR, and adds the correction.  The final fused
variance is the norm of the refined residual vector.

Prediction: hard-family mean error will meet the measured eight-perturbation
1-ulp envelope and fused-`u` relative error will stay below `1e-6`; all eight
near-identical cells remain at zero above-1% failures and `fuse_seq` does not
worsen.  Rank-deficient exact ties receive zero correction because their
residual is already orthogonal to the represented column space.
