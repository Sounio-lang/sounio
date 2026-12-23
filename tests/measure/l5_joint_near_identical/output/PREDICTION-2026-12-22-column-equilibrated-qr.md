# Prediction 8 — column-equilibrated Householder QR

Date: 2026-12-22

The failed QR holdout identified a scale issue in the rank test: one global
unscaled column norm can classify a real small edge as rank deficient beside
a much larger edge.  The next solver scales each edge column by its own
Euclidean norm, performs the same column-pivoted Householder QR, and maps the
solution back by the same scales.  This is algebraically the same least-
squares problem and makes the rank bound relative to the equilibrated R
factor.

Prediction: the hard-family per-case mean error will be bounded by the
measured eight-perturbation 1-ulp sensitivity and relative fused-`u` error
will be at most `1e-6`; the eight original cells remain at zero failures above
1%, and `fuse_seq` does not worsen.  Exact ties and zero-variance readings
remain valid because zero columns are rank-deficient by the same derived QR
bound and are handled by their existing deterministic variance/identity
rules.
