# Prediction 6 — exact zero-variance axis

Date: 2026-12-22

The difference solve will retain the exact-zero-variance reading as the
unique GLS axis with weight one.  This is derived from the validated
covariance diagonal, not from a tolerance or from an input identity.  The
fused value and variance will therefore be bit-exact for the existing exact
observation witness, while the eight near-identical measurement cells and
the hard-family results will remain unchanged.  The full run-pass corpus will
have no new failure relative to base.
