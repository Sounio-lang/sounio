# Prediction 10 — compensated value-difference reconstruction

Date: 2026-12-22

The QR edge coefficients now give a near-exact fused uncertainty in the hard
family, while mean errors remain.  The remaining operation is the required
`value_0 + sum(t_i * (value_child - value_parent))`; its terms can be huge
and opposite-signed in the mixed-scale family.  The next revision sums those
value differences in increasing magnitude with a compensated binary64 sum.

Prediction: hard-family mean errors will fall to the per-case 1-ulp
perturbation envelope while fused-`u` remains within `1e-6`; all eight
near-identical cells remain at zero above-1% failures and `fuse_seq` does not
worsen.  The exact-axis branch remains only to preserve a zero-variance
observation bit-for-bit.
