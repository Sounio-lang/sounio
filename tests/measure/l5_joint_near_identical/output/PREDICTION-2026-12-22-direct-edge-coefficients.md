# Prediction 9 — direct QR edge coefficients

Date: 2026-12-22

The standalone C++23 reproduction gives the expected hard-family mean with
the same explicit rows and Householder QR.  The remaining Sounio-specific
risk is the tree-to-axis-to-subtree round trip after the solve.  The next
revision uses QR's edge coefficients directly for ordinary nonzero edges;
the remapping remains only when an exact zero edge or an exact zero-variance
axis makes the coefficient non-unique or prescribed.

Prediction: the hard-family per-case mean errors will meet the measured
eight-perturbation 1-ulp bound and fused-`u` relative error will be at most
`1e-6`; the eight original cells remain at zero above-1% failures and
`fuse_seq` does not worsen.
