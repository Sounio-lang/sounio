# L5 joint attack follow-up prediction 3 — 2026-12-23

Status: PREDICTION, written before measuring the stable source-reconstruction
revision.

The QR weights are unchanged. For each source, the output amplitude is also
reconstructed as a power-of-two-scaled weighted sum of the solved axis
amplitudes. This catches a nonzero small source contrast when the root-plus-
edge reconstruction rounds to zero. The existing gamma bound still controls
whether a tiny amplitude occupies one of the four tracked slots; its squared
value is retained in the residual lower bound.

Prediction: the F2 p/q witness reports status 0 and strictly positive `u`,
the capacity witness keeps its three source slots, and exact ties remain
zero. No near-identical or hard-family criterion changes are expected.
