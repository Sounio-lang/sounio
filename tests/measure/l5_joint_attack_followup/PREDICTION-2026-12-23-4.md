# L5 joint attack follow-up prediction 4 — 2026-12-23

Status: PREDICTION, written before the post-hard-family integration rerun.

The joint finalization now uses the established observation-residual
reconstruction for mixed source/observation results, as in the accepted
cleanup head. Only a source-only result with no positive observation residual
keeps the QR residual directly; this is the F2 false-certainty case. The
stable weighted source reconstruction is a fallback only when the contrast
reconstruction is exactly zero.

Prediction: the hard-family fused-u errors return to the cleanup behavior,
while F2 remains strictly positive and the capacity/provenance focused tests
remain green. No change is predicted for the near-identical zero-failure
table.
