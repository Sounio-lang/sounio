# L5 joint-differences fix 3 prediction — 2026-12-23

Status: PREDICTION, written before the first measurement of the restored-
`f7d35f05f7` solver with the smaller F1–F4 patch.

The production files are restored to `f7d35f05f7` before these changes. The
only intended numerical changes are: uncertainty/id canonical axis ordering;
smallest-uncertainty root selection; complete parent/child tie ordering; the
rank-bound nonzero-column refusal; difference-form affine evaluation anchored
at the more precise operand; preservation of the QR residual in
`set_fused_value`; and R6 guards for nonrepresentable arithmetic.

Prediction for the focused Slurm run: the F1 coarse/fine witness remains
status 0 and is identical in both orders; the F2 positive-tail witness remains
strictly positive; all three F3 below-bound nonzero-column witnesses return
status 6; and no focused test fails because an exactly dependent consistent set
was weakened. The attack case 887 produces a refusal with output rather than
aborting, and cases 889–894 do not regress.

The hard-family fused-u regression caused by direct-sum fallback is predicted
to disappear: zero hard cases exceed relative u error `1e-6`. The ordinary
family and order-invariance measurements are predicted to have zero refusals
and zero order differences, but this is not assumed until measured.
