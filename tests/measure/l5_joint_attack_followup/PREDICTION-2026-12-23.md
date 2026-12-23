# L5 joint attack follow-up prediction — 2026-12-23

Status: PREDICTION, written before compiling or measuring the follow-up head.
The baseline for this prediction is cleanup head `f7d35f05f72f3a5929a8e8691df5169ce764e4d9`.

## Model

1. Anchor every affine reconstruction at the valid operand with the smallest
   exact stored variance, breaking ties by observation ID. For an affine pair
   whose coefficients sum to one, evaluate from that anchor as
   `anchor + other_coefficient * (other - anchor)`. This should remove the
   coarse-root error in cases 890 and 891 and make the corresponding
   `fuse_seq`, `fused_pair`, and overlap paths order-stable to ordinary binary64
   rounding.
2. The joint QR tail is the uncertainty that remains after reconstructing the
   tracked source amplitudes. The final correlated value must retain a positive
   residual whenever that tail or the observation residual is positive; the
   reconstruction-roundoff bound may not turn a positive tail into zero. Cases
   1, 2, 3, 770, 773, 1068, and 1069 should therefore never report `u = 0`.
3. A QR pivot below the derived backward-error bound is accepted only when the
   remaining column is exactly zero in the represented contrast system. A
   nonzero below-bound direction should return existing status R6, not status 0.
   Exact ties and exact rank-deficient systems whose remaining columns reduce
   to zero should retain status 0 and their existing symmetric result.
4. Form covariance and contrast norms after a common power-of-two scaling of
   uncertainty amplitudes. This should prevent the finite-input false R4,
   overflow, and underflow cases 880, 881, 885, 886, and 958 without changing
   ordinary values except for F1–F3 corrections.

## Expected measurements

- Cases 890 and 891: new mean error at or below the binary64 input effect in
  both operand orders; the old head remains at approximately 1.34e10 and
  1.37e12 times the single-input-ulp effect.
- Cases 1, 2, 3, 770, 773, 1068, and 1069: new status 0 with strictly positive
  fused uncertainty for valid inputs; nested fusions no longer use a zero-u
  result. The old head remains as recorded in the attack findings.
- Cases 835, 836, 855, 927, 963, 964, 966, and 1067: every operand order and
  ID assignment has one outcome. Nonzero unresolved directions return R6;
  exact singular/tie witnesses remain status 0.
- F4 witnesses 880, 881, 885, 886, 887, 888, 958, 948, 949, 957, and 961:
  no valid finite input is falsely refused or silently converted to a wrong
  finite result by a square overflow/underflow.
- The eight near-identical cells retain zero joint failures under the previous
  one-percent-of-fused-u criterion, and the hard family retains zero failures
  under its per-case one-ulp-effect and fused-u criteria.
- A new ordinary family of at least 2,000 cases is expected to have zero cases
  whose mean error exceeds both the maximum eight-perturbation one-ulp effect
  and `1e-12 * exact_u`.

If F3 reveals a valid nonzero below-bound direction whose exact mean is
identifiable but whose weights are not, this prediction is falsified and the
result will be reported rather than hidden behind a new status or threshold.
