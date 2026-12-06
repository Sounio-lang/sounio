`geo::pure::types` returned squared Euclidean distances: its private `sqrt`
was the identity stub `fn sqrt(x: f64) -> f64 with Div { x }`, so
`point2d_distance((0,0),(3,4))` printed `25.000000` and
`line_segment_contains_point_2d` compared squared lengths. The corrected value
moves toward the exact Euclidean oracle (25.0 → 5.0 on that input), so this is
a `numerical-correction` under ADR-018 §3.5, not a no-output fix. The stub is
now a Newton iteration on a range-reduced argument, +inf is returned before
reduction, and both distances are scaled norms — each delta divided by
max(|delta|) before squaring — so representable distances neither overflow
((0,0)-(1e200,0)) nor underflow ((0,0)-(1e-200,0)) their squared
intermediates. The zero and infinite shortcuts return the sum of the absolute
deltas, so a NaN coordinate is not discarded by the maximum selection and
propagates (NaN mixed with +inf stays NaN); a NaN point is therefore not on a
segment. The three public functions that call it declare the honest `Mut`
effect.

Oracle receipt: the discovered run-pass fixture
`tests/run-pass/stdlib_deep_geo_distance.sio` asserts the exact values for the
cited inputs — 2D 3-4-5 → 5, 3D (1,2,2) → 3, coincident points → 0,
(3e6,4e6) → 5e6, (3e-6,4e-6) → 5e-6, 3D (1e6,2e6,2e6) → 3e6, ratios 1.0 for
the 1e200 and 1e-200 extremes, +inf for an infinite coordinate, and NaN for
each NaN coordinate position — and fails on the identity stub (`FAIL d2_345`,
rc=1), an unscaled-norm mutant (`FAIL d2_overflow`, rc=7), and a NaN-masking
mutant (`FAIL d2_nan_x`, rc=12).
