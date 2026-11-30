`geo::pure::types` computed squared distances: its private `sqrt` was the
identity stub `fn sqrt(x: f64) -> f64 with Div { x }`, so `point2d_distance`
returned 25.0 for a 3-4-5 triangle and `line_segment_contains_point_2d`
compared squared lengths. The repo's own run-proof
(`tests/stdlib/geo/test_geo_types_stdlib.sio`, run by
`scripts/verticals_batch5_gate.sh`) failed with `FAIL d2`, and
`tests/stdlib_geo/test_geo_e2e.sio` reported `FAIL (d=25.000000)`. The stub is
now a Newton iteration on a range-reduced argument (scale by powers of 4 into
[1, 4), ten Heron steps from 1.5, scale back), accurate across the f64 range
on both engines — the builtin is wrong under lean_single for arguments past
about 1e6, so the module keeps its own. +inf is returned up front (ordered
compares only, so NaN propagates), and the distances are scaled norms — each
delta divided by max(|delta|) before squaring — so representable distances
neither overflow ((0,0)-(1e200,0)) nor underflow ((0,0)-(1e-200,0)) their
squared intermediates. The three public functions that call it declare the
honest `Mut` effect. The behaviour is pinned by the discovered run-pass
fixture `tests/run-pass/stdlib_deep_geo_distance.sio`, enumerated by both the
suite harness and the deep-science gate.
