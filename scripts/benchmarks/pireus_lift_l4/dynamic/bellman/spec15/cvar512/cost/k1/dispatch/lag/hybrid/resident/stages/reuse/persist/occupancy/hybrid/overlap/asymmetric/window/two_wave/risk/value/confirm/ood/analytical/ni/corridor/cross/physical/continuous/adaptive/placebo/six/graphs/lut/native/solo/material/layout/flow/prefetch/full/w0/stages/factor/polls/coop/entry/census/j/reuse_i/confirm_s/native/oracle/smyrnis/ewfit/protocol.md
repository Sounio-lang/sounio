# Frozen GP2 comparison with matched EWMA output calibration

Pin the previous gain replay at 97bb4feaf4d877d93e9e86e15866ac047d16b339.
Verify the original package manifest before extending the launcher.
Require all ten original outputs to match on both GPUs. F retains its
causal updates, gate and selective rollback on raw proposals.

Compare A expanding AR(2), B AR(2) + EWMA, C AR(2) + fitted EWMA,
D AR(2) + GP2 quarter and E the previous F. The new C fits only a
per-person output coefficient on Run 1 TR indices 32 to 145. At each
step pair the pre-update integer EWMA c with the rounded AR innovation r.
Use clip(sum(c*r)/sum(c*c),0,1), zero if denominator vanishes.
Keep smoothing 1/8, rounding and initial states unchanged. Freeze this
coefficient for all 146 Run 2 predictions. Combine in binary64.
Primary comparisons are D and E vs C, also report vs B and A.
Pool 26 x 146 squared errors, resample participants with replacement
50000 times (seed 59273), nominal paired percentile 95% intervals.
Same previously inspected panel. No independent generalization claim.
