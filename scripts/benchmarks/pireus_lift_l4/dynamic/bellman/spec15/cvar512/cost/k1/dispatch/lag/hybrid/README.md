# H16K1 hybrid sentinel protocol

Freeze the parent B, D, calibration, cohorts and current 128-warp
dispatch. Compare the previous ±20 us lagged controller and hybrids
with 1, 2, 4, 8 and 16 stratified current warps. Start each history on
B. If the small sample's nearest calibration point (zero deadband)
disagrees with the lagged prediction, use the full current probe.
Otherwise keep the prediction. After executing, use exact counter
feedback with the parent deadband for the next batch. Charge every
probe, escalation, queue operation, reduction and host readback.

Use 65536 lanes. Vary plateau length over powers of two from 2 to 64.
The sequence is 5% scattered, 90% scattered, 5% scattered, 5% grouped,
90% grouped, 90% scattered, 5% scattered. Change one factor at a time.
An abrupt transition is the first batch on a new plateau. For gradual
changes insert three intermediate batches, then count those and the
first batch at target as the transition. Interpolate eligible fraction
or fraction of warp-aligned lanes in quarters. Shuffle whole warps after
mixing. Each plateau has the specified number of target batches.
Report initial, transition and steady batches separately. Compare the
same transition windows for all arms.

Use nine timed repetitions per batch in rotating order after two warmups,
then one verification pass, each with independent controller history.
Use summed batch medians for throughput and time excess relative to
the best paired B/D median per batch. Separate the penalty for choosing
a slower path from the total including controller costs. Reuse the
held-out fixtures for timing. Full 250-sample checks exercise both
incoming routes on both cohorts. The scientific population is unchanged.
