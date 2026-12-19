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

## Replay

From the [lagged build](../README.md) retain Probe16.ptx, the parent
cubins, CPU headers, inputs, expected, fresh and policy. Set NVIDIA
to the directory with bin/ptxas and include/cuda.h and y to the absolute
directory of this file.

```bash
set -eo pipefail
bash "$y/run.sh"
python3 "$y/report.py"
python3 "$y/plot.py"
```

The script derives a variable-width probe from the frozen PTX, preserving
its per-stratum index calculation. Each width partitions the batch into
equal strata, with one warp per stratum. The 128-warp reference retains
its original binary. The lagged and hybrid arms read back eight bytes
of eligibility counts after each execution. The sentinel adds its own
synchronous readback of 4 bytes per sampled warp. Selection uses nearest
Euclidean distance in the two fractions. No policy training occurs here.

A raw batch line contains the gradual flag, dwell, phase, age, four
times density percent, four times aligned fraction, eligible lanes and
active warps. Then come nine binary paths in B, D, current, lag,
S1, S2, S4, S8, S16 order. Each of the five sentinels logs its eligible
lanes, active warps and escalation bit. The remaining fields are nine
event times per arm in the same order (microseconds). Negative ages
are intermediate ramp steps. Verification is separate from timing.

For each cell summary.csv reports the sum of decisions divided by
summed per-batch median times, mean and median of those batch times,
and total excess time relative to the sum of the fastest paired fixed
medians. The selection term uses the median for the chosen fixed arm
minus the fastest fixed median. Residual overhead includes timing noise.
Dwell zero pools all lengths, weighting every batch equally. The initial
batch is included only in full-sequence totals. report.py and plot.py can
also be run in the receipt directory using its frozen ancestor policy.

conditional.csv groups controller residual times by escalation status.
These are observed differences against the selected fixed path, including
timing variation. Escalation is endogenous to the workload, so subtracting
group averages would not isolate the causal cost of the second probe.
