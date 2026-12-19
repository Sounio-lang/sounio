# Lagged H16K1 dispatch under regime changes

Keep the parent calibration, 688 held-out synthetic crossings and B/D
cubins. Compare B, D, the existing current-prefix probe, a lag-only
ablation and lag with a symmetric 20 us deadband. Start each sequence
on B. Predict the saving from the nearest frozen point using eligible
lane and warp fractions from the previous batch. Enter D above +20 us,
return to B below -20 us and hold in between. Use zero for the ablation.
Keep the existing size gate (no probing when no gain exceeds 70 us).
Do not update the table. The two lagged arms count eligible lanes and
warps from positive K1 budgets after execution. Include reduction,
counter reset, eight-byte host readback and next choice in event timing.
This moves the synchronization to the end of the batch.

Use 32,768 through 262,144 lanes in powers of two. Alternate 5% and
90% eligibility and random versus warp-grouped order in both directions,
changing one factor per boundary. Compare plateaus of 2 and 12 batches
with the same sequence of regimes. Reorder and cycle matched fixtures
per batch. Include a separate 250-sample correctness replay. The timing
unit is a resident 16-sample decision including window finalization.
Exclude input staging and restoring the common snapshot. Hold policy
state across batches, separately for each repetition and arm.

Use 15 timed repetitions after five warmups, rotating arm order. Use
per-batch median event time and sum across the sequence. Compare to
the smaller of paired B and D medians per batch. Report total time
excess including overhead and path selection excess separately. Define
transition as the first batch after a switch. Exclude initial cold start
from transition and steady strata. Include it in full sequence totals.

## Reproduction

In the parent [dispatch build](../README.md), retain the cubins, reference
headers and data named by freeze.sha256. Set x to the absolute directory
containing this file and NVIDIA as in the previous run. The previous
policy and fixtures are reused. No fitting or generation is needed.
The report and figure also run from the receipt directory.

```bash
set -eo pipefail
bash "$x/run.sh"
python3 "$x/report.py"
python3 "$x/plot.py"
```

Each sequence starts at 5% scattered eligibility. Swap density to 90%
and back, group warps, swap density and back, scatter, switch to 90%,
group and scatter again, then return to 5%. The target runs use identical
states across arms. Each batch is a fresh permutation of the two fixture
pools. Only the dispatcher carries information between batches.
The extra verification pass follows its own policy history. GPU state,
forecasts, actions, CVaR maximum and budget are compared per lane after
each batch of that pass. Counts are checked against CPU on every pass.
The separate 250-sample controls force each incoming lagged route once,
independent of the timed sequences, and check rollback against Fixed16.

Log batch rows start with size, dwell, phase, age, percent, grouping,
eligible count and active warps, then B/D choices (0/1) for five arms,
then 15 event times in microseconds per arm in the same order. Arms are
B, D, current, lag, hysteresis. The report recomputes the lagged choices
from previous counts and the calibration file. Summary rates divide
total lanes by summed medians. The chart instead averages per-batch
percentages with equal weight, excluding the initial plateau.
