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
