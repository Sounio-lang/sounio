# Mirrored W0 capture experiment

Use all 192 sequences in each of the five frozen W0 panels on one L4.
A is native, B computes Value but never applies its recommendation.
Each sequence recreates one quartet at a time. Rotate the four layouts
ABBA, BAAB, AAAA and BBBB in a Williams square. Rotate slot order
independently over sequence IDs within layout. Warm each handle on
the entire sequence and time two passes in opposite orders. Include
route reset, maps, corrections and sequence fence. Exclude staging,
capture, shadow clear and checks. Keep the two-path audit, warmup
comparisons and full 250-step rollback controls in all four layouts.

Primary time is wall microseconds per batch, pooled over batches after
averaging the two replays per slot. In mixed layouts, estimate B minus
A at each identical capture index by swapping ABBA and BAAB. Average
the four contrasts for the predictor cost. Report the homogeneous BBBB
minus AAAA contrast separately. Estimate inner (1,2) minus outer (0,3)
averaging over arms in mixed layouts and separately in each control.
Interaction is the difference between inner and outer predictor costs.
Report device times and throughput as secondary outcomes.

Use percentile 95% paired intervals with 50000 draws (seed 53837).
Resample job-panel pairs, then sequences within six families independently
for each copy, retaining all layouts and slots together. Also check shared
sequence indices across panels and job-only resampling. Intervals are
pointwise. These are capture indices, not measured hardware addresses.
