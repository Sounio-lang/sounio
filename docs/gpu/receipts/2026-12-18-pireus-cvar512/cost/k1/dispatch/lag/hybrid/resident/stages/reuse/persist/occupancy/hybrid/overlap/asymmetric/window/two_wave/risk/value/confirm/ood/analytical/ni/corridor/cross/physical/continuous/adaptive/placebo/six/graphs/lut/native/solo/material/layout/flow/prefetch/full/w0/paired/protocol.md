# Paired W0 predictor ablation on L4

Replay the five frozen W0 panels once each, in cohort order. A uses
the native six kernels. B adds the frozen Value advance kernel with
private history. Neither consumes predictions. Clear the shadow buffer
before timing both arms. Charge the same prior-route reset, map copy,
graph, correction and fence as native W0. Check CPU history in audit
mode, including zero history in A. Run both full rollback controls on
both arms under natural and forced routes.

Capture in ABBA order on shared buffers. For each sequence warm each
handle once and time eight pairs crossing first arm and early/late
capture pair twice. No timestamp probes inside the timed graphs.

Primary estimate is 100*(wall_B/wall_A-1), positive for higher native
throughput. Sum sequence medians over the eight repetitions per arm.
Also report wall_B-wall_A per batch and absolute throughput. Bootstrap
50,000 draws (seed 52996) of five job-panel pairs with replacement,
then 32 sequence IDs per family (six families) independently per copy,
keeping both arms paired. Two-sided percentile 95% intervals. Repeat
with shared template draws and job-only draws. Report sensitivity to
capture and execution order. One L4, synthetic snapshots, five jobs.
