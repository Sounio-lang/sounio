# Overlapping the GPU4 hybrid probe on L4

[Implementation and protocol](../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/README.md) ·
[Serial parent](../README.md) · [Frozen source manifest](protocol.sha) ·
[Binary hashes](tested.sha) · [Held-out seeds](newpanel.csv) ·
[Raw events](overlap.log) · [Paired batches](paired.csv) ·
[Summary](summary.csv) · [Warp timing diagnostic](clocks.csv).

The protocol and binary inputs were frozen at 21f4dabf6e before CPU
jobs 43456, 43457, 43460 and 43463 generated panels 1970–1985.
There were 656 synthetic crossings, including 19 eligible cases,
with no seed overlap against the three prior cohorts. The 1,872
batches of 65,536 lanes reuse those cases under different density
and grouping schedules. They are not independent observations.

The standard hybrid waits for the S4 probe before starting work.
Concurrent predicts B on every batch. Lagged predicts the previous
final route in VRAM and resets to B for each schedule. Both speculative
arms use a second stream, cancel mismatched work at the observation
16 check when the result is available and replay the correct route
from the immutable input on disagreement. This experiment uses a
separate probe CTA and charges the fork, join, resets, queue work,
history operations and corrections. It does not fuse the probe into
the persistent kernel.

![Latency savings and throughput](overlap.png)

## Paired results

Job 43464 completed in 255 seconds with exit 0. The held-out run
reused the schedule of job 43408, with two warmups and nine rotated
event timings per batch and arm. Latency averages per-batch medians.

| Policy | M decisions/s | Batch µs | Ramp selection µs | Ramp total excess µs |
|---|---:|---:|---:|---:|
| Current | 94.32 | 694.80 | 24.05 | 74.58 |
| Concurrent | 67.79 | 966.76 | 24.05 | 403.67 |
| Lagged | 97.45 | 672.53 | 24.05 | 94.97 |

The same-job probe contrast (Current minus Supplied) was 42.61 µs,
close to the prior 42.08 µs. Lagged saved 22.28 µs net (52.27%)
and won 1,702/1,872 pairs. The mean remained 17.17 µs above the
655.36 µs boundary for 100 M/s. Concurrent added 271.96 µs.

The final route was always confirmed by the current probe. Therefore
selection regret against the faster standalone B or D is equal
by construction. Total excess includes dispatch, cancellation and
corrections. In 144 ramp batches Lagged won 107 pairs but required
24 corrections and lost 20.39 µs per batch on average. Overall
Lagged saved 34.18 µs on 1,808 unchanged predictions. Its 38 B to D
corrections added 444.35 µs on average and 26 D to B corrections
added 123.23 µs. Concurrent needed 813 corrections.

## Timing and safety checks

Job 43471 completed in nine seconds. The separate globaltimer
diagnostic recorded 500 replays on 250 batches. The probe overlapped
at least one worker prefix for 97.17% of its marked duration in
Concurrent and 96.45% in Lagged. The instrumented probe durations
were 45.20 and 51.94 µs respectively. These intervals include
contention and marker effects. They do not measure net savings.

All seven arms passed CPU/PTX comparisons on separate audit replays
of all batches. The 30 full-window checks reproduced the same
357 original and seven new rollbacks, including both forced correction
directions and both correct predictions. The suffix and state were
bit-exact against Fixed16, excluding the already delivered forecast.
Repeated controls do not increase the number of distinct events.
