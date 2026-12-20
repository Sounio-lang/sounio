# Cancellable B speculation on NVIDIA L4

[Replay instructions](../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/README.md) · [Parent](../README.md) ·
[Panels](windowpanel.csv) · [Protocol](protocol.sha) · [Primary log](window.log) ·
[Primary medians](batches.csv) · [Primary summary](summary.csv) ·
[Immediate log](immediate/window.log) · [Immediate medians](immediate/batches.csv) ·
[Immediate summary](immediate/summary.csv).

## Matched synthetic workload

Commit a45e090836 froze the primary protocol before jobs 43519–43522
generated panels 1940–1955. There were 698 distinct crossings including
20 eligible cases. Their seed IDs were disjoint from the five parent
cohorts. The 65,536 lanes per batch reuse these cases by design.
The batch counts measure synthetic load, not independent observations.

All online arms use the current four-warp probe. Lagged starts work
according to the previous GPU decision. Limited starts only 58 CTAs on
a B prediction and continues after confirmation. The four new kernels
launch all 464 CTAs with independent pending-ticket and tile counters.
Serial waits for the current decision. Standalone B and D provide the
per-batch oracle. State restore and readback are outside the event
interval. Timings include dispatch, synchronization and correction.
Each arm has two warmups, nine timed replays and one separate audit
per batch. Rates use total decisions divided by summed batch medians.

The main experiment (43523) uses up to 128 poll iterations. After
observing slow B hits early in that job, we added a sensitivity run
(43525) that immediately retires excess CTAs after one final acquire.
Both have a post-join recovery path. Only the eight window cubins
changed, including both horizons. Removing the loop also changed
compiler allocation. For the 16-step W58 kernel the reported stack
frame changed from 416 to 352 bytes. Compare each window to the controls
within its own job. The second job reuses the same seeds and is exploratory.

![Window sweep](windows.png)

## Reading the measurements

Transition columns are mean excess µs over Serial on the same hint and
confirmed path. The initial B hint of each schedule is included.
Total ramp regret subtracts the faster standalone kernel per batch
from elapsed online time and includes dispatch. Selection regret
uses only the cost of the confirmed path. All times are µs per batch.

| Job | Arm | M decisions/s | B → D | B → B | Ramp regret |
|---|---|---:|---:|---:|---:|
| 43523 | Serial | 98.30 | 0.00 | 0.00 | 68.04 |
| 43523 | Lagged | 100.54 | 390.43 | -21.39 | 97.54 |
| 43523 | Limited | 93.50 | 60.19 | 77.99 | 109.69 |
| 43523 | W32 | 38.91 | 105.97 | 1854.80 | 825.47 |
| 43523 | W58 | 55.86 | 99.34 | 931.49 | 563.69 |
| 43523 | W116 | 70.70 | 119.20 | 485.31 | 291.65 |
| 43523 | W232 | 90.34 | 131.80 | 121.06 | 144.58 |
| 43525 | Serial | 101.15 | 0.00 | 0.00 | 68.59 |
| 43525 | Lagged | 102.99 | 356.36 | -14.18 | 82.51 |
| 43525 | Limited | 96.48 | 56.13 | 72.84 | 105.23 |
| 43525 | W32 | 25.34 | 69.53 | 3519.19 | 1708.06 |
| 43525 | W58 | 40.07 | 81.44 | 1801.15 | 927.33 |
| 43525 | W116 | 65.01 | 83.47 | 667.36 | 395.77 |
| 43525 | W232 | 90.05 | 95.75 | 160.27 | 153.67 |

The four windows cut the cost of an incorrect B hint relative to Lagged,
but even W232 lost more on the 1,036 B hits than it recovered on the
38 B misses. Limited had lower B miss cost than every new window.
Excluding the twelve initial hints leaves 26 B → D transitions.
For Lagged, Limited, W32, W58, W116 and W232, respectively, excess times
were 401.88, 58.02, 103.80, 99.10, 115.42 and 132.77 µs in 43523 and
314.69, 50.07, 67.68, 78.66, 80.48 and 92.08 µs in 43525.

In all 144 ramp batches the same path was confirmed across policies.
Mean selection regret was 22.07 µs in 43523 and 22.19 µs in 43525.
Total regret rose for every new window relative to Lagged in both jobs.

All B → D audits issued exactly W tiles. In the B → B audits, at least
one CTA retired early in 537, 940, 965 and 761 batches in ascending
window order in 43523, and in all 1,036 for every window in 43525.
Surviving CTAs can keep draining the queue before the recovery kernel
runs. This is consistent with underutilization at small W. The audits
do not identify the timing of publication or prove the cause of stalls.

## Correctness

Both jobs passed 1,872 paired 16-step audits per arm with all 17 state
words, decision fields, trace and risk counters checked against CPU.
Each also passed 70 full 250-step controls covering both cohorts and
forced routes, including 357 original and 12 new rollback cases.
Rollback compares restored state and the Fixed16 suffix bit for bit.
The prediction already emitted at observation 16 remains charged.
These checks use separate poisoned-buffer replays, not every timed launch.
