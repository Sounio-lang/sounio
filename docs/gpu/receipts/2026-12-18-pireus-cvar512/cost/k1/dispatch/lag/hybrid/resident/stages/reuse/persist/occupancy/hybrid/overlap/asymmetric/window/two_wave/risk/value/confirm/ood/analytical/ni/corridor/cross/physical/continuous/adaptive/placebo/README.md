# L4 synchronization placebo · Slurm 47527

The fixed Flow placebo saved **266.05 µs [228.08, 302.29]** on the
167 new B → D cases where the frozen predictor selected Flow. That
covers the historical 250.83 µs contrast from job 47330. Online saved
269.54 µs [231.65, 306.08] against fixed Flow in this job. The ratio
of point estimates is 98.7%. The placebo performs the real prediction,
waits and reads back four bytes, then ignores the result. Its effect
combines these operations. This design cannot separate the wait alone.

![Paired Flow launch contrasts and diagnostic replays](placebo.png)

## Primary factorial

These 167 batches came from 64 sequence IDs. Every cell ran Flow.
The estimated effect of enabling the predictor and wait, averaged
over the fixed and adaptive rows, was −245.15 µs [−276.07, −211.63].
Interaction was +41.80 µs [−1.02, 89.51].

| Dispatch | No predictor launch | Predictor plus wait | Paired difference, µs |
|---|---:|---:|---:|
| Fixed Flow | 1376.14 | 1110.10 | −266.05 [−302.29, −228.08] |
| Adaptive choosing Flow | 1330.85 | 1106.60 | −224.25 [−264.03, −180.86] |

Online was 3.50 µs faster than placebo [1.65, 5.81]. Replay was
45.29 µs faster than fixed Flow [2.71, 93.00]. Those residuals
remain even when the worker agrees. They limit attribution to a
single mechanism. The repeated Williams design balances arm positions
and adjacent arms, but does not hold the entire launch history fixed.

## Diagnostic timing

GPU globaltimer times in µs relative to the first active worker block.
Negative start means the probe began first. Values average per-batch
medians of three separate diagnostic runs. Cancellation times omit
replays with no event. The release marker immediately precedes the store.

| Arm | Probe start | Release | First cancellation | Last cancellation | Blocks cancelled |
|---|---:|---:|---:|---:|---:|
| Flow | 229.41 | 288.22 | 253.29 | 305.56 | 263.90 |
| Flow placebo | −4.75 | 40.98 | 46.43 | 128.52 | 464.00 |
| Online | −4.71 | 41.01 | 46.46 | 128.78 | 464.00 |

Release moved earlier by 247.23 µs [206.65, 286.11]. For Flow,
48/501 replays had zero cancellations and 269/501 cancelled all 464.
Both synchronized Flow arms cancelled all 464 in 501/501. The baseline
first cancellation and release summaries have different denominators.
Profiled mean totals differed from primary timings (1248.75 versus
1376.14 for Flow and 980.11 versus 1110.10 for placebo). The profiled
contrast was −268.64 µs [−315.08, −220.13]. Timestamps support earlier
probe scheduling as a mechanism, without establishing an exact additive
breakdown of the primary effect.

## All eligible batches

| Arm | Latency µs | M decisions/s |
|---|---:|---:|
| Flow | 962.61 | 68.08 |
| Flow placebo | 912.62 | 71.81 |
| W232 | 961.83 | 68.14 |
| W232 placebo | 979.32 | 66.92 |
| Adaptive replay | 949.44 | 69.03 |
| Adaptive online | 946.43 | 69.25 |

The Flow placebo interval itself averaged 19.80 µs. Including that cost,
it added 22.07 µs [20.88, 23.21] on 1497 B → B batches and saved
262.75 µs [240.52, 285.15] on all 507 B → D batches. It beat Online
by 33.81 µs [29.71, 37.68] overall and 29.04 µs [23.98, 34.06] on
565 ramp batches. W232 placebo added 17.48 µs [16.01, 18.98] overall.

## Scope and checks

The frozen design e9759f7918 used 13,585 new cases disjoint from the
two training panels and the prior holdout. There were 2004 selected
batches from 133 of 192 sequence templates, out of 22016 batches.
Throughput is conditional on prior Value-only interventions. Intervals
are marginal paired 95% bootstraps with 20000 whole-sequence draws
stratified by family. The six arms share the original worker binaries.

Job 47492 stopped with CUDA 715 during instrumentation and contributed
no observations. Commit d897913a52 kept the entry timestamp but moved
its write past the first barrier and preserved predicated exits.
Job 47527 restarted all four blocks. It passed 12024 separate prefix
audits and 9126 diagnostic profiles. The full 250-step checks reproduced
357 historical and 223 new rollbacks bit for bit across all arms and
natural and forced routes. Diagnostic timing runs check timestamps
and route separately from the uninstrumented state audits.
A clean rebuild matched build.sha.

[Effects and CIs](effects.csv) · [Stage estimates](stages.csv) ·
[Raw timestamp summaries](stamps.csv) · [Batches](observations.csv) ·
[Job log](job.log) · [Hashes](logs.sha) · [Seed list](seeds.csv)

[Protocol](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/README.md)
