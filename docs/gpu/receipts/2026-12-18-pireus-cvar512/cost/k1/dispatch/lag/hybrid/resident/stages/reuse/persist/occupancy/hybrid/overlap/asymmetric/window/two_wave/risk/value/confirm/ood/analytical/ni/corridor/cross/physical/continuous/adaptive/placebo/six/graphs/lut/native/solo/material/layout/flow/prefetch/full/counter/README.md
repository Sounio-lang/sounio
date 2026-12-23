# Matched GP2 width counterfactual on L4 · 52416

Keep RP and the paired harness. Defer any change to production policy.
On the 1,032 B → D interventions, forcing W232 instead of W0 on the
same batches cost **58.25 µs [57.00, 59.73]**. Most of the historical
342.88 µs gap reflects which batches received the intervention.

## Additive decomposition

The 52355 observed gap was 342.876891 µs. The new Value replay gave
337.88 µs [312.12, 364.02], a change of −5.00 µs [−30.75, 21.14]
relative to that fixed historical estimate. All terms below come from
the new replay. S denotes the 1,032 selected B → D events, U the other
1,241. Intervals are marginal paired sequence bootstraps.

| Contrast | Graph µs [95% interval] |
|---|---:|
| W232(S) − W0(S) | +58.25 [57.00, 59.73] |
| W0(S) − W0(U) | +278.20 [252.51, 304.22] |
| Value(S) − W232(S) + W0(U) − Value(U) | +1.42 [−0.32, 3.09] |

The paired W232 cost was 56.68 µs on U and 57.40 µs [56.54, 58.29]
on all 2,273 B → D events. The selected versus unselected difference
in action cost was 1.57 µs [−0.01, 3.33]. On the 2,297 selected B → B
events W232 saved 6.34 µs [5.55, 7.13].

## Throughput and decision

| Arm | Wall M decisions/s [95% interval] | Wall µs/batch |
|---|---:|---:|
| W0 | 84.570 [83.127, 86.062] | 774.93 |
| W232 | 84.350 [82.898, 85.860] | 776.95 |
| Value | 84.677 [83.210, 86.191] | 773.95 |

Value gained 0.106 M/s [0.021, 0.190] over W0 on wall timing. All arms
also computed the predictor and had one extra width copy. In the separate
graph event pass Value minus W0 was −0.23 µs [−1.06, 0.57]. Reconstructing
only the 3,329 natural interventions using the two fixed arms adds 2.07 µs
[1.73, 2.44] per total batch. This exploratory calculation combines
+2.73 from B → D with −0.66 from B → B. It does not estimate wall time.

On 10,761 prior-D events, the first B worker bypasses the width. The
W232 minus W0 contrast was still −2.65 µs [−3.26, −2.02]. This negative
control flags timing differences on the scale of the small global gain.
Do not use it as a universal correction. A physical graph-slot crossover
with identical-action controls would help resolve those effects.

## Integrity and scope

The [protocol](protocol.md) uses the exact [52355 fixtures](../README.md),
private history clones and immutable input snapshots. All six permutations
ran per sequence in both timing blocks. A separate audit compared all
three arms on every input against the CPU, including 17 state words,
defined outputs and traces, four warp counts, prior and current routes,
actual width and all six next-history fields. The shared Flow250 controls
reproduced 357 legacy and 232 fresh rollback cases on natural and both
forced routes in each arm. The original five undefined long-window
fields remain outside the prefix comparison. Warmups and timed endpoints
passed. Worker cubins are unchanged.

The first attempt (52403) exhausted its 9 GiB host allocation. Job 52416
reused an elapsed-time cell and CUDA symbol after stream synchronization
and reserved 24 GiB. Only 52416 contributed results. Same-path recompilation
reproduced the measured ELF. The intervals cover sequence variation on
one job. They do not quantify between-job uncertainty.

[Decomposition](decomposition.csv) · [Transitions](transitions.csv) ·
[Rates](rates.csv) · [Diagnostic](diagnostic.csv) · [Log](job.log.gz) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/counter/README.md)
