# Physical CUDA Graph crossover on L4 · job 52530

W0 led after balancing the slots. Value lost 0.253 M decisions/s
[−0.338, −0.165] and added 2.324 µs [1.502, 3.126] per batch versus W0.
The small apparent advantage in [52416](../README.md) did not persist.
Retain W0 as the performance reference and keep production unchanged.

![Prior-D control and Value swap](slots.png)

## Negative control on 10,761 prior-D events

Slot 1 minus slot 0 in graph µs was −3.040 [−3.980, −2.106] at all W0,
−2.427 [−3.231, −1.615] at all W232 and −2.733 [−3.392, −2.061] pooled.
The earlier −2.654 µs falls inside each interval. Across all three slots,
W232 minus W0 on those same events was −0.780 [−1.583, 0.116].
The result supports a slot effect of the observed magnitude. Graph
identity and the associated history address stayed together. The
experiment cannot distinguish their contributions.

## Throughput and sensitivity

| Policy | Wall M/s [95% CI] | Wall µs/batch |
|---|---:|---:|
| W0 | 84.679 [83.232, 86.187] | 773.933 |
| Value | 84.426 [82.961, 85.941] | 776.257 |
| W232 | 84.115 [82.673, 85.622] | 779.122 |

An exploratory swap using mean wall times in slots 0 and 2 gave
Value minus W0 of −0.649 µs [−1.623, 0.339] in the original assignment
and +5.983 [4.886, 7.102] reversed. The half-sum is +2.667 [1.857,
3.469], the average policy difference across the two slots. Within
slots 0, 1 and 2 the mean differences were +2.402, +2.549 and +2.932 µs.
The primary estimate above takes the median of all six balanced
uninstrumented sequence times before pooling. All arms charge prediction.

In the separate CUDA event pass Value minus W0 was +2.778 µs
[2.090, 3.486] across all batches. W232 minus W0 on the selected
B → D events was +61.212 µs [59.819, 62.553] versus −3.789 µs
[−4.933, −2.704] on selected B → B. See [event contrasts](events.csv).

## Validation

One L4 allocation completed 13,824 chain timings and 792,576 individual
graph intervals. All 192 sequences passed schedule checks. The [protocol](protocol.md)
uses 50,000 paired resamples of sequences within six families. Intervals
are marginal and exclude between-job variation. The [52355 data](../../README.md)
and all cubins matched the frozen manifests. Each of the 22,016 input
snapshots passed CPU checks of the 17 state words, defined outputs and
traces, route, actual width, warp counts and next policy state on each
slot with all policies. Five undefined full-window fields remain outside
the prefix contract. Both 250-step cohorts passed natural and forced
routes with 357 and 232 bit-exact rollback cases. No production code changed.

[Throughput](rates.csv) · [Slot swap](value_swap.csv) · [GPU log](job.log.gz) ·
[Telemetry](job.sensors.gz) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/counter/slots/README.md)
