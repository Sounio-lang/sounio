# Distance versus Value-W232 · L4 crossover 44733

The protocol changed the relative performance of the two policies.
Across panels, ten arms reduced Distance's ramp disadvantage by
3.972 µs per batch [1.395, 6.557]. The absolute regret of both policies
increased. The seed panel and interaction intervals include zero.

[Protocol frozen at 2b6883c4c1](../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/design.md) · [Reproduce](../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/README.md) ·
[Estimates](estimates.csv) · [Sequence sums](sequences.csv) ·
[Job](job.log) · [Block digests](logs.sha) · [Binary digests](tested.sha)

All four cells were measured again. The historical jobs supply fixtures,
sequence assignments and audit references only. Positive ramp excess
means Distance took longer. Positive relative throughput favors Distance.

| Cell | Panel | Arms | Value M/s | Distance M/s | Relative throughput | Ramp excess µs [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| A | 44277 | 4 | 93.217 | 93.035 | −0.194% | 5.966 [2.908, 9.086] |
| B | 44277 | 10 | 82.061 | 82.316 | +0.311% | 1.525 [−1.445, 4.599] |
| C | 44507 | 4 | 93.451 | 93.269 | −0.194% | 4.327 [1.225, 7.409] |
| D | 44507 | 10 | 82.170 | 82.355 | +0.224% | 0.824 [−2.366, 4.016] |

![Paired panel, protocol and interaction effects](effects.png)

| Contrast | Ramp excess µs [95% CI] | Relative throughput, percentage points [95% CI] |
|---|---:|---:|
| Panel 44507 − 44277 | −1.170 [−4.586, 2.193] | −0.043 [−0.260, 0.183] |
| Protocol 10 − 4 | −3.972 [−6.557, −1.395] | +0.462 [0.292, 0.636] |
| Interaction (D−C)−(B−A) | +0.939 [−3.882, 5.834] | −0.087 [−0.392, 0.210] |

The protocol contrasts were −4.442 µs for 44277 and −3.503 µs for
44507. The diagonal D−A was −5.142 [−9.593, −0.765], equal to the
sum of the two marginal effects. The older jobs had a larger diagonal
shift of −9.158 µs. This run cannot fully account for that shift.

The ten-arm layout cost Value 11.218 M decisions/s and Distance
10.817 M decisions/s. In an exploratory breakdown, unequal actions
contributed −3.551 µs [−4.919, −2.126] to the protocol contrast.
Value-only interventions followed by B→B accounted for −2.648 µs
[−2.858, −2.443] of that change. Contributions divide by all ramp
batches. The policies took exactly the same actions across protocols
within a panel. Their measured costs changed.

Job 44733 ran for 03:35:01. All 16 compressed block logs were verified
against the worker digests. Each cell contained 192 sequences with
22,016 batches including 4,800 ramp batches. All 2,464 full-length
controls passed with bit-exact rollback (357 legacy cases, 216 on
44277 and 246 on 44507, repeated across blocks). GPU state, trace
and decision checks passed. Both protocols reproduced the historical
probe counts, assignments, routes and widths for the shared arms.

Intervals use 20,000 paired bootstrap draws of complete sequences
stratified by family. They are conditional on these templates, panels
and GPU execution. This is one balanced crossover, with no independent
estimate of run-to-run variance. Arm count, rotations and replay workload
changed together. No new noninferiority test was specified.
