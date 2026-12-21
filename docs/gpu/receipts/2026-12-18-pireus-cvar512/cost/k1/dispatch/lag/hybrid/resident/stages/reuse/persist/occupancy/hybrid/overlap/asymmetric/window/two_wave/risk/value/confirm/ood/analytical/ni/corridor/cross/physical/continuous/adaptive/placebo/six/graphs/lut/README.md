# GP2 probe factorial · NVIDIA L4 job 49138

Warp reduction alone gave the earliest measured publication, 38.86 µs
[38.52, 39.17]. It advanced publication by 0.679 µs [0.481, 0.897]
versus the concurrent GP2 original. The original also cleared 41 µs
in this job. Differences from the prior job are not treatment effects.

![LUT and warp effects](lut.png)

| GP2 probe | B → D release µs | Extra B → B µs vs D0 | M decisions/s | Full cancellations |
|---|---:|---:|---:|---:|
| Original | 39.54 [39.23, 39.81] | −1.77 [−2.83, −0.73] | 72.562 | 1521/1521 |
| LUT | 40.93 [40.59, 41.24] | −1.23 [−2.30, −0.21] | 72.534 | 1521/1521 |
| Warp | 38.86 [38.52, 39.17] | −2.19 [−3.23, −1.11] | 72.598 | 1521/1521 |
| Both | 39.19 [38.88, 39.44] | −1.89 [−3.01, −0.85] | 72.582 | 1521/1521 |

All four cells met the mean release target and the upper cost bound
of 5 µs. Only LUT alone had an upper release endpoint above 41 µs.
Each complete replay cancelled all 464 CTAs. These counts apply to
the diagnostic launches. Throughput is measured separately without
timestamp instructions. Warp beat direct priority −5 by 2.051 M/s
[1.747, 2.347]. Its difference from GP2 was +0.036 M/s [−0.038, 0.104].
There is no clear evidence of a throughput improvement over GP2.

## Factorial effects

Averaging across the other factor, the LUT delayed release by 0.856 µs
[0.648, 1.072] and warp reduction advanced it by 1.208 µs [1.042, 1.384].
Interaction was −1.059 µs [−1.496, −0.644]. Adding the LUT delayed
release by 1.386 µs [1.052, 1.752] with atomics and by 0.326 µs
[0.092, 0.577] with warp reduction. The timings establish the direction
of these contrasts on this panel. They do not identify the hardware
cause of the LUT cost. No primary throughput factorial interval excluded
zero. Publication is the pre-store timestamp relative to the earliest
worker entry. For Warp, the probe began 6.22 µs before that entry
and ran for 45.10 µs on average. Medians are computed per metric.

## Eligibility, equivalence and rollback

Frozen at 255e5b359e. All four blocks passed. The 13729 new cases were
disjoint from six historical seed lists. The 192 original templates
produced 22016 batches. The prior Value-only rule selected 1935 in
134 sequence IDs, with 1428 B → B, 507 B → D and 554 ramp cases.
Intervals are marginal paired 95% bootstrap intervals with 20000 draws
of whole sequences stratified by family. There were twelve timed
rotations per arm, two warmups and three diagnostic repeats per D case.

The 645-entry byte table matched the CPU route, preserving first-minimum
tie breaking at all seven tied cells. On the L4 the synthetic preflight
covered 1185921 ordered four-warp count tuples and 315 reachable pairs.
Both PTX routing fragments and the CPU agreed. This test uses prefix
masks for each count and does not enumerate every lane mask. The actual
probe also matched CPU counts, votes, hits and routes in the state audits.

All six arms passed 11610 separate prefix audits in total. Full 250-step
controls reproduced the common 357 and fresh 221 rollbacks bit for bit
on natural and both forced routes. The 9126 diagnostic replays are
separate from the uninstrumented state checks. A clean rebuild matched
all frozen build digests. Primary probes used 168 registers without LUT
and 164 with LUT, all with zero spill bytes. Diagnostic probes retained
the prior 128-register limit with 132 spill load and 132 spill store
bytes. Warp adds 16 shared bytes.

[Screen](screen.csv) · [Paired effects](effects.csv) · [Factorial](factorial.csv) ·
[Route table](routes.csv) · [CPU check](validation.txt) · [Assembly](assembly.txt) ·
[Stages](stages.csv) · [Counts](cancellations.csv) · [Batches](observations.csv) ·
[Job](job.log) · [Raw hashes](logs.sha)

[Protocol](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/README.md)
