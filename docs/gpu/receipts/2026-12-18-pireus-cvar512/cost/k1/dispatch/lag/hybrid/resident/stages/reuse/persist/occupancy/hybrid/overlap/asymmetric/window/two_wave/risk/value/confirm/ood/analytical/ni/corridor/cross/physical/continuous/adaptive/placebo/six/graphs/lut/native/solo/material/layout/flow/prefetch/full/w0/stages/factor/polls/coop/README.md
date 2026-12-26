# Cooperative StartD entry on L4

W saved **1.00 µs [0.34, 1.64]** versus G on steady D. It recovered
15.23% [5.38, 23.56] of the concurrent G penalty of 6.58 µs, leaving
5.58 µs [4.96, 6.23] versus C. The previous 6.20 µs came from separate
jobs. W retained 99.87% [99.10, 100.71] of G's transition savings.
These data leave both exact equivalence on transitions and a throughput
advantage over G unresolved. Production dispatch remains unchanged.

| Arm | Entry check | Threads | D to D µs | D to B µs | Wall M decisions/s [95% CI] |
|---|---|---:|---:|---:|---:|
| C | None | 32 | 691.96 | 920.14 | 84.621 [83.966, 85.279] |
| E | Per thread, check again at 16 | 32 | 699.69 | 813.66 | 85.579 [84.934, 86.225] |
| G | Per thread, adaptive | 32 | 698.54 | 814.34 | 85.622 [84.981, 86.267] |
| W | Warp shuffle | 32 | 697.54 | 814.47 | 85.677 [85.032, 86.327] |
| X | Warp shuffle | 64 | 697.89 | 822.74 | 85.566 [84.926, 86.211] |
| T | Shared word and barrier | 64 | 699.80 | 823.29 | 85.523 [84.885, 86.168] |

## Paired contrasts

Positive time values are savings for the first arm.

| Pair | D to D saved µs | D to B saved µs | Wall gain M/s |
|---|---:|---:|---:|
| W vs G | 1.00 [0.34, 1.64] | −0.13 [−0.96, 0.75] | 0.056 [−0.010, 0.121] |
| W vs E | 2.15 [1.56, 2.80] | −0.82 [−1.69, 0.06] | 0.098 [0.028, 0.167] |
| X vs W | −0.36 [−1.05, 0.35] | −8.27 [−9.42, −7.09] | −0.111 [−0.176, −0.048] |
| T vs X | −1.91 [−2.68, −1.17] | −0.55 [−1.40, 0.36] | −0.043 [−0.142, 0.051] |

Most of T's transition penalty versus W also appears with warp sharing
at 64 threads. At that width sharing one read across both warps costs
1.91 µs on steady D. These effects include scheduling and code generation.
All three candidates retain G's adaptive checks after entry. All six new
kernels use 164 registers and zero spills. T uses four shared bytes and
one barrier. Only StartD changes geometry.

## Validation

Jobs 56231, 56234, 56238, 56241 and 56260 passed on one L4. Each arm
passed defined CPU/PTX state, output, trace and routing checks on 110,080
synthetic batches including 42,516 D to D and 11,201 D to B. The five
undefined prefix diagnostics remain excluded as in [W0](../../../../README.md).
All passed bit-exact 250-step rollback under natural and forced B and D
routing for 1,150 panel cases plus the same 357 reference cases per job.

The [protocol](protocol.md) uses two reversed profile passes for graph
latency excluding map copy and two plain passes for throughput including
map, reset, graph and sequence fence. Uploads and validation are outside
timing. Pointwise paired intervals use 50,000 hierarchical bootstrap
draws over five job-panel pairs and sequences within six families. Job
and panel effects vary together. The 192 templates recur across jobs.

[Rates](rates.csv) · [Contrasts](contrasts.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/README.md)
