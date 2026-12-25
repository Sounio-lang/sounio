# Mirrored native W0 crossover on NVIDIA L4

The shadow Value kernel added **1.118 µs per batch [0.728, 1.527]**
in a paired comparison at the same capture index. Removing it improved
throughput by **0.144% [0.093, 0.197]**. Native W0 reached 84.189 M/s
[83.492, 84.890] and W0 with shadow Value reached 84.068 M/s
[83.382, 84.758]. Device time gave +1.118 µs [0.728, 1.527].

| Job | Frozen panel | B minus A, µs | BBBB minus AAAA, µs |
|---|---|---:|---:|
| 54506 | 52937 | 1.096 | 0.947 |
| 54524 | 52964 | 1.780 | 1.089 |
| 54527 | 52977 | 1.234 | 0.716 |
| 54533 | 52983 | 0.580 | 0.730 |
| 54536 | 52996 | 0.900 | 1.086 |

## Separating positions and prediction

A uses six W0 kernels. B adds the original Value kernel with its own
history. Width stays zero. Within ABBA the B minus A contrast was
+0.943 µs [0.430, 1.426]. Within BAAB it was +1.293 µs [0.886, 1.760].
Their half-sum compares B against A at identical capture indices. The
homogeneous control estimate was +0.913 µs [0.651, 1.183]. The difference
between the two estimates was +0.204 µs [−0.223, 0.630].

| Contrast | µs per batch | Pointwise paired 95% interval |
|---|---:|---:|
| Inner (1, 2) minus outer (0, 3), mixed | −0.175 | [−0.423, 0.072] |
| Same, AAAA | +0.008 | [−0.332, 0.336] |
| Same, BBBB | +0.436 | [0.083, 0.791] |
| Inner minus outer predictor cost, mixed | −0.117 | [−0.613, 0.369] |
| Inner minus outer predictor cost, controls | +0.427 | [−0.053, 0.927] |

The BBBB contrast alone cannot establish a predictor-by-position
interaction. Neither interaction interval excludes zero. These are
capture indices. The experiment did not measure physical addresses.

The sign differs from the [earlier ABBA-only run](../README.md).
This experiment also recreated the quartet for every sequence and
layout and averaged two reversed passes per slot. The earlier run kept
handles across sequences and used medians. The sign change cannot
be attributed solely to slot placement. Prefer the mirrored estimate
for this replay protocol. This measures the incremental cost of keeping
the kernel in the graph with its actions disabled.

## Verification and scope

All five allocations passed on one L4. The worker checked the original
CPU snapshots, lane maps and kernel manifests. The separate two-path
audit checked all 110,080 batches and six shadow history fields with
16,924 nonzero recommendations. Every timed handle also passed a full
untimed warmup comparison and timed endpoint checks. The same defined
state words, outputs and traces as the [frozen W0](../../README.md)
matched CPU bit for bit. Every layout passed 250-step natural and forced
B/D rollback checks on 1,150 fresh cases across panels and the same 357
reference cases per panel. The 30,720 timed sequence replays total
230,854,492,160 lane decisions.

The [protocol](protocol.md) uses 50,000 paired hierarchical draws across
five synthetic job-panel pairs and sequences within six families. Sharing
template indices gave [0.684, 1.569] µs and resampling jobs alone gave
[0.786, 1.494] µs for the mixed predictor cost. The first two allocations
requested 16 GiB host memory and the remaining three requested 12 GiB.
The binary and input protocol were unchanged.

[Rates](rates.csv) · [All intervals](intervals.csv) · [Layouts by slot](slots.csv) ·
[Slurm](accounting.txt) · [Log checksums](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/paired/mirror/README.md)
