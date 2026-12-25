# W0 StartD cancellation and persistent B factorial on L4

Combining both changes increased wall throughput by **1.401%**
[1.257, 1.543] versus the concurrent W0 reference. It led in all five
jobs. The paired gain was 1.170 M decisions/s [1.052, 1.286].
Production dispatch and the frozen reference remain unchanged.

| Arm | StartD | Persistent B | B to B µs | D to B µs | D to D µs | Wall M/s [95% interval] |
|---|---|---|---:|---:|---:|---:|
| A | Original | Original | 783.57 | 935.06 | 699.33 | 83.509 [82.849, 84.179] |
| B | Early | Original | 783.18 | 828.65 | 712.36 | 84.371 [83.725, 85.022] |
| C | Original | Fused | 777.96 | 928.58 | 698.25 | 83.878 [83.215, 84.545] |
| D | Early | Fused | 778.17 | 823.18 | 711.20 | 84.679 [84.035, 85.325] |

## Paired effects

Positive entries are savings in graph microseconds per batch.

| Natural transitions | Count | Early cancellation | Fused admission | Combined vs A |
|---|---:|---:|---:|---:|
| B to B | 43,956 | 0.09 [−0.39, 0.57] | 5.30 [4.68, 5.88] | 5.39 [4.68, 6.10] |
| D to B | 11,201 | 105.91 [104.66, 107.04] | 5.98 [5.27, 6.71] | 111.89 [110.72, 113.14] |
| D to D | 42,516 | −12.99 [−13.57, −12.41] | 1.12 [0.59, 1.61] | −11.87 [−12.68, −11.06] |
| B to D | 11,447 | 1.17 [0.52, 1.81] | 1.10 [0.47, 1.75] | 2.27 [1.48, 3.12] |

Main effects average over the other factor. Interaction intervals include
zero for B to B, D to B and throughput. The throughput interaction was
−0.061 M/s [−0.166, 0.047]. The D to D penalty limits generalization to
workloads with long D runs. Uninstrumented chain time fell from 784.779
to 773.932 µs, a paired saving of 10.846 µs [9.713, 11.962].

## Implementation and validation

StartD checks for a published B at entry and after samples 4 and 8,
keeping the original sample 16 check. The persistent worker combines tile
assignment and cancellation before publishing a shared tile number,
reducing admission barriers from four to two. Both first B and Retry B
use this worker. A preliminary controller hoist increased static spills
and was dropped before L4 runs. The 16-step B worker kept 128 registers
and eight resident blocks per SM at 64 threads. The assembler reported
384/388 bytes of spill stores/loads versus 396/416 originally.

Jobs 55432, 55435, 55439, 55444 and 55447 passed on one NVIDIA L4.
Every arm passed the defined CPU/PTX state, output, trace, probe and
route checks over 110,080 frozen batches, subject to the same undefined
prefix exclusions as [native W0](../../README.md). The 250-step controls
passed bit-exact rollback under natural and both forced routes for 1,150
panel cases and the same 357 reference cases per panel. The original
cubins matched frozen hashes. The candidates were built from the pinned
PTX sources with the same transformations for the long controls.

The [protocol](protocol.md) uses 50,000 paired hierarchical draws across
five job-panel pairs and sequences within six families. Intervals are
pointwise. Two profiled passes measure graph time excluding map copy.
Two uninstrumented passes include the map, reset, graph and sequence
fence. Inputs are synthetic snapshots. There are no internal stage
markers in these runs, so the changes estimate effects on whole graphs.

[Rates](rates.csv) · [Effects](effects.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/README.md)
