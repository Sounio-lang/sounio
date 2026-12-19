# Persistent H16K1 dispatch on NVIDIA L4

[Implementation and protocol](../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/README.md) at c4a4ed45b7 ·
[Previous checkpoint run](../README.md) · [Calibration](calibration.csv) ·
[Frozen hashes](frozen.sha) · [Held-out seeds](seeds.csv) ·
[Assembly](assembly.txt) · [Summary](summary.csv) · [Paired timings](batches.csv) ·
[Fit log](fit.log) · [Test log](test.log).

## Scope

Each of 58 persistent CTAs takes tiles from an atomic work counter
until all 256 tiles complete. The common prefix lives in the owner
thread's registers. The block exchanges risk inputs and a result in
shared memory only for compacted work. Both sm_89 kernels use 224
registers per thread, 26,628 shared bytes per block and zero spills.
The CUDA occupancy query gave one active 256-thread block per SM.
There is no whole-grid barrier or global prefix checkpoint.

The policy chooses direct B or packed D independently per tile.
The threshold is the minimum number of risk warps saved by packing.
Job 43308 swept 0 through 8 on 250 batches of the original 688
crossings. Threshold 6 minimized mean batch latency at 784.32 µs.
The next two thresholds by score were 4 and 5 at 786.14 and
786.16 µs. This small gap does not establish a unique optimum.

The frozen executable, cubins and threshold were used for job 43310.
CPU jobs 43304, 43303, 43306 and 43302 generated panels 1810–1825.
The 673 synthetic crossings contain 17 eligible cases and share
zero seed IDs with the development set. The 1,872 repeated batches
of 65,536 lanes vary density and grouping. They do not represent
independent new crossings. Timing uses nine CUDA event trials per
batch after two warmups, in rotating order. The 144 ramp batches
cover the four steps of each gradual change.

![Calibration and held-out latency](persist.png)

## Results

Both Slurm jobs exited 0 in 44 and 247 seconds respectively.

| Arm | M decisions/s | Mean µs | Ramp µs | Ramp excess µs vs original fixed oracle |
|---|---:|---:|---:|---:|
| Original B | 89.66 | 730.90 | 742.62 | 67.14 |
| Original D | 96.75 | 677.41 | 731.51 | 56.03 |
| Fused | 99.28 | 660.10 | 719.06 | 43.59 |
| RegB | 82.98 | 789.81 | 816.81 | 141.34 |
| RegD | 82.44 | 794.93 | 810.60 | 135.13 |
| Reg | 84.02 | 780.00 | 809.18 | 133.71 |

Reg packed 21.38% of tiles overall and 9.22% on ramps. It saved
9.81 µs against RegB and 14.93 µs against RegD on average. Its mixed
decision beat the per-batch minimum of the two uniform persistent
medians by 5.67 µs overall but exceeded it by 12.19 µs on ramps.
Fused selection alone lost 7.19 µs on ramps against the original
B/D pair. A per-tile selection oracle was not timed. The last column
uses the same original per-batch reference for all arms and includes
dispatch and execution.

Reg won 80 of 1,872 comparisons against Fused, including 11 of 144
ramps. Throughput fell 15.37% overall. Low residency, synchronization
and the shared-memory exchange are candidate explanations. No
individual cause is isolated. Retain Fused as the baseline.

All six held-out arms matched the CPU on the audit pass of every
batch. The original and held-out full-window controls reproduced
357 of 357 and 10 of 10 rollbacks respectively. The already delivered
forecast is excluded from equality against Fixed16. The calibrated
route chose direct on all 256 tiles in the held-out rollback control.
Forced RegD separately exercised the packed path on that cohort.
