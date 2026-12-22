# Four D layouts on NVIDIA L4 · job 50338

The original indirect layout was fastest. At 66.740 M decisions/s
[66.328, 67.243] it reached 92.15% of the historical 72.427 M/s fixture
rate. The remaining 5.688 M/s difference is descriptive. The fixture
excluded materialization and ran separately. No alternative recovered
additional throughput relative to the concurrent original.

| Input layout | GPU µs | Wall µs | Wall M/s | Δ wall µs vs original | Δ M/s vs original |
|---|---:|---:|---:|---:|---:|
| Original, 3272 B | 981.28 | 981.97 | 66.740 | — | — |
| Compact, 640 B | 983.37 | 984.05 | 66.598 | +2.09 [1.08, 3.08] | −0.142 [−0.208, −0.073] |
| SoA state | 990.06 | 990.76 | 66.147 | +8.79 [7.52, 9.95] | −0.592 [−0.667, −0.510] |
| SoA with warp grouping | 996.15 | 996.84 | 65.744 | +14.88 [13.89, 15.88] | −0.996 [−1.070, −0.926] |

Times are per 65536-lane batch. The 1935 conditional snapshots match
the [resident panel](../../README.md), including 1428 B → B and 507 B → D
cases in 134 of 192 sequences. Twelve balanced rounds per sequence
produced 6432 chain timings. Marginal 95% intervals use 20000 paired
whole-sequence bootstrap draws stratified by family. Every throughput
estimate includes map preparation and the stream fence per sequence.
The one-time bank conversions (365 µs compact, 314 µs columnar) are
excluded. Both conversions were timed once.

## Grouping and integrity

Grouping added 6.08 µs [4.98, 7.35] versus ungrouped SoA in the primary
measurement. Across 3962880 input warps the number of contiguous runs
of equal IDs fell from 22.91 to 11.27 on average. Sorting within a warp
preserves the set of records accessed. Adjacent equal IDs alone did not
predict a throughput gain. No hardware cache counters were collected.
A separate diagnostic rotation timed the map at 7.01 µs for grouped
versus 5.56 µs for SoA. Diagnostic means cannot be subtracted directly
from the primary sequence medians to infer a causal breakdown.

All four layouts passed prefix state, output, trace, routing and warp
count checks against the frozen CPU oracle. The grouped path also
checked order and permutation membership against original lane IDs.
Full 250-step controls reproduced the 357 and 221 rollback cases on
natural and both forced routes. Every warmup output was checked, along
with the last output after every timed chain. The audit is outside the
timing window. Clean rebuilding reproduced all four kernel sets, the
layout kernels and the ELF. The nine original indirect cubins matched
the [parent experiment](../README.md) byte for byte. Production defaults
are unchanged.

[Paired intervals](paired.csv) · [Stages](stages.csv) ·
[Per-batch diagnostics](detail.csv) · [Input locality](locality.csv) ·
[Slurm log](job.log.gz) · [Telemetry](job.sensors.gz)
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/README.md)
