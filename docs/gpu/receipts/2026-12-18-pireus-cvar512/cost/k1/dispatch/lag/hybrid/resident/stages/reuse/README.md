# GPU4 prefix reuse on NVIDIA L4

[Benchmark and replay](../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/README.md) at 2513794f14.
[Parent experiment](../README.md) · [Raw event log](reuse.log) ·
[Hashes](reuse.sha) · [Assembly report](reuse-assembly.txt) ·
[Paired medians](batches.csv) · [Summary](summary.csv).

Job 43264 uses 1,872 paired batches of 65,536 lanes and the exact
Fused binary from job 43201. The 688 held-out synthetic crossings
include 14 eligible records. Repetition, reordering and density changes
do not increase the number of independent cases. Each timing is the
median of nine CUDA event measurements after two warmups. The reported
latency averages those medians. Decisions cover 16 observations each.

![Paired latency differences and logical global memory payload](reuse.png)

## What changed

Sample reuses the fused probe's 128 lane prefixes. Common computes
one prefix per lane and uses exact counts with the existing lookup.
The checkpoint size is 30 KiB for Sample and 15 MiB for Common. The
harness reserves the larger buffer once for all arms. The sizes
describe live checkpoint data, not incremental device allocations.
All 17 new cubins compiled for sm_89 without spills.

The L4 restricted profiling counters to administrators. The memory
columns are modeled global PTX payload from the verified paths and
counts. Actual DRAM transfers and cache hits were unavailable. The
largest absolute observation in the timed prefixes was 1086, consistent
with the no-restore assumption in the byte model.

## Results

Slurm completed in 254 seconds with exit 0. The report reproduced
the parent schedule, sampled votes and sampled path for every batch.
CPU/PTX checks passed for all seven arms on the separate verification
passes. Both 250-sample controls reproduced all 357/21,835 and 11/688
rollbacks bit for bit, including the suffix and final state. The
already emitted forecast at observation 16 remains charged.

| Online arm | M decisions/s | Mean batch µs | Logical MiB | Ramp selection µs | Ramp total µs |
|---|---:|---:|---:|---:|---:|
| Fused | 95.32 | 687.55 | 59.49 | 6.158 | 52.82 |
| Sample | 92.50 | 708.47 | 59.53 | 6.158 | 58.68 |
| Common | 92.73 | 706.72 | 99.19 | 0.018 | 53.59 |

Fused remains fastest on average. Sample added 1.50 µs when both
selectors chose B (1,053 batches) and 46.69 µs when both chose D
(808 batches). The measured split does not isolate the cause.
Common added 18.14 and 21.27 µs respectively.

The last two columns compare against the faster unguarded B or D on
each of 144 ramp batches. Exact counts changed 10 of 144 choices
and 11 of 1,872 overall. On ramps the 6.14 µs reduction in selection
regret was offset by 6.92 µs more residual time. Common finished
0.78 µs slower on average than Fused there.

The cost curve changed. Scoring the sampled and exact decisions on
the same forced CommonB/CommonD timings gives 15.59 and 20.02 µs
of ramp selection regret respectively. Forcing D in Common averaged
731.00 µs on ramps versus 742.42 µs with the frozen lookup. This
diagnostic includes the full prefix and lookup even when forcing D.
The table learned for the original paths needs separate calibration
and held-out testing before drawing a conclusion about optimal routing.
