# H16K1 register limits and persistent CTA size on L4

[Implementation and protocol](../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/README.md) at efdebd35a7 ·
[Parent validation](../README.md) · [Timings](occupancy.log) ·
[Paired medians](batches.csv) · [Summary](summary.csv) ·
[Resources](resources.csv) · [Warp intervals](warp-times.csv) ·
[Instrumented build](clock-resources.csv).

## Measurement

Job 43348 repeated the 1,872 synthetic batches of job 43310. The
same 673 held-out crossings, including 17 eligible cases, were reused
for all configurations. Permutations and timing repetitions do not
increase the underlying population. This is a tuning sweep. The fastest
configuration has no separate prospective confirmation.

Each of 16 arms received two warmups, nine CUDA-event timings and a
separate correctness replay per 65,536-lane batch. The baseline uses
the original fused probe plus all guarded launches. Each persistent
kernel processes the full batch, with a tile of 64, 128 or 256 threads
and a proportional cutoff of 1, 3 or 6 saved risk warps respectively.
This avoids disabling packing entirely for the smaller blocks. Cross-size
differences include that change. Rates divide total decisions by the
sum of batch medians.

![Throughput and warp timing](occupancy.png)

## Register pressure

The requested and actual register counts coincide in all 15 builds.
The following ptxas statistics are identical across the three sizes
and the 16- and 250-sample kernels. They describe generated code, not
dynamic traffic. Shared bytes per block are 6,660, 13,316 and 26,628.

| Registers per thread | Local bytes/thread | Spill store/load bytes | Potential occupancy 64 / 128 | Potential occupancy 256 |
|---:|---:|---:|---:|---:|
| 96 | 480 | 1216 / 1560 | 41.67% | 33.33% |
| 128 | 352 | 696 / 824 | 33.33% | 33.33% |
| 160 | 224 | 304 / 356 | 25.00% | 16.67% |
| 192 | 88 | 124 / 132 | 16.67% | 16.67% |
| 224 | 0 | 0 / 0 | 16.67% | 16.67% |

All four reference cubins were rebuilt byte-for-byte and have no
spills. CUDA reports 168 registers and a 25% per-SM limit for the
128-thread probe, which launches only one CTA on the whole device.
The three 32-thread guarded stages use 194, 164 and 188 registers
with per-SM limits 16.67%, 25% and 16.67% respectively.

## Results

Both jobs completed with exit 0. Job 43348 ran for 653 seconds.
Job 43352 took 52 seconds and recorded 4,000 instrumented replays
on the first 250 batches. RmProfilingAdminOnly was enabled.
The last column estimates the fraction of machine warp capacity
covered by entry-to-exit intervals. It includes waiting time and
instrumentation, and is not a hardware occupancy counter. The
diagnostic enables tile audit writes. GateSelect16 used 162 rather
than 164 registers with clocks. All block residency limits matched.
For the reference, combine kernel intervals over all four stages,
excluding inter-kernel gaps. The per-stage estimates were 0.14%
for the probe, 13.55% for direct, 20.86% for select and 7.00% for
gather, including guarded returns.

| Threads / cap | M decisions/s | Mean µs | vs Fused | Timed warp capacity |
|---|---:|---:|---:|---:|
| Fused | 85.04 | 770.67 | +0.00% | 13.76% |
| 64 / 96 | 80.33 | 815.81 | -5.53% | 34.64% |
| 64 / 128 | 86.28 | 759.60 | +1.46% | 27.80% |
| 64 / 160 | 84.29 | 777.49 | -0.88% | 21.42% |
| 64 / 192 | 78.35 | 836.50 | -7.87% | 14.63% |
| 64 / 224 | 79.19 | 827.54 | -6.87% | 14.58% |
| 128 / 96 | 79.88 | 820.38 | -6.06% | 34.93% |
| 128 / 128 | 86.27 | 759.65 | +1.45% | 28.10% |
| 128 / 160 | 84.05 | 779.73 | -1.16% | 21.73% |
| 128 / 192 | 75.97 | 862.70 | -10.67% | 14.70% |
| 128 / 224 | 77.46 | 846.05 | -8.91% | 14.62% |
| 256 / 96 | 74.99 | 873.95 | -11.82% | 28.39% |
| 256 / 128 | 80.71 | 812.03 | -5.09% | 28.12% |
| 256 / 160 | 68.81 | 952.40 | -19.08% | 14.76% |
| 256 / 192 | 73.24 | 894.76 | -13.87% | 14.75% |
| 256 / 224 | 73.71 | 889.09 | -13.32% | 14.72% |

The 64 and 128 thread variants at cap 128 finished only 0.043 µs
apart. The 64-thread arm saved 11.06 µs on average and won 935 of
1,872 pairs. Its median paired difference was 0.304 µs slower than
Fused. On 144 ramps it averaged 778.35 µs versus Fused at 845.38 µs
(+8.61% throughput). The reference rate is specific to this job.
The prior job's 99.28 M/s is not a paired baseline for this run.

The post hoc split by Fused decision is substantial. For 1,059 B
batches, 64/128 took 782.76 µs vs 914.92 µs (+16.88% throughput).
For 813 D batches it took 729.45 µs vs 582.76 µs (−20.11%).
This observation motivates a prospective test of routing across
implementations. It does not include the cost of a new selector.

All 1,872 batches passed CPU/PTX checks for every arm. Both the
357/21,835 and 10/673 full-window rollback controls passed across
16 regular and 15 forced-D arms each. These 62 checks include the
suffix and final state, excluding the already delivered forecast
when comparing against Fixed16. Audit replays are separate from
the nine timed trials.
