# Prospective GPU4 hybrid on L4

[Implementation and replay](../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/README.md) ·
[Parent tuning sweep](../README.md) · [Measurement protocol](protocol.sha) ·
[Binary hashes](hybrid.sha) · [Evaluated files](tested.sha) ·
[Seed IDs](prospective.csv) · [Raw timings](hybrid.log) ·
[Paired medians](paired.csv) · [Aggregates](summary.csv) ·
[Dispatch accounting](costs.csv).

## Design

The dispatch source and build were frozen at 84e406d894 before CPU
jobs 43404 through 43407 generated 16 panels (1900–1915). The 689
synthetic crossings include 16 eligible cases. Seed IDs were checked
against the 688 development and 673 prior validation cases, with no
overlap. Repetition and permutation of these cases provide controlled
load. They do not create 1,872 independent statistical observations.

The original fused S4 kernel selects a route on the device. B launches
the guarded 64-thread, 128-register persistent kernel, including its
internal one-warp packing threshold. D runs the original GPU4 select
and gather. Both routes are enqueued. The inactive kernels return
before consuming work. The guarded persistent kernel retained the same
128 registers, 6,660 shared bytes per block and 352 local bytes per
thread as the standalone binary. All three guarded launches, record,
probe and queue resets and the live probe are charged. Snapshot
restore and readback are excluded.

Job 43408 used 65,536 lanes per batch, two warmups and nine rotated
measurements per arm. Report the mean of the 1,872 per-batch medians.
All rates are from the same job. The precomputed arm supplies the route
before timing and serves only to estimate incremental dispatch cost.

![Latency and hybrid dispatch cost](hybrid.png)

## Results

Slurm completed in 201 seconds with exit 0.

| Arm | M decisions/s | Mean batch µs | Ramp µs |
|---|---:|---:|---:|
| Fused | 97.82 | 669.96 | 718.74 |
| Persistent | 95.37 | 687.18 | 691.66 |
| Hybrid | 99.84 | 656.44 | 711.55 |
| Precomputed diagnostic | 106.67 | 614.36 | 669.68 |
| Standalone D | 95.82 | 683.96 | 734.28 |

The live hybrid improved aggregate throughput 2.06% over Fused and
saved 13.53 µs per batch on average. It won 776/1,872 pairs. Its
median paired latency was 11.33 µs higher. Mean savings were positive
at all six dwell lengths. On 144 ramps the hybrid beat Fused by
7.19 µs on average, while standalone Persistent was fastest among
the live arms there.

| Route | Batches | Fused µs | Hybrid µs | Hybrid throughput change |
|---|---:|---:|---:|---:|
| B | 1056 | 783.09 | 749.04 | +4.55% |
| D | 816 | 523.57 | 536.60 | −2.43% |

The mean standalone cost of the selected path was 607.68 µs.
The hybrid added 48.76 µs, including 42.08 µs versus a supplied
decision and 6.68 µs remaining overhead. These are paired elapsed
differences rather than isolated kernel timings. Selection cost
relative to the better of Persistent and D on each batch was another
11.00 µs, bringing total excess over that hindsight oracle to 59.76 µs.

The five arms matched CPU state, forecasts, actions, risk scores
and budgets on every audit replay. All 14 full-window controls passed,
including forced hybrid B and D on each cohort. All 357 original
and 11 prospective rollbacks matched the reference suffix and state
bit for bit, excluding the already emitted forecast at sample 16.
Repeated arms are checks of the same events.
