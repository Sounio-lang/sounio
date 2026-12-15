# Native D launch overhead on NVIDIA L4

Slurm 39483 compared the [39344 baseline](2026-12-15-pireus-l4-native-d-39344.md)
at `307f5d4a2` with prepared launches at `469044977` on a single L4
(driver 595.71.05). The executables ran in baseline, prepared, prepared,
baseline order. All four modules and the CPU oracle matched the committed
[manifest](../../../scripts/benchmarks/pireus_lift_l4/native_d.sha256).
The two hosts use the same synchronization and event boundaries.
The prepared host resolves five driver functions before the first panel,
reuses two events and reuses the buffer for the elapsed time.

The [raw measurements](2026-12-15-pireus-l4-cached-launch-39483.csv) use
nanoseconds. The events host is the prepared version. Each cell pools
two runs with 21 samples each after two warmups per run. The 4000-chain
batch repeats the same 256 centered streams. Each rate is two million
updates divided by the median paired duration. Gap is one minus host
rate divided by CUDA rate. The last column reports the median of the
paired host minus event intervals divided by two launches, in microseconds.

| Panel | Chains | Mode | CUDA M/s before → after | Host M/s before → after | Host gain | Gap before → after | Extra µs/launch before → after |
|---|---:|---|---:|---:|---:|---:|---:|
| NORMAL | 250 | Q18 + fallback | 715.132 → 716.369 | 707.636 → 712.589 | +0.70% | 1.05% → 0.53% | 14.77 → 7.43 |
| NORMAL | 250 | Q20 | 744.318 → 745.699 | 736.294 → 741.553 | +0.71% | 1.08% → 0.56% | 14.63 → 7.45 |
| NORMAL | 4000 | Q18 + fallback | 10599.564 → 10878.138 | 9197.051 → 10082.297 | +9.63% | 13.23% → 7.32% | 14.36 → 7.26 |
| NORMAL | 4000 | Q20 | 10984.243 → 11291.843 | 9444.298 → 10443.373 | +10.58% | 14.02% → 7.51% | 14.81 → 7.24 |
| STRESS | 250 | Q18 + fallback | 715.058 → 716.349 | 707.517 → 712.580 | +0.72% | 1.05% → 0.53% | 14.84 → 7.42 |
| STRESS | 250 | Q20 | 744.349 → 745.690 | 736.090 → 741.545 | +0.74% | 1.11% → 0.56% | 14.85 → 7.49 |
| STRESS | 4000 | Q18 + fallback | 10608.560 → 10870.570 | 9182.989 → 10074.273 | +9.71% | 13.44% → 7.33% | 14.55 → 7.32 |
| STRESS | 4000 | Q20 | 10993.904 → 11300.010 | 9480.246 → 10439.994 | +10.12% | 13.77% → 7.61% | 14.45 → 7.26 |

All four runs passed. Per run and precision, 256 streams across two
panels and five checkpoints (1, 250, 4000, 1M, 10M) matched 2560 CPU
records bitwise, including parity and bound status. All 2560 inversions
recovered their exact origins. Every warmup and timed pair passed too.
Slurm reported COMPLETED, 0:0 in 123 seconds.

The host measurement includes synchronization and event instrumentation.
Downloads and verification are outside the interval. Events can include
idle time during submission. The PTX was identical throughout, so the
change in event rates should not be interpreted as faster arithmetic.
The two repetitions use the same streams and one GPU allocation.

## SHA-256

    6287e5bf03f475be125bfbee995454db6b8caf6722c7daac7829ce0a2d086273  baseline
    4a33f3ae32a25904a9d3c65366f1416b8be084053e83200b26c971bc847d29d2  events
    107e12d9a9fe299cb7ebdce2306bfc73b3478289757384e6345513caae75e0d4  abba.log
