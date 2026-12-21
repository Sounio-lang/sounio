# Adaptive-22 · NVIDIA L4 job 47330

Frozen at 51138ebae4. Adaptive was fastest on the selected fresh batches
with the prediction and host synchronization included. Its throughput
lead over W232 was 0.733 M decisions/s [0.452, 1.063]. Ramp regret
fell by 7.52 µs [4.34, 10.75]. This comparison covers the full measured
dispatch path. The advantage of the selection rule alone remains uncertain.

![Holdout effects](adaptive.png)

| Policy | µs/batch | M decisions/s | Ramp regret µs | Δ throughput Adaptive minus fixed | Δ ramp regret Adaptive minus fixed µs |
|---|---:|---:|---:|---:|---:|
| W0 | 871.69 | 75.18 | 79.07 | +0.97 [0.25, 1.72] | −22.86 [−39.15, −6.75] |
| W232 | 868.91 | 75.42 | 63.73 | +0.73 [0.45, 1.06] | −7.52 [−10.75, −4.34] |
| Flow | 881.01 | 74.39 | 88.80 | +1.77 [0.95, 2.68] | −32.59 [−49.77, −15.79] |
| Adaptive | 860.55 | 76.16 | 56.21 | — | — |

The GPU forecast interval averaged 4.24 µs [4.20, 4.26]. Waiting,
reading four bytes and choosing a worker added 17.08 µs [16.59, 17.48].
The full interval was 21.31 µs [20.79, 21.74], already in the totals.
These are CUDA event intervals including instrumentation and host gaps.

## Interpretation

The original 192 schedules used new lane, order and partition seeds
and 13,410 fixtures disjoint from both training panels. Of 22,016
batches, 1,948 met the prior Value-only condition, including 573 of
4,800 ramp batches. There were 1,441 B → B and 507 B → D outcomes.
The GPU tree chose W232 in 1,134 batches (30.51% switched) and Flow
in 814 (19.78% switched). On ramps those switch rates were 35.98%
and 23.64%, both above the frozen 21.72% threshold.

Exploratory substitution of the selected fixed-arm medians gave
−4.39 µs [−10.49, +1.67] against W232 overall and −1.20 µs
[−9.59, +7.98] on ramps. Among the 161 Flow selections followed by D,
Adaptive took 1,005.76 µs versus 1,256.59 µs with fixed Flow on
the same batches. The paired difference was −250.83 µs
[−283.15, −219.50]. Identical worker binaries can have different
timings across launch contexts. Separating any timing effect of
synchronization requires a matched launch control.

## Checks and scope

Each batch has eight rotated repetitions after two warmups. Each
arm uses the median. Throughput divides 65,536 by mean µs. Regret
subtracts the best fixed median per batch. Intervals use 20,000
paired sequence resamples within six families, marginal 95%.
The common candidate filter, history construction and snapshot
restoration were outside timing. The compiler and default runtime
are unchanged.

All four blocks passed 7,792 separate prefix audits in total.
The 250-step controls reproduced the 357 common and 252 fresh
rollbacks bit for bit for each arm on natural and forced routes.
Checks reuse the same cohorts. CPU forecasts matched GPU ppm output
on audited cases. A clean rebuild reproduced the entire build manifest.

[Effects](effects.csv) · [Choices](choices.csv) · [Matched workers](matched.csv) ·
[Batches](observations.csv) · [Seeds](seeds.csv) · [Job](job.log) ·
[Raw hashes](logs.sha) · [Tree](tree.txt) · [PTX](Adaptive.ptx)

[Protocol](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/README.md)
