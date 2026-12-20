# Frozen value policies on NVIDIA L4 · Slurm 43671

[Design fixed before seed generation](../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/design.md) · [Replay](LINK/README.md) ·
[Model](model.json) · [Original risk tree](prior.json) · [Seeds](members.csv) ·
[Log](confirm.log) · [Batches](batches.csv) · [Sequences](sequences.csv) ·
[Estimates](summary.csv) · [Paired intervals](paired.csv) · [Actions](actions.csv)

Commit 2593b49af4 froze the protocol before generating panels 1664–1727.
The value and risk tree hashes match the parent fixed-margin and risk
receipts. No fitting occurred. The 2,790 cases, including 60 eligible
records, were disjoint from ten previous cohorts. Forty-eight sequences
used nonoverlapping case pools, with four independently shuffled sequences
per dwell and shape. Each pool contained only one or two eligible cases,
reused across lanes. These intervals describe the synthetic workload and
the timing conditions of this L4 run. They do not measure cross-device
uncertainty or sensitivity to new regime families.

Each of 7,488 batches used 65,536 lanes. Ten arms including standalone B,
standalone D and Serial each occupied all ten timing positions once after
two warmups. Intervals are marginal 95% percentile intervals over 20,000
stratified draws of whole matched sequences. Batch counts are fixed by
stratum. For ramps 24 sequences contributed 576 batches. Positive savings
favor the tested arm. No multiplicity correction was applied.

![Paired differences](confirmation.png)

| Policy | M decisions/s | Mean µs | Saved µs vs Masked | Ramp regret µs |
|---|---:|---:|---:|---:|
| Lagged | 94.20 | 695.72 | −1.82 | 97.15 |
| Masked | 94.45 | 693.90 | 0 | 100.99 |
| Risk-W232 | 94.56 | 693.08 | 0.82 | 82.21 |
| Value-10 | 94.55 | 693.13 | 0.78 | 85.21 |
| Value-20 | 94.65 | 692.39 | 1.52 | 79.98 |
| Value-30 | 94.63 | 692.51 | 1.39 | 83.27 |
| Value-W232 | 94.71 | 691.93 | 1.98 | 81.42 |

The primary contrast, Value-W232 vs Masked, reduced mean total ramp
regret by 19.57 µs [11.84, 26.75]. The reduction vs Lagged was 15.73 µs
[8.92, 22.43] and vs Risk-W232 was 0.78 µs [−3.13, 4.65]. All policies
confirmed the same path, so selection regret was 16.46 µs on ramps.
No policy reached 100 M decisions/s.

The only positive leaves were W232 at 38.531 µs and W464 at 14.650 µs
before the threshold. Value-20, Value-30 and Value-W232 made identical
decisions in every batch. Their timing scatter cannot identify a better
threshold. Value-W232 intervened on 48 ramp batches (31 B misses, 17 B
hits), saving 11.59 ms vs Masked on these batches alone. Value-10 added
32 W464 actions (6 misses, 26 hits) costing 1.44 ms vs Masked. The direct
Value-W232 vs Value-10 ramp reduction was 3.79 µs [−1.12, 8.56].
Conditional action totals are descriptive. The primary result supports
using the W232 leaf over masking. A ramp advantage over the existing
Risk-W232 policy remains unresolved.

The 200 full-horizon controls passed on both cohorts, including forced
routes and widths. The 357 legacy and 51 new rollbacks matched Fixed16
state and suffix bit for bit, retaining the already charged prediction
at observation 16. Separate poisoned-buffer replays checked all 17 state
words, decision fields, trace, risk, prediction and cursor. Offline
replay also checked all 44,928 predictor decisions and the full
nonoverlapping partition of the seed IDs.
