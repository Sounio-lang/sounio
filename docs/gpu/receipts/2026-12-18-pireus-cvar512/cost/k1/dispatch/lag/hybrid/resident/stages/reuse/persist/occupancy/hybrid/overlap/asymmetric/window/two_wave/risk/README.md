# Frozen causal dispatch on NVIDIA L4

[Protocol and reproduction](../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/README.md) · [Model](model.json) ·
[Seeds](riskpanel.csv) · [Primary log](risk.log) · [Paired times](batches.csv) ·
[Summary](summary.csv) · [Effects](effects.csv) ·
[Masked replay](ablation/risk.log) · [Masked summary](ablation/summary.csv) ·
[Masked effects](ablation/effects.csv)

## Prospective run 43573

Commit 566a6723fd froze the tree, policy costs and protocol before CPU
jobs 43569–43572 generated panels 1880–1895. The tree used 3,179 B hints
with 79 next-D outcomes from the previous three development schedules.
The evaluation set had 647 crossings including 12 eligible cases and
nine rollbacks. All seed IDs were disjoint from the seven previous
cohorts. Lanes reuse these records to generate load. Only seeds and
permutations changed. Schedule structure was familiar to the predictor.

The first job used nine timed rotations and separate audits on 1,872
matched batches of 65,536 lanes. Each risk policy computes its next
prediction inside the timed interval on GPU. The current probe always
confirms the final path. All policies therefore have identical selection
regret (26.05 µs on 144 ramp batches). The initial B hint in each of
twelve schedules has no risk score.

| Policy | M decisions/s | Mean µs | Ramp total regret µs | B → D µs | B → B µs |
|---|---:|---:|---:|---:|---:|
| Lagged | 97.30 | 673.53 | 109.99 | 1180.09 | 778.28 |
| Risk32 | 97.80 | 670.13 | 92.78 | 1081.42 | 774.53 |
| Risk232 | 97.78 | 670.21 | 103.62 | 1069.61 | 773.40 |
| Adaptive | 96.63 | 678.23 | 121.96 | 1160.66 | 788.21 |

The two transition columns show full elapsed time excluding starts.
The tree flagged 5 of 25 B misses and 14 of 1,034 B hits. All three
risk arms fired on the same 19 batches. Adaptive used W32 ten times
and W232 nine times. All five correct alerts and six false alerts
occurred on ramps. Risk32 saved 2.036 ms on correct alerts, spent
2.247 ms on false alerts and saved 6.575 ms on unflagged batches
relative to Lagged. Its global advantage cannot be attributed to
the alerts from these data alone.

## Exploratory control 43586

The initial control attempt 43584 aborted before timing because the
CPU reference omitted masking in the extra arm. The corrected replay
added the mask to the CPU check, retained the frozen tree and reused
the same workload. It adds a shared predictor mode that computes
the score and suppresses the action, with balanced rotation across
eight arms. This is a sensitivity check on the same inputs.

![Throughput and ramp regret](risk.png)

| Policy | M decisions/s | Ramp regret µs | Net ms vs Masked on 19 flagged batches |
|---|---:|---:|---:|
| Lagged | 98.21 | 81.13 | |
| Risk32 | 98.12 | 94.40 | +1.145 |
| Risk232 | 98.34 | 85.62 | +0.588 |
| Adaptive | 98.32 | 84.75 | +0.888 |
| Masked | 98.13 | 92.87 | 0 |

The masked path averaged 0.576 µs more than Lagged including differences
in dispatch, state management and scoring. This is not a kernel-only
timer. On flagged batches every policy spent more on false alerts than
it saved on correct alerts relative to Masked. On unflagged batches
the actions coincide with Masked but measured times still differ.
The primary ramp improvement versus Lagged did not repeat. No online
arm exceeded 100 M decisions/s. Retain Lagged as the baseline.

## Correctness

Both jobs passed the paired 16-step CPU/PTX checks of all 17 state words,
decision fields, risk and trace. The GPU predictor's history, integer
score and width matched CPU and independent replay from probe counts.
The 74 primary and 92 additional full-horizon controls included forced
widths and corrections. All 357 original and 9 new rollback cases matched
the Fixed16 state and suffix bit for bit excluding the prediction already
paid at observation 16. Checks use separate poisoned-buffer audits.
