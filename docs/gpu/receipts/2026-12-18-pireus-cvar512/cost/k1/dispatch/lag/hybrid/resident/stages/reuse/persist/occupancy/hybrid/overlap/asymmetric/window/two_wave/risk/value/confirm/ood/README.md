# Dispatch transfer on NVIDIA L4 · Slurm 44025

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/design.md) · [Replay](LINK/README.md) ·
[Schedule](schedule.txt) · [Seed partition](members.csv) · [Log](ood.log) ·
[Batch medians](batches.csv) · [Sequence sums](sequences.csv) ·
[Estimates](summary.csv) · [Paired intervals](paired.csv) · [Actions](actions.csv)

Commit 03fa11dcf6 fixed the schedule, binaries and primary contrast
before generation of panels 1728–1807. The 3,417 cases were disjoint
from eleven previous cohorts. The predictor and workers are identical
to those from job 43671. Only the host runner was rebuilt. Each of 48
sequences drew on a separate pool of records with one or two eligible
cases reused across synthetic lanes. The experiment tests changes to
dispatch schedules, not transfer to another device or natural data.

The 5,504 batches of 65,536 lanes include 1,200 ramp batches in 40
sequences. Each arm occupied all seven timing positions. Intervals
are paired percentile bootstrap estimates from 20,000 resamples of
whole sequences within family. The family and length breakdowns and
additional omission analyses are exploratory without multiplicity
adjustment. Unequal sequence lengths affect the batch-weighted means.

![Paired time savings](transfer.png)

| Policy | M decisions/s | Mean µs | Ramp regret µs |
|---|---:|---:|---:|
| Lagged | 90.33 | 725.56 | 126.75 |
| Masked | 90.08 | 727.57 | 132.62 |
| Risk-W232 | 90.79 | 721.85 | 118.31 |
| Value-W232 | 90.80 | 721.73 | 118.70 |

Value-W232 reduced total ramp regret against Masked by 13.92 µs per
batch [6.94, 20.71], the primary comparison. Against Lagged the reduction
was 8.05 [0.29, 15.56] and against Risk-W232 it was −0.39 [−4.07, 3.43].
All arms confirmed the same S4 route. The difference reflects dispatch
costs. The global throughput difference vs Risk-W232 was +0.015 million
decisions/s [−0.278, 0.309].

Value-W232 intervened 820 times, including 256 B misses and 564 B hits.
Of 25.14 ms saved versus Masked on those batches, 20.10 ms came from
boundary oscillations. There were no interventions in the sparse family.
Identical actions can still have different measured times.

After observing this concentration, we omitted each family in turn.
The paired ramp reduction against Masked remained positive with a lower
bound above zero in every omission. Without boundary oscillations it
was 9.30 µs [2.16, 16.15]. The all-batch saving then fell to 2.51 µs
[−0.50, 6.03]. In the abrupt-only family Value-W232 was slower than
Risk-W232 by 5.26 µs [0.56, 14.77]. These results support a ramp
benefit relative to masking but do not establish a universal advantage.

All 110 full-horizon controls passed, including 357 legacy and 50 new
rollback cases. State and the Fixed16 suffix matched bit for bit while
retaining the already charged observation 16. Separate poisoned-buffer
audits on every batch checked 17 state words, decision fields, trace,
queue and predictor history against CPU. Offline replay verified 16,512
predictor decisions and the complete seed partition.
