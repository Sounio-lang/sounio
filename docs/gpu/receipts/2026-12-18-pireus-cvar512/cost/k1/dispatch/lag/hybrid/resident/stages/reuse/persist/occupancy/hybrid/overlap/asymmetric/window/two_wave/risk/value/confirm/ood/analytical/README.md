# Analytical S4 dispatch on NVIDIA L4 · job 44138

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/design.md) · [Replay](../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/README.md) · [Log](geo.log) ·
[Cases](members.csv) · [Batch medians](batches.csv) · [Sequence sums](sequences.csv) ·
[Estimates](summary.csv) · [Paired intervals](paired.csv) · [Actions](actions.csv)

The primary comparison went against one-batch crossing. Its mean ramp
regret exceeded frozen Value-W232 by 9.27 µs per batch [2.22, 16.49].
The direction persisted when omitting each family in turn. Distance had
the closest point estimates. Its intervals allow small gains and losses.
No equivalence margin was specified.

![Paired savings against Value-W232](analytical.png)

| Rule | M decisions/s | Saved µs/batch vs Value [95% CI] | Ramp regret µs/batch | Ramp reduction vs Value [95% CI] |
|---|---:|---:|---:|---:|
| Value-W232 | 82.135 | reference | 123.09 | reference |
| Distance | 82.113 | −0.22 [−2.83, 2.63] | 125.76 | −2.68 [−8.22, 2.67] |
| Speed | 80.981 | −11.38 [−16.67, −6.79] | 132.42 | −9.34 [−14.91, −3.90] |
| Crossing | 81.231 | −8.89 [−12.77, −5.39] | 132.35 | −9.27 [−16.49, −2.22] |

Distance intervened on 313 batches (132 B→D and 181 B→B), compared with
820 (260 and 560) for Value. It saved 4.79 µs [2.12, 7.64] per batch
against Masked. Speed intervened on 643 batches, including 536 B→B.
These counts describe the workload. They do not identify causal effects
of individual interventions.

Commit e998464fa6 froze the protocol before panels 1560–1639. Job 44066
passed but its temporary timing log was lost. All estimates come from
one repeat, 44138. The rebuilt executable, every cubin, inputs, expected
outputs, policy, schedule and regenerated panel matched [tested.sha](tested.sha).
[Original generation](panels.log) and [repeat generation](repeat.txt) list
CPU job IDs. Panel block 1588 was resubmitted after a transport failure.
The model and all inherited kernels match job 44025. There was no refit.

The 3,406 new cases include 63 eligible cases partitioned across 48
sequences. Synthetic lanes reuse cases within each sequence. Each of
5,504 batches had 65,536 lanes, two warmups and ten balanced timing
positions per arm, including prediction and correction. The 1,200 ramp
batches cover 40 sequences. Regret subtracts the faster standalone B or
D time per batch. Positive savings reduce cost. Percentile intervals
use 20,000 paired resamples of whole sequences within six families.
Other comparisons are exploratory with marginal intervals. This tests
one synthetic schedule on one GPU. It does not establish equivalence
or transfer to other workloads.

All 200 full 250-sample controls passed with 357 legacy and 55 new
rollbacks per respective cohort. State and the Fixed16 suffix matched
bit for bit with observation 16 already charged. Separate audits on
every timed batch checked 17 state words, decision fields, traces,
queues and history against CPU. Offline replay verified 33,024 predictor
outputs and all 645 quantized boundary distances.
