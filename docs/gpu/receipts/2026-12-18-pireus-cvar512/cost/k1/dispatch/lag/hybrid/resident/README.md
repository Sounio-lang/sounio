# Resident S4 on the L4

[Protocol and replay](../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/README.md)
frozen in 64fa3d7dda. Slurm 43187. [Event log](resident.log),
[hashes](resident.sha), [ptxas](resident-assembly.txt),
[per-batch data](batches.csv), [paired differences](paired.csv),
[summary](summary.csv) and [parent benchmark](../README.md).

The same 1,872 synthetic batches of 65,536 lanes use the parent schedule,
including 36 abrupt and 144 gradual transition batches. Each abrupt
change counts the first batch at target. Ramps also include the three
intermediate batches. Plateaus last 2, 4, 8, 16, 32 or 64 batches.
Long plateaus have more weight in the aggregate. Timing uses the same
688 held-out crossings, 14 eligible. Repetition of lanes and batches
does not increase the number of independent scientific observations.

The two direct S4 policies use the same four sample warps. Only Hybrid
retains feedback and escalates on disagreement. GPU decisions stay in
VRAM between kernels, including the hybrid's next prior. The host
issues all launches and waits after the end event. Inactive paths
still launch and return early. A faster path is not assumed.

Regret is elapsed time in excess of the smaller of the paired fixed B
and D medians for each batch. Selection regret uses the chosen fixed
median minus that minimum. Residual is actual time minus the chosen
fixed median. It includes controller work, any cost of gated execution
and measurement variation. Positive paired savings favor the named
arm. Quantiles describe the batch distribution, not confidence bounds.

![Transition and plateau results](resident.png)

## Results

Job 43187 completed in 239 seconds, exit 0. The independent audit
matched the parent schedule, eligible and active warp counts, S4 votes,
Host128 paths and all hybrid decisions including 64 escalations.
Host4 and GPU4 agreed on every batch. All CPU/PTX state, action,
forecast and budget checks passed. Both incoming hybrid histories were
exercised in 250-step controls. Escalation may override the initial
choice. Each controller reproduced the 357 original and 11 held-out
rollbacks with bitwise state and suffix agreement against Fixed16,
excluding the already served prediction at sample 16.

| Controller | M decisions/s | Mean batch us | Selection us | Residual us | Total regret us |
|---|---:|---:|---:|---:|---:|
| Host128 | 97.89 | 669.47 | 0.281 | 49.34 | 49.62 |
| Host4 | 97.45 | 672.53 | 0.425 | 52.26 | 52.69 |
| GPU4 | 98.19 | 667.42 | 0.425 | 47.15 | 47.58 |
| Hybrid | 95.78 | 684.23 | 0.240 | 64.14 | 64.38 |

GPU4 saved 5.11 us on average against Host4 and 2.04 us against
Host128, winning 1,612 and 1,354 paired batches respectively. The
0.31% throughput gain over Host128 is small and not uniform across
plateau lengths. The observed residual remains above 20–25 us.
Hybrid reduced the selection penalty but increased total cost.

All controllers matched the faster fixed route in the 36 abrupt
batches. On the 144 ramp batches GPU4 selected a slower path 11 times,
versus 5 for Host128 and 6 for Hybrid. Mean ramp selection cost was
5.27, 1.43 and 2.86 us respectively. These conclusions apply to this
benchmark, not independent trials of unseen data. No changes to
production dispatch were made.
