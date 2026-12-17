# Does waiting one sample improve the AR(2) refit?

The [protocol, training data hash and model](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/wait/)
were frozen at 7ec9237df before measuring synthetic panels 16–23. The
[previous experiment](../2026-12-17-pireus-counterfactual/) supplied
development panels 8–11 only. No holdout outcomes entered training or
model selection. A regression tree estimates the clipped change in
first-250 RMSE from refitting now versus one sample later. Only prefix
features enter the decision. Repeatedly taking this one-step decision
is a greedy policy. It does not estimate the value of future decisions.

The tree waits through sample 14. After crossing the frozen slot error
budget it refits at 15 if rho is at least 0.25, otherwise at 16. Gram
can refit at 10–16 with rho at least 0.5 and trace at least 32 times
slot variance, with fallback at 16. Fixed16 checks only at 16. Without
a crossing all three keep the original decision.

## Matched evaluation

Jobs 41195 and 41197 used 8,096 new ABABC streams with distinct noise
blocks, including two window lengths, two noise levels and five signal
amplitudes. The native Sounio host clones all 17 live state words from
Fixed16 before B returns at window 224 and before novel C at 288.
Every alternative sees identical inputs and two protected lags. Only
Fixed16 continues. This isolates the effect on the first 250 predictions
of that window. Timing runs separately allow each policy to carry its
own history.

Regret averages individual RMSE above the best forced refit with
hindsight. The unrestricted oracle chooses from 10–16. The feasible
oracle must wait until the first budget crossing. The difference of
two policies' regrets is identical for these two oracles. Pooled RMSE
takes the square root after pooling SSE. Intervals are pointwise paired
percentiles from 10,000 stream bootstrap draws (seed 41808), conditional
on this frozen model. Positive differences mean more error for Wait.

### First 250 predictions at the 320 novel C crossings

| Policy | Pooled RMSE | Mean RMSE | Regret 10–16 | Feasible regret |
|---|---:|---:|---:|---:|
| Fixed16 | 205.075 | 166.010 | 3.388 | 2.484 |
| Gram | 205.409 | 166.487 | 3.865 | 2.961 |
| Wait | 205.939 | 166.687 | 4.065 | 3.161 |

| Wait minus reference | Mean regret difference [95% CI] | Pooled RMSE difference [95% CI] | Wins / ties / losses |
|---|---:|---:|---:|
| Fixed16 | +0.677 [0.226, 1.312] | +0.863 [0.229, 1.646] | 109 / 94 / 117 |
| Gram | +0.200 [−0.620, 1.039] | +0.530 [−0.302, 1.409] | 87 / 120 / 113 |

Over all C events the corresponding pooled RMSE values were 390.778,
390.785 and 390.796 for Fixed16, Gram and Wait. Only four B returns
crossed. Gram and Wait matched on every B SSE, with pooled RMSE
113.87589 versus 113.87591 for Fixed16. This gives little information
about decisions at B. See [metrics](metrics.csv), [paired contrasts](intervals.csv)
and [refit ages](stops.csv). In intervals.csv d_mean is the difference
in mean per-stream RMSE and gain_pct is positive for improvement.

### Why the learned rule lost

At 1,083 eligible C prefixes the predicted value had Pearson r = 0.158
with the realized one-step benefit. Predicting the raw benefit gave
RMSE 29.670 versus 29.916 for a constant zero. The rule got 541 signs
right, versus 549 for always waiting, with one exact tie. These are
descriptive counts with multiple prefixes per stream.

Only one leaf recommends stopping. At 15 it predicted a waiting
benefit of −0.465 on 226 events. The measured benefit was +0.959
on average, or +0.668 after applying the training clip. The mean was
positive in each of the eight new panels. Advancing the refit saved
117.48 summed RMSE units across 109 streams and cost 334.16 across
117. Of the remaining 94 events, 32 first crossed at 16 and 62 had
the option to stop earlier. The evidence favors keeping Fixed16 here.
The interval against Gram allows either ordering. This conclusion
concerns the frozen policy on this synthetic distribution.

See [prediction errors](forecast.csv) and the retrospective
[15 versus 16 breakdown](selection.csv), where panel −1 pools panels
and positive differences favor waiting.

## Native throughput and checks

CPU job 41192 rebuilt Madaros and ran the focused CMS positive and
E344/E354 negative cases. L4 job 41193 checked old panel 0. The two
matched jobs ran 832 additional cloned launches and three V3 forks per
table. Timing job 41198 used 36 continuous V4 cases on panel 16, three
rotated orders for each shape and noise level. Both asynchronous batches
and graph replay carry their own state. Each timed group covers 16
million attempted samples. Report the median of three rates, each based
on the median wall time of 42 resident groups after two warmups per
table. Setup, transfers, oracle and checks are excluded. The short
shape cycles 256 streams through 4,000 lanes. Repeats share one GPU
allocation, so small differences should be treated as descriptive.

| Lanes × samples | Launch | Fixed16 | Gram | Wait |
|---|---|---:|---:|---:|
| 4,000 × 250 | Async | 8.5647 | 8.5320 | 8.5406 |
| 4,000 × 250 | Replay | 8.6228 | 8.5897 | 8.5829 |
| 250 × 4,000 | Async | 0.6901 | 0.6907 | 0.6872 |
| 250 × 4,000 | Replay | 0.6904 | 0.6911 | 0.6875 |

Rates in billions of samples per second. See [repeats](throughput.csv)
and [continuous panel 16 RMSE](online.csv). Across the matched and timed
jobs the host checked 1,911,923,584 i64 audit words against the CPU
oracle, plus final live states, with zero mismatches. Timing scores
repeated exactly with rollback flags only at windows 95 and 245.
All five [Slurm jobs](jobs.txt) exited successfully.

## Offline audit

From the repository root, with Python and NumPy, run the following.

```bash
r=$PWD/docs/gpu/receipts/2026-12-17-pireus-wait
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/wait
d=$(mktemp -d)
tar -xJf "$r/evidence.tar.xz" -C "$d"
cd "$d"
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
for f in metrics intervals stops forecast selection throughput online; do
    cmp "$f.csv" "$r/$f.csv"
done
```
