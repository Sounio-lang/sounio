# Prospective confirmation of frozen 8RB on NVIDIA L4

## Design and decision rule

Commit 78cd33656 locked the [protocol and hashes](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/confirm64/)
before the L4 runs. The model is the original rich-feature fitted
Bellman policy trained at 8× development volume in the
[exploratory study](../2026-12-17-pireus-bellman/). It reused the
same weights, compiled PTX and integer reference, with no fitting or
threshold changes. The only CPU reader change parameterizes the
panel offset. The Slurm reservations 41440 and 41441 were cancelled
while pending. The submitted jobs used 4 GiB each.

The primary contrast is mean feasible regret of 8RB minus Fixed16
at novel C crossings. A negative upper endpoint of the paired 95%
interval confirms improvement under the registered rule. All other
contrasts are secondary. A positive gain denotes lower regret.
Intervals refer to test streams conditional on this frozen model
and synthetic stimulus generator. They exclude training uncertainty.

The earlier 2.84% reduction used a hindsight oracle allowed to refit
at any age 10–16. The earlier feasible reduction was 4.37%. The
feasible oracle may only refit at or after the first budget crossing.
For each stream, regret is the policy's first-250 RMSE minus the oracle's
RMSE. The oracle term cancels in a paired difference, so the two
definitions have the same absolute contrast but different denominators
for relative reductions. Pooled RMSE takes the square root after
combining SSE across streams.

The synthetic ABABC sequence uses panel indices 60–123. Each of the
64 panels has 1,012 streams with two lengths, two noise levels and five
amplitudes. Noise block indices are disjoint from panels 0–59. Each
policy and each of the seven forced ages sees a clone of the same
17-word Fixed16 state and the same future observations. The B return
and novel C switches occur at windows 224 and 288. Comparisons hold
the pre-switch history fixed. Continuous runs for timing let each
policy carry its own state.

## Confirmation outcome

The 8RB improvement did not replicate. At the 2,746 novel C crossings
the primary difference was +0.1348 [−0.0855, +0.3627] RMSE units.
The interval admits both improvement and harm. The relative intervals
exclude the previous point estimates. This does not constitute a formal
test of a difference between the exploratory and confirmatory studies.

| Regret reduction against Fixed16 | Exploratory | Confirmation | Paired 95% interval |
|---|---:|---:|---:|
| Feasible | +4.37% | −4.57% | [−13.02%, +2.82%] |
| Unrestricted | +2.84% | −3.00% | [−8.39%, +1.87%] |

| Novel C | Feasible regret | Unrestricted | Mean RMSE | Pooled RMSE | All 64,768 pooled |
|---|---:|---:|---:|---:|---:|
| Fixed16 | 2.951 | 4.487 | 172.101 | 218.931 | 386.320 |
| Gram | 3.243 | 4.779 | 172.393 | 219.092 | 386.324 |
| 8RB | 3.085 | 4.622 | 172.236 | 218.849 | 386.318 |

| 8RB minus reference | Δ regret [95% CI] | Δ pooled RMSE [95% CI] | Wins / ties / losses |
|---|---:|---:|---:|
| Fixed16 | +0.135 [−0.085, +0.363] | −0.081 [−0.391, +0.235] | 463 / 1,959 / 324 |
| Gram | −0.157 [−0.406, +0.100] | −0.243 [−0.547, +0.072] | 451 / 1,810 / 485 |

Bootstrap percentile intervals use 10,000 paired draws, seed 41810.
Resampling entire panels yielded +0.135 [−0.081, +0.366] against
Fixed16 and −0.157 [−0.406, +0.098] against Gram for mean regret.
8RB beat Fixed16 on mean regret in 29 of 64 panels, and Gram in 38.
The 45 B return crossings produced feasible regrets of 0.191, 1.076
and 0.162 for Fixed16, Gram and 8RB. Only five B decisions differed
between 8RB and Fixed16. Their paired regret difference was −0.029
[−0.089, +0.003]. These sparse B results are secondary.

### Why the two error summaries move in different directions

The following breakdown by realized stopping time is exploratory.
In C the 463 wins saved a summed 1,403.61 RMSE units, while 324 losses
cost 1,773.89. Their difference of 370.28 divided by 2,746 gives the
primary contrast. Refits at ages 12, 13 and 14 contributed +383.12,
+65.78 and +134.57 respectively. The 71 refits at 15 contributed
−213.20. They also saved 61.51 million squared error units, enough
to lower the pooled RMSE despite the increase in mean regret.
These groups are selected by the policy. They do not establish the
benefit of forcing an age or changing the rule on these panels.

See [policy metrics](metrics.csv), [paired contrasts](contrasts.csv),
[panel estimates](panels.csv), [stops](stops.csv) and the
[post hoc accounting](diagnostic.csv).

## Throughput and numerical checks

The [rates by panel](throughput.csv) below are summarized in billions
of attempted samples per second. Each entry is the median of three
panel rates (60, 92 and 123). Each panel rate uses the median wall
time of 42 resident groups after warmup, excluding setup, transfers
and checks. Policy order rotates across panels. The three panels share
a single allocation. Small timing differences are descriptive.

| Lanes × length | Launch | Fixed16 | Gram | 8RB |
|---|---|---:|---:|---:|
| 4,000 × 250 | Async | 8.6202 | 8.6092 | 8.6509 |
| 4,000 × 250 | CUDA Graph | 8.6763 | 8.6574 | 8.7007 |
| 250 × 4,000 | Async | 0.6904 | 0.6913 | 0.6960 |
| 250 × 4,000 | CUDA Graph | 0.6907 | 0.6916 | 0.6963 |

[Slurm jobs](jobs.txt) 41442 and 41443 completed on the L4.
The native host checked 1,295,360 matched rows plus the timing runs,
1,850,523,520 i64 audit fields in total, with zero mismatches against
the CPU. Separate live state checks passed. All timing rows reported
only the two expected rollbacks at windows 95 and 245. Reanalysis from
the archive reproduced all six tables byte for byte.

## Offline audit

Run from the repository root with Python and NumPy. No GPU or training
inputs are needed to check the archived outcomes.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/confirm64
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-8rb-confirmation
d=$(mktemp -d)
tar xJf "$r/evidence.tar.xz" -C "$d"
cd "$d"
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
for f in metrics panels stops contrasts diagnostic throughput; do
    cmp "$f.csv" "$r/$f.csv"
done
```

See the [replay guide](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/confirm64/REPLAY.md)
for the file layout and L4 commands.
