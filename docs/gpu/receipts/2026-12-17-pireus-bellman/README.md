# Can more data, richer features or a longer decision horizon help?

On the synthetic ABABC panel, fitted backward induction reduced mean
regret relative to one-step learning. The lowest observed regret came
from the 8× rich Bellman policy. Its advantage over Fixed16 remains
uncertain. Keep Fixed16 as the operational reference.

## Design

The [code and reproduction instructions](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/)
include the tree weights, PTX specialization, native Sounio evaluation
host and CPU reference. Every model fits six age-specific trees with the
same capacity, minimum leaf size and target clipping. G uses the Gram
statistics and variance. R adds cumulative residual energy, the latest
innovation and a coefficient stability proxy derived from the normal
equations. M uses the one-step advantage. B fits the advantage over
continuing with the later learned stops by backward induction. The
estimated continuation policy is trained in-sample. There is no claim
that this approximation recovers the optimal stopping policy.

| Training volume | Panels | Streams | Crossings | Eligible prefix rows |
|---|---|---:|---:|---:|
| 1× | 8–11 | 4,048 | 166 | 567 |
| 2× | +24–27 | 8,096 | 335 | 1,156 |
| 4× | +28–35 | 16,192 | 711 | 2,348 |
| 8× | +36–51 | 32,384 | 1,435 | 4,833 |

CPU jobs 41269, 41270 and 41268 generated training data. The 1×
records reproduced the [original development outcomes](../2026-12-17-pireus-counterfactual/)
including all seven forced refits. Job 41267 generated only hashes for
the test table and states before training. No test labels were used
to fit or choose models. Test panels 52–59 contain 8,096 fresh streams.
Noise blocks are disjoint across all 60 panel indices. The same two
noise settings, two lengths and five amplitudes occur in each panel.

At B return and novel C the evaluator starts each arm from the same
17-word Fixed16 state, with identical observations and two protected
lags. The 19 policies include the two requested baselines and the
[previous pooled Wait](../2026-12-17-pireus-wait/). Seven diagnostic
arms force refits after 10 through 16 observations. Error uses the first
250 delivered predictions, including the probe. Regret is the per-stream
RMSE difference from the best forced choice in hindsight. The feasible
oracle restricts choices to times after the error budget first crosses.
Both give identical policy contrasts. Pooled RMSE averages SSE before
taking the square root.

## Matched results

Of 8,096 C events, 348 crossed the common budget by age 16.
Only two B returns crossed, too few for reliable conditional inference.
All other events had identical SSE across policies.

| Training | G one step | G Bellman | R one step | R Bellman |
|---|---:|---:|---:|---:|
| 1× | 4.001 | 4.111 | 5.599 | 3.863 |
| 2× | 4.179 | 3.581 | 6.367 | 3.870 |
| 4× | 6.531 | 3.270 | 5.780 | 3.295 |
| 8× | 3.844 | 3.347 | 4.752 | 3.205 |

Entries are mean regret at C crossings. Bellman reduced regret in
seven of eight paired settings. Its effect includes fewer early refits.
For example, at 8× with rich features the one-step rule stopped by 12
on 61 events and waited until 16 on 198. Bellman did so on 27 and 253.

| Factor contrast, averaged over other factors | Δ regret | Paired 95% CI | Simultaneous 95% CI |
|---|---:|---:|---:|
| 8× minus 1× | −0.607 | [−1.421, 0.185] | [−1.567, 0.353] |
| R minus G | +0.483 | [−0.029, 1.108] | [−0.203, 1.169] |
| Bellman minus one step | −1.564 | [−2.486, −0.797] | [−2.592, −0.535] |

| Policy | Regret | Feasible regret | Pooled RMSE | All C pooled RMSE |
|---|---:|---:|---:|---:|
| Fixed16 | 3.299 | 2.145 | 198.503 | 385.670 |
| Gram | 3.876 | 2.722 | 198.948 | 385.680 |
| Previous pooled Wait | 4.075 | 2.921 | 199.244 | 385.687 |
| 8RB | 3.205 | 2.052 | 198.312 | 385.666 |

8RB minus Fixed16 gives −0.094 [−0.625, 0.430] regret and −0.191
[−0.799, 0.395] pooled RMSE. Against Gram the pointwise intervals
favor 8RB at −0.671 [−1.460, −0.061] and −0.636 [−1.400, −0.031].
Selecting the best of 16 cells is exploratory. The simultaneous regret
interval against Gram is [−1.793, 0.452], so these data do not establish
superiority over either baseline after selection.

Each of 10,000 bootstrap draws resamples whole paired streams with
replacement (seed 41809). Pointwise intervals use percentiles. The
additional simultaneous intervals use the 95th percentile of the maximum
absolute centered deviation divided by its bootstrap SD across each
family. Families include three main contrasts and, separately per metric,
32 comparisons of the 16 models to the two baselines. These intervals
condition on the fitted models and do not include training-set variation.

See [metrics](metrics.csv), [pointwise comparisons](contrasts.csv),
[main effects](effects.csv), [simultaneous intervals](simultaneous.csv)
and [stopping counts](stops.csv).

## L4 execution and verification

Two excluded pilot timings caught V3 inconsistencies. In job 41281
the PTX used the current predictor for the gradient while the CPU used
the frozen retrieved slot. In job 41282 the innovation still depended
on which predictor V3 or V4 used. Both features now use the retrieved
slot in both implementations. The frozen model weights were unchanged.
The full V4 matched evaluation was repeated after the correction, using
the same kernel hashes as the final timing pass.

The timing host ran continuous V4 histories on panel 52 with paired
V3 forks. For each policy and shape it used both noise levels, reversing
the order of policies between them. Each rate is 16 million attempted
samples divided by the median wall time of 42 resident groups, excluding
two warmups per table, uploads, scoring and checks. Each group contains
16 windows. Short windows repeat 256 distinct inputs across 4,000 lanes.
The long shape uses 250 lanes. All rates share one allocation and one
pass per table. Small throughput differences are descriptive. The
continuous RMSE columns cover only panel 52, separately from the
matched evaluation above.

| Policy | 4,000 × 250 async | Graph | 250 × 4,000 async | Graph |
|---|---:|---:|---:|---:|
| Fixed16 | 8.6072 | 8.6568 | 0.6901 | 0.6904 |
| Gram | 8.4152 | 8.4911 | 0.6909 | 0.6912 |
| Previous pooled Wait | 8.4322 | 8.5412 | 0.6871 | 0.6875 |
| 8RB | 8.6169 | 8.6578 | 0.6956 | 0.6961 |

Rates in billions of samples per second. See [all 19 policies](throughput.csv)
and [Slurm accounting](jobs.txt). No retraining occurs on device.
The PTX and C++ reference are specialized offline. The Sounio ELF
launches each kernel through the CUDA driver.

Final jobs 41291 (timing) and 41292 (matched) completed with zero
CPU/PTX differences across 3,832,623,744 audited i64 fields and the
separate live state checks. The 420,992 matched rows reproduced job
41286 byte for byte. The timing scores showed only the expected rollback
windows 95 and 245. All 16 model-specific CPU prefix suites passed.
Rebuilding in the original directory reproduced both binary manifests.
Offline retraining and reanalysis reproduced the model and all six CSVs.

## Reproduce the tables

Run from the repository root with NumPy. The archive contains the
development rows, matched and timing logs and scores, and CPU suffix
test output. The [benchmark guide](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/)
also describes rerunning on the L4.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman
r=$PWD/docs/gpu/receipts/2026-12-17-pireus-bellman
d=$(mktemp -d)
tar xJf "$r/evidence.tar.xz" -C "$d"
cd "$d"
python3 "$p/train.py"
cmp models.json "$p/models.json"
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
for f in metrics contrasts effects stops simultaneous throughput; do
    cmp "$f.csv" "$r/$f.csv"
done
```
