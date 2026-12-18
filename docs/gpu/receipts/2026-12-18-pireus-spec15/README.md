# One-sample speculative refit with exact rollback on L4

Every rejection restored the conservative state and eliminated excess
suffix error. The worst Late15 loss survived validation. It occurred
on a stream whose immediate forecast improved. This experiment does
not establish a tail advantage over Late15.

## Protocol

The [policy and endpoints](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/)
were fixed at bb31699a7. Synthetic panels 188–251 comprise 64,768 new
streams with noise blocks disjoint from panels 0–187. No policy was
retrained. Each replay starts from the identical Fixed16 history just
before B returns or C begins. All three arms use the same observations.
The original Late15 gate decides whether to predict sample 16 using
a provisional fit. Spec retains this fit only when its absolute error
on 16 is strictly smaller than the conservative error. Otherwise it
commits the Fixed16 update and retains the speculative error already
incurred. Scores include the entire first 250 predictions.

## Matched results

| Arm | Mean feasible regret | ES95 regret | Pooled RMSE | ES95 harm | Worst harm |
|---|---:|---:|---:|---:|---:|
| Fixed16 | 2.370 | 28.163 | 212.050 | 0 | 0 |
| Late15 | 2.297 | 27.027 | 211.719 | 1.313 | 65.963 |
| Spec | 2.382 | 28.530 | 212.044 | 1.188 | 65.963 |

These are the 2,760 C crossings. Feasible regret subtracts the lowest
first-250 RMSE among CPU forced refits at or after the first crossing
through age 16. Pooled RMSE combines squared error before taking the
square root. Harm is positive excess per-stream RMSE over Fixed16.
ES95 averages the upper 5% with fractional mass at the boundary.
Pointwise percentile intervals use 10,000 paired stream resamples,
seed 41812, with a fresh tail for each arm in each draw.

| Contrast | Mean regret difference [95% CI] | Pooled RMSE difference [95% CI] |
|---|---:|---:|
| Spec − Fixed16 | +0.012 [−0.038, 0.076] | −0.006 [−0.114, 0.104] |
| Spec − Late15 | +0.084 [−0.003, 0.239] | +0.325 [−0.015, 0.941] |

The ES95 harm contrast against Late15 was −0.125 [−0.427, 0.052].
ES95 regret increased by 1.503 [−0.049, 4.381]. All 24 B crossings
waited to 16 in every arm. See [metrics](metrics.csv), [subsets](subsets.csv)
and [paired intervals](contrasts.csv).

## Instantaneous and propagated losses

Relative to Fixed16 the first 15 predictions agree. The excess SSE
is the signed difference at 16 plus the signed difference over 17–250.
For additive RMSE contributions divide each signed difference by
250 times the sum of policy and reference RMSE on that stream.
Keep both signs for streams with net loss. Give zero weight to both
terms on wins and ties when measuring positive harm.

| C subset | Arm | Δ SSE at 16 | Δ SSE at 17–250 |
|---|---|---:|---:|
| 74 accepted | Both | −37,857,720 | +32,035,862 |
| 31 rejected | Late15 | +4,178,158 | −95,033,927 |
| 31 rejected | Spec | +4,178,158 | 0 |
| All 105 attempts | Late15 | −33,679,562 | −62,998,065 |
| All 105 attempts | Spec | −33,679,562 | +32,035,862 |

The 31 rejections include one tie at 16. Of those rejections, 16
would have improved total RMSE under Late15 and 15 would have hurt.
Among the 74 accepted improvements at 16, 21 lost on first-250 RMSE.
An exact rollback removes subsequent gains as well as losses.

| Positive harm ranking and scored policy | Sample 16 | Samples 17–250 | ES95 harm |
|---|---:|---:|---:|
| Late15, Late15 | −0.157 | +1.470 | 1.313 |
| Late15, Spec on the same weighted tail | −0.155 | +1.291 | 1.136 |
| Spec, Spec | −0.103 | +1.291 | 1.188 |
| Late15, Late15 among attempts | −0.741 | +25.578 | 24.836 |
| Spec, Spec among attempts | −1.245 | +24.549 | 23.304 |

Only 36 Late15 and 51 Spec crossings had positive harm, fewer than
the 138 observations in a 5% tail. Zero ties share the remaining
weight uniformly. The attempt-only tails contain 5.25 observations
by weight. The maximum in both policies was seed 225575395, accepted
after saving 32,121 SSE units at 16. It added 6,131,038 afterward,
giving −0.347 + 66.311 = 65.963 RMSE units up to rounding.
See [SSE and RMSE contributions](decomposition.csv), [tail attribution](tails.csv)
and [worst stream](extremes.csv).

## Verification

[Slurm accounting](jobs.txt) records CPU preparation 41736, pilot
41742 and complete L4 replay 41743. The [pilot](first.log) detected
a trace mismatch at sample 16 because logging happened after register
restoration. Commit fc6cd9ab9 moved the trace before restoration.
The decision rule and SSE accounting were unchanged. The final run
passed all 24 launches across 388,608 matched window evaluations.
The GPU trace matched the CPU on 17 state words and seven controller
fields immediately after 16, all 250 forecasts, 32 audit fields and
the final 17 live words. For every rejection, the CPU additionally
checked the boundary fields, every forecast except the already issued
one, and final state directly against Fixed16. Thus the checked suffix
has 31 × 234 = 7,254 exactly matching predictions. This is empirical
evidence on the measured windows. No runtime speed claim is made for
the instrumented kernels.

The [log](final.log) pins the compressed and uncompressed scores.
Rebuild instructions are in the benchmark directory. To reproduce all
six tables from the repository root with Python and NumPy, run

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-spec15
d=$(mktemp -d)
cp "$r"/{final.log,held.gz} "$d/"
cd "$d"
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
for f in metrics contrasts tails subsets extremes decomposition; do
    cmp "$f.csv" "$r/$f.csv"
done
```
