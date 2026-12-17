# Matched AR(2) refit times on NVIDIA L4

[Protocol and file format](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/counterfactual/README.md)
frozen at c6694688b before opening panels 8–15. The sample comprises
8,096 synthetic ABABC streams, two events per stream. At window 224
(return to B) and 288 (novel C), the native Sounio host copies the 17
live A state words from GPU memory and restores them for every fork.
The same device input is reused, with the same two protected lags.
Replaying the common prefix gives the same pre-switch history. A
continues from its own state only. This measures a one-window decision
conditional on A history. It does not compare whole online histories.

A checks at 16. B checks at 10, 12 and 16. C checks at 12 and 16.
D checks like B but uses persistence until a fit at 12 if it rejects
at 10. Dense checks at each age 10–16. Gram checks like Dense with
rho >= 0.5 and trace >= 32 times slot variance, falling back at 16.
All six require a crossing of the same cumulative error budget.
Seven additional GPU branches force a refit on a retrieved switch
after each age 10–16 even when evidence has yet to cross. These are
diagnostics. The operational kernels match their previous PTX hashes.

The main analysis includes switches crossing by age 16. This event
is determined from the frozen slot on the unchanged input path.
A secondary association analysis includes all retrieved switches.
The common future covers samples 17–250. The post-fit evaluation
covers t+1 through 250. Policy losses include all first 250 delivered
predictions, so delay and the initial probe count. Each bootstrap
draw samples whole trajectories with all seven alternatives linked.
Intervals are pointwise percentiles from 10,000 such draws.

## Verification

CPU Slurm 41164 rebuilt Madaros with the focused E344/E354 and CMS
checks. Job 41166 tested the host on old panel 0. Jobs 41168 and 41178
ran development and held-out panels on the L4. Each table runs the
resident A baseline, V3 controls and 24 additional matched launches.
The audit compares all 32 result words in each matched row, including
the forced-prefix SSE, SSE at 16, Gram trace and determinant. The
report checks score hashes and validates replay of the 0.5 rule
against its actual GPU branch. Other thresholds are offline selections
from the measured forced branches. All figures are synthetic.

Reproduce from the repository root with NumPy and SciPy:

```bash
set -eu
d=$(mktemp -d)
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/counterfactual
tar -C "$d" -xf docs/gpu/receipts/2026-12-17-pireus-counterfactual/evidence.tar.xz
(cd "$d" && OPENBLAS_NUM_THREADS=1 python3 "$b/report.py")
```

## Does conditioning predict future error?

Of 8,096 entries into C, 672 switched slots and 346 crossed the error
budget (164 development, 182 test). Among the 182 test crossings, mean
within-stream Spearman correlation of rho with post-fit RMSE across
the seven ages was −0.312 [−0.382, −0.241]. For the common future
it was −0.322 [−0.396, −0.248]. After removing stream and age means
from rho and log RMSE the latter correlation was −0.146
[−0.215, −0.078]. These describe association, conditional on crossing.

An additional exploratory regression (forecast.csv) fits log RMSE
on development streams with seven age indicators, shape, noise and
log2 amplitude, then adds rho. On the 182 test crossings the reduction
in prediction error on the log scale was 0.26% [−0.83, 1.36] on
the common future. Across all 337 test switches in C it was 1.38%
[0.15, 2.61]. Intervals resample test streams with fitted coefficients
fixed. The more precise result in the wider population does not
establish incremental predictive power in the smaller decision set.
In B only three switches crossed and all six policies agreed. Across
all 6,868 B switches the common-future mean rank correlation was
0.007 [−0.002, 0.016], excluding 171 constant-rank streams. Three
crossings cannot support a B-specific timing conclusion. Degenerate
correlation resamples are excluded from percentile calculations.

## Threshold transfer

The development minimum among nine thresholds was 0.25 (199.914 vs
201.979 at 0.5). In held-out C crossings, 0.25 scored 217.206 vs
203.489 at 0.5. The selected rule lost 6.74% [1.71, 12.76] against
0.5. Gram at 0.5 improved over Dense by 7.68% [3.29, 12.38] but
scored −0.32% [−0.85, 0.03] against fixed 16 (202.833). No unique
optimal threshold is established. The minimum forced age on pooled
data is descriptive and was not used for threshold selection.

## Regret

Mean of per-stream first-250 RMSE differences on the 346 C crossings.
The first comparator can refit at any age 10–16. The second waits for
the first crossing before choosing retrospectively. A and Gram trade
places for pooled RMSE vs mean regret because pooling weights larger
errors more heavily. See regret.csv for intervals and test-only splits.

| Policy | Pooled RMSE | Regret vs any age | Regret after crossing |
|---|---:|---:|---:|
| A | 202.901 | 4.507 | 3.532 |
| B | 219.083 | 13.141 | 12.165 |
| C | 209.611 | 8.012 | 7.037 |
| D | 209.242 | 7.865 | 6.890 |
| Gram | 202.775 | 4.739 | 3.764 |
| Dense | 221.802 | 15.356 | 14.381 |

Hindsight pooled RMSE was 195.018 over all ages and 195.876 over
feasible ages. Across all 8,096 C entries, including those unaffected
by timing, A and Gram scored 388.676 and 388.673. All policies scored
112.984 at B return. The results concern synthetic signals and do
not certify a universal learning rule.
