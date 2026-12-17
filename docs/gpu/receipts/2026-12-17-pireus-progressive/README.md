# Shared-budget early stopping for synthetic AR(2) recall

[Protocol and reproduction](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/progressive/README.md)
frozen at 4dd0fc292 before measurement. Panel 5 has 1,012 fresh streams
in 20 strata with the same synthetic ABABC schedule. N8 selects at 8.
After a recognized switch only, test the frozen slot on observations
starting at 9. Both kernels use a single sum of squared errors with
strict threshold 32 times historical slot variance. Progressive checks
at 10, 12 and 16. Fixed checks only at 16. A crossing refits the guarded
prefix, resets fast adaptation and affects the next prediction.
All delivered predictions count in first-250 pooled RMSE.

For identical inputs and starting state, nonnegative squared errors
imply the two rules agree on whether to stop by 16. At B and C the CPU
oracle also runs fixed from the progressive state, asserts this property
and compares full rows if no early stop occurred (after normalizing the
age tag). Online trajectories can diverge following an early stop.

All 95% intervals use 10,000 common paired seed resamples stratified by
shape, noise and amplitude. Intervals are pointwise. Tiled lanes and
timing replicas do not increase the statistical sample size.

## Accuracy

| Event | Fixed V4 | Progressive V4 | RMSE reduction % [95% CI] |
|---|---:|---:|---:|
| B return | 113.32484 | 113.32484 | 0 [0, 0] |
| New C | 387.99572 | 387.57594 | 0.10819 [−0.01653, 0.34496] |

In B every seed has equal SSE. No late rejection occurs. Against the
device-cloned V3 refit (113.69498), both retain a gain of 0.32556%
[0.25783, 0.41495]. In C the matched V3 refits score 388.18230 and
387.76234. Retrieval gains are 0.04806% [−0.00211, 0.13215] and
0.04807% [−0.00233, 0.13220]. There is no clear difference between
policies in C. The matched forks and continuous V3 are reported
separately in paired.csv.

Both policies reject 41 times after the initial selection in C.
The progressive policy saves 98 observations across those 41 decisions
(mean age 13.61 vs 16). Each saved observation means one prediction
using an earlier refit. The full workload stays the same size.

| Progressive stop | Count | Lower SSE than fixed | Equal | Higher | Sum of SSE differences |
|---|---:|---:|---:|---:|---:|
| 10 | 9 | 3 | 0 | 6 | +2,072,386 |
| 12 | 11 | 5 | 0 | 6 | −84,442,325 |
| 16 | 21 | 0 | 21 | 0 | 0 |

Only 20 C outcomes changed, with eight improvements, twelve regressions
and 992 ties overall. Magnitudes explain why pooled RMSE can fall despite
more regressions. Stop-age groups are selected by the observed trajectory
and cannot establish which fixed timing would be best.

## Audit

CPU Slurm 40652 rebuilt Madaros and passed the focused CMS tests (E344
and E354). The original fixed PTX reproduced byte for byte. L4 job
40654 passed the nonzero initial state control and detected 13 injected
one-bit discrepancies. CPU tests covered 2,400 prefix cases plus strict
budget ties and changes to the suffix following an early decision.

Replay the archived logs and first score panel from the repository root:

```bash
set -eu
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/progressive
d=$(mktemp -d)
tar -C "$d" -xf docs/gpu/receipts/2026-12-17-pireus-progressive/evidence.tar.xz
(cd "$d" && python3 "$b/report.py")
```

L4 jobs 40655, 40657 and 40663 completed all 48 cases with identical
per-stream scores across replicas. All 2,407,200,000 audited CPU/PTX
i64 words matched. The 408,000 rollback executions restored all 16
learning words bit for bit while advancing the cursor. Counts include
tiled lanes and repetitions. Reanalysis from the archive reproduced
every CSV table.

Median V4 throughput in Gsamples/s across three job medians (42 groups
per method and shape per job, resident wall time excluding setup,
transfers and audits). The L4 reported 962 MiB free at startup.

| Chains × steps | Fixed replay | Progressive replay | Fixed async | Progressive async |
|---|---:|---:|---:|---:|
| 4000 × 250 | 8.67593 | 8.65715 | 8.61756 | 8.59699 |
| 250 × 4000 | 0.690636 | 0.690565 | 0.690308 | 0.690222 |
