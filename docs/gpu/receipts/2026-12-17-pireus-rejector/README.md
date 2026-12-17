# Guarded AR(2) memory selection on NVIDIA L4

Frozen implementation and [protocol](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/rejector/README.md)
at aa1c26286. Synthetic ABABC, panel 3, 1,012 fresh paired streams across
20 strata. V4 retrieves a stored predictor on a recognized switch. V3
refits on that prefix. Both refit on abstention. F8 already had relative
novelty detection. N8 introduces a per-slot absolute test after excluding
the first two targets from AR statistics. NS can wait for 16 or 32
observations in ambiguous windows. All delivered predictions count.

## First 250 samples

Each cell shows pooled RMSE of V3 cloned from V4 immediately before the
window, V4 RMSE, and percent reduction with a pointwise paired 95% CI.
The same 10,000 stratified seed draws apply throughout. See paired.csv
for continuous V3, comparisons across policies and absolute intervals.

| Policy | Return to B (224) | New C (288) |
|---|---|---|
| F8 relative | 174.359 → 123.232, +29.323% [26.191, 32.443] | 386.301 → 400.076, −3.566% [−4.942, −2.313] |
| G8 guarded | 114.174 → 113.796, +0.331% [0.245, 0.434] | 403.443 → 424.176, −5.139% [−6.746, −3.668] |
| N8 guarded with abstention | 114.312 → 113.965, +0.304% [0.238, 0.385] | 392.682 → 394.072, −0.354% [−0.873, −0.009] |
| NS sequential | 114.049 → 113.702, +0.303% [0.237, 0.384] | 392.598 → 393.990, −0.355% [−0.873, −0.010] |

N8 V4 improves B over F8 V4 by 7.520% [4.705, 10.543]. Guarding also
improves refitting, so the gain attributable to retrieval falls by
29.019 percentage points [25.880, 32.156]. In C the relative gain
improves by 3.212 points [1.856, 4.663] and clears the specified −1%
margin against the matched refit. Negative transfer remains detectable.
The direct C improvement over F8 V4 is uncertain at 1.501% [−0.855,
3.728]. Relative to the original continuous F8 V3, N8 V4 in C scores
−2.012% [−4.289, 0.128]. Only comparisons within each fork hold the
entire preceding state constant.

N8 abstains 38 times in B and 798 times in C. All abstentions have
identical fork and V4 SSE. In C the full panel has 15 wins, 938 ties
and 59 losses. Exploratory breakdown in impact.csv shows two losses
among 50 streams with length 4,000, noise 8× and amplitude 1,024 account
for 261,896,008 of 276,668,344 net excess SSE (94.66%). This share uses
signed differences including wins. All seeds remain in the estimates.
NS stops at eight in 997 B and 993 C streams. Further tuning requires
another panel.

## Execution and verification

Slurm 40587 rebuilt Madaros and checked CMS including E344 and E354.
L4 job 40588 passed the nonzero canary and detected all 13 injected
bit flips. Jobs 40589, 40592 and 40593 reproduced all scores across
96 cases with 4,814,400,000 matching i64 audit words including forks.
816,000 rollback executions restored the 16 learning words bit for bit
while advancing the cursor. These counts include tiled lanes and repeats.

V4 CUDA Graph replay throughput in Gsamples/s, median across the three
job medians of resident wall time rates (42 groups per shape per job,
16M samples per group). Excludes setup, transfers and audit. See
throughput.csv for asynchronous launches and ranges. The L4 had 962 MiB
free at startup. These are same-kernel comparisons under observed load.

| Chains × steps | F8 | G8 | N8 | NS |
|---|---:|---:|---:|---:|
| 4000 × 250 | 9.6842 | 9.6843 | 9.6865 | 9.1605 |
| 250 × 4000 | 0.79636 | 0.79635 | 0.79642 | 0.79249 |

To reproduce the tables from the repository root, extract into scratch.

```bash
set -eu
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/rejector
d=$(mktemp -d)
tar -C "$d" -xf docs/gpu/receipts/2026-12-17-pireus-rejector/evidence.tar.xz
(cd "$d" && python3 "$b/report.py" && python3 "$b/check_fixed.py")
```

The archive contains the first score panel, all job logs and legacy
oracle scores. The previous probe PTX compared byte for byte and the
original oracle agreed on all 2,024 F8 numerical outcome rows.
