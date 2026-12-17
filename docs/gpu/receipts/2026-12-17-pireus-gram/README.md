# Conditioning and energy before early AR(2) refits on NVIDIA L4

[Protocol and build](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/gram/README.md)
frozen at 962510e9d before GPU measurement. Synthetic panel 7 has 1,012
new paired streams and 20 strata. A reviews at 16, B at 10/12/16,
Dense and Gram at every sample from 10 through 16. N8 selection and
initial abstention at eight are unchanged. The early check applies
only when a stored slot replaces the active one.

All four require the same accumulated squared error on samples from 9
to exceed 32 times the slot variance. Gram also tests tr(G) >= 32 times
that variance and 8 det(G) >= tr(G)^2 before 16. The latter corresponds
to rho >= 0.5. These are heuristic thresholds, with no guarantee of
model validity. At 16 the original rejection rule applies regardless of
conditioning. A failed early test retains the previous predictor.

## First 250 delivered predictions

Pooled RMSE of online V4 and a V3 refit forked from the V4 state
immediately before each event. Positive gain means lower error.
Intervals are pointwise 95% paired bootstrap intervals over 10,000
common stratified seed resamples. Replicas do not add seeds.

| Policy | B return V3 | B return V4 | Novel C V3 | Novel C V4 |
|---|---:|---:|---:|---:|
| A | 114.56130 | 114.22399 | 381.54516 | 381.58650 |
| B | 114.56130 | 114.22399 | 381.95668 | 381.99742 |
| Gram | 114.56126 | 114.22391 | 381.52608 | 381.56705 |
| Dense | 114.56126 | 114.22391 | 382.02401 | 382.06517 |

At B return, Gram retains a gain over the cloned refit of 0.29447%
[0.18480, 0.39817]. It ties Dense in all streams. In C its gain over
the matched refit is −0.01074% [−0.02314, 0.00127]. No evidence of
complete elimination of transfer error.

| C reference V4 | Gram reduction % [95% CI] | Lower / equal / higher SSE |
|---|---:|---:|
| A | +0.00510 [−0.00381, 0.02077] | 6 / 998 / 8 |
| B | +0.11267 [−0.01062, 0.29623] | 10 / 990 / 12 |
| Dense | +0.13038 [−0.00079, 0.31989] | 12 / 988 / 12 |

Gram has the lowest point estimate in C. All three intervals include
zero. In particular, excluding one stream can reverse the comparison
against A (influence.csv). The data do not establish an accuracy
advantage. Dense controls for the higher frequency of checks.

## When the tests mattered

For the 41 late rejections in C, the first error crossing on Gram's
own trajectory occurred on average at 12.93. At that crossing all 41
passed the energy floor and 13 passed conditioning. Six more passed
conditioning later. The final decision occurred on average at 14.90.
Fourteen were early (4 at 11, 4 at 12, 1 at 13, 1 at 14 and 4 at 15).
Five passed at 16 and 22 reached the forced fallback. Dense had 36
early decisions and A had none. The energy floor never bound at the
first C crossing on this panel. Two late rejections at B both passed
at 15. The 794 immediate abstentions in C are outside this test.

The supplementary CPU replay in crossings.csv recomputes residuals
individually using the recalled slot from the pre-window state. It
records the trace, variance and rho at the first error crossing.
Rows with no crossing use zero placeholders. Tag 116 is forced at 16.
Jobs 41104 and 41105 reproduced the same sorted rows. The analysis
checks all 2,024 event tags and SSEs against GPU-verified outcomes.

## Reproduction

Madaros was rebuilt in CPU job 41100 with focused CMS tests including
E344 and E354. A and B reproduced their prior PTX byte for byte.
Job 41102 passed the nonzero canary and caught all 13 one-bit faults.
CPU tests cover 3,200 prefix perturbations plus targeted Gram cases.

From the repository root, extract the first score panel and all logs:

```bash
set -eu
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/gram
r=$PWD/docs/gpu/receipts/2026-12-17-pireus-gram
d=$(mktemp -d)
tar -C "$d" -xf "$r/evidence.tar.xz"
cp "$r/crossings.csv" "$d"
(cd "$d" && python3 "$b/report.py")
```

To regenerate the secondary replay separately, compile
`g++ -std=c++17 -O3 -fopenmp -static "$b/diagnose.cpp" -o "$d/diagnose"`
and run the executable on a CPU worker with 12 threads and 4 GiB.
Compare CSV rows by window and seed since thread order can vary.

## L4 measurements

Jobs 41103, 41110 and 41115 reproduced all scores across 96 cases.
All 4,814,400,000 audited CPU/PTX i64 words matched. There were
816,000 rollback executions with bit-exact restoration of all 16
learning words and cursor advance. Counts include replicated lanes
and timing runs. Reanalysis reproduced all summary tables.

V4 median Gsamples/s across three job medians (42 timed resident groups
per method and shape per job after warmup). Setup, transfers and audit
are excluded. The L4 reported 962 MiB free at startup.

| Policy | Replay 4000 × 250 | Replay 250 × 4000 | Async 4000 × 250 | Async 250 × 4000 |
|---|---:|---:|---:|---:|
| A | 8.60922 | 0.690485 | 8.58261 | 0.690228 |
| B | 8.57227 | 0.690628 | 8.51157 | 0.690286 |
| Gram | 8.61628 | 0.691082 | 8.55664 | 0.690594 |
| Dense | 8.54864 | 0.687893 | 8.51578 | 0.687494 |

The median Gram replay rates are within 0.1% of A on both shapes.
These measurements do not establish a general performance advantage.
