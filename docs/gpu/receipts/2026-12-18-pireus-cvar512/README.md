# Prospective CVaR grid, synthetic PIREUS C and B

Freeze 970f142fa preceded fixture generation for panels 1020–1531.
[Replay and data format](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/REPLAY.md).
The cohort comprised 518,144 streams. The L4 replay used all 22,103
eligible crossings, with identical starting states and futures for all
12 policies. CPU jobs 42244–42247 generated inputs and 42257 checked
and packed them. Pilot 42253 failed JIT compilation due to a duplicate
PTX register name. Pilot 42256 passed after renaming it. Only L4 job
42268 contributed estimates. It completed all 12 arms in 18 seconds.

## Novel C

There were 21,835 crossings and 486 acceptances by the frozen pair of
vetoes. CVaR challenged only these acceptances. Here k denotes the number
of largest signed losses across 16 cyclic prefix rotations. These are
stress scenarios without a calibrated probability interpretation.
Harm is positive excess RMSE250 vs Fixed16. Regret is signed excess over
the best feasible single refit. ES99 averages exactly the upper 1% of
crossings including fractional mass and zeros.

| Horizon | k | ES99 harm | Max harm | Mean regret | Helped | False | Total rollbacks |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed16 | – | 0 | 0 | 2.56337 | – | – | 0 |
| Two vetoes | – | 3.07124 | 32.68672 | 2.55095 | – | – | 181 |
| 8 | 1 | 1.78606 | 27.06039 | 2.54264 | 95 | 68 | 344 |
| 8 | 2 | 1.89279 | 27.06039 | 2.54241 | 83 | 59 | 323 |
| 8 | 4 | 1.99924 | 27.06039 | 2.54337 | 69 | 49 | 299 |
| 8 | 8 | 2.30491 | 32.68672 | 2.54456 | 54 | 31 | 266 |
| 8 | 16 | 2.59151 | 32.68672 | 2.54590 | 23 | 11 | 215 |
| 16 | 1 | 1.54671 | 27.06039 | 2.53884 | 109 | 67 | 357 |
| 16 | 2 | 1.68878 | 27.06039 | 2.53915 | 102 | 63 | 346 |
| 16 | 4 | 1.88977 | 27.06039 | 2.54118 | 82 | 53 | 316 |
| 16 | 8 | 2.00379 | 27.06039 | 2.53989 | 66 | 30 | 277 |
| 16 | 16 | 2.53486 | 32.68672 | 2.54516 | 32 | 10 | 223 |

H16K1 reduced ES99 harm by 49.64% and worst harm by 17.21% vs the
two-veto policy. H16K8 reduced ES99 harm by 34.76%, with 37 fewer
false vetoes than H16K1. Their post hoc paired difference (K1 minus K8)
in mean regret was −0.00105, 95% interval [−0.00598, 0.00390]. The ES99
harm difference was −0.4571 [−0.7528, −0.2126]. The 10,000 panel bootstrap
intervals are pointwise. Selection on this grid needs fresh confirmation.
The new worst harm at H16K1 and H16K8 was seed 1612841481.

ES99 regret was 101.29228 for the two-veto policy and 101.26676–101.26814
for the CVaR variants. Maximum regret stayed 326.60992. The 268 B crossings
had no triggers and identical outcomes for every policy.

## Verification

All 12 CPU/PTX comparisons passed including signed top-k sums and budgets
for the ten CVaR policies. The 2,966 rollbacks across those ten arms count
repeated events separately. Every rollback matched Fixed16 at the boundary,
through the remaining 234 forecasts and in the final state. The paid
sample 16 remained charged. See [metrics](metrics.csv), [decisions](decisions.csv),
[intervals](paired.csv) and [L4 log](final.log). Run plot.py in the
receipt directory for the Portuguese chart.
