# Prospective two-veto factorial on NVIDIA L4

Protocol 3d79225a9 froze both predicates and the metrics before generating
panels 508–1019. See [reproduction instructions](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/factor512/REPLAY.md).
Jobs 42124–42127 generated matched histories. Job 42129 replayed all five
arms for 518,144 synthetic streams at two windows each. All 320 arm/batch
comparisons passed. The full stream and block hashes were verified before
retaining all crossings. The noise block check covered panels 0–1019.

## Novel C

21,833 eligible crossings. Harm is positive excess first-250 RMSE over
Fixed16. Regret uses the best feasible single refit after the crossing
through age 16. ES99 includes fractional boundary mass.

| Arm | Mean regret | ES99 regret | ES99 harm | Max harm | Additional vetoes | False | Rollbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed16 | 2.53965 | 104.28971 | 0 | 0 | 0 | 0 | 0 |
| Spec | 2.57032 | 106.24669 | 7.19882 | 275.60066 | 0 | 0 | 189 |
| Spectral | 2.53841 | 104.23713 | 4.06673 | 39.76413 | 7 | 0 | 196 |
| Forced | 2.56985 | 106.24669 | 7.15354 | 275.60066 | 1 | 0 | 190 |
| Both | 2.53794 | 104.23713 | 4.02136 | 39.76413 | 8 | 0 | 197 |

Maximum regret was 350.09103 in every arm. Of 522 original acceptances,
176 lost to Fixed16. The two rules act on disjoint coefficient classes.
All eight interventions in eight distinct panels improved over both
acceptance and Fixed16. The rules missed 168 harmful acceptances. Every
rollback restored the state at 16, forecasts 17–250 and final state
bitwise while retaining the prediction already delivered at 16.

Both vs Spec reduced ES99 harm by 44.14% and worst harm by 85.57%.
The supplementary paired panel bootstrap gave an ES99 harm difference
of −3.1775 (95% interval −6.5934 to −0.7485). Mean regret changed by
−0.03238 (−0.06728 to −0.00761) vs Spec and by −0.00171 (−0.01479 to
0.01138) vs Fixed16. The incremental benefit vs Spectral relied entirely
on seed 672269260. The ES99 harm difference of −0.04538 has an interval
of −0.13763 to 0. The rarity of interventions limits precision.

The original worst harm, seed 794952492, was vetoed by Spectral. The
remaining worst harm was seed 748815263 with coefficients (14,0) and
(11,0) on the scale of 16. The observed absence of false vetoes provides
limited evidence about future rates.

## B return

All 221 crossings had identical decisions across arms and zero triggers.
Mean regret was 0.21859 and ES99 regret was 3.56136. This sample gives
no information on veto effectiveness during B triggers.

See [metrics](metrics.csv), [interventions](vetoes.csv), [paired
contrasts](paired.csv) and the [L4 run log](final.log).
