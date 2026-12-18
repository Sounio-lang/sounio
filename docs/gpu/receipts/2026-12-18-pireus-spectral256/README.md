# Prospective synthetic confirmation on NVIDIA L4

Protocol 72bd242f2 froze the marginal-to-contracting veto before fixture
generation. See [replay instructions](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/spectral256/REPLAY.md).
CPU jobs 41830 and 41835 generated disjoint panels 252–507. The block
check covers panels 0–507. Job 41838 checked the first batch. Job 41844
checked the old seed with the new kernels. Only job 41845 contributes
to estimates, with 259,072 streams and two matched windows per stream.

| C, 10,874 crossings | Mean feasible regret | ES99 regret | Max regret | ES99 harm | Max harm | Rollbacks |
|---|---:|---:|---:|---:|---:|---:|
| Fixed16 | 2.72997 | 115.30234 | 341.44854 | 0 | 0 | 0 |
| Spec | 2.74536 | 116.93575 | 341.44854 | 6.21209 | 147.42964 | 96 |
| Guard | 2.70806 | 115.13343 | 341.44854 | 2.51309 | 21.54793 | 100 |

Harm means positive excess first-250 RMSE over Fixed16. Feasible regret
uses the best eligible single refit on the same stream. ES99 averages
the upper 1% with fractional mass. B had 137 crossings and no triggers.
All three means were 0.16685 there, with ES99 regret 2.83009.

Of 267 original acceptances on C, 95 lost to Fixed16. Four spectral
vetoes across three panels avoided four losses. Each also beat Fixed16
after charging the delivered forecast. Zero false vetoes and zero ties
among four interventions leave substantial uncertainty. The 91 other
harmful acceptances remain. Worst residual harm was seed 340918943
with fits (13,0) and (12,0), both strictly contracting. Observations
are synthetic and the difference in means relies on very few events.

All 96 arm-by-block comparisons passed. Every rollback matched Fixed16
on boundary state, suffix forecasts through 250 and final state.
See [log](final.log), [vetoes](vetoes.csv) and [metrics](metrics.csv).
The Slurm output stream lost its footer after the raw score hash.
Both raw and compressed hashes were independently read on the cluster
and checked against local data using [remote.sha256](remote.sha256).
The retained crossings.gz reproduces the tables. Full noncrossing rows
were checked for equal SSE and no action before compacting.
