# AR(2) residual prediction on Smyrnis · 2027-01-01 UTC

L4 pod gp2-resid-0101 and GB10 job 65108 (COMPLETED, 0:0).
All nine output files matched byte for byte. CPU and PTX agreed on
15,184 forecast words, the GP2 traces and final states. The expanding
affine AR(2) outputs reproduced the prior six-arm replay exactly.

Same 26 ds000102 bilateral insula pairs. Run 1 supplied scaling, initial
fits and correction warmups from causal innovations starting at index 32.
Run 2 contributed 3,796 one-step forecasts per arm. Pooled RMSE is in
Run 1 SD. Paired percentile intervals use 50,000 resamples of people
(seed 59273). This is retrospective. Intervals are nominal.

| Arm | RMSE | Reduction vs AR(2), % [95% CI] | Wins |
|---|---:|---:|---:|
| AR(2) | 0.91783 | reference | — |
| Scalar EWMA | 0.90914 | 0.95 [−0.22, 2.13] | 14 |
| GP2 Fixed16 | 0.96990 | −5.67 [−8.43, −3.13] | 4 |
| GP2 Fixed16 with gate and rollback | 0.95283 | −3.81 [−4.96, −2.66] | 2 |

The gate issued 760 corrections and rolled back 426 tentative updates
across 26 participants. Each changed at least one word. All three words
(fast, velocity, error EMA) were restored exactly on each rejection and
carried into the next step. AR history and gate evidence continued.
The issued prediction stayed in the score. The gate reduced RMSE by
1.76% [−1.17, 4.63] versus ungated GP2. Neither GP2 arm improved AR(2).

For unrounded residual r and issued correction c, the MSE change is
mean(c²) − 2 mean(r c). The terms were 0.21865 and 0.12036 without
the gate, 0.17993 and 0.11446 with it. The positive alignment was too
small relative to the squared correction. This descriptive decomposition
does not test a different gain or rule out residual predictability.

Protocol SHA-256 at 14:00:42 UTC before scoring
`62befbd454d7999f5879c84d8d12565646f06b332e69ae21b6236e478a275bab`.
See result for point estimates and interval endpoints, input.sha for
the package and the two device logs for output digests. Reproduction
scripts are under confirm_s/native/oracle/smyrnis/residual.
