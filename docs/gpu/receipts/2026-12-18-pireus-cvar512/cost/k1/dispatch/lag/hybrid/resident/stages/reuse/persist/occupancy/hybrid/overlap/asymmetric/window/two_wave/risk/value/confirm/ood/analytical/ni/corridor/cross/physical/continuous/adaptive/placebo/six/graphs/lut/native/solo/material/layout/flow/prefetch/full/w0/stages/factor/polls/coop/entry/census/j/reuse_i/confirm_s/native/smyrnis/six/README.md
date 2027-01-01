# Smyrnis causal ablation · 2027-01-01 UTC

L4 pod gp2-six-0101 and GB10 job 65092 (COMPLETED, 0:0). The six
output files matched byte for byte. The 7,592 adaptive AR predictions
matched the CPU binary64 words. Independent least-squares refits differed
by at most 3.91e-14 Run 1 SD. GP2 states, result words and traces matched
the Sounio references. Both GP2 arms had zero natural eligibility and
zero natural rollbacks. The frozen baseline and full GP2 outputs also
matched the prior replay. Python launched PTX through the Driver API.

The same 26 bilateral insula pairs from ds000102 contributed 3,796
Run 2 forecasts per arm. Run 1 determined scaling, warmup and initial
fits. Each adaptive AR model used expanding affine OLS, carrying lags
across runs and adding observations only after prediction. Pooled RMSE
is in Run 1 SD. Percentile intervals resample paired participants 50,000
times with seed 59273. Hardware replicas contribute no additional pairs.

| Arm | RMSE | Paired full GP2 gain in % [95% CI] |
|---|---:|---:|
| Persistence | 1.02066 | 8.23 [5.08, 10.85] |
| Frozen AR(1) | 1.15405 | 18.84 [6.56, 30.21] |
| Adaptive AR(1) | 0.93296 | −0.40 [−2.48, 1.87] |
| Adaptive AR(2) | 0.91783 | −2.05 [−4.24, 0.14] |
| GP2 without fast correction | 1.06690 | 12.21 [3.22, 21.79] |
| Full GP2 | 0.93666 | reference |

Full GP2 minus adaptive AR(2) was +0.01883 [−0.00129, +0.03914],
with GP2 lower for 9/26 participants. The estimated original advantage
disappeared. The interval includes zero. The fast correction helped
within GP2. This retrospective comparison cannot establish equivalence
or isolate a benefit of speculative decisions. Secondary contrasts
have nominal intervals without multiplicity adjustment.

The result file gives point, lower and upper values. Retained absolute
gap divides (adaptive AR2 − full) by (frozen AR1 − full) within each
resample. That ratio can be unstable near a zero denominator. The
primary comparison uses adaptive AR2 as the relative reduction baseline.
Protocol SHA-256 recorded at 13:43:56 UTC before scoring
`d8a94fadc2f1f8bd51deca6532e47cb17832e445b316986504c38b56197de5f4`.
Sources and instructions are under confirm_s/native/oracle/smyrnis/six.
