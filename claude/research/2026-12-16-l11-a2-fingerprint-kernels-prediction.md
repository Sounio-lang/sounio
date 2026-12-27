# L11/A2 fingerprinting kernels: prediction

Written 2026-12-16, before the module was compiled or any result computed.
No fingerprinting quantity is computed on ds003720 here. That is A3, and it needs its own pre-registration.

## Object

`stdlib/fmri/fingerprint.sio`: repetition residual (`E_D` of G0 v3), functional connectivity (FC) with a standard error, I_diff with an exact label permutation, cross-fitted regression (`E_L`, `E_T`), encoding r with a noise ceiling, clip permutation and clip bootstrap.

## Choices, with their source

| Choice | Value | Source |
|---|---|---|
| Residual | each repetition minus the mean of the other three, slope 1 | G0 v3 (`E_D`) |
| FC and I_diff | Pearson, Fisher z, upper triangle; I_self - I_others | G0 code |
| Missing tail | only phases present in all four repetitions are used: 145 of 150 | A1 receipt: 595 s per run |
| FC standard error | Bartlett product of autocorrelations, lags inside a repetition only, degrees of freedom times (R-1)/R | derived here |
| Noise ceiling | signal power from repetitions, CCmax = sqrt(SP / var(mean)) | Schoppe et al. 2016; chosen here |
| Bootstrap unit | the clip with its four repetitions, same draw for all subjects | chosen here; all five subjects heard the same order |

The text of Spec v2 D4 and v1 M5 was not available to this lane.

Reason for (R-1)/R: the four residuals of one phase sum to zero, so a fraction 1/R of the samples carries no information. E_D = R/(R-1) times the deviation from the repetition mean, so the scale does not change FC.

## Predictions

- **P1 (twin).** Sounio and an independent C++23 twin agree to 1e-12 (relative, floor 1) on every kernel output of the synthetic test, and exactly on permutation counts.
- **P2 (promotion).** On the G0 v3 generator, I_diff of `E_D` from the stdlib equals column 76 of the G0 code to 1e-12, in all 55 cells.
- **P3 (standard error).** Null edges, AR(1) with rho = 0.6, design 3 runs x 4 repetitions x 145 s: mean stated SE within 5 % of the empirical SD of Fisher z after `E_D`. Without the (R-1)/R factor the SE is too small by a factor sqrt(3/4) = 0.866, within 3 %.
- **P4 (truncation).** With 145 phases the median bias of `E_D` against T3, both truncated alike, stays below 1 % in 55/55 cells. The truncated I_diff is slightly smaller than the 150-phase I_diff in most cells.
- **P5 (permutation).** Five identifiable subjects give p = 1/120, the smallest value this design can reach. Under exchangeable subjects, P(p <= 0.05) <= 0.05 plus Monte Carlo error.
- **P6 (ceiling).** With known signal power the median ceiling is within 2 % of truth. With no signal, between 40 % and 60 % of units are refused, and none is given a ceiling by clamping.
- **P7 (bootstrap).** The bootstrap SE of I_diff is within a factor [0.8, 1.25] of its sampling SD. The bootstrap mean lies below the estimate, because repeated clips add no information, so a percentile interval would be biased. No interval is offered unless this is measured and corrected.

Gates: P1 to P6. P7 decides only whether an interval may be published later.
