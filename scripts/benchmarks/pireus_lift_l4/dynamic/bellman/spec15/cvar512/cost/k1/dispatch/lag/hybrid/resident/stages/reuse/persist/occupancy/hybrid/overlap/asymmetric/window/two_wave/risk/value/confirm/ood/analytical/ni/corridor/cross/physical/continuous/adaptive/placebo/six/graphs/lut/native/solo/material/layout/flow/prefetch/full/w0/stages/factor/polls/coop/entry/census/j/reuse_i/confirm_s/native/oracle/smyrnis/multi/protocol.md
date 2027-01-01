# Four-region replay on ds000102

Keep the 26 paired subjects. Include all four S4 ROI columns, excluding
the four nuisance regressors. Run 1 mean and sample SD per series,
quantize to 1/128 SD. Report pooled and regional Run 2 one-step RMSE.
Use paired percentile bootstrap by subject (all regions together),
50000 draws, seed 59273. Nominal intervals on previously inspected data.

A independent expanding affine AR2 + Run 1 calibrated EWMA.
B frozen affine VAR2 ridge on standardized Run 1, unit penalty on the
eight lag coefficients, intercept unpenalized, carry final lags.
C independent AR2 + GP2 Fixed16 quarter gain.
D same predictions through the four PIREUS signed dyads in one i64[16]
fast state. Pair regions 0/1 and 2/3 using complementary signs for
fast and velocity. E uses the same shared bank and the previous F
causal gain, gate and per-region rollback. Restore fast, velocity and
EMA after harmful raw interventions, preserving other channels. Keep
issued losses and advance evidence, AR history and gain statistics.

Clone the clean replay four times per person. Add 4 Run 1 SD to a
single source ROI at Run 2 indices 64 through 67. Compare all three
unperturbed forecasts bitwise on indices 65 through 145, report RMS
and peak changes. Positive response in VAR can be intended coupling.
Check the source responds, all earlier predictions match, and count
natural rollbacks only on clean data. Audit the full 16-word bank
immediately before tentative writes and after undo. Report sizeof
persistent prediction state per subject, including parameters, lags
and accumulators. Separate rollback scratch and exclude IO, debug
logs, calibration and execution workspace. No compression assumed.
