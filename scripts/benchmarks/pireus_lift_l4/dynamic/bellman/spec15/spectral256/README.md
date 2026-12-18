# Frozen spectral veto confirmation

Freeze e8c737e18 diagnostic/guard.sio and the parent Spec and Fixed16
models. Use panels 252 through 507 in order with the same paired
histories, two lengths and both noise levels. No exclusions or tuning.
Evaluate C crossings first, B separately. Charge the delivered prediction
at 16. Veto an original acceptance only for unit radius at age 15 and
strict contraction at 16. Compare state after 16, subsequent predictions
through 250 and final state against Fixed16 on every rejection.

Report mean feasible regret (RMSE250 minus the best feasible single
refit at ages 10 through 16 from the first crossing), ES99 and maximum
of that regret and of positive excess RMSE250 vs Fixed16. Use fractional
upper 1% mass including zeros. Keep signed regret if a hybrid beats the
single-refit oracle. False veto means the original accepted Spec would
have beaten rollback on the identical suffix. Count ties separately.
Report comparisons against Fixed16 as well. No refitting on outcomes.
