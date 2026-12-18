# Frozen prospective 2×2 confirmation

Use synthetic panels 508–1019 inclusive, paired B and C windows, both lengths
and both noise levels. Keep the original Spec decision and Fixed16 history.
Use the spectral and two-step forced-response tests from 5ad9989bd as-is.
Veto only an original acceptance. Combine by logical OR. Neither test
reads the future. Charge the delivered sample 16 and restore Fixed16 on
rejection. Check the state after 16, remaining forecasts through 250
and final state bitwise.

Primary set C crossings, report B separately. Score RMSE250. Report
mean signed regret vs the best feasible single refit at ages 10–16
from first crossing. Compute ES99 (fractional upper 1%, zeros included)
and maximum for regret and for positive excess RMSE vs Fixed16.
Count false vetoes when rollback hurts compared with keeping the
accepted forecast, ties separately. Also count vetoed wins vs Fixed16.
No tuning, panel exclusions or policy changes based on outcomes.
