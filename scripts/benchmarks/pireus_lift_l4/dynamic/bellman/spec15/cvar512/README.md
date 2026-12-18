# Prospective CVaR factorial

Freeze before generating panels 1020–1531. Use all eligible crossings
from the same matched histories as factor512 at both lengths and noise
levels, C primary and B separate. Keep Fixed16 and the frozen two-veto
policy as references. Only challenge its surviving acceptances.

For each prefix, simulate the same 16 cyclic shifts of y1..16 for both
forecasts. Accumulate signed speculative minus Fixed16 squared loss
at 8 and 16 future steps. For each horizon rank the 16 scenarios by
that loss and veto iff the sum of the worst k exceeds k times the paid
saving at 16, for k in 1, 2, 4, 8, 16. Keep equality. No refitting or
outcome-dependent thresholds. These are empirical stress scenarios.

Charge the paid forecast at 16. Check rollback against Fixed16 at the
boundary, for forecasts 17–250 and at final state. Report RMSE250
mean signed regret against the best feasible single refit from the
first crossing through 16, ES99 and maximum of regret and of positive
excess RMSE vs Fixed16 (fractional 1% mass including zeros). Count
additional vetoes that worsen RMSE relative to accepting, ties separately.
