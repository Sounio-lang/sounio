# Prospective confirmation of frozen 8RB

Before launch, pin the SHA-256 manifest and this protocol. Use the
8RB PTX and model 15 from 7052b5f99 without training, calibration or
selection. Compare only with Fixed16 and Gram. Run all 64 synthetic
ABABC panels 60–123 (64,768 streams), excluding panels 0–59. No early
stopping. Replay the same 17-word Fixed16 history and future inputs
for all decisions at return B and novel C. Forced ages 10–16 are
diagnostics only. All scores include the first 250 predictions.

Primary endpoint is the paired mean difference in feasible regret
(8RB minus Fixed16) on novel C events crossing the common error budget
by age 16. Regret subtracts the best per-stream RMSE from first crossing
through 16. Require the upper endpoint of the two-sided 95% interval
to be below zero to confirm improvement. Also report relative reduction
as one minus the ratio of mean regrets with a paired interval. Compare
the previous 2.84% on the unrestricted 10–16 oracle and 4.37% on the
feasible oracle separately. Assess compatibility with these estimates
and distinguish evidence of improvement from evidence of at least that
magnitude. Gram, pooled RMSE, unrestricted regret, B, all-stream scores
and per-panel consistency are secondary. Use 10,000 paired bootstrap
draws of whole streams, percentile intervals, seed 41810. Add paired
panel resampling as a sensitivity check. Intervals are pointwise.

Measure continuous throughput separately on panels 60, 92 and 123,
rotating policy order. Use both window lengths and noise levels, 16
million samples per resident group. Discard two warmups per table.
Report median of three panel rates per shape and method, each from
42 wall times. Exclude setup, transfers and audits. Timing inputs are
a subset of the 64 panels and do not increase statistical sample size.
