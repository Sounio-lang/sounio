# L4 transfer test

Keep both tree files and compiled predictor and worker kernels identical to
job 43671. No fitting or action threshold changes. Compare Value-W232,
Risk-W232, Masked and Lagged on 48 disjoint sequences from 80 fresh panels.
Reuse the same separate standalone B and D timing oracles and serial control.
Seven timed cyclic positions after two warmups. Each arm occupies each position
once. Include all device prediction, history, routing and correction work.

Six families with eight sequences each. One long or short challenge plateau
per sequence (1, 3, 7, 12, 24, 48, 96, 256 batches). In each non-abrupt
family include one jump and four ramps of 2, 4, 8 and 16 samples. The final
ramp batch also starts its target plateau. Basis points determine eligibility
and the fraction kept grouped before scattering the remaining lanes.
Reversals change both coordinates. Oscillations straddle the switch between
the 60% and 75% ungrouped S4 table entries. Reset history each sequence.

Primary contrast is Value-W232 vs Masked in mean total ramp regret. Use
20000 paired whole-sequence bootstrap draws within family, percentile 95%
intervals. Report overall throughput, per-family and per-length effects,
and conditional action counts. Other comparisons exploratory. Positive
time savings favor Value. No extrapolation beyond this synthetic test.
