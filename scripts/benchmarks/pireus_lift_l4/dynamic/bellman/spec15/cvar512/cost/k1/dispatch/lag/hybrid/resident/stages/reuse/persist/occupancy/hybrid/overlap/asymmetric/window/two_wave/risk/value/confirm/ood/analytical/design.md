# Analytical next-batch dispatch on the frozen transfer schedule

Use job 44025's schedule and compiled predictors and workers. Compare
distance, approach speed and one-batch crossing time against Value-W232.
At confirmed B, d is Euclidean distance to the nearest opposite-route
Voronoi interface in the normalized S4 square (votes/128, active warps/4).
Round to units of 1/65536. Use width 232 for the next batch if
d <= 2048, or for the speed policy if previous d minus d >= 2048,
or for the crossing policy if that difference is positive and >= d.
2048 represents four vote increments, a design threshold. D and reset
store zero, disabling a motion trigger until two consecutive B decisions.
No fitting. Masked, Lagged, Risk-W232, Serial and standalone B and D
remain controls. Charge all predictions. Use ten timed rotations and
two warmups. Generate panels 1560–1639 and partition cases by sequence.

Primary comparison is crossing vs Value-W232 on mean ramp regret.
Report all three vs Value, including throughput and paired savings.
Use 20,000 paired bootstrap resamples of eight sequences per family
with replacement, preserving within-sequence dependence. Marginal
percentile 95% intervals. Other comparisons are exploratory.
