# Prospective risk-sensitive and late-only refits

Freeze before launching panels 124–187. Reuse the 8RB and Fixed16 PTX
from the previous study. Late15 defers through 14 and takes the exact
frozen 8RB age-15 decision if eligible. Risk fits the same depth-three
rich trees on the 32 original development panels only (8–11 and 24–51).
Use no data from either previous holdout. Let L be per-stream first-250
RMSE, F the Fixed16 RMSE, and h(L) = max(L − F − 16, 0). At each age,
fit the backward target clip(L_now − L_continue, −16, 16) +
0.25 × (h(L_now) − h(L_continue)). This preserves a penalty above
the clipping point for extreme additional error. It is a surrogate
for tail protection. Neither future losses nor F enter inference.
All arms keep the original crossing condition and fallback at 16.

Use 64 new synthetic panels (64,768 streams) without early stopping.
Evaluate matched B and C switches with identical cloned Fixed16 history.
At novel C crossings, primary measures are mean feasible regret and ES95
of feasible regret (mean of the worst 5%, with fractional boundary mass).
The feasible oracle minimizes first-250 RMSE from crossing through 16.
Also report ES95 of harm max(0, RMSE − F), its 99th percentile, maximum,
frequency above 16 and pooled RMSE. Include ties and zero harm. Compare
both candidates with 8RB and Fixed16, and compare the candidates.
B, all-stream and panel-resampling summaries are secondary.

Use 10,000 paired stream bootstrap draws, seed 41811. Recompute each
policy's own tail on each shared draw. Report pointwise 95% percentile
intervals and simultaneous 95% max-deviation intervals over the eight
primary contrasts (two policies × two references × two endpoints).
Require both simultaneous upper limits below zero to claim joint
improvement against a reference. Do not use these panels to tune.
Continuous timing rotates order across four panels (124,145,166,187),
two noise levels and both shapes. Median of four panel rates, each
from 42 warmed resident groups, excludes uploads and CPU checks.
