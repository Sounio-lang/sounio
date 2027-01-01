# Output-only gains

Replay the 26 insula pairs from the four-arm residual panel. Same
normalization, expanding AR(2), integer innovations, GP2 Fixed16
warmup (two 57-sample windows starting at index 32 of Run 1), EWMA,
and raw GP2 gate and rollback. Never feed the gain into state evolution,
gate evidence or rollback. Score all 146 Run 2 forecasts per person,
including losses that caused rollback. Count hardware replicas once.

A AR(2), B AR(2)+EWMA, C AR(2)+quarter GP2, D frozen GP2 gain,
E causal GP2 gain, F causal gain on the gated trajectory. Fit a
through-origin output coefficient per participant from the 114 Run 1
pairs of issued GP2 correction c and quantized innovation r. Use
clip(sum(c*r)/sum(c*c),0,1), zero for zero denominator. E and F start
from the same Run 1 sums and accumulate their own prior Run 2 pairs
after forecasting. F uses zero c on closed steps. Combine in binary64
with separate multiply and add. Retain the unscaled rollback audit.

Report pooled RMSE and paired relative reductions against A and B with
nominal 95% percentile intervals over 50000 subject resamples, seed
59273. Exploratory reuse of an inspected panel. Quarter gain was
suggested by the earlier Run 2 analysis. No selection or retuning.
