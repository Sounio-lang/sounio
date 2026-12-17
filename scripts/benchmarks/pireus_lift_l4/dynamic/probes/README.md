# Sequential and fixed temporal probes

Frozen before confirmation. Use dynamic panel 2 (1012 streams with seed
offset 2097152), unchanged clean ABABC schedule, spikes at 95 and 245,
range gate and the two original shapes. Primary metric is delivered
pooled RMSE on samples 1–250 of the second B, including all samples before
selection. For each probe, fork V3 from V4 on the device before window
224. Report continuous V3 separately. Reuse the previous stratified
bootstrap of 10000 paired seed resamples with RNG seed 39574, taking
percentile intervals for 100 × (1 − RMSE(V4)/RMSE(forked V3)). Compare
sequential V4 with each fixed V4 on those same resamples. Intervals are
pointwise. No tuning against the confirmation panel.

The fixed policies decide once at 2, 4, 8, 16 or 32 samples. The sequential
policy starts at 2, accumulating the two frozen unrounded AR losses from
sample 1. At each sample through 31 it stops if both slots are valid,
the larger SSE is at least twice the smaller and their difference exceeds
eight times the previously active residual variance. This heuristic has
no calibrated false-alarm guarantee. Otherwise use 32. Decisions take
effect on the following sample. Use the same novelty test, scaled by the
actual prefix length, for every arm. The policy runs on every window
including training. Slots, fast state and evidence can therefore differ
between policies. The fork within a policy holds those histories fixed.

Opt-in PTX mode --emit-pireus-probes uses the existing dynamic host and
configuration (policy << 6) + arm, with 1 for sequential and arms 3/4.
Audit words 17 and 18 now hold the delivered prefix SSE and decision
sample. The first two SSE columns per phase in the score file have the
same new meanings. Without the new mode, the original dynamic ABI applies.
The timing protocol uses three Slurm allocations with one pass per
shape and noise panel per allocation. Alternate order across panels,
reverse the second allocation and permute the third. Each arm has 42
post-warmup groups per launch method and shape per allocation.
