# One-step value of waiting for an AR(2) refit

Freeze before panels 16–23. Use only dev.csv from the counterfactual
receipt, panels 8–11, with an enforced SHA-256. Each training label is
first-250 RMSE after refitting at t minus RMSE after refitting at t+1
on identical data and history. Include all eligible ages 10..15 at or
after the error crossing. Positive means wait. This is a one-step
contrast, not a multi-step optimal value function. Future outcomes
are labels only. Features use age, prefix Gram conditioning and energy,
and stored variance. No future samples or regime labels enter inference.

The 166 crossing events include 20 with first crossing at 16 and no
choice. Fit 567 decision rows. Leave one entire panel out in each fold,
selecting among 24 depth/minimum leaf/target clipping configurations by
mean per-event regret. Refit on the four development panels. The winning
tree has depth 3, minimum 30 rows and symmetric clipping at 16 RMSE units.
Its estimates are quantized in units of 1/256. PTX policy 80 folds
same-sign leaves, waiting through 14 and stopping at 15 if rho >= 1/4
and the original budget has crossed. Otherwise use fixed 16. The CPU
evaluates all five leaves. Replay checks the compiled decisions against
model.json. The i64 trace guard is inactive for the bounded fixtures.

Primary evaluation uses novel C crossings with identical fixed-16 states
and future observations on the L4. Score the same first 250 predictions
for every arm and report all-stream results separately. Regret is mean
per-stream RMSE above the best forced refit from 10..16, and separately
above the best at or after the Dense crossing. Use 10,000 paired stream
bootstrap resamples, RNG 41808, pointwise 95% intervals for differences
and pooled RMSE reductions against Gram and fixed 16. B is secondary.
No tuning on panels 12–15 or 16–23. Report raw one-step prediction
quality as well as policy outcomes.

Time continuous V4 runs separately on panel 16 using all three policies
in three rotated orders per table. Report medians of three per-repeat
rates from 42 resident groups per shape and launch method per repeat
after warmup. Exclude uploads, audits and setup. These timing repeats
share an allocation and inputs, and do not add independent streams.
