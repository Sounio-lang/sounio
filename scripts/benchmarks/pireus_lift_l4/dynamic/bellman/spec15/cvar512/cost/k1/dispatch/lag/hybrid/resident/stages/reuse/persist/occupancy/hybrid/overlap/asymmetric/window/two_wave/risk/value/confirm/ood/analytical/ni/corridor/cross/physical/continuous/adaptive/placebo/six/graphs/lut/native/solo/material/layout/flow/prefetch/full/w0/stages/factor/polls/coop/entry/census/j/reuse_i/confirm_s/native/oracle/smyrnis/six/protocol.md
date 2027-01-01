# Six-way paired replay

Same retrospective bilateral insula cohort, Run 1 mean and sample SD,
1/128 quantization, 26 pairs, 146 scored Run 2 observations each.
Persistence, affine frozen AR(1) and full GP2 H16K1 repeat the earlier
controls. Turn off both fast and velocity during both warmup windows
and evaluation for the GP2 ablation. Keep all other GP2 rules.

For each adaptive affine AR(p), use all 146-p Run 1 lagged rows as the
initial OLS fit. Carry the final p observations over. Predict each Run 2
observation before adding its row to the expanding sufficient statistics.
No forgetting, tuning or resets. Check binary64 CPU and GPU predictions
and independently refit each prefix by least squares.

Primary contrast is pooled RMSE reduction of full GP2 relative to
adaptive AR(2). Also report the fraction of the previous absolute gap
retained with that comparator. Paired percentile 95% intervals over
50,000 resamples of participants (seed 59273), never hardware replicas.
