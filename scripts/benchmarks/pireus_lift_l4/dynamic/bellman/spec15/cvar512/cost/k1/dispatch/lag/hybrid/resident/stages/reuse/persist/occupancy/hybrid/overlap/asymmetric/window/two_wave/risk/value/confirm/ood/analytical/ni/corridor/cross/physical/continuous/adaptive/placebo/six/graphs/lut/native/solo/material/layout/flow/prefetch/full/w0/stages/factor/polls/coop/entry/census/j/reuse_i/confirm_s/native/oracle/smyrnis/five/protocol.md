# Five-way Smyrnis replay

Reuse the previously evaluated 26 insula pairs, Run 1 mean and sample SD,
1/128 quantization, two 73-TR warmups and the unchanged GP2 250-step
container. Score exactly the 146 Run 2 predictions per person, including
sample 16 as issued. Persistence and affine OLS AR(1) use the final Run 1
observation to start and thereafter the previous observation. Freeze OLS
after 145 Run 1 pairs. Keep exact rational forecasts.

Compare Fixed16, original H16K1 and H16K1 with only the age-15 threshold
changed. Fit the GP2 grid on the first 73 TR of Run 1. For each rolling
15-TR window wholly inside the other 73 TR, sum squared residuals in
sixteenths on positions 9 through 15. Divide by training residual variance
(GP2 integer floor), take nearest-rank p90 rounded up to an integer and
clip to [8193,131072]. Preserve recall, guard, scenarios and age 16.
Count scenario eligibility after Guard. Expect rare opportunities.

Use pooled RMSE, relative reduction versus frozen AR and persistence,
and paired participant bootstrap percentile 95% intervals (50000 draws,
seed 59273). Count each participant once. Audit natural rollback separately
from all 357 historical H16K1 rollback fixtures at the original threshold.
This is retrospective and evaluates signal prediction only.
