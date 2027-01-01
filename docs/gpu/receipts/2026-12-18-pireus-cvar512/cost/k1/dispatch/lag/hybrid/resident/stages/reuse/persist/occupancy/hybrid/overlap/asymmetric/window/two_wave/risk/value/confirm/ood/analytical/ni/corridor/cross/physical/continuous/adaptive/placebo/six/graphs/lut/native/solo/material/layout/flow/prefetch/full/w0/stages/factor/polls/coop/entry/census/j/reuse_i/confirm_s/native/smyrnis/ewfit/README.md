# Frozen GP2 vs calibrated EWMA · 2027-01-01 UTC

L4 pod gp2-ewfit-0101 and GB10 Slurm 65362 (COMPLETED, 0:0).
The original gain package at 97bb4feaf4d877d93e9e86e15866ac047d16b339
passed its manifest check before extension. All ten original output
files matched their prior digests. The eleven current files matched
across GPUs. CPU and PTX agreed on 18,980 final forecast words and
3,796 calibration words per device.

The 26 ds000102 bilateral insula pairs contributed 146 Run 2 targets
each. AR(2) and controller updates stayed causal. Fit one EWMA output
coefficient per participant on 114 pre-update Run 1 corrections and
rounded innovations, constrained to [0,1]. Median gain was 0.52151,
with five zeros. The smoothing factor remained 1/8.

| Arm | RMSE in Run 1 SD | Reduction vs calibrated EWMA, % [95% CI] |
|---|---:|---:|
| A AR(2) | 0.91783 | |
| B AR(2) + original EWMA | 0.90914 | |
| C AR(2) + calibrated EWMA | 0.90287 | reference |
| D AR(2) + quarter GP2 | 0.90884 | −0.66 [−1.23, −0.13] |
| E AR(2) + previous F | 0.91138 | −0.94 [−1.68, −0.26] |

D minus C was +0.00597 [0.00112, 0.01125]. E minus C was +0.00850
[0.00232, 0.01513]. C won 19/26 against D and 18/26 against E with
one tie in the latter. Neither GP2 arm showed a clear advantage over
the original EWMA. C reduced pooled RMSE by 0.69% [0.10%, 1.23%]
against B and by 1.63% [0.76%, 2.54%] against A. Intervals use 50,000
paired percentile resamples of people, seed 59273. These nominal
intervals describe an exploratory replay of previously analyzed data.

The previous F kept its causal gain, gate and unscaled rollback rule.
The gate opened 760 times. All 426 rollback events restored the fast
correction, velocity and error EMA exactly, with continuity into the
next step. 356 events had nonzero scaled corrections. All issued
losses remained in the score. Hardware replicas count only once.

Protocol SHA-256 at 21:02:47 UTC before the matched comparison
`a40347035276f9f1081ab721477c3893231bb9438269a9cc54cd7a6f0da5dfe6`.
See result for full contrasts and native/oracle/smyrnis/ewfit for
reproduction. No participant traces are included.
