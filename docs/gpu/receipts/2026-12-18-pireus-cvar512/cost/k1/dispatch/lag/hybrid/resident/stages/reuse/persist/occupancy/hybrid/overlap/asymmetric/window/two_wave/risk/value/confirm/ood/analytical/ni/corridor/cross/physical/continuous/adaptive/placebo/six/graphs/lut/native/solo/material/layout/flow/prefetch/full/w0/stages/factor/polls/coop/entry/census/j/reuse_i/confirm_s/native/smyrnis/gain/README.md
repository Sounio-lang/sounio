# Output-only GP2 gains on the AR(2) residual · 2027-01-01 UTC

L4 pod gp2-gain-0101 and GB10 Slurm 65302 (COMPLETED, 0:0).
Both devices used identical inputs and PTX. All ten GPU files matched
byte for byte. The nine pre-existing output files also matched the
previous residual run on each GPU. The verifier checked 22,776 binary64
forecast words and 11,388 gain words per device against CPU references.

The same 26 ds000102 bilateral insula pairs supplied 3,796 Run 2 targets.
Run 1 determined normalization, model warmup and initial gain fits. The
GP2 output is multiplied by the gain only when added to AR(2). Initial
fits use the last 114 causal innovations of Run 1. E and F update after
each forecast. F uses the raw gate and raw rollback criteria unchanged.

| Arm | Pooled RMSE | Reduction vs A, % [95% CI] | Reduction vs B, % [95% CI] |
|---|---:|---:|---:|
| A AR(2) | 0.91783 | reference | |
| B AR(2) + EWMA | 0.90914 | 0.95 [−0.22, 2.13] | reference |
| C quarter GP2 | 0.90884 | 0.98 [0.27, 1.70] | 0.03 [−0.69, 0.74] |
| D frozen GP2 gain | 0.91813 | −0.03 [−1.78, 1.21] | −0.99 [−2.87, 0.42] |
| E causal GP2 gain | 0.91400 | 0.42 [−0.95, 1.57] | −0.53 [−1.97, 0.59] |
| F causal gated GP2 | 0.91138 | 0.70 [0.21, 1.19] | −0.25 [−1.21, 0.70] |

C and F improved on A at nominal 95% confidence. No GP2 comparison
against B excluded zero. C was motivated by earlier inspection of this
same Run 2. This is exploratory, without adjustment for multiple
comparisons. RMSE units are Run 1 SD. Percentile intervals use 50,000
paired participant resamples (seed 59273), counting the cohort once.

The raw gate opened 760 times. F issued 626 nonzero corrections.
All 426 raw rollbacks restored fast correction, velocity and error EMA
bitwise, including continuity into the next step. Of these, 356 had
nonzero scaled output. These events test state integrity. They are
not a count of losses from scaled predictions. Every issued loss is
included in RMSE.

The result file contains point estimates, endpoints and counts. Input
and device manifests identify the package and output files. Protocol
SHA-256 recorded at 20:38:26 UTC before six-arm scoring
`379fd4d42e2e0454eaa9c6a53d8754fb212319fb270a12f92585c8d70184264e`.
Sources and reproduction are under confirm_s/native/oracle/smyrnis/gain.
