# Smyrnis four-region replay · 2027-01-01 UTC

L4 pod gp2-multi-0101 and GB10 Slurm 65430 (COMPLETED, 0:0) produced
identical predictions, audit traces and layout sizes. CPU predictions
and traces matched byte for byte. All clean Fixed16 and gated correction
sequences agreed with the independent Sounio references. The insula
forecasts for A, C and E reproduced the earlier panel exactly.

In each of the 52 verified ds000102 S4 files, 146 rows covered four
pre-fMRIPrep scanner-space ROI signals. Excluded nuisance regressors.
Calibrate per series on Run 1 and score all 15,184 clean Run 2 targets
per arm. Units are Run 1 SD. Bootstrap the same 26 people with regions
kept together, 50,000 draws, seed 59273. Nominal exploratory intervals.

| Arm | Pooled RMSE [95% CI] | Insula | PCC | vmPFC | IPS/DLPFC | Bytes per subject |
|---|---|---:|---:|---:|---:|---:|
| A AR2 + calibrated EWMA | 0.83078 [0.76973, 0.89131] | 0.90287 | 0.74414 | 0.83471 | 0.83373 | 416 |
| B frozen ridge VAR2 | 1.21622 [1.00527, 1.46084] | 1.46737 | 0.95418 | 1.29797 | 1.08095 | 352 |
| C independent quarter GP2 | 0.83889 [0.77480, 0.90317] | 0.90884 | 0.75121 | 0.85438 | 0.83348 | 832 |
| D shared quarter GP2 | 0.83889 [0.77480, 0.90317] | 0.90884 | 0.75121 | 0.85438 | 0.83348 | 864 |
| E shared gated GP2 | 0.84618 [0.77896, 0.91600] | 0.91138 | 0.75372 | 0.87276 | 0.83884 | 928 |

D minus A was +0.00812 [0.00337, 0.01328]. E minus A was +0.01540
[0.00611, 0.02809]. D and C predictions matched bitwise in all five
conditions. E also changes the output gain and gate, so E minus D
cannot identify the rollback effect alone. B used a unit penalty on
standardized coefficients and no Run 2 refitting. Its performance does
not characterize adaptive VAR models.

The 104 single-source +4 SD bursts changed 0/25,272 foreign predictions
for each of A, C, D and E. B changed 1,560/25,272, RMS 0.17589 and
peak 3.64708 SD across all protected targets. B intentionally couples
regions. Foreign GP2 traces matched at every step and all source series
responded. Clean E opened 2,952 times and restored 1,684 changed
proposals (426, 410, 412, 436 by ROI) across all 26 people. Every undo
restored the full physical bank exactly. The perturbation replays
contributed another 6,523 verified undos, excluded from clean scoring.

Standalone device layouts include AR statistics, parameters and lags.
C uses 352 bytes for AR, 384 for GP2 profiles and 96 for fast state.
D replaces 96 with 128 bytes. E adds 64 bytes for gain statistics and
needs 24 transient bytes for targeted undo, excluding instrumentation.
Sharing preserved isolation without a memory saving in these layouts.

Protocol hash before scoring at 21:59:29 UTC
`ae957011a81efb23a76e10b3c373f89df18bfc5d295fa1903aa1b347b3ca3aa3`.
See result for paired contrasts and native/oracle/smyrnis/multi for
implementation and reproduction. No subject data included.
