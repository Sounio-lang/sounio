# Smyrnis five-way replay · 2027-01-01 UTC

L4 pod gp2-five-0101 and GB10 Slurm 64988 (COMPLETED, 0:0).
All 52 S4 insula TSVs passed provenance checks. This is a retrospective
comparison on the same 26 participants as the original 8.23% result.
Calibration used Run 1 alone. The paired bootstrap resampled people
50,000 times with seed 59273. RMSE pools 3,796 one-step forecasts
in units of Run 1 sample SD. Both GPUs evaluated the same data once.

| Predictor | RMSE [95% CI] | Paired difference from AR [95% CI] |
|---|---|---|
| Persistence | 1.0207 [0.9208, 1.1130] | −0.1334 [−0.3343, 0.0361] |
| Frozen affine AR(1) | 1.1541 [0.9748, 1.3564] | reference |
| GP2 Fixed16 | 0.9367 [0.8508, 1.0164] | −0.2174 [−0.4031, −0.0659] |
| GP2 H16K1 | 0.9367 [0.8508, 1.0164] | −0.2174 [−0.4031, −0.0659] |
| GP2 calibrated H16K1 | 0.9367 [0.8508, 1.0164] | −0.2174 [−0.4031, −0.0659] |

GP2 improved on persistence by 8.23% [5.08%, 10.85%] and on AR by
18.84% [6.56%, 30.21%], winning against AR for 18/26 people.
The AR point estimate was worse than persistence. Their paired interval
includes zero. The percentages have different denominators.

All 26 warmups ended with slot 0 active and slot 1 empty. No alternative
profile could be recalled. Both H16K1 arms had 0/26 eligible decisions
and zero natural rollbacks. All calibrated thresholds hit the 8193 floor.
Every GP2 forecast equaled Fixed16. These data cannot identify a benefit
of the speculative step. The frozen AR comparison concerns the full GP2
predictor, including its causal feedback.

The CPU and both GPU runs matched on baseline lag and rational forecast
words, GP2 traces and final states. The verifier translates Fixed16's
event label 3 to PTX age 16. The seven GPU files matched byte for byte.
Each H16K1 replay included the same 357 historical positive controls
at the original threshold. All restored 17 state words exactly and
matched the Fixed16 trajectory except for the already issued sample 16.
The controls do not contribute to the reported RMSE.

See result for full precision, input.sha for package hashes and the two
device logs for output digests. Protocol SHA-256 at 12:50:10 UTC, before
five-way scoring, was
`4e33f74b4669ac5953bf68a02c4b520157b6fb2ad8c85dd8c2309e5bcacfbd18`.
Reproduction scripts are under confirm_s/native/oracle/smyrnis/five.
