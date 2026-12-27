# L11/A2 fingerprinting kernels: receipt

Date: 2026-12-16. Branch `feat/fmri-l11-a2-fc-idiff`, stacked on A1 (PR #3980). Kernels last changed at `a5a0fe4b4`.
Prediction: `2026-12-16-l11-a2-fingerprint-kernels-prediction.md`, commit `b83846db6`, made before the module was compiled. No threshold was changed.

**Verdict: the gating predictions P1 to P6 hold, and so does P7. NOT on main.**

| | Prediction | Observed | |
|---|---|---|---|
| P1 | twin agrees to 1e-12, permutation counts exact | 4,924 values, worst 1.3e-14, counts equal | held |
| P2 | I_diff of `E_D` equals G0 v3 to 1e-12, 55 cells | 1.0e-15 on 11,000 rows, for `E_D` and T3 | held |
| P3 | stated SE within 5 % of the empirical SD at rho = 0.6; 0.866 without the (R-1)/R factor | 0.998; 0.864 | held |
| P4 | median bias of `E_D` below 1 % at 145 phases, 55/55 cells; I_diff slightly smaller in most cells | worst 0.25 %; smaller in 55/55 cells, by 0.06 % to 0.35 % | held |
| P5 | p = 1/120 for identifiable subjects; size at most 0.05 | 1/120; 0.04995 over 20,000 null experiments | held |
| P6 | median ceiling within 2 %; 40 % to 60 % refused without signal | within 0.33 %; 52.6 % | held |
| P7 | bootstrap SE within [0.8, 1.25] of the sampling SD, mean below the estimate | 0.965 and 0.968; mean lower by 0.36 and 0.81 SD | held |

## Runs

- P2, P4: Slurm array `39914`, 55 cells x 200 replicates; verdict in job `39930`. At 150 phases the worst bias is 0.27 %, the value of the G0 v3 receipt.
- P3, P5, P6, P7: Slurm array `39925`, tasks 0 to 3.
- `g0_sim.sio` without `--a2`: one v1 row and one v3 row (cell 2, replicate 0) byte-identical to the archived tables.
- Data and logs: `/orangefs/training/claude-hpc/jobs/l11-a2`, `SHA256SUMS` with SHA-256 `dcde2b6a221cd7d0...`.
- Gate `scripts/ci/fmri_a2_fingerprint_gate.sh` passed on t560, sabotage checks included.

## What A3 must know

1. **The 5 s lost per run (A1) are affordable.** Using the 145 phases present in all four repetitions keeps the bias of `E_D` at 0.25 %.
2. **Five subjects cannot reach p below 1/120 = 0.0083** in the label permutation, whatever the data.
3. **The (R-1)/R factor is needed.** Without it the FC standard error is 14 % too small.
4. **Measure the autocorrelation first.** At rho = 0.9 (1 Hz) the stated SE is 4.6 % too small and 95 % coverage falls to 94.0 %.
5. **The bootstrap gives an SE, not an interval.** Its mean is biased low, so percentiles would be wrong. It describes variation over clips and noise for these subjects, not over subjects.

## Not established

- Nothing was computed on ds003720. Real-data fingerprinting belongs to A3, with its own prediction.
- P4 rests on the G0 generator: Gaussian, independent repetitions, no habituation. G0 v3 found up to 8 % bias at 50 % habituation.
- The FC standard error assumes true correlation zero at all lags. It was not tested for non-null edges.
- The noise ceiling and the bootstrap unit were chosen here. The text of Spec v2 D4 and v1 M5 was not available.
- CI has not run on this branch.
