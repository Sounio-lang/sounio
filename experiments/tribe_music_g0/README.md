# Station G0: Synthetic Gate for Residual Fingerprinting (TRIBE Music Demo)

Placed in `experiments/tribe_music_g0/` because `experiments/` is the established repository location for research instruments (alongside `associator_gum_variance/`, `deep_four/`, `faers_fano_order_asymmetry/`, and `non_assoc_connectomics/`).

## Files

- `g0_sim.sio` — Pure Sounio simulator (`math::pure::exp`, `collections::numeric_buffer`, `linalg::dynamic_factorize::dynamic_cholesky`, `io::sci_print::print_f64_sci`, hardware `sqrt` builtin, full-precision `ln_exact`).
- `g0_sim.cpp` — Independent C++23 twin (`-std=c++23 -O2 -fno-fast-math -ffp-contract=off`).
- `g0_analyze.sio` — Pure Sounio analyzer: checks `<= 1e-9` relative agreement on every whole-brain and per-network `I_diff`, computes per-cell medians and IQRs (R type-7 quantiles), fits the pre-registered 7-parameter `E_L` correction model via `dynamic_cholesky` / `dynamic_cholesky_solve` on even-indexed `P=100` cells, validates on odd-indexed held-out cells + `P=200`, and evaluates G-P1, G-P2, G-P3, and the PASS/FAIL gate.
- `g0_analyze.cpp` — Independent C++23 analyzer twin.
- `g0_smoke.sbatch` — Self-contained Slurm smoke job (`2 cells x 5 reps`, both languages).
- `g0_full.sbatch` — Self-contained Slurm full-grid job (`54 cells @ P=100 + 1 cell @ P=200`, `200 reps/cell`, both languages).

## Generator & Seed Derivation

- **Dimensions**: `S = 5` subjects, `P = 100` parcels (plus cell 54 at `P = 200`), `K = 7` equal contiguous parcel networks (first `P % 7` networks have `floor(P/7) + 1` parcels; remainder `floor(P/7)`).
- **Time grid**: `6` runs/subject (runs `0..2` = half A, `3..5` = half B), simulated on the 1 Hz aligned grid corresponding to 400 post-dummy volumes at TR 1.5 s (`600 s/run = 4 reps x 10 clips x 15 s`, `T_half = 1800`, `T_total = 3600`).
- **Signal model**: `y_s(t) = e(t) + a_i * i_s(t) + x_s(t) + eps_s(t)`:
  - `e`: shared evoked, identical across subjects and across the 4 reps of a run; per-clip AR(1) (`phi = 0.5`) convolved with SPM canonical double-gamma HRF at 1 Hz (`L = 32 s`, `a1=6, a2=16, c=6`, unit L2 norm), loaded via a fixed row-normalized 7-factor spatial matrix `W_e` (`W_e[p,k] ~ N(0,1)`) + clip-smooth parcel noise (`sigma_pn = 0.5`), z-scored per parcel (`var(e) = 1`).
  - `i_s`: subject-specific evoked, identical construction independent per subject (`W_{i,s}`, temporal factors, parcel noise), identical across 4 reps, z-scored per parcel (`var(a_i * i_s) / var(e) = a_i^2`).
  - `x_s`: intrinsic AR(1) (`rho in {0.3, 0.6}`), independent across reps and runs, stationary spatial covariance `Sigma_s = (R / 1.3) * (Sigma_group + 0.3 * Sigma_ind_s)` where `Sigma_group` (7-network block rank-7 + `0.5 * I`) and `Sigma_ind_s` (subject-specific random rank-7) are each normalized to unit trace per parcel (`trace(Sigma)/P = 1`), giving `trace(Sigma_s)/P = R`. Factorized via Cholesky (`dynamic_cholesky` in Sounio, scaled Kahan Cholesky in C++23).
  - `eps_s`: i.i.d. white noise with `var(eps_s) = 0.25 * (1 + a_i^2 + R)`.
  - `e_hat`: synthetic TRIBE `r * e_z + sqrt(1 - r^2) * n_z` (`n` independent, generated like `e`).
  - `N`: null regressor = `e_hat` of run `(run + 1) % 3` within the same half.
- **Grid indexing**: Cells `0..53` (`P = 100`) indexed as `cell_id = ((irho * 3 + ir) * 3 + ia) * 3 + iR` where `irho in {0.3, 0.6}`, `ir in {0.1, 0.3, 0.5}`, `ia in {0, 0.5, 1}`, `iR in {0.5, 1, 2}`. Because `3` is odd, even-indexed (`0, 2, ..., 52`) and odd-indexed (`1, 3, ..., 53`) cells form a balanced 27/27 split across all four factors (`r`, `a_i`, `R`: exact 9/9/9 in each split; `rho`: 14/13 vs 13/14). Cell `54` is the `P = 200` check at `(r = 0.3, a_i = 0.5, R = 1.0, rho = 0.3)`.
- **PRNG & seed hash**: Standard Blackman & Vigna (2021) `xoshiro256**` with Marsaglia polar standard normals, seeded via SplitMix64:
  ```
  splitmix64(x):
      x += 0x9e3779b97f4a7c15
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
      x = (x ^ (x >> 27)) * 0x94d049bb133111eb
      return x ^ (x >> 31)

  seed(cell_id, rep_id) = splitmix64(
      splitmix64(0x4730545249424530 ^ (cell_id * 0x9e3779b97f4a7c15)) ^ rep_id
  )
  ```
  State `(s0, s1, s2, s3)` is initialized by 4 consecutive SplitMix64 outputs starting from `seed(cell_id, rep_id)`.

## Pre-Registered Predictions & Analytical Notes

Coordinator predictions:
- **G-P1**: `E_O` recovers intrinsic `I_diff`, median bias within `±10%` of truth, every cell.
- **G-P2**: `E_L` bias vs `(intrinsic + idiosyncratic)` truth is negative and grows monotonically with `R`.
- **G-P3**: at `r = 0.3`, `I_diff(E_T) < bias-corrected I_diff(E_L)` in every cell with `a_i > 0`.

Pre-run analytical predictions (`agy`):
1. **Disagreement with G-P1 ("every cell within ±10%")**: `E_O` is expected to show systematic **negative** bias exceeding `-10%` in low-`R`/high-`a_i` cells (e.g., `R = 0.5, a_i = 1.0`) and/or high-`R`/`a_i = 0` cells for two analytical reasons: (a) ground truth `x_s` is noiseless while `y_s` contains white noise `eps_s` with `var(eps_s) = 0.25 * (1 + a_i^2 + R)` (at `R = 0.5, a_i = 1`, `var(eps_s) = 0.625 > var(x_s) = 0.5`, attenuating FC SNR relative to `x_s`), and (b) errors-in-variables OLS attenuation `lambda = sigma_v^2 / (sigma_v^2 + sigma_w^2/3)` leaves `(1 - lambda)^2 * sigma_v^2` of shared evoked `e` in `R_{E_O}` (at `a_i = 0, R = 2`, `lambda ≈ 0.52`, leaving `~23%` of shared `e`).
2. **Nuance on G-P2**: `E_L` bias vs `x_s + a_i * i_s` will be strictly **negative** in all 54 cells (from four additive mechanisms: other-subject intrinsic leakage `gamma_L^2 / 16 * Sigma_{-s}`, other-subject idiosyncratic evoked leakage `gamma_L^2 / 16 * a_i^2 * Sigma_{i,-s}`, leftover shared evoked `(1 - gamma_L)^2 * Sigma_e`, and white noise `eps_s`). However, because `var(eps_s) / var(x_s + a_i * i_s) = 0.25 * (1 + 1 / (R + a_i^2))` **decreases** as `R` grows while intrinsic leakage grows with `R`, monotonicity with `R` may fail in low-`a_i` slices if white-noise attenuation dominates over `1/16` intrinsic leakage.
3. **Agreement with G-P3**: At `r = 0.3`, `E_T` leaves `1 - r^2 = 91%` of shared evoked `e`, strongly suppressing `I_diff(E_T)` below bias-corrected `I_diff(E_L)` whenever `a_i > 0`.

## Pre-Registered `E_L` Correction Model (Observable-Only)

Using only quantities observable from `y_s` and `R_{E_L}` (no ground truth or simulation parameters):
- `I_EL` and `O_EL`: raw `E_L` differential identifiability and mean off-diagonal similarity.
- `v_tot`: mean parcel variance of `y_s`.
- `v_e`: cross-subject covariance of `y_s` (estimates shared evoked variance).
- `v_rep`: within-subject cross-rep covariance of `y_s` (estimates repeatable evoked variance `e + a_i*i_s`).
- `v_i = max(0, v_rep - v_e)`, `v_w = max(0, v_tot - v_rep)`, `eta_w = v_w / v_tot`, `eta_i = v_i / v_tot`.
- `q_leak = (v_w / 16 + v_i / 4) / (max(v_e, 1e-12) + v_w / 16 + v_i / 4)` (analytical EIV attenuation `1 - gamma_L`).
- `rho_1`: pooled within-rep lag-1 autocorrelation of `R_{E_L}` (tracks temporal autocorrelation and intrinsic-vs-noise ratio).

7-parameter OLS model fit on the 27 even-indexed `P=100` cell medians (`y_c = med(I_truth_idio) - med(I_EL)`), validated on the 27 odd-indexed held-out `P=100` cells and `P=200`:
```
I_diff_corr(E_L) = I_EL + t0 + t1*I_EL + t2*O_EL + t3*eta_w + t4*eta_i + t5*q_leak + t6*rho_1
```

## Outcome of the three gate versions

| Version | Verdict | Reason |
|---|---|---|
| v1 | FAIL | `E_O` was compared with a noiseless truth that no estimator can reach |
| v2 | FAIL | `E_O` regresses on a noisy repetition mean, so its slope is diluted and evoked signal leaks into the residual (bias -3.6 % to -5.0 %, limit 1 %) |
| v3 | PASS | `E_O` replaced by `E_D`: each repetition minus the mean of the other three, slope 1 |

v3 (`--v3`, seed domain separator `0x4730545249424533`, 83 columns, 55 cells x 200 replicates):

- `g0_sim.sio` and `g0_sim.cpp` agree on 11,000 rows to 9.1e-14 relative. `g0_analyze_v3.sio` and `g0_analyze_v3.cpp` reach the same verdict.
- `E_D` against its reference: worst median bias 0.27 % (limit 1 %), 55/55 cells.
- `E_L` correction: worst held-out error 0.99 % (limit 10 %), 27/27 cells.
- A non-gating prediction failed: the bias from idiosyncratic habituation was positive in 13 of 18 cells, not 18.

Limits: at 50 % habituation of the idiosyncratic response the `E_D` bias reaches 8 %, so habituation must be measured on real data and reported with any result. The generator is Gaussian with independent repetitions. The v2 analyzers fit 7 parameters on 6 cells; their `V2_P3` line is not evidence.

`g0_analyze_v2.sio` copies two local arrays into heap buffers before `solve7`: casting a local fixed array to `*mut f64` compiled and then crashed at run time.
