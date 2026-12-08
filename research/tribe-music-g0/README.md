# TRIBE music demo — G0 synthetic gate

This instrument is a synthetic, reduced validation of residual fingerprinting. It does not touch real fMRI and does not support an empirical or clinical claim.

## Fixed protocol

There are five subjects, six runs, 400 post-dummy TR samples per run, four repeated 100-sample phases, ten 15-second clips per phase, and seven equal parcel blocks. The latent stimulus is generated on the 1 Hz grid (150 latent seconds per run sequence), convolved with the canonical double-gamma form

```text
h(t) = t^5 exp(-t)/5! - 0.35 t^15 exp(-t)/15!,  t >= 0
```

and sampled at 1.5-second TRs. The first ten dummy volumes are outside the generated/analysed 400 samples. Evoked signals repeat over the four phases of a run; intrinsic signals are newly generated per phase and run.

The double-gamma kernel is normalized by its discrete 32-sample sum in both implementations; the subsequent finite-sample scaling makes the reported variance ratios explicit.

The group covariance is a rank-7 factor component with weight 0.4 plus shared diagonal weight 0.3. Subject-specific rank-7 covariance has weight 0.3 (`w_ind=0.3`); factor rows are normalized to unit norm, so the theoretical intrinsic parcel trace is one. White noise is generated after signal scaling with variance 0.25 of total signal variance. The finite-sample variance normalization is explicit in both implementations: `var(x)/var(e)=R` and `var(i)/var(e)=1` before multiplying by `a_i`.

## Grid and seeds

Cell order is the nested order

```text
for r in {0.1,0.3,0.5}
  for a_i in {0,0.5,1}
    for R in {0.5,1,2}
      for rho in {0.3,0.6}
```

The cell ID is `((r_index*3 + ai_index)*3 + R_index)*2 + rho_index`. Cell 31 (`r=0.3, a_i=0.5, R=1, rho=0.6`) is the P=200 witness; all other cells are P=100. The seed is a 64-bit SplitMix/FNV-style fold of the integer tuple `(r_index, ai_index, R_index, rho_index, P, replicate)`, starting at `0x243f6a8885a308d3`; each fold adds `0x9e3779b97f4a7c15 + (h<<6) + (h>>2)` and applies SplitMix64. Source streams are further separated by fixed tags (`E=0x10`, `N=0x20`, idiosyncratic evoked `0x30`, intrinsic `0x40`, noise `0x60`) and subject/run/phase constants. Both programs use xoshiro256** with SplitMix64 state expansion and consume normals in the same nested loop order.

## Estimators and analysis

Regressors are z-scored per parcel using the training half. OLS beta is `sum(z*y)/sum(z*z)`, estimated on the opposite half and applied to the requested half. E_L averages the other four subjects and their four phases at the same run/within-phase sample; E_O averages the subject's other three phases. N uses the cyclic next run within the same half. The FC calculation uses Pearson correlation, Fisher z on parcel edges, and a fixed row-major upper-triangle order. I_diff is the mean diagonal minus the mean off-diagonal of the 5×5 cross-half FC correlation matrix.

## Pre-registered E_L correction

Before inspecting E_L outcomes, the correction is fixed as

```text
truth_hat = b0 + b1 * I_L + b2 * R_obs
```

where `R_obs` is computed only from the observed data: the variance of each sample's deviation from the four-phase run mean divided by the variance of that run mean, averaged over subjects, halves and runs. `b0,b1,b2` are fit by ordinary least squares on even-indexed cell IDs and validated on odd-indexed IDs. No latent `R`, `a_i`, `x`, `i`, or ground-truth value is used as a predictor. The held-out validation error is reported as median absolute error and RMSE against the intrinsic-plus-idiosyncratic truth.

## Predictions in the job header

```text
G-P1: E_O recovers intrinsic I_diff, median bias within +/-10% of truth, every cell.
G-P2: E_L bias vs (intrinsic + idiosyncratic) truth is negative and grows monotonically with R.
G-P3: at r = 0.3, I_diff(E_T) < bias-corrected I_diff(E_L) in every cell with a_i > 0.
Model behind P2: E_L subtracts the other subjects' intrinsic fluctuations (~Sigma/16); any two subjects share 3 of 4 'others', injecting between-subject similarity and lowering I_diff.
```

The C++ twin's `--compare` mode compares every `G0ROW` numeric field and fails if the maximum relative difference exceeds `1e-9`. Any failed prediction or language disagreement is retained and classified in the Slurm receipt.

## Local checks

```sh
g++ -std=c++23 -O2 g0_twin.cpp -o g0_cpp
./../../bin/souc check g0_sounio.sio
G0_CELL=0 G0_REPS=1 ./g0_cpp
```

The Slurm jobs are the authoritative smoke/full runs; local runs are only compiler and small deterministic controls.
