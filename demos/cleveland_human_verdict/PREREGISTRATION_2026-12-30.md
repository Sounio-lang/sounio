# Pre-Registration: Cleveland Clinic Coronary Angiography Real Human Cohort Verdict (Study 101 / Study 202)

**Date:** `2026-12-30`
**Status:** FROZEN BEFORE FITTING OR EVALUATING HELD-OUT `Study 202` (rows `152..303`)
**Protocol hash file:** `demos/cleveland_human_verdict/protocol.sha256`

This pre-registration locks every dataset digest, split boundary, missingness rule, model specification, uncertainty budget, V4 finite-evidence study identity, `SCG` epistemic gate, Layer-3 `Sporos` enclosure check, and falsifiable prediction (`P1`–`P6`) before inspecting, fitting, or evaluating the held-out human validation cohort (`Study 202`). No threshold, feature, regularization constant, or prediction may be edited after `Study 202` is evaluated.

---

## 1. Real Public Human Dataset (SHA-256 Pinned)

- **Source:** UCI Machine Learning Repository — Cleveland Clinic Foundation Coronary Artery Disease database (`datasets/san_real_patient/processed.cleveland.data`), Robert Detrano, M.D., Ph.D., *American Journal of Cardiology*, 1989; 64:304–310.
- **Documentation:** `datasets/san_real_patient/heart-disease.names`.
- **SHA-256 digests:**
  - `datasets/san_real_patient/processed.cleveland.data`: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`
  - `datasets/san_real_patient/heart-disease.names`: `ec7ed5aa4ed8321097808f47b836301c2a0c36f3bb09c40b8b43b622363e6b61`
- **Total rows:** `N = 303` patients, 14 comma-separated attributes per row:
  1. `age` (years)
  2. `sex` (`1` = male, `0` = female)
  3. `cp` (chest pain type, `1..4`)
  4. `trestbps` (resting blood pressure, mmHg)
  5. `chol` (serum cholesterol, mg/dL)
  6. `fbs` (fasting blood sugar > 120 mg/dL, `0/1`)
  7. `restecg` (resting ECG, `0..2`)
  8. `thalach` (maximum heart rate, bpm)
  9. `exang` (exercise-induced angina, `0/1`)
  10. `oldpeak` (ST depression, mV / scaled units as recorded)
  11. `slope` (peak exercise ST slope, `1..3`)
  12. `ca` (number of major vessels colored by fluoroscopy, integer domain `[0, 3]`, missing marker `?`)
  13. `thal` (thallium-201 scintigraphy defect code, domain `[3, 7]` over `{3, 6, 7}`, missing marker `?`)
  14. `num` (angiographic diameter narrowing: `0` = `< 50%`, `1..4` = `>= 50%`)
- **Primary Endpoint:** binary angiographic CAD presence `y = 1` iff `num >= 1`, `y = 0` iff `num == 0`.

---

## 2. Locked File-Order Split & Model (`Study 101` -> `Study 202`)

- **Discovery / Calibration (`Study 101`, runtime `study_id = 101`):** rows `1..151` (`N_disc = 151`).
  - Only complete cases in rows `1..151` (excluding rows with `?`, specifically row `88` where `thal = ?`; `N_complete_disc = 150`) are used to compute standardization statistics and regression weights.
  - Feature standardization for `j = 1..13`:
    - `mu_j = (1 / N_c) * sum_i x_{i,j}`
    - `s_j = sqrt((1 / N_c) * sum_i (x_{i,j} - mu_j)^2)`
  - Design matrix `Z` (`N_c x 14`): `z_{i,0} = 1.0`, `z_{i,j} = (x_{i,j} - mu_j) / s_j` for `j = 1..13`.
  - Target vector: `y_tilde_i = +1.0` if `y_i == 1`, else `-1.0`.
  - Closed-form ridge linear discriminant with fixed `lambda = 10.0` (penalizing all non-intercept and intercept terms identically as `(Z^T Z + lambda I_14) w = Z^T y_tilde`), solved by deterministic Gaussian elimination with partial pivoting.
  - Raw-space decision score:
    - `beta_j = w_j / s_j` for `j = 1..13`
    - `beta_0 = w_0 - sum_{j=1}^{13} beta_j * mu_j`
    - `M_i = beta_0 + sum_{j=1}^{13} beta_j * x_{i,j}` (decision boundary at `0.0`).
- **Locked Held-Out Validation (`Study 202`, runtime `study_id = 202`):** rows `152..303` (`N_val = 152`), completely untouched during parameter estimation.

---

## 3. Baseline vs Certified 4-Channel `SoundEnclosure` Pipeline

### 3.1 Naive Baseline (Standard ML Mode Imputation)
- Missing `ca = ?` imputed to mode `0.0`.
- Missing `thal = ?` imputed to mode `3.0`.
- Uncertainty channels collapsed: `u = 0`, `K = 0`.
- Classification: `y_hat_naive = 1` iff `M_naive > 0.0`, else `0`.

### 3.2 Certified Epistemic Pipeline (`val`, `err`, `u`, `K` Separated)
- **Channel `val`:**
  - Complete cases: `M_i = beta_0 + sum_{j=1}^{13} beta_j * x_{i,j}`.
  - Censored `ca = ?`: midpoint `x_{i,ca} = 1.5` (exact physical domain `[0, 3]`).
  - Censored `thal = ?`: midpoint `x_{i,thal} = 5.0` (exact coding domain `[3, 7]`).
- **Channel `err` (outward floating-point rounding enclosure):**
  - `scale_i = 1.0 + |beta_0| + sum_{j=1}^{13} |beta_j * x_{i,j}|`
  - `round_rad_i = 64.0 * 2.220446049250313e-16 * scale_i`
  - `[err_lo_i, err_hi_i] = [val_i - round_rad_i, val_i + round_rad_i]`
- **Channel `u` (GUM aleatory bedside measurement uncertainty, fixed a priori):**
  - `sigma_trestbps = 2.0` mmHg (col 4)
  - `sigma_chol = 6.0` mg/dL (col 5)
  - `sigma_thalach = 2.0` bpm (col 8)
  - `sigma_oldpeak = 0.10` mV (col 10)
  - All other discrete/categorical features: `sigma_j = 0.0`.
  - `u_i = sqrt((beta_4 * 2.0)^2 + (beta_5 * 6.0)^2 + (beta_8 * 2.0)^2 + (beta_10 * 0.10)^2)`
  - 95% Gaussian half-width: `a95_i = 1.96 * u_i`.
- **Channel `K` (Knightian epistemic ignorance half-width):**
  - Complete cases (`ca != ?` and `thal != ?`): paired Cleveland Clinic assay reference cancels (`kcal - kcal -> K_live = 0.0`, ADR-032 A1.3 `Zc` release).
  - Censored `ca = ?`: `K_ca = |beta_ca| * 1.5`.
  - Censored `thal = ?`: `K_thal = |beta_thal| * 2.0`.
  - Total `K_i = K_ca * I[ca = ?] + K_thal * I[thal = ?]`.
- **Tri-Valued Decision Rule:**
  - `L_i = err_lo_i - a95_i - K_i`
  - `U_i = err_hi_i + a95_i + K_i`
  - `SE_DECIDED_ABOVE (1)` (`CAD_RULE_IN`): `L_i > 0.0`
  - `SE_DECIDED_BELOW (2)` (`CAD_RULE_OUT`): `U_i < 0.0`
  - `SE_ABSTAIN_BAND (3)` (`EPISTEMIC_DEFER`): `L_i <= 0.0 <= U_i`.

---

## 4. Pre-Registered Falsifiable Predictions (`P1`–`P6`)

- **`P1` (Held-Out Selective Risk Reduction):** On locked held-out `Study 202` (`N = 152`), the decided-subset misclassification rate satisfies `Err_decided < Err_naive` with non-vacuous decided coverage `Cov_decided >= 0.65` (at least `99 / 152` patients decided).
- **`P2` (Censored Patient Safety):** Among the 5 censored held-out patients (`167, 193, 267, 288, 303`), zero patients whose Knightian interval (`ca in [0, 3]` or `thal in [3, 7]`) straddles `0.0` are falsely cleared or falsely ruled in (`0` unflagged boundary-straddling censored errors; exact per-patient breakdown reported whether or not naive mode imputation errs on each of the 5).
- **`P3` (`#4091` V4 Atomic Study Records):** Runtime study records written with `try_record_study` and replayed with `replay_study` for `Study 101` and `Study 202` preserve exact `study_id` (`101` vs `202`) and integer payload, while cross-study replay (`101` reading `202`'s `.evd`) fails with V4 `failure_code == 1` and single-byte-tampered `.evd` replay fails with V4 `failure_code == 2`.
- **`P4` (Ousadia A Live Internal Madaros `--emit-scg` Bridge):** Current-source rebuilt Madaros `--emit-scg` lowers `demos/cleveland_human_verdict/gates/observed_calibrator_gate.sio` (`check: OK`, 4/4 `SCG` engines `typed num`) and `demos/cleveland_human_verdict/gates/censored_ca_unreleased_gate.sio` (`error[E314]`, 4/4 `SCG` engines `refused E314`).
- **`P5` (Independent C++23 Twin Parity):** `tests/oracles/cleveland_human_verdict_twin.cpp` (`-std=c++23 -O2 -Wall -Wextra -Werror`) agrees with Sounio on all weights `beta_0..beta_13`, all `152` held-out patients' `(val, err_lo, err_hi, u, a95, K)`, all tri-valued verdicts, and all emitted `.cert` bytes (`max_diff < 1e-12`, `0` decision mismatches).
- **`P6` (Layer-3 `Sporos` `.spb` + `ptrace` + `TMR`):** Checker-valid `demos/cleveland_human_verdict/cad_cert_verify.spb` passes Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`) and achieves 4-way execution parity (`Lean 4`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`) on valid decided (`exit 0`), valid abstain (`exit 2`), and 3 sabotaged `.cert` mutants (`exit 1`), with `ptrace(PTRACE_SINGLESTEP)` retired x86-64 instruction counts and Lean-verified exact rational `TMR` fault bounds.
