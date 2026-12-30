# Pre-Registration: Wisconsin Diagnostic Breast Cancer (WDBC) & Multi-Specialty Real Human Clinical Federation (`N = 872`: Study 101/202 Cardiology + Study 303/404 Oncology)

**Date:** `2026-12-30`
**Status:** FROZEN BEFORE INSPECTING OR EVALUATING HELD-OUT `Study 404` (rows `285..569`)
**Protocol hash file:** `demos/wdbc_human_verdict/protocol.sha256`

This pre-registration locks every dataset digest, split boundary, model formula, uncertainty budget, `#4092`/`#4093` V4 finite-evidence federation contract, multi-module Madaros `--emit-scg` gate, Layer-3 `Sporos` enclosure check, and falsifiable prediction (`P1`–`P6`) before inspecting, fitting, or evaluating the held-out human validation cohort (`Study 404`, rows `285..569`). No threshold, feature, coefficient, or prediction may be edited after `Study 404` is evaluated.

---

## 1. Real Public Human Datasets (SHA-256 Pinned)

### 1.1 Oncology Cohort — Wisconsin Diagnostic Breast Cancer (`WDBC`, `N = 569`)
- **Source:** UCI Machine Learning Repository — University of Wisconsin Clinical Sciences Center (`datasets/san_real_patient/wdbc.data`), William H. Wolberg, M.D., W. Nick Street, Ph.D., and Olvi L. Mangasarian, Ph.D., *Operations Research*, 1995; 43(4):570–577.
- **Documentation:** `datasets/san_real_patient/wdbc.names`.
- **SHA-256 digests:**
  - `datasets/san_real_patient/wdbc.data`: `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`
  - `datasets/san_real_patient/wdbc.names`: `840e04e3f20f8a5b326892f3b9cbc01c4cd6f7e6c597630b701ef6c0ac79f5ef`
- **Total rows:** `N = 569` fine-needle aspirate (FNA) breast mass biopsies, 32 comma-separated columns, zero missing values:
  - Col `0`: numeric patient/sample ID
  - Col `1`: biopsy diagnosis (`M` = malignant, `y = 1`; `B` = benign, `y = 0`)
  - Cols `2..11`: 10 nuclear morphometry means $x_{i,j}$ ($j = 0 \dots 9$: `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension`)
  - Cols `12..21`: 10 empirical per-biopsy nuclear standard errors $s_{i,j}$ ($j = 0 \dots 9$, identical physical units to $x_{i,j}$)
  - Cols `22..31`: 10 "worst" nuclear means (excluded from this pre-registered model to maintain strict 1-to-1 physical uncertainty pairing between $x_{i,j}$ and its measured slide SE $s_{i,j}$).
- **Recoding precision (`wdbc.names` §7):** *"All feature values are recoded with four significant digits."*

### 1.2 Paired Cardiology Cohort — Cleveland Clinic (`N = 303`, Previously Frozen)
- Pre-registration: `demos/cleveland_human_verdict/PREREGISTRATION_2026-12-30.md` (`Study 101` discovery rows `1..151`, `Study 202` held-out rows `152..303`).
- Combined real human patient count across both specialties: $303 + 569 = 872$ unique patient records.

---

## 2. Locked File-Order Split & Model (`Study 303` -> `Study 404`)

- **Discovery Cohort (`Study 303`, runtime `study_id = 303`):** exact file order rows `1..284` (`N_disc = 284`).
- **Locked Held-Out Evaluation Cohort (`Study 404`, runtime `study_id = 404`):** exact file order rows `285..569` (`N_eval = 285`), untouched during parameter estimation.
- **Closed-form Diagonal-Variance Fisher Linear Discriminant (fitted solely on `Study 303`):**
  For each feature $j \in \{0 \dots 9\}$:
  - Class means: $\mu_{1,j}$ over malignant (`M`) rows and $\mu_{0,j}$ over benign (`B`) rows in `Study 303`.
  - Overall mean: $\bar{x}_j = \frac{1}{N_{\text{disc}}} \sum_{i=1}^{284} x_{i,j}$.
  - Pooled variance: $\sigma_j^2 = \frac{1}{N_{\text{disc}}} \sum_{i=1}^{284} (x_{i,j} - \bar{x}_j)^2 + 10^{-12}$.
  - Weight: $w_j = \frac{\mu_{1,j} - \mu_{0,j}}{\sigma_j^2}$.
  - Midpoint bias: $b = -\frac{1}{2} \sum_{j=0}^{9} w_j (\mu_{1,j} + \mu_{0,j})$.
  - Point margin: $m_i = b + \sum_{j=0}^{9} w_j x_{i,j}$.

---

## 3. Baseline vs Certified 4-Channel `SoundEnclosure` Pipeline

### 3.1 Naive Baseline (Standard ML Point Classifier)
- Collapses `err = 0`, `u = 0`, `K = 0`.
- Predicts `y_hat_naive = 1` (malignant) iff $m_i > 0.0$, else `0` (benign).

### 3.2 Certified Epistemic Pipeline (`val`, `err`, `u`, `K` Separated)
- **Channel `val`:** point margin $m_i = b + \sum_{j=0}^{9} w_j x_{i,j}$.
- **Channel `err` (`SoundEnclosure`, outward IEEE-754 rounding):**
  Computed using public combinators `se_point`, `se_mul`, `se_add`, `se_lo`, `se_hi` from `stdlib/epistemic/enclosure.sio`, yielding $[L_{\text{num},i}, U_{\text{num},i}]$ with guaranteed containment $m_i \in [L_{\text{num},i}, U_{\text{num},i}]$.
- **Channel `u` (Aleatory GUM uncertainty — measured per patient slide):**
  $$u_i = \sqrt{\sum_{j=0}^{9} (w_j s_{i,j})^2}$$
  with coverage factor $k_{\text{aleatory}} = 1.0$ (1-SE standard uncertainty of the slide nuclear mean).
- **Channel `K` (Knightian uncalibrated inter-lab staining/segmentation + 4-sig-fig quantization half-width):**
  For each feature value $v$, define the 4-significant-digit recoding half-ULP:
  $$\delta_{\text{quant}}(v) = \begin{cases} 0.0 & v = 0 \\ 0.5 \times 10^{\lfloor \log_{10}|v| \rfloor - 3} & v \neq 0 \end{cases}$$
  Then:
  $$K_i = \sum_{j=0}^{9} |w_j| \cdot (0.10 \, s_{i,j} + \delta_{\text{quant}}(x_{i,j}))$$
- **Total Decision Enclosure:**
  $$L_i = L_{\text{num},i} - u_i - K_i, \qquad U_i = U_{\text{num},i} + u_i + K_i$$
  Outward-rounded decision rule via `se_decide`:
  - `SE_DECIDED_ABOVE (1)` (`MALIGNANT_RULE_IN`): $L_i > 0.0$
  - `SE_DECIDED_BELOW (2)` (`BENIGN_RULE_OUT`): $U_i < 0.0$
  - `SE_ABSTAIN_BAND (3)` (`EPISTEMIC_DEFER_HISTOPATH`): $L_i \le 0.0 \le U_i$.

---

## 4. Pre-Registered Falsifiable Predictions (`P1`–`P6`)

- **`P1` (Held-Out Selective Risk on `Study 404`, `N = 285`):** `Err_decided <= Err_naive` with decided coverage `Cov_decided >= 0.75` (at least `214 / 285` biopsies decided). Strict inequality `Err_decided < Err_naive` is also tested and reported honestly either way.
- **`P2` (Zero Enclosure Straddle & Borderline Error Capture):** Among decided biopsies, `straddle_decided == 0` (every decided biopsy strictly clears `0.0` outside its `[L_i, U_i]` enclosure). Exact counts of naive false-benign (`M -> B`) and false-malignant (`B -> M`) errors intercepted by `SE_ABSTAIN_BAND (3)` are recorded.
- **`P3` (`#4092` `discover_study` + `#4093` `route_study` Blind Multi-Specialty Clinical Federation Across `N = 872` Patients):**
  An independently compiled router binary (`demos/wdbc_human_verdict/federated_clinical_router.sio`) inspects V4 `.evd` files purely by path without hardcoded study IDs:
  - Recovers `study_id == 101, 202` (Cleveland Cardiology) and `303, 404` (Wisconsin Oncology) via `discover_study` (`#4092`) and multi-family single-buffer `route_study` (`#4093`, dispatching `FRiskEstimate` and `FAcquisitionPolicy`).
  - Refuses cross-specialty join (`202` vs `404` -> `-1`) and discovery-into-heldout join (`303` vs `404` -> `-1`).
  - Refuses byte-tampered V4 `.evd` (`route_study` fallback `reason == 1`) and failed-premise V4 `.evd` (`route_study` fallback `reason == 2`).
- **`P4` (Multi-Module Current-Source Madaros `--emit-scg` 4-Way Gate):**
  - `demos/wdbc_human_verdict/gates/fna_differential_release_gate.sio` (importing `fna_stain_calibrator.sio`): cancels shared `wisc_fna_stain_shift` across paired measurements -> `check: OK`, 4/4 `SCG` engines `typed num`.
  - `demos/wdbc_human_verdict/gates/fna_uncalibrated_raw_gate.sio` (importing `fna_stain_calibrator.sio`): leaves live `wisc_fna_stain_shift` at `req(...)` -> Madaros `error[E314]`, 4/4 `SCG` engines `refused E230`.
- **`P5` (Independent C++23 Twin Parity):** `tests/oracles/wdbc_human_verdict_twin.cpp` (`-std=c++23 -O2 -Wall -Wextra -Werror`) recomputes `Study 303` weights and all `285` `Study 404` patient tuples `(m_i, u_i, K_i, L_i, U_i, verdict)` and `.cert` payloads from raw `wdbc.data` with `max_diff < 1e-12`, `0` decision mismatches, and `2/2` byte-identical `.cert` files.
- **`P6` (Layer-3 `Sporos` `.spb` + `ptrace` + `TMR`):** Checker-valid `demos/wdbc_human_verdict/fna_cert_verify.spb` verifies `Origin`-tagged 38-field Q16.16 oncology `.cert` payloads (`magic == 0x57444243` `"WDBC"`, `study_id == 404`) across Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`) and 4-way `Sporos` (`c_vm`, `lean_lrun`, `sio_vm`, `x86_elf`) on decided (`exit 0`), abstained borderline (`exit 2`), and 3 sabotaged mutants (`exit 1`), with `ptrace` instruction counts and exact rational `TMR` fault bounds.
