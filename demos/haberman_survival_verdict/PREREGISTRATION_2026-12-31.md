# Pre-Registration: Billings Hospital Post-Surgical 5-Year Breast Cancer Survival Verdict (`Haberman`, `N = 306`, Studies `707/808`) & 4-Specialty Human Federation (`N = 1,208`)

**Date:** `2026-12-31`
**Status:** FROZEN BEFORE INSPECTING OR EVALUATING ANY ODD-INDEXED HELD-OUT ROW (`Study 808`, `N = 153`)
**Protocol hash file:** `demos/haberman_survival_verdict/protocol.sha256`

This pre-registration locks the dataset digest, deterministic split boundary, feature mapping, diagonal-variance log-prior Fisher LDA fit procedure, separated 4-channel `SoundEnclosure` (`val`, `err`, `u`, `K`), V4 atomic study records (`Study 707` / `Study 808`), and falsifiable predictions (`H1`–`H4`) before reading or evaluating any odd-indexed held-out row (`1, 3, ..., 305`) of `datasets/san_real_patient/haberman.data`. No weight, threshold, uncertainty floor, or prediction may be edited after `Study 808` is evaluated.

---

## 1. Real Public Human Dataset (SHA-256 Pinned)

- **Source:** Haberman's Survival Data (Haberman, S. J., *Proc. 9th Int. Biometrics Conf.*, Boston, 1976, pp. 104–122; University of Chicago Billings Hospital, 1958–1970), committed at `datasets/san_real_patient/haberman.data`.
- **Volume:** `306` post-surgical breast cancer patients, `0` missing values.
- **SHA-256:** `b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2`
- **Combined 4-Specialty Real Human Federation Count:**
  Cleveland Cardiology (`303`) + Wisconsin Oncology FNA (`569`) + PhysioNet EEGMMIDB (`30` subjects, `120` raw `.edf` files) + Chicago Billings Surgical Oncology Survival (`306`) = **`1,208` unique real human patients/subjects**.

---

## 2. Locked Even/Odd Patient Split (`Study 707` -> `Study 808`)

Because `haberman.data` is sorted ascending by patient age, an even/odd split (`0`-indexed) balances age across cohorts without peeking at held-out outcomes:
- **Discovery Cohort (`Study 707`, runtime `study_id = 707`):** `0`-indexed even rows (`0, 2, ..., 304`; `N_DISC = 153`).
- **Locked Held-Out Validation Cohort (`Study 808`, runtime `study_id = 808`):** `0`-indexed odd rows (`1, 3, ..., 305`; `N_EVAL = 153`), completely untouched before this protocol is SHA-256 frozen.

---

## 3. Target, Features & Model (Fit Strictly on `Study 707`)

- **Binary outcome:** `y = 1` if class `== 2` (died within 5 years of surgery); `y = 0` if class `== 1` (survived `≥ 5` years).
- **Features:** `x0 = age`, `x1 = year` (operation year minus 1900), `x2 = ln(1.0 + nodes)`.
- **Diagonal-variance log-prior Fisher LDA** (fit strictly on `Study 707`, `N_DISC = 153`):
  $$v_j = \text{var}_{707}(x_j) + 10^{-9}, \qquad w_j = \frac{\mu_{\text{pos},j} - \mu_{\text{neg},j}}{v_j}$$
  $$\text{bias} = -\tfrac{1}{2} \sum_{j=0}^{2} w_j (\mu_{\text{pos},j} + \mu_{\text{neg},j}) + \ln\!\left(\frac{n_{\text{pos},707}}{n_{\text{neg},707}}\right)$$
  Naive prediction: $\hat{y} = \mathbf{1}[\text{bias} + w \cdot x > 0]$.

---

## 4. Separated 4-Channel `SoundEnclosure` (`val`, `err`, `u`, `K`)

- **Numerical quantization (`err`):** Quantize `bias` and `w[0..2]` to 4 decimal places (`1e-4`), enclosing each coefficient with `±0.5e-4` rounding radius inside `SoundEnclosure` (`se_point` widened by `±0.5e-4`), propagated via outward-rounded `se_mul` / `se_add`.
- **Aleatory uncertainty (`u`):** Integer-year rounding (`±0.5 yr` uniform ⇒ `σ_yr = 1 / √12`) on `age` and `year`, and Poisson-root delta-method SE on log-transformed positive axillary node count (`σ_x2 = √(nodes + 0.25) / (1 + nodes)`):
  $$u_i = \sqrt{(w_0 \sigma_{\text{yr}})^2 + (w_1 \sigma_{\text{yr}})^2 + (w_2 \sigma_{x2,i})^2}$$
- **Historical Knightian floor (`K`):** 1958–1970 surgical cohort lacks ER/PR/HER2 molecular receptor status and tumor size — locked discovery-calibrated constant `K_HER2 = 0.25` (from `Study 707` calibration: `dec_err = 23/128 = 17.97%` vs `naive_err = 34/153 = 22.22%` at `83.7%` coverage).
- **Decision rule:** `se_decide(enc_score, K_HER2, u_i, 0.0)`: `SE_DECIDED_ABOVE (1)` (high 5-year mortality risk), `SE_DECIDED_BELOW (-1)` (5-year survival), or `SE_ABSTAIN_BAND (0)` (defer for molecular staging).

---

## 5. Pre-Registered Falsifiable Predictions (`H1`–`H4`)

- **`H1` (Held-Out Selective Risk Reduction on `Study 808`, Unspared From Falsification):** Record exact held-out `Err_naive`, `Err_decided`, coverage, and naive errors caught by abstention. Prediction: `Err_decided < Err_naive` on locked `Study 808`. Report honestly if falsified!
- **`H2` (Independent C++23 Twin Parity):** `tests/oracles/haberman_survival_verdict_twin.cpp` agrees with Sounio on all `153` held-out patients (`max_diff < 1e-11`).
- **`H3` (In-Compiler Madaros `--check-scg` & `--scg-lint` 5-Way Clinical Gates):** Multi-module receptor-era gates (`demos/haberman_survival_verdict/gates/`) pass in-process Madaros `--check-scg` and agree across `sounio`, `cpp23`, `ocaml`, `lean4`, and embedded Madaros `--scg-lint` (`typed num` vs `refused E230` / Madaros `E314`), lifting `madaros_emit_scg_4way_gate.sh` to **`30/30` 5-way cases**.
- **`H4` (Blind `N = 1,208` 4-Specialty V4 Federation):** `grand_federation_router.sio` discovers and routes all `9` `.evd` files across `8` cohorts and `4` specialties (`101/202`, `303/404`, `505/606`, `707/808` = `1,208` real humans) via `#4092` `discover_study` and `#4093` `route_study` with zero hardcoded study IDs, refusing every cross-specialty join, every discovery→held-out join, and tampered files.
