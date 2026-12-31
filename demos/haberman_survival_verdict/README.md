# Billings Hospital Post-Surgical 5-Year Breast Cancer Survival Verdict (`Haberman`, `N = 306`, Studies `707/808`)

**Date:** `2026-12-31`
**Pre-registration:** `demos/haberman_survival_verdict/PREREGISTRATION_2026-12-31.md` (FROZEN before inspecting any odd-indexed held-out row)
**Protocol SHA-256 (`protocol.sha256`):** `0559550d14ef8543bf44733f193a895a93a2ae7f49267b57c483a35ece773f26`
**Dataset SHA-256 (`datasets/san_real_patient/haberman.data`):** `b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2`

## Measured Results (`Study 707` Discovery -> Locked Held-Out `Study 808`)

- **Fit strictly on `Study 707` (even rows, `N = 153`: `38` died `<5 yr`, `115` survived `≥5 yr`):**
  - `BIAS = -2.6797839433` (`BQ = -2.6798000000`)
  - `W = [0.0010184217, 0.0093579012, 0.7969836729]` (`WQ = [0.0010, 0.0094, 0.7970]`)
  - Discovery error: `34/153` (`22.22%`, `V4_707 = 222`).
- **Locked held-out `Study 808` (odd rows, `N = 153`):**
  - **Naive error:** `43/153` (**`28.10%`**, `naive_err_pm = 281`)
  - **Selective decided error (`K_HER2 = 0.25`):** `29/122` (**`23.77%`**, `decided_err_pm = 238`, **`V4_808 = 238`**) — **`-4.33 pp` reduction** (`H1` **CONFIRMED**)
  - **Coverage & abstention:** `122/153` (`79.7%`) decided (`rule_in = 4`, `rule_out = 118`), **`31/153` (`20.3%`, `V4_808P = 20`) abstained**, catching **`14/43` (`32.6%`) naive errors**, **`0` enclosure straddles**.
- **Independent C++23 twin (`H2`):** **`HABERMAN_TWIN_PASS rows=153 max_diff=4.957e-11 tol=1.000e-09`**.
- **In-compiler Madaros 5-way SCG gates (`H3`):** `axillary_receptor_calibrated_gate.sio` → `'typed num'`; `unmeasured_her2_era1958_gate.sio` → Madaros `E314` / SCG `'refused E230'` (`30/30` cases in `scripts/ci/madaros_emit_scg_4way_gate.sh`).
- **4-Specialty blind V4 federation (`H4`):** **`GRAND_FEDERATION_OK cohorts=8 specialties=4 total_humans=1208`**.

## `ESTABLISHED` vs `NOT ESTABLISHED`

- **`ESTABLISHED`:** Pre-registered selective risk reduction (`23.77% < 28.10%`) on the locked 153-patient held-out split, `4.957e-11` twin parity, V4 `Study 707`/`808` atomic records, and 5-way clinical SCG gates.
- **`NOT ESTABLISHED`:** Modern clinical utility (1958–1970 surgical cohort predates ER/PR/HER2 assays, mammography screening, and modern adjuvant therapy) or calibration of `K_HER2 = 0.25` beyond this single cohort.
