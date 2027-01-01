# Verdict Receipt — Pediatric Intractable Epilepsy Continuous Scalp-EEG Verdict (`2027-01-01`)

- **Pre-registration:** `PREREGISTRATION_2027-01-01.md` (FROZEN before touching `chb06..chb11`)
- **Frozen SHA-256 (`protocol.sha256`):** `0e8fdd08af2f1fc96bab2f2c8b535e47fbbf85a40daef3e20ba4721b4d339f5e`
- **Oracle Twin:** `tests/oracles/chbmit_epilepsy_verdict_twin.cpp` (`CHBMIT_TWIN_PASS total_seiz=58 cv_norm=0.934546 ge_cv=309 max_diff=1.90476e-07`)
- **V4 Atomic Study Records:** `study1717_chbmit_disc.evd` (`26` discovery seizures, `197` EDFs), `study1818_chbmit_heldout.evd` (`32` held-out seizures, `136` EDFs)

## 1. Held-Out Cohort (`Study 1818`: `chb06..chb11`, 6 Pediatric Patients)

| Patient | Files | Hours | Seizures | Total Dur (s) | `< 300 s` | `V` / `E` | `mean_F1` | `max_2delta` | `dd64_drift` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chb06` | 18 | 66.74 | 10 | 153 | 10 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |
| `chb07` | 19 | 67.05 | 3 | 325 | 3 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |
| `chb08` | 20 | 20.01 | 5 | 919 | 5 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |
| `chb09` | 19 | 67.87 | 4 | 276 | 4 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |
| `chb10` | 25 | 50.02 | 7 | 447 | 7 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |
| `chb11` | 35 | 34.79 | 3 | 806 | 2 | 21 / 21 | -0.190476 | 4 | 0.0000000000 |

## 2. Locked Hypothesis Verdicts (`Study 1818`)

| Hypothesis | Criterion | Measured | Status |
| --- | --- | --- | --- |
| **H1** | `eval_mean_dur in [20, 180]s` AND `frac(<300s) >= 0.90` | `91.4375 s`, `31/32 = 96.88%` (1 prolonged event in `chb11`) | **CONFIRMED** |
| **H2** | Pooled normalized `CV_norm > 1.00` AND `perm_p < 0.05` vs `B=2,000` uniform arrivals | `CV_norm = 0.934546` (`n_isi = 26`), `ge = 309/2000`, `perm_p = 0.154923` | **FALSIFIED** |
| **H3** | Bipolar 10-20 montage `mean_F1 < 0.0` AND `max_2delta > 0` | `mean_F1 = -0.190476`, `max_2delta = 4` on all 6 patients | **CONFIRMED** |
