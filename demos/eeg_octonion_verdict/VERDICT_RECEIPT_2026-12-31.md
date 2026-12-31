# Verdict Receipt: PhysioNet EEGMMIDB Raw 64-Channel `.edf` Octonion Associator, 16D Sedenion Collapse, Motor Imagery (`R03/R04`) & `N = 1,209` 5-Specialty Federation

See full verified receipt tables and `ESTABLISHED` / `NOT ESTABLISHED` boundaries in [`README.md`](README.md).

- **Pre-registration:** [`PREREGISTRATION_2026-12-31.md`](PREREGISTRATION_2026-12-31.md) (`protocol.sha256`: `eb249da1072f2569b8ab59ce3cc9174ee7724922ccd94d1c5cdf9345b35d287e`)
- **Dataset manifest:** `cb260f19132148fcfc44cdfca4dff8e6e7010d7b57da830c52358781d8cc2727` (`119` intact `.edf` files + `1` truncated `S018R03.edf` refused fail-closed: `1,818,606` vs `2,555,616` bytes)
- **Measured `Study 606` held-out Berger Alpha (`P2`):** **`13/15` (`86.7%`) wins (`R02 > R01`), `2` losses, `0` abstentions, `mean_delta_rho = +0.1169235333`**
- **Measured `Dd64` vs `f64` drift (`P3`):** **`DD64_MAX_DRIFT = 1472.0000000000`**
- **Measured `eeg_sedenion_collapse_audit.sio` (`437,362` real pairs):** `oct_max_degen_defect = 1.110e-15` vs `sed_max_norm_defect = 0.7723586258` (`sed_gt_1pct = 285,499`, `sed_gt_10pct = 55,532`, `moreno_zd_norm = 0.0000000000`)
- **Measured 5-specialty blind federation (`P5`):** **`GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209`** (`strace` single-FD OK)
- **Measured Motor Execution vs Imagery (`eeg_motor_imagery_audit.sio`):** `EEG_MOTOR_IMAGERY_AUDIT_OK pairs=29 trunc_refused=1` (held-out `9/14` `R04 > R03`, `mean_drho=+0.0375533959`, `mean_dchir=+36773.0403610523`)
- **Measured C++23 twins:** `TWIN_PASS recs=119 trunc_refused=1 max_diff=5.000e-11 tol=1.000e-09 cert_exact=2/2`, `HABERMAN_TWIN_PASS rows=153 max_diff=4.957e-11 tol=1.000e-09`
- **Measured Layer-3 `Sporos` (`P6`):** `octonion_assoc_verify.spb` (`4,263` B, `SPR1_CHECK_OK`, Root-A `x86run` `exit 0` / `exit 1`), all `5/5` cases 4-way identical (`Lean 4 lrun`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`), `SPOROS_P_TMR <= 831/781250000000` (`1.064e-9`).
- **Gate:** `EEG_OCTONION_VERDICT_GATE_OK` (`--require-4way`).
