# Verdict Receipt: WDBC Oncology (`N = 569`) & Multi-Specialty Real Human Clinical Federation (`N = 872`)

**Date:** `2026-12-30`
**Pre-registration:** [`PREREGISTRATION_2026-12-30.md`](PREREGISTRATION_2026-12-30.md) (frozen **before** inspecting/evaluating held-out `Study 404` rows `285..569`)
**Protocol SHA-256:** `2403001463a47e8786cedeaaa9343f32edb3ee48a86b12b09d1397e92f24f39c` (`protocol.sha256` verified `OK`)
**Dataset SHA-256 (`datasets/san_real_patient/wdbc.data`):** `d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a`
**Gate script:** [`scripts/ci/wdbc_federated_verdict_gate.sh`](../../scripts/ci/wdbc_federated_verdict_gate.sh) → **`WDBC_FEDERATED_VERDICT_GATE_OK`** (`6/6` stages, `--require-4way`)

---

## 1. Cohort Summary (`MEASURED`)

### Discovery (`Study 303`, rows `1..284`, `N = 284`)
- Malignant (`M`): `145`, Benign (`B`): `139`
- Diagonal-variance Fisher discriminant discovery errors: `26 / 284` (`92`‰ = `9.15%`)
- `BIAS = -32.060777251931590`

### Locked Held-Out Validation (`Study 404`, rows `285..569`, `N = 285`)
| Metric | Value | Status |
|---|---|---|
| Naive point classifier errors | `11 / 285` (`3.86%`, `39`‰) | `MEASURED` |
| Certified `SoundEnclosure` decided | `263 / 285` (`92.28%` coverage) | `MEASURED` |
| Certified `SoundEnclosure` decided errors | `5 / 263` (`1.90%`, `19`‰; `4` FN, `1` FP) | `MEASURED` |
| Selective risk reduction (`naive - decided`) | **`-20`‰ (`-1.96` pp; >50% relative reduction)** | `DERIVED` |
| Abstained borderline biopsies (`SE_ABSTAIN_BAND = 3`) | `22 / 285` (`7.72%`, `77`‰) | `MEASURED` |
| Rule-in (`MALIGNANT`, `1`) / Rule-out (`BENIGN`, `2`) | `61` / `202` | `MEASURED` |
| Naive errors intercepted by abstention | **`6 / 11` (`54.5%`: `2` FN malignant + `4` FP benign)** | `MEASURED` |
| Enclosure straddles among decided biopsies | **`0`** | `MEASURED` |
| Representative decided / abstained rows | Row `285` / Row `289` | `MEASURED` |

---

## 2. Prediction-by-Prediction Audit (`P1`–`P6`)

- **`P1` (Held-Out Selective Risk): HELD (`ESTABLISHED` on this retrospective split).** `Err_decided = 5/263 (1.90%) < Err_naive = 11/285 (3.86%)` at `Cov_decided = 263/285 (92.28% >= 75.0%)`.
- **`P2` (Zero Straddle & Error Capture): HELD (`MEASURED`).** `straddle_decided = 0`; abstaining on `7.72%` (`22/285`) of borderline FNA biopsies intercepted `2` false-benign malignant cases and `4` false-malignant benign cases (`6/11 = 54.5%` of all naive errors).
- **`P3` (`#4092` `discover_study` + `#4093` `route_study` Blind Federation, `N = 872` patients): HELD with documented negative-control nuance (`MEASURED`).**
  - Independent compiled binary [`federated_clinical_router.sio`](federated_clinical_router.sio) contains zero hardcoded study IDs and blindly recovered all 5 V4 `.evd` records across 2 specialties and 4 cohorts (`303 + 569 = 872` patients):
    - Cleveland Cardiology: `101` (`FValidation=127`), `202` (`FFairnessGap=7`)
    - Wisconsin Oncology: `303` (`FValidation=92`), `404` (`FFairnessGap=20`), `404` (`FAcquisitionPolicy=7`, integer abstention percent `floor(22*100/285)=7`, because built-in `FAcquisitionPolicy` ceiling is `10000` so `22*1000=22000` is rejected as out-of-domain)
  - Joins: `same_404 = 404`, `cross_specialty (202 vs 404) = -1`, `disc_vs_heldout (303 vs 404) = -1`.
  - `route_study` refused `tampered.evd` (`reason=1`) and `does_not_exist.evd` (`reason=1`). `strace` confirmed `study404_policy.evd` opened twice total (once by `discover_study`, once by `route_study`).
  - *Honest nuance vs frozen `P3` wording:* failed-premise rejection (`reason = -2`) was exercised via `try_study(404, "FValidation", naive_err_pm, decided_err_pm) -> -2` inside [`wdbc_human_verdict.sio`](wdbc_human_verdict.sio), rather than writing a failed-premise `.evd` file to disk for `route_study`, because `try_record_study` atomically refuses to persist a record whose premise fails.
- **`P4` (Multi-Module Current-Source Madaros `--emit-scg` 4-Way): HELD (`MEASURED`).**
  - [`gates/fna_differential_release_gate.sio`](gates/fna_differential_release_gate.sio) (importing [`gates/fna_stain_calibrator.sio`](gates/fna_stain_calibrator.sio)): Madaros `check: OK` → `--emit-scg` → `4-way == 'typed num'`.
  - [`gates/fna_uncalibrated_raw_gate.sio`](gates/fna_uncalibrated_raw_gate.sio) (importing `fna_stain_calibrator.sio`): Madaros `error[E314]` → `--emit-scg` → `4-way == 'refused E230'`.
  - Note: uses concrete imported boundary functions (`req_fna`, `req_fna_exact`) because Madaros's legacy multi-module preflight checker rejects cross-module unspecialized generic `preserve_shift<T>` with `E009`.
- **`P5` (Independent C++23 Twin Parity): HELD (`MEASURED`).**
  - `TWIN_PASS rows=285 max_diff=4.263e-14 tol=1.000e-11 cert_exact=2/2` (`0` decision mismatches across all `285` held-out biopsies).
- **`P6` (Layer-3 `Sporos` `.spb` + Root-A + `ptrace` + `TMR`): HELD (`MEASURED` execution / `DERIVED` bounds / `ASSUMED` `p7`).**
  - `fna_cert_verify.spb`: `1,395` bytes (`self_check=OK`).
  - Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`): valid `exit 0` (`0x40091b`), flipped mutant `exit 1` (`0x40012a`).
  - 4-way parity (`lean=lrun/vm/fast/audit`):
    - `decided_study404` (Row `285`): `rc=0`, `388/388` `.cert` bytes in `Origin` set (`16,117` origins), `SPOROS_STEPS == L_VM_VOTE_CALLS == 16,922`, `X86_TOTAL_STEPS = 2,212,475`, `X86_TOTAL_P_TMR <= 265497/1000000000000 (~2.654970e-07)`.
    - `abstained_study404` (Row `289`): `rc=2`, `388/388` `.cert` bytes in `Origin` set (`16,117` origins), `SPOROS_STEPS == L_VM_VOTE_CALLS == 17,077`, `X86_TOTAL_STEPS = 2,231,657`, `X86_TOTAL_P_TMR <= 6694971/25000000000000 (~2.677988e-07)`.
    - 3 sabotaged mutants (`sab_val_lo`, `sab_val_hi`, `sab_malformed`): `rc=1` across `DAG/vm/fast/audit`.

---

## 3. Genuine Boundaries (`NOT ESTABLISHED`)

- Retrospective observational analysis of public historical UCI data; prospective clinical trials and regulatory approval are `NOT ESTABLISHED`.
- Physical silicon radiation-beam calibration for `p7 = [5e-8, 2e-7]` and `TMR.lean:22-30` voter assumptions remain `ASSUMED`.
- Study IDs (`101`, `202`, `303`, `404`) enforce anti-leakage and separation inside validated V4 records; they do not cryptographically authenticate physical laboratory instruments or chain of custody.
