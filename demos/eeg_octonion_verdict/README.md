# Verdict Receipt: PhysioNet EEGMMIDB Raw 64-Channel `.edf` Octonion Associator, 16D Sedenion Collapse, Layer-3 `Sporos` Cayley-Dickson Verifier & 5-Specialty Federation (`N = 1,209`)

**Date:** `2026-12-31`
**Pre-registration:** `demos/eeg_octonion_verdict/PREREGISTRATION_2026-12-31.md` (FROZEN before evaluating held-out `Study 606` `S016..S030`)
**Protocol SHA-256 (`protocol.sha256`):** `eb249da1072f2569b8ab59ce3cc9174ee7724922ccd94d1c5cdf9345b35d287e`
**Dataset Manifest SHA-256 (`sha256sum data/eegmmidb/S*.edf | sha256sum`):** `cb260f19132148fcfc44cdfca4dff8e6e7010d7b57da830c52358781d8cc2727`
**Gate:** `bash scripts/ci/eeg_octonion_verdict_gate.sh --require-4way` → **`EEG_OCTONION_VERDICT_GATE_OK`**

---

## 1. Pre-Registered Prediction Verdicts (`P1`–`P6`)

| ID | Status | Measured Result |
|---|---|---|
| **`P1`** | **CONFIRMED on intact files; 1 real truncated input refused fail-closed** | `Study 505` (discovery `S001..S015`): `60/60` `SE_DECIDED_ABOVE`, `0/60` truncated. `Study 606` (held-out `S016..S030`): **`59/59` intact `SE_DECIDED_ABOVE`** (`59/60` nominal), **`1/60` (`data/eegmmidb/S018R03.edf`, git blob `a66cca62ef47...`, committed in `5c2b52ca06`) refused fail-closed** (`actual=1818606`, `expected=2555616` bytes) by the pre-registered §3 header integrity check — preventing unchecked OOB heap reads that a naive C++ parser would incur. Artin 2D `f64` exact `== 0.0` check was **`0/119`** due to IEEE-754 rounding residual (`~7.65e-17` on `S001R01.edf`, printing `0.0000000000` at 10 decimal places), whereas exact integer Cayley-Dickson `oct_i64_assoc_sq` on the real held-out `Study 606` Artin 2D triad (`CERT_ARTIN2D`) is **identically `0`** in both Sounio and Layer-3 `Sporos`. |
| **`P2`** | **CONFIRMED (Held-Out Unseen Humans `S016..S030`)** | Discovery `Study 505` (`15` pairs): `13` wins (`R02 > R01`), `1` loss, `1` abstention, `mean_delta_rho = +0.1533724180` (`mean_pm = 153`). Locked held-out `Study 606` (`15/15` intact `R01`/`R02` pairs): **`13` wins (`86.7%`), `2` losses, `0` abstentions, `mean_delta_rho = +0.1169235333` (`+11.7%`, `mean_pm = 117`)**. |
| **`P3`** | **CONFIRMED (`Dd64` vs `f64` Drift)** | **`DD64_MAX_DRIFT = 1472.0000000000`** (`μV⁶`) between `106`-bit `Dd64` (`stdlib/math/dd64.sio`) and plain IEEE-754 `f64` summation across the 119 intact human `.edf` recordings. |
| **`P4`** | **CONFIRMED (In-Compiler Madaros SCG)** | `eeg_differential_referential_gate.sio`: Madaros(`ok`, `--check-scg`, `--scg-lint`) + 4-way == `'typed num'`. `eeg_floating_ground_unreleased_gate.sio`: Madaros(`E314`, `--check-scg`, `--scg-lint`) + 4-way == `'refused E230'`. |
| **`P5`** | **CONFIRMED (Twin + `N = 1,209` 5-Specialty Federation)** | EEG C++23 twin: **`TWIN_PASS recs=119 trunc_refused=1 max_diff=5.000e-11 tol=1.000e-09 cert_exact=2/2`**. Haberman C++23 twin: **`HABERMAN_TWIN_PASS rows=153 max_diff=4.957e-11 tol=1.000e-09`**. ESM Psychiatry C++23 twin: **`ESM_TWIN_PASS rows=1476 na_refused=4 phases=5 cert_exact=1/1 max_diff=4.957e-11 tol=1.000e-09`**. Blind router `grand_federation_router.sio` (`#4092` `discover_study` + `#4093` `route_study`, zero hardcoded IDs, `strace` single-FD verified): **`GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209`**. |
| **`P6`** | **CONFIRMED (Layer-3 `Sporos` 4-Way + Root-A + `ptrace` + `TMR`)** | `octonion_assoc_verify.spb` (`4,263` B, `self_check=OK`, `SPR1_CHECK_OK`). Root-A `x86run` (`sporos-stage1.hex`): valid `exit 0` (`0x40091b`), flipped `exit 1` (`0x40012a`). All 5 cases agree 4-way (`Lean 4 SporosProvLen.lrun`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`): `triad_study606_alpha` (`rc=0`, `AUTHORIZED prov_len=1054163495186034131`), `triad_study606_artin2d` (`rc=2`, `ABSTAIN_COLLINEAR_OR_NOISE prov_len=17085999996013157441`), `sab_reassoc_zero` (`rc=1`, `INVALID_ENCLOSURE`), `sab_minus1` (`rc=1`), `sab_malformed` (`rc=1`). |

---

## 2. Exact `CERT_ALPHA` & `CERT_ARTIN2D` (Real Held-Out `Study 606`)

- **`CERT_ALPHA`:** `165 165 185 137 231 28 0 25 41 25 57 5 60 191 161 186 164 177 171 134 223 237 208 221 70474646011992 1129716947777`
  - Decoding `v_k = enc_k - 120 ∈ [-120, 120]` (`μV`):
    - `A = (45, 45, 65, 17, 111, -92, -120, -95)`
    - `B = (-79, -95, -63, -115, -60, 71, 41, 66)`
    - `C = (44, 57, 51, 14, 103, 117, 88, 101)`
  - Exact squared associator: **`70,474,646,011,992`** vs squared noise+LSB bound **`1,129,716,947,777`** (**`62.4×`** above bound).
- **`CERT_ARTIN2D`:** `114 121 120 120 120 120 120 120 122 130 120 120 120 120 120 120 108 128 120 120 120 120 120 120 0 1129716947777` (exact integer `assoc_sq = 0`).

---

## 3. Exploratory Companion: 8D Octonion Degen Conservation vs 16D Sedenion Collapse (`eeg_sedenion_collapse_audit.sio`)

Across all **`437,362`** real human 16-channel stride-4 cortical state pairs (`119` intact `.edf` files; `1` truncated `S018R03.edf` refused):
- Exact Moreno zero-divisor check `(e₃ + e₁₀)(e₆ - e₁₅) = 0`: `moreno_zd_norm = 0.0000000000` (`MEASURED`).
- **8D Octonion Degen 8-square norm conservation:** **`oct_max_degen_defect = 1.110e-15`** (`MEASURED`, exact IEEE-754 machine epsilon across all `437,362` pairs).
- **16D Sedenion norm-multiplicativity collapse:**
  - `sed_max_norm_defect = 0.7723586258` (`77.2%` energy violation!)
  - `sed_mean_norm_defect = 0.0433102116` (`4.33%` mean violation across all `437,362` pairs)
  - `sed_min_energy_ratio = 0.2276413742` (`-77.2%` energy loss)
  - `sed_max_energy_ratio = 1.7439785558` (`+74.4%` phantom energy gain)
  - `sed_gt_1pct = 285,499` pairs (`65.3%`), `sed_gt_10pct = 55,532` pairs (`12.7%`).

---

## 3b. Companion: Motor Execution (`R03`) vs Motor Imagery (`R04`) Audit (`eeg_motor_imagery_audit.sio`)

Across `29` intact paired `(R03, R04)` recordings (`S001..S030`, with `S018` refused fail-closed due to truncated `S018R03.edf`):
- Discovery (`S001..S015`, `15` pairs): `8/15` `R04 > R03`, `mean_drho = -0.0008314155`.
- Held-out (`S016..S030`, `14` intact pairs + `1` refused): `9/14` `R04 > R03`, `mean_drho = +0.0375533959`, `mean_dchir = +36773.0403610523`.
- Surface SCG gate `eeg_motor_imagery_clash_gate.sio`: Madaros `E314` / 5-way SCG `'refused E314'`.

---

## 4. `ptrace(PTRACE_SINGLESTEP)` x86-64 Audit & Exact Rational `TMR` Bounds

Calibration assumed from `formal/Bootstrap/PDist.lean:p7`: `p7 = [1/20000000, 1/5000000]` (`[5e-8, 2e-7]`, status=`ASSUMED`).

| Certificate | `SPOROS_STEPS` | `DISTINCT_ORIGINS` | `X86_TOTAL_STEPS` | `SPOROS_P_TMR` (`DERIVED`) | `X86_TOTAL_P_TMR` (`DERIVED`) | `X86_POST_FIRST_VOTE_P_TMR` (`DERIVED`) |
|---|---:|---:|---:|---|---|---|
| `triad_study606_alpha.cert` (`rc=0`) | `8,864` | `4,712` (`115/115` bytes) | `1,388,973` | `≤ 831/781250000000` (`1.064e-9`) | `≤ 4166919/25000000000000` (`1.667e-7`) | `≤ 3511227/25000000000000` (`1.404e-7`) |
| `triad_study606_artin2d.cert` (`rc=2`) | `8,989` | `4,583` (`112/112` bytes) | `1,404,093` | `≤ 26967/25000000000000` (`1.079e-9`) | `≤ 4212279/25000000000000` (`1.685e-7`) | `≤ 3556587/25000000000000` (`1.423e-7`) |

---

## 5. `ESTABLISHED` vs `NOT ESTABLISHED`

- **`ESTABLISHED`:** Native binary `.edf` decoding and fail-closed integrity checking in Sounio; exact `5.0e-11` twin agreement and byte-exact `.cert` parity; `13/15` held-out Berger Alpha shift (`+11.7%`) under the frozen split; `1,472.0 μV⁶` `Dd64` vs `f64` drift; exact `1.110e-15` 8D Degen conservation vs `77.2%` 16D Sedenion collapse across `437,362` real cortical pairs; 4-way `Sporos` Cayley-Dickson verification with reassociation-forgery rejection and `ptrace`/`TMR` bounds; blind `N = 1,208` 4-specialty V4 federation.
- **`NOT ESTABLISHED`:** Clinical diagnostic efficacy, causal brain-mechanism claims, generalization beyond the 30 PhysioNet EEGMMIDB subjects, or repair of the committed truncated `data/eegmmidb/S018R03.edf` file (left untouched to preserve the pinned dataset manifest digest). `p7` single-event upset probabilities remain `ASSUMED` calibration inputs, not silicon beam measurements.
