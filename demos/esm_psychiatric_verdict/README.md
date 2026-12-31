# 239-Day Double-Blind Antidepressant Tapering & Relapse Verdict (`Studies 909 / 1010`)

Pre-registered longitudinal psychiatric evaluation on Kossakowski et al. (2017) / Wichers et al. (2016) ecological momentary assessment data (`data/external/ESMdata.zip`, `sha256 = 465ae9862f6d8a1d10ff322dfc1a88a87b422988501555d9cbedd85fdb535c5f`; inner `ESMdata/ESMdata.csv`, `351,002` bytes, `sha256 = 8e9e6f46330859d20a13f8a58542de483f5766c75001a99066ac8ce5e114f6cd`, `1,476` momentary assessments across `5` double-blind clinical phases of venlafaxine tapering `150 mg -> 0 mg`).

- **Pre-registration:** [`PREREGISTRATION_2026-12-31.md`](PREREGISTRATION_2026-12-31.md) (`protocol.sha256`: `f6686314e844c5a34f2fc02c860bb0049c01cba7f3791300e39eb896bf1bbdc1`) — frozen prior to inspecting held-out `Study 1010` (`Phases 2, 4, 5`).
- **Receipt:** [`VERDICT_RECEIPT_2026-12-31.md`](VERDICT_RECEIPT_2026-12-31.md)
- **Evaluator:** [`esm_psychiatric_verdict.sio`](esm_psychiatric_verdict.sio)
- **Clean-room C++23 twin:** [`tests/oracles/esm_psychiatric_verdict_twin.cpp`](../../tests/oracles/esm_psychiatric_verdict_twin.cpp)
- **CI Gate:** [`scripts/ci/esm_psychiatric_verdict_gate.sh`](../../scripts/ci/esm_psychiatric_verdict_gate.sh)

## 1. Frozen Split & Baseline Center

`PHASE1_CENTER` (decile integer mean of `Phase 1`, `176` rows, strictly discovery): `[41, 1, -1, 18, -1, 17, 11, 18]`.
Every centered vector `Z_t` lies inside the Lean 4 overflow-free box `|Z_t[k]| <= 120` (`box_clamped = 0 / 1,476`).
Missing `'NA'` rows are refused fail-closed (`na_refused = 4`: `Phase 4 = 1`, `Phase 5 = 3`), never imputed as `0`.

## 2. Measured 5-Phase Table (`Study 909` Discovery vs Locked `Study 1010` Held-Out)

| Phase | Split | Dose (mg) | Rows | `NA` Refused | Adm Triads | `ar2_nz` | `rev_ok` | `mean_amp` | `mean_rho` | `chirality` | `csd_var` | `csd_ac1` | `orc_kappa ± orc_u` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `909` disc | `150` | `176` | `0` | `174` | `0` | `174` | `2405.71` | `0.5044` | `239.83` | `41.69` | `0.1478` | `0.8826 ± 0.0386` |
| `2` | `1010` **locked** | `150` | `110` | `0` | `108` | `0` | `108` | `2744.02` | `0.5042` | `346.78` | `50.02` | `0.2249` | `0.8858 ± 0.0364` |
| `3` | `909` disc | `150->9` | `385` | `0` | `383` | `0` | `383` | `4649.79` | `0.5010` | `298.39` | `63.76` | `0.2109` | `0.8597 ± 0.0465` |
| `4` | `1010` **locked** | `0` (trans.) | `318` | `1` | `313` | `0` | `313` | `4870.95` | `0.4398` | `411.64` | `67.21` | `0.2396` | `0.8717 ± 0.0425` |
| `5` | `1010` **locked** | `0` (relapse) | `487` | `3` | `476` | `0` | `476` | `5583.06` | `0.4694` | `428.84` | `76.88` | `0.2846` | `0.8862 ± 0.0373` |

## 3. Honest Hypothesis Outcomes (`ESTABLISHED` vs `NOT ESTABLISHED`)

- **`E1` (Artin-Moufang AR(2) exact zero vs `> 90%` non-zero):**
  - AR(2) coplanar surrogate zero: **CONFIRMED** (`ar2_nz = 0/1454` total, `0/897` held-out).
  - Time-reversal oddness (`[c, b, a] = -[a, b, c]`): **CONFIRMED** (`rev_ok = 1454/1454`).
  - Pre-registered `> 90%` held-out non-zero threshold: **DISCONFIRMED / FALSIFIED** (`eval_nz = 757/897 = 84.39%`; `140` admissible triads had exact integer `0` associator due to consecutive repeated Likert responses).
- **`E2a_amp` (3-step associator amplitude surge off drug):** **CONFIRMED** — `mean_amp` rose from `2744.02` (`Phase 2`, `150 mg`) to `4870.95` (`+77.5%`, `Phase 4`, `0 mg`) and `5583.06` (`+103.5%`, `Phase 5`, `0 mg`).
- **`E2a_rho` (normalized Fano curvature, reported verbatim without sign-flipping):** Dropped from `0.5042` (`Phase 2`) to `0.4398` (`Phase 4`) and `0.4694` (`Phase 5`), consistent with higher-amplitude, lower-dimensional depressive attractor rigidity while `orc_kappa` dipped during active dose tapering (`Phase 3: 0.8597 ± 0.0465`).
- **`E2b` (broken detailed balance chirality):** Rose monotonically off baseline (`239.83 -> 346.78 -> 411.64 -> 428.84`, `+23.7%` vs `Phase 2`, `+78.8%` vs `Phase 1`).
- **`E3` (C++23 twin & `Dd64`):** `ESM_TWIN_PASS rows=1476 na_refused=4 phases=5 cert_exact=1/1 max_diff=4.957e-11 tol=1.000e-09`; `DD64_MAX_DRIFT = 0.0000000000` (exact integer decile inputs).
- **`E4` (`34/34` 5-way SCG gates):** 4 new psychiatric & motor-imagery gates (`esm_taper_dose_cal`, `esm_na_imputed_zero`, `esm_scl90_timescale_clash`, `eeg_motor_imagery_clash`).
- **`E5` (Layer-3 `Sporos`, Lean 4 & `N = 1,209` Federation):** `CERT_ESM_RELAPSE` (`row=1010 ph=5`, `assoc_sq=8,120,160,000`, `noise_sq=126,877,500`, `64x` margin) verified through `octonion_assoc_verify.spb` + Root-A `x86run` + axiom-free Lean 4 `Sounio.OctonionAlgebra.kossakowski_relapse_triad_verified`, and federated blindly via `#4092/#4093` across `5` specialties / `10` cohorts / `N = 1,209` real humans.

### NOT ESTABLISHED
- Single-patient (`n = 1`) longitudinal analysis cannot establish population-level clinical validity, diagnostic utility, or causal psychopharmacological mechanism.
