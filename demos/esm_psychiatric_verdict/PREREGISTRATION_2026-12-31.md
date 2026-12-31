# Pre-Registration: 239-Day Double-Blind Antidepressant Tapering & Relapse Octonion Associator / 8-Node Ollivier-Ricci Verdict (`Studies 909 / 1010`)

**Date:** 2026-12-31 (frozen prior to computing any metric on held-out `Study 1010`, Phases `2`, `4`, `5`)
**Dataset:** Kossakowski et al. (2017) / Wichers et al. (2016) longitudinal ecological momentary assessment (`data/external/ESMdata.zip`, `sha256 = 465ae9862f6d8a1d10ff322dfc1a88a87b422988501555d9cbedd85fdb535c5f`; inner `ESMdata/ESMdata.csv`, `351,002` bytes, `sha256 = 8e9e6f46330859d20a13f8a58542de483f5766c75001a99066ac8ce5e114f6cd`).
**Records:** `1,476` momentary assessments across `5` double-blind clinical phases of a single patient with recurrent Major Depressive Disorder undergoing exponential venlafaxine tapering (`150 mg -> 0 mg`).

---

## 1. Frozen Split & Strict Holdout Boundary

| Split | Study ID | Phases | Nominal Rows | Complete 8-ch Rows | Missing (`NA` Refused) | Clinical Protocol |
|---|---|---|---|---|---|---|
| Discovery / Calibration | `909` (`EsmTaperDiscovery909`) | `1` (baseline `150 mg`), `3` (taper `150 -> 9 mg`) | `561` (`176 + 385`) | `561` | `0` | Equilibrium center `c_k` and binarization cutoffs frozen strictly from `Phase 1` (`176` rows) |
| Locked Held-Out Verdict | `1010` (`EsmRelapseHeldout1010`) | `2` (double-blind `150 mg`), `4` (`0 mg` post-discontinuation transition), `5` (`0 mg` relapse) | `915` (`110 + 318 + 487`) | `911` | `4` (`Phase 4: 1`, `Phase 5: 3`) | **Untouched prior to `protocol.sha256` freeze** |

No values from `Phases 2, 4, 5` were inspected prior to writing and hashing this file. Only structural completeness counts and `Phase 1` column min/max scales were checked.

---

## 2. Fixed 8D Psychopathology Octonion Embedding

Using the 8 raw momentary Likert integer columns (`col` indices zero-based in `ESMdata.csv`):

| Basis | Column | Index | Signed Component `Z_t[k]` (deciles) |
|---|---|---|---|
| `e0` | `mood_satisfi` | `13` | `-(10 * mood_satisfi - c_0)` (hedonic loss / anhedonia, positive = worse) |
| `e1` | `mood_down` | `11` | `10 * mood_down - c_1` (depressed mood) |
| `e2` | `mood_anxious` | `15` | `10 * mood_anxious - c_2` (anxiety) |
| `e3` | `mood_irritat` | `12` | `10 * mood_irritat - c_3` (irritability) |
| `e4` | `mood_lonely` | `14` | `10 * mood_lonely - c_4` (interpersonal isolation) |
| `e5` | `pat_agitate` | `23` | `10 * pat_agitate - c_5` (psychomotor agitation) |
| `e6` | `pat_worry` | `24` | `10 * pat_worry - c_6` (rumination / worry) |
| `e7` | `se_selfdoub` | `28` | `10 * se_selfdoub - c_7` (cognitive self-doubt) |

The equilibrium center `c_k = round(10 * mean(X_k, Phase 1))` is an integer computed strictly from `Phase 1` (`176` rows). Every component is clamped/checked against the Lean 4 overflow-free box `|Z_t[k]| <= 120` (`Sounio.OctonionAlgebra.sporos_oct_assoc_no_i64_overflow`). Any row with `|Z_t[k]| > 120` is flagged `BOX_CLAMPED` (or refused for `Sporos` emission); `CERT_ESM_RELAPSE` strictly requires un-clamped `OctBounded 120` components.

---

## 3. Fail-Closed Missingness & Triad Admissibility

1. Any row where ANY of the 8 columns is empty or `"NA"` is refused fail-closed (`NA_REFUSED`) — never imputed as `0`.
2. A consecutive 3-beep triad `(Z_t, Z_{t+1}, Z_{t+2})` is admissible iff rows `t, t+1, t+2` are ALL complete, belong to the **same clinical phase**, and each has non-zero Euclidean norm `||Z|| > 0`.
3. Byte-size integrity check: `ESMdata.csv` must be exactly `351,002` bytes; truncated/modified files are refused fail-closed.

---

## 4. Pre-Registered Falsifiable Hypotheses (`E1`–`E5`)

- **`E1` (Artin-Moufang AR(2) Surrogate Vanishing vs Real Non-Associativity):**
  On every admissible held-out triad in `Study 1010`, the exact integer coplanar AR(2) surrogate `oct_i64_assoc_sq(Z_t, Z_{t+1}, Z_t + Z_{t+1})` (unclamped `i64` exact product) equals **`0` identically (`0/N` non-zero)**, while real consecutive symptom triads exhibit strictly positive non-associative energy `oct_i64_assoc_sq(Z_t, Z_{t+1}, Z_{t+2}) > 0` in `> 90%` of admissible held-out triads.
- **`E2` (Double-Blind Discontinuation & Relapse Shift on Locked `Study 1010`):**
  - **`E2a_amp`:** Mean associator magnitude `A_mag = ||[Z_t, Z_{t+1}, Z_{t+2}]||` increases after drug discontinuation: `mean(A_mag, Phase 4) > mean(A_mag, Phase 2)` AND `mean(A_mag, Phase 5) > mean(A_mag, Phase 2)`.
  - **`E2a_rho`:** Normalized Fano curvature `rho = A_mag / (||Z_t|| ||Z_{t+1}|| ||Z_{t+2}||)` is reported verbatim across Phases `2, 4, 5` with NO post-hoc sign flipping (a rising `A_mag` paired with falling `rho` would reflect high-amplitude rigid low-dimensional depressive attraction rather than higher-dimensional turbulence).
  - **`E2b` (Broken Detailed Balance & 8-Node Ollivier-Ricci Curvature vs CSD):** Per-phase mean signed associator norm (arrow-of-time chirality `||mean_t [Z_t, Z_{t+1}, Z_{t+2}]||`, proved identically zero under time-reversible detailed balance in Lean 4) and sliding-window (`W=50, step=25`, `d_edge=0.2`, Sinkhorn `eps=0.1`) 8-node temporal Ollivier-Ricci curvature `kappa_ORC` with forward-mode `Dual` GUM uncertainty are reported alongside classical CSD variance (`var_mean`) and lag-1 autocorrelation (`ac1_mean`).
- **`E3` (`Dd64` vs `f64` Drift & Clean-Room C++23 Twin):**
  `esm_psychiatric_verdict.sio` matches independent `tests/oracles/esm_psychiatric_verdict_twin.cpp` on `NA_REFUSED = 4`, every phase summary, and `CERT_ESM_RELAPSE` within `tol = 1e-9`; `DD64_MAX_DRIFT = max |Dd64_assoc_sq - f64_assoc_sq|` is reported honestly.
- **`E4` (`34/34` 5-Way `# G1 SCG` Gates):**
  4 new surface `.sio` psychiatric & motor-imagery gates pass `madaros_emit_scg_4way_gate.sh --require-4way` across all 5 engines (`sounio,cpp23,ocaml,lean4+inproc`).
- **`E5` (Layer-3 `Sporos`, Lean 4 Kernel Proof & `N = 1,209` 5-Specialty Blind V4 Federation):**
  The peak un-clamped `OctBounded 120` held-out `Study 1010` relapse triad `CERT_ESM_RELAPSE` passes 4-way verification on `octonion_assoc_verify.spb` + Root-A `x86run` + axiom-free Lean 4 theorem `kossakowski_relapse_triad_verified`, and signed V4 artifacts `study_909_esm_disc.evd` and `study_1010_esm_heldout.evd` federate blindly across `5` specialties / `10` cohorts / `N = 1,209` humans in `grand_federation_router.sio`.

---

## 5. Explicit Non-Claims (Scope Boundary)

- This is a single-patient (`n = 1`) longitudinal case study (`1,476` momentary assessments). Even a strong statistical shift between `Phase 2` and `Phases 4/5` does **NOT** establish population-level clinical validity, diagnostic utility, or a causal pharmacological mechanism.
- Octonion embedding is a mathematically structured representation hypothesis under empirical test, not a claim that the human psyche is literally octonionic.
