# Pre-Registration: Raw 64-Channel Human Brainwave (`.edf`) Non-Associative Octonion Associator, `Dd64` Precision, Layer-3 `Sporos` Cayley-Dickson Verifier, and 3-Specialty Federation (`N = 902`: Studies 101/202 + 303/404 + 505/606)

**Date:** `2026-12-31`
**Status:** FROZEN BEFORE INSPECTING OR EVALUATING HELD-OUT `Study 606` (`S016..S030`, 60 raw `.edf` files)
**Protocol hash file:** `demos/eeg_octonion_verdict/protocol.sha256`

This pre-registration locks the dataset manifest digest, subject-level split boundary, native binary `.edf` decoding formula, 8-channel cortical octonion embedding, Cayley-Dickson associator statistic, `Dd64` vs `f64` control, Artin 2D alternativity control, 4-channel `SoundEnclosure` uncertainty budget, Layer-3 `Sporos` overflow-free Cayley-Dickson certificate check, and falsifiable predictions (`P1`–`P6`) before inspecting any recording from held-out subjects `S016..S030`. No threshold, lag, channel selection, or prediction may be edited after `Study 606` is evaluated.

---

## 1. Real Public Human Dataset (SHA-256 Pinned)

- **Source:** PhysioNet EEG Motor Movement/Imagery Dataset (`EEGMMIDB`, Schalk et al., *IEEE Trans. Biomed. Eng.*, 2004; 51(6):1034–1043), committed under `data/eegmmidb/S001R01.edf .. S030R04.edf`.
- **Volume:** `30` unique human subjects × `4` runs = `120` raw binary `.edf` (`EDF+C`) files (`160 Hz`, `64` scalp EEG channels + `1` `EDF Annotations` channel):
  - `R01`: Eyes-Open resting baseline (~61 s)
  - `R02`: Eyes-Closed resting baseline (~61 s; classic Berger posterior alpha rhythm)
  - `R03`: Motor Execution (left/right fist open/close, ~125 s)
  - `R04`: Motor Imagery (imagined left/right fist, ~125 s)
- **Manifest SHA-256 (`sha256sum data/eegmmidb/S*.edf | sha256sum`):**
  `cb260f19132148fcfc44cdfca4dff8e6e7010d7b57da830c52358781d8cc2727`
- **Combined 3-Specialty Human Federation Count:**
  Cleveland Cardiology (`303`) + Wisconsin Oncology (`569`) + PhysioNet EEGMMIDB (`30` subjects / `120` `.edf` recordings) = **`902` unique human patients/subjects**.

---

## 2. Locked Subject-Level Split (`Study 505` -> `Study 606`)

- **Discovery Cohort (`Study 505`, runtime `study_id = 505`):** subjects `S001..S015` (`15` humans, `60` raw `.edf` files).
- **Locked Held-Out Validation Cohort (`Study 606`, runtime `study_id = 606`):** subjects `S016..S030` (`15` humans, `60` raw `.edf` files), completely untouched until after this protocol is SHA-256 frozen.

---

## 3. Native Binary `.edf` Decoding & 8D Cayley-Dickson Octonion Trajectory

- **Dynamic header parsing:** Pure Sounio reads `header_bytes`, `nrec`, `ns`, channel labels (trimmed of trailing spaces and `.`, case-insensitive), `phys_min`, `phys_max`, `dig_min`, `dig_max`, and `samples_per_record`, and validates `file_size(path)` against `header_bytes + 2 * nrec * sum(spr)`.
- **Canonical 8-channel cortical octonion embedding (`e0..e7`):**
  `e0 = Cz`, `e1 = C3`, `e2 = C4`, `e3 = Fc3`, `e4 = Fc4`, `e5 = O1`, `e6 = O2`, `e7 = Oz`.
- **Calibration & DC removal:**
  For each 16-bit signed little-endian ADC sample $d_{c,t} \in [-32768, 32767]$:
  $$g_c = \frac{\text{phys\_max}_c - \text{phys\_min}_c}{\text{dig\_max}_c - \text{dig\_min}_c}, \qquad v_{c,t} = \text{phys\_min}_c + (d_{c,t} - \text{dig\_min}_c) \cdot g_c$$
  $$x_{c,t} = v_{c,t} - \bar{v}_c \quad (\mu\text{V})$$
- **Non-overlapping stride-4 triads ($\Delta = 4$ samples = `25 ms` quarter-alpha lag):**
  For $t = 4, 8, \dots, T - 5$ ($M$ triads per recording):
  $A_t = O(t - 4)$, $B_t = O(t)$, $C_t = O(t + 4) \in \mathbb{O}$, evaluated via Cayley-Dickson multiplication (`stdlib/algebra/octonion.sio`):
  $$L_t = (A_t \cdot B_t) \cdot C_t, \qquad R_t = A_t \cdot (B_t \cdot C_t), \qquad \alpha_t = L_t - R_t$$
- **`Dd64` (`106`-bit double-double) vs `f64` control:**
  Accumulate $\Sigma_\alpha = \sum_{t} \|\alpha_t\|^2$, $\Sigma_\Pi = \sum_{t} \|A_t\|^2 \|B_t\|^2 \|C_t\|^2$, and sensitivity sum $\Sigma_S = \sum_{t} (\|A_t\|\|B_t\| + \|B_t\|\|C_t\| + \|A_t\|\|C_t\|)$ in both `Dd64` (`stdlib/math/dd64.sio`) and plain `f64`, logging $|\Sigma_{\alpha,\text{dd64}} - \Sigma_{\alpha,\text{f64}}|$.
- **Summary observables:**
  $$V_{\text{assoc}} = \sqrt{\Sigma_{\alpha,\text{dd64}} / M}\; (\mu\text{V}^3), \qquad V_{\text{prod}} = \sqrt{\Sigma_{\Pi,\text{dd64}} / M}\; (\mu\text{V}^3), \qquad \rho = \frac{V_{\text{assoc}}}{V_{\text{prod}}} \in [0, 2]$$
- **Artin 2D alternativity negative control:**
  Projecting onto the 2D complex subalgebra $O_{\text{2D}}(t) = (x_{0,t}, x_{5,t}, 0, 0, 0, 0, 0, 0) \in \text{span}(e_0, e_1)$ must yield exact $\Sigma_{\alpha,\text{2D}} = 0$.

---

## 4. Separated 4-Channel `SoundEnclosure` (`val`, `err`, `u`, `K`)

- Per-channel ADC quantization SD $\sigma_{\text{ADC},c} = |g_c| / \sqrt{12}$, electrode thermal noise $\sigma_{\text{elec}} = 1.0\,\mu\text{V}$, combined $\sigma_{\text{chan}} = \sqrt{\max_c \sigma_{\text{ADC},c}^2 + 1.0^2}$, and Knightian half-LSB worst-case step $\delta_{\text{LSB}} = 0.5 \max_c |g_c|$.
- Recording RMS associator uncertainty (non-overlapping triads):
  $$u_V = \frac{2\sqrt{6}\,\sigma_{\text{chan}}\,(\Sigma_S / M)}{\sqrt{M}}, \qquad K_V = \frac{4\,\delta_{\text{LSB}}\,(\Sigma_S / M)}{\sqrt{M}}$$
- Dimensionless ratio uncertainty: $u_\rho = u_V / V_{\text{prod}}$, $K_\rho = K_V / V_{\text{prod}}$.
- Paired within-subject Berger Alpha shift $\Delta \rho_s = \rho_{s,R02} - \rho_{s,R01}$ with outward `SoundEnclosure` `se_sub`, $u_{\Delta\rho,s} = \sqrt{u_{\rho,R02}^2 + u_{\rho,R01}^2}$, $K_{\Delta\rho,s} = K_{\rho,R02} + K_{\rho,R01}$, decided via `se_decide(enc_delta, K_delta, u_delta, 0.0)`.

---

## 5. Pre-Registered Falsifiable Predictions (`P1`–`P6`)

- **`P1` (Non-Associative Cortical Signal Existence & Artin 2D Control):** All `60/60` held-out recordings (`Study 606`, `S016..S030` × `R01..R04`) satisfy `se_decide(se_point(V_assoc), K_V, u_V, 0.0) == SE_DECIDED_ABOVE (1)`, while all `60/60` Artin 2D controls satisfy $\Sigma_{\alpha,\text{2D}} == 0$.
- **`P2` (Held-Out Berger Alpha Shift `R02 > R01` on `S016..S030`, Unspared From Falsification):** Record exact held-out mean $\overline{\Delta \rho}_{\text{Study 606}}$ and per-subject decided wins (`R02 > R01`), losses (`R02 < R01`), and abstentions (`SE_ABSTAIN_BAND`). Prediction: $\overline{\Delta \rho}_{\text{Study 606}} > 0$ and strictly more than 50% of decided held-out subjects show `SE_DECIDED_ABOVE`. Report honestly if falsified!
- **`P3` (`Dd64` vs `f64` Drift Witness):** Observe and report nonzero `max |sum_dd64 - sum_f64| > 0` across the `120` real EEG recordings.
- **`P4` (In-Compiler Madaros `--check-scg` & `--scg-lint` 4-Way Gate):** Multi-module EEG reference gates (`demos/eeg_octonion_verdict/gates/`) pass in-process Madaros `--check-scg` and match across `souc --scg-lint`, `cpp23`, `ocaml`, and `lean4` (`typed num` vs `refused E230` / Madaros `E314`).
- **`P5` (Independent C++23 `.edf` Twin & `N = 902` 3-Specialty Blind Federation):** `tests/oracles/eeg_octonion_verdict_twin.cpp` matches Sounio on all `120` recordings (`max_diff < 1e-10` on $\rho$, exact `.cert` bytes `2/2`). Blind router `grand_federation_router.sio` discovers and routes all `6` V4 `.evd` studies (`101/202`, `303/404`, `505/606` = `902` humans) via `#4092` `discover_study` and `#4093` `route_study` with zero hardcoded study IDs, refusing cross-specialty joins (`-1`), discovery→held-out joins (`-1`), and tampered/missing files (`reason=1`).
- **`P6` (Layer-3 `Sporos` Cayley-Dickson Octonion Verifier `octonion_assoc_verify.spb`):** Executes full 8D integer Cayley-Dickson `(A*B)*C` and `A*(B*C)` inside `Sporos` with fail-closed `|v_k| <= 120` overflow guard, verifies exact Euclidean squared associator norm `sum_{k=0}^7 (L_k - R_k)^2`:
  - Real held-out `Study 606` peak clean alpha triad (`max |v_k| <= 120`, `norm_sq > noise_bound_sq`): `exit 0` (`AUTHORIZED`)
  - Real held-out `Study 606` Artin 2D collinear triad (`norm_sq == 0 <= noise_bound_sq`): `exit 2` (`ABSTAIN_COLLINEAR_OR_NOISE`)
  - 3 sabotaged mutants including a **reassociation-forged mutant** (`claimed_assoc_sq = 0` on non-associative triad, `norm_sq - 1`, malformed): `exit 1` (`INVALID_ENCLOSURE`)
  - Verified on Root-A `spr1_check` + `sporos-stage1.hex` (`x86run`), 4-way `Sporos` (`Lean 4 lrun`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`), `ptrace`, and exact rational `TMR` bounds.
