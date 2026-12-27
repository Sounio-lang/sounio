# [Sato] A3 Q4 — Synthetic Dataset Specification & Pre-Analysis Expected Signs (`EXPECTED.md`)

Generated deterministically by `experiments/tribe_music_a3/gen_q4.cpp` on Slurm (`cpu-hpc`) **prior to implementing or running `q4.cpp`**.

---

## 1. Directory Layout (`BASE = .../a3-q4/synthetic`)

Matches the relative layout of `a3-q1/synthetic` and every path required by `CONTRACT.md` §1 and `AMENDMENT-1.md`:

- **Atlases** (copied verbatim from `a3-q1/synthetic`):
  - `images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label/{lh,rh}.aparc.a2009s.annot`
  - `data/schaefer2018-200-fsaverage5/{lh,rh}.Schaefer2018_200Parcels_7Networks_order.annot`
- **TRIBE predictions** (`6` files):
  - `a3-q1/preds/true-run-0{1..6}.f32` — little-endian `float32`, vertex-major `[20484][615]`, headerless (`50,390,640` bytes each).
- **Functional GIfTIs, sidecars & confounds** (`S = 1..5`, `R = 1..6`):
  - `derivatives/fmriprep-25.2.8/sub-00S/func/sub-00S_task-Test_run-0R_hemi-{L,R}_space-fsaverage5_bold.func.gii` (`60` files, `410` `NIFTI_TYPE_FLOAT32` arrays of `Dim0 = 10242`, RFC 1950 zlib `GZipBase64Binary`).
  - `derivatives/fmriprep-25.2.8/sub-00S/func/sub-00S_task-Test_run-0R_hemi-{L,R}_space-fsaverage5_bold.json` (`60` sidecars, `"RepetitionTime": 1.5`, `"StartTime": 0.709`).
  - `derivatives/fmriprep-25.2.8/sub-00S/func/sub-00S_task-Test_run-0R_desc-confounds_timeseries.tsv` (`30` tab-separated files, `410` volume rows + header, containing the `14` fMRIPrep columns `trans_x`, `trans_y`, `trans_z`, `rot_x`, `rot_y`, `rot_z`, their six `*_derivative1` columns with `"n/a"` in row `0`, `csf`, and `white_matter`).
- **Top-level convenience symlinks, manifest & readiness sentinel**:
  - `preds -> a3-q1/preds`, `sub-00{1..5} -> derivatives/fmriprep-25.2.8/sub-00{1..5}`
  - `EXPECTED.md`, `SHA256SUMS` (covering all regular files above), and empty `READY` written last.

---

## 2. Generator Parameters (`gen_q4.cpp`)

| Parameter | Symbol / Constant | Value | Role |
|---|---|---|---|
| Master PRNG seed | `kMasterSeed` | `0x5341544F41335134` (`"SATOA3Q4"`) | Counter/stream-seeded SplitMix64 -> `xoshiro256**` |
| Acquisition grid | `TR`, `StartTime`, `N_vol` | `1.5 s`, `0.709 s`, `410` | Volume $k$ acquired at $t_k = 0.709 + 1.5\,k$ s ($k = 0..409$) |
| Alignment parameters | `first`, `rate`, `offset` | `15.0 s`, `1.0 Hz`, `5.0 s` | Stimulus time $u_k = t_k - 5.0$ s; period `150 s = 100 TR` exact |
| Auditory parcel set | `kAudParcels` | `{P015, P016, P044, P116, P117}` | 5 Schaefer parcels with $\ge 50\%$ vertices in superior temporal plane |
| Shared evoked amplitude | `kEvokedGainAud`, `kEvokedGainOther` | `1.5` (5 AUD), `0.9` (195 other) | 7-factor spatial loading $W_e$ + `0.5` local neural AR(1, $\phi=0.5$), circular 32-s canonical double-gamma HRF, period `150 s` (identical across all 4 repetitions) |
| Idiosyncratic evoked | `kIdioAmp` | `0.5` in 5 AUD parcels, `0.0` elsewhere | Independent per-subject 3-factor + local HRF-convolved 150-s periodic series $i_S$ (unit SD per AUD parcel before `0.5` scaling) |
| Subject evoked scaling | `alpha_S` | `1.0` ($S=1..4$), `0.3` ($S=5$) | Multiplies total evoked signal $e + 0.5\,i_S$ for subject $S$ |
| Intrinsic AR(1) | `kIntrRatio`, `kIndCovWeight`, `kIntrRhoVol` | `R = 1.0`, `w_ind = 0.40`, `rho_vol = 0.30` | $\Sigma_{x,S} = \frac{1}{1.4}(\Sigma_{\text{group}} + 0.40\,\Sigma_{\text{ind},S})$ across the 7 Schaefer networks (rank-7 group + $0.5 I$, rank-10 individual + $0.1 I$, each unit trace/parcel), volume AR(1) |
| Confounds & motion leakage | `kMotionWeightSd` | `0.10` per confound (`14` cols) | `trans_*` ($\phi=0.85$), `rot_*` ($\phi=0.85$), finite-diff `*_derivative1` (`"n/a"` at $k=0$), `csf`/`white_matter` ($\phi=0.70$); subject-specific parcel weights $B_S[p,m] \sim \mathcal{N}(0, 0.10^2)$ ($\text{Var}_{\text{mot}} \approx 0.14$) |
| Vertex noise | `kVertexNoiseSd` | `0.80` | Independent per-vertex, per-volume $\mathcal{N}(0, 0.80^2)$ around baseline `1000.0` (`scale 10.0`) |
| TRIBE prediction | `kTribeCorrAud`, `kPredVertexOffsetSd` | `0.5` in AUD, `0.0` elsewhere; `0.20` vertex offset | In 5 AUD parcels: $0.5\,e_{\text{unit}} + \sqrt{0.75}\,n_{\text{AUD}}$ ($\text{Corr}(x_T, e) \approx 0.5$); in 195 non-AUD parcels: i.i.d. $\mathcal{N}(0,1)$ noise; plus zero-sum within-parcel vertex offset ($\text{SD} \approx 0.20$) |
| Amendment 1 constant vertex | `(S, R, parcel)` | `sub-002`, `run-03`, first vertex of `P015` (`hemi-L`) | Set to `0.0f` across all `410` volumes in `sub-002` `run-03` **only** (`86/87` active vertices in `P015`; `0` constant vertices everywhere else) |

---

## 3. Pre-Analysis Analytical Derivation of Expected Signs (`G1..G5` in `AUD` and `ALL`)

Let $I_{\text{diff}}(E) = I_{\text{self}}(E) - I_{\text{others}}(E)$ on an edge set (`ALL` = all $19{,}900$ parcel pairs; `AUD` = the $985$ pairs with at least one endpoint in `{P015, P016, P044, P116, P117}`, comprising $10$ within-AUD edges and $975$ AUD-to-non-AUD edges).

1. **`G1 = EL - E0` (`+` in `AUD`, `+` in `ALL`):**
   - In `E0`, the shared evoked component $\alpha_S e_{R,p}$ carries a run-invariant spatial factor covariance $\Sigma_e \propto W_e W_e^\top$ common to all subjects across Half A and Half B. This injects a strong shared FC pattern into every subject's connectome, inflating between-subject similarity $I_{\text{others}}(E_0)$ and compressing $I_{\text{diff}}(E_0)$ in both `AUD` and `ALL`.
   - Cross-fitted leave-one-subject-out regression `EL` fits each subject's own slope (handling $\alpha_5 = 0.3$ as well as $\alpha_{1..4} = 1.0$) and removes $(1 - q_{\text{leak}})^2 \approx 97\text{--}99\%$ of shared evoked variance across all 200 parcels, sharply lowering $I_{\text{others}}$ and raising $I_{\text{diff}}$. Hence **`G1 > 0` in both `AUD` and `ALL`**.

2. **`G2 = EL - ET` (`+` in `AUD`, `+` in `ALL`):**
   - Because $x_T$ has correlation $r \approx 0.5$ with $e$ in the 5 `AUD` parcels and $r \approx 0$ in the remaining 195 parcels, cross-fitted TRIBE regression `ET` removes only $r^2 \approx 25\%$ of shared evoked variance in the 5 `AUD` parcels (leaving $75\%$ of $e$ on `AUD` endpoints) and $0\%$ in the 195 non-AUD parcels.
   - `EL` removes nearly all of $e$ across all 200 parcels while retaining idiosyncratic auditory signal, so $I_{\text{diff}}(E_L) > I_{\text{diff}}(E_T)$ in both edge sets. Hence **`G2 > 0` in both `AUD` and `ALL`**.

3. **`G3 = ET - mean(N1..N5)` (`+` in `AUD`, `+` in `ALL`):**
   - Mismatched-run regressors `N1..N5` pair run $R$'s cortical response with run $((R - 1 + k) \bmod 6) + 1$'s prediction ($k = 1..5$), which is independent of run $R$'s stimulus $e_R$ in all 200 parcels ($\mathbb{E}[\hat{\beta}] = 0$).
   - Matched-run `ET` removes $\sim 25\%$ of shared evoked $e$ on all 5 `AUD` parcels, reducing shared evoked cross-covariance across all $985$ `AUD` edges (which constitute $100\%$ of `AUD` and carry $\sim 12\%$ of shared evoked edge energy in `ALL` due to `kEvokedGainAud = 1.5` vs `0.9`), while experiencing identical out-of-sample noise-regressor variance on the 195 non-AUD parcels as `N1..N5`. Hence **`G3 > 0` in both `AUD` and `ALL`**.

4. **`G4 = EL - ED` (`-` in `AUD`, `-` in `ALL`):**
   - Because $150\text{ s} = 100 \times \text{TR}$ exactly, both $e$ and $0.5\,i_S$ repeat identically across the 4 within-run repetitions after detrending, `surface_align`, and per-repetition 135-phase centring. Repetition differencing `ED` therefore cancels **100%** of shared evoked $e$ (and $0.5\,i_S$) with zero errors-in-variables residual and zero cross-subject leakage, recovering pure intrinsic (+ motion + noise) identifiability.
   - In **`ALL`** ($19{,}900$ edges, $95.05\%$ non-AUD where $i_S = 0$), `EL` suffers classic errors-in-variables shared-evoked residual $q_{\text{leak}} e$ plus cross-subject intrinsic/motion leakage $-\frac{\gamma_L}{4}\sum_{S'\neq S}\bar{w}_{S'}$ across all 200 parcels (the negative `EL` bias characterized in Station G0), so $I_{\text{diff}}(E_L) < I_{\text{diff}}(E_D)$ (`G4 < 0`).
   - In **`AUD`** ($985$ edges = $10$ within-AUD + $975$ AUD-to-non-AUD), $0.5\,i_S$ is nonzero **only** on the 5 AUD parcels (`BRIEF-C.md`), so on $975 / 985 = 98.98\%$ of `AUD` edges $i_S$ vanishes on the non-AUD endpoint: it contributes zero cross-parcel covariance to the numerator of $\text{FC}_{ab}$ while adding $+0.25\,\alpha_S^2$ variance to the AUD denominator (attenuating intrinsic AUD-to-cortex correlations by $\sim 8\text{--}10\%$), compounded by `EL`'s larger EIV shared-evoked leakage $q_{\text{leak}}$ in high-evoked AUD parcels and cross-subject leakage of $(i_{S'}, x_{S'})$. Across $985$ edges this negative bias and dilution far outweigh the $10$ within-AUD edges ($1.02\%$ of `AUD`). Hence **`G4 < 0` in both `AUD` and `ALL`**.

5. **`G5 = ET - E0` (`+` in `AUD`, `+` in `ALL`):**
   - In **`AUD`**, removing $\sim 25\%$ of shared evoked $e$ from the 5 AUD parcels directly reduces common evoked FC inflation across all $985$ `AUD` edges, raising $I_{\text{diff}}(E_T)$ well above $I_{\text{diff}}(E_0)$ (`G5 > 0`).
   - In **`ALL`**, the systematic gain across the $985$ `AUD` edges ($\Delta I_{\text{diff,ALL}} \sim +0.006\text{ to }+0.010$) exceeds the tiny out-of-sample OLS slope-noise dilution from independent 1 Hz white-noise regressors on the 195 non-AUD parcels ($\mathbb{E}[\hat{\beta}^2] \sim O(1/405)$, penalty $< 0.001$). Hence **`G5 > 0` in both `AUD` and `ALL`**.

### Summary Table of Pre-Analysis Expected Signs (`P5`)

| Contrast | Definition | Expected Sign in `AUD` (`985` edges) | Expected Sign in `ALL` (`19,900` edges) |
|---|---|:---:|:---:|
| **`G1`** | `I_diff(EL) - I_diff(E0)` | **`+`** | **`+`** |
| **`G2`** | `I_diff(EL) - I_diff(ET)` | **`+`** | **`+`** |
| **`G3`** | `I_diff(ET) - mean(N1..N5)` | **`+`** | **`+`** |
| **`G4`** | `I_diff(EL) - I_diff(ED)` | **`-`** | **`-`** |
| **`G5`** | `I_diff(ET) - I_diff(E0)` | **`+`** | **`+`** |
