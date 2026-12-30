# Pre-registration: L11/B7 — native-chain parity with fMRIPrep on ds003720

Registered 2026-12-29, before any parity number exists. This commit is
the registration timestamp. Feasibility facts measured today (geometry
bridge check, EPI contrast profile, BBR cost at two alignments, on
sub-001 run-01) are listed under "Pilot measurements" and were used
only to fix protocol constants (contrast sign, grid choice); no
parity metric was computed before this registration.

## Question

Does the native phase-B chain (B1 NIfTI → B2 slice timing → B3
motion → B4 confounds → B5 BBR → B6 surface sampling to fsaverage5),
run on the raw ds003720 test runs, produce surface time series whose
tSNR, functional connectivity, and differential identifiability
match the fMRIPrep 25.2.8 derivatives of the same runs within the
tolerances below — closing phase B ("the demo re-run with no
fMRIPrep in the loop")?

## Data (all pre-existing, inventoried 2026-12-29)

Root `/orangefs/training/claude/tribe-music` (worker path):

- Raw: `data/ds003720/sub-001..005` — 6 test runs each
  (96×96×68×410, 2 mm, TR 1.5 s, LAS oblique ~3°, int16) + BIDS
  sidecars with 68-entry SliceTiming; T1w per subject.
- FreeSurfer: `data/freesurfer/sub-001..005` (OpenNeuro derivatives
  sourcedata) — `surf/{lh,rh}.{white,pial,sphere,sphere.reg}` in FS
  binary, geometry trailer present (256³ @ 1 mm conformed).
- Reference: `derivatives/fmriprep-25.2.8/sub-*` — 12 func.gii
  (fsaverage5, 10242×410) + 6 confounds TSV per subject, HMC and
  boldref→T1w coreg transforms, WM/CSF probseg in T1w space.
- Parcellation: `data/schaefer2018-200-fsaverage5/*.annot`.
- Target sphere: `tools/templateflow/tpl-fsaverage/tpl-fsaverage_hemi-{L,R}_den-10k_sphere.surf.gii`,
  converted once to FS binary with nibabel as a data-prep step
  (sha256 of both forms recorded in the run receipt). The pipeline
  that runs is 100% Sounio; nibabel never touches subject data.

Shared inputs (declared, not native): FreeSurfer surfaces and
fMRIPrep's WM/CSF probseg masks. Segmentation/recon-all is not a
phase-B station; A3 already treats FS output as a given anatomical
input.

## Native chain, exactly (per subject, per run, per hemisphere where applicable)

1. B1 load raw BOLD + sidecar SliceTiming.
2. B2 slice-timing correction on the native grid (reference: the
   middle slice time, as in the B2 station test convention).
3. One resampling pass onto an axis-aligned RAS grid: 2 mm steps,
   origin at the RAS bounding-box minimum of the raw affine. This is
   where obliquity and the LAS flip are absorbed; it is one extra
   trilinear interpolation relative to fMRIPrep, declared.
4. B3 motion estimation against the temporal-mean volume of the
   aligned series; B3 apply.
5. Alignment: vertices tkRAS + cras (parsed from the FS geometry
   trailer) → scanner RAS → voxel-mm frame of the aligned grid.
   Initial rigid: translation aligning the centroid of the BOLD
   brain mask (fixed intensity threshold at the series median of
   the mean volume, stated in the driver) to the centroid of the
   sampled white-surface vertices; rotations zero. B5 BBR
   (δ = 1 mm, sign = −1, see pilot) refines on the motion-corrected
   mean volume, lh+rh vertices jointly.
6. B4 confounds against the motion-corrected aligned series:
   Friston-24 from step 4's parameters, DCT basis at 128 s cutoff
   (DC dropped, per B4), aCompCor (2+2) with probseg masks sampled
   nearest-neighbour into aligned BOLD space through the BBR rigid.
7. B6 ribbon sampling (white→pial, fractions 0..1 step 0.1 — the
   fMRIPrep sampling) under the BBR rigid; spherical resampling
   sphere.reg → fsaverage5 target.

Two arms are scored: **primary** = chain through step 7 WITHOUT
step 6's regression (isolates geometry + STC + motion against
fMRIPrep's func.gii, which is also not denoised); **secondary** =
full chain with step 6. The same A1 cleaning
(`surface_detrend_zscore`, then the A1 align window used by A3) is
applied identically to native and fMRIPrep series before FC/I_diff.

## Metrics and pre-registered tolerances

Per run (30 runs), unless stated:

- **tSNR** (per vertex mean/std on the sampled series before A1
  cleaning): median over used vertices; native/fMRIPrep ratio in
  [0.85, 1.10] for ≥ 27/30 runs; spatial Pearson correlation of the
  two tSNR maps (fsaverage5, vertices finite in both) ≥ 0.90 median.
- **FC**: Schaefer-200 parcel means after identical A1 cleaning;
  200×200 Pearson FC; upper-triangle Pearson correlation between
  native and fMRIPrep FC ≥ 0.85, median over runs.
- **I_diff** (5 subjects × 6 runs, A2 `identifiability` over the
  run×run FC-similarity matrix, grouped by subject as in A3):
  |native − fMRIPrep| ≤ 0.10 and both > 0 with label-permutation
  p < 0.05 (`identifiability_permutation`).
- **Geometry sanity (per run)**: BBR cost at the native estimate ≥
  BBR cost at fMRIPrep's coreg transform (converted to the house
  parameterization) − 0.005; FD series Pearson (B3 vs fMRIPrep
  confounds `framewise_displacement`) ≥ 0.90.

Hard falsifiers (any one fails the station as registered): any
non-finite value in a native series; >5% empty vertices in any
sampled run; motion or BBR stage returning non-OK on any run; BBR
final cost below its initial cost on any run; BBR geometry check
above failing on >20% of runs (estimator outside its basin — a
finding about B5's capture range, reported as such, not tuned away).

Declared systematic differences the tolerances must absorb: no
susceptibility-distortion correction (no phase-B station covers
SDC; fMRIPrep applied it), two trilinear passes where fMRIPrep
composes transforms into fewer, cubic vs Fourier slice timing
(B2's stated floor), plain Behzadi aCompCor vs fMRIPrep's
high-variance variant (B4's stated scope; secondary arm only).

## Pilot measurements (2026-12-29, sub-001 run-01, nibabel+numpy)

- Bridge: scannerRAS = tkRAS + cras puts lh.white vertices on the
  T1 gray/white boundary: mean T1 intensity 350.3 / 340.0 / 309.2 /
  279.1 / 258.1 at −1.5 / −0.75 / 0 / +0.75 / +1.5 mm along outward
  normals. Convention confirmed, no sign freedom left.
- EPI contrast at the boundary is WM > GM (520.7 inside → 498.7
  outside over ±2 mm in the fMRIPrep alignment): BBR sign = −1 for
  this dataset, hence registered above.
- Header-only alignment vs fMRIPrep coreg: mean vertex displacement
  4.61 mm (p95 7.53) — outside B5's documented few-mm basin, hence
  the centroid initialization in step 5 and the BBR falsifier.

## Run predictions

To be filled from the truncated smoke run (sub-001 run-01, 60
volumes) BEFORE the full submission, as an amendment to this file in
a separate commit: per-run wall time, peak RSS, and the BBR cost at
centroid-init / native estimate / fMRIPrep transform. The full run
is one Slurm job (cpu-hpc, selfcompile QoS for the build step only
if the gate pattern requires it) over 30 runs; expected failure
mode if any is BBR capture, not runtime.
