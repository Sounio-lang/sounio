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

---

## Amendment 1 (2026-12-30, after the 60-volume smoke, before submission)

Protocol constants changed below are justified by measurements
stated with each; **no tolerance or falsifier threshold changes**.
Where the original text and this amendment disagree, the amendment
wins.

1. **Target sphere source.** The templateflow checkout's den-10k
   sphere files are 0-byte placeholders. The fsaverage5 target is
   instead the FreeSurfer subject shipped inside the fMRIPrep
   25.2.8 image (`opt/freesurfer/subjects/fsaverage5/surf/
   {lh,rh}.sphere.reg`, FS binary, 10242 vertices, radius 100),
   copied to `l11-b7/fsaverage5_{lh,rh}.sphere.reg.fs`, sha256
   `5772df32ee7a0eaaf1f3296a3c4f1c51c075e7fe58e53cbc92bdb5ddec62fbf4`
   (both hemispheres identical). No format conversion is needed.

2. **Motion reference.** `motion_estimate` takes a reference volume
   index, not a temporal mean: the chain uses the middle volume
   (ref_t = nt/2), with the estimator's warm start across volumes.

3. **A1 cleaning.** Primary-arm cleaning is `surface_detrend_zscore`
   only. `surface_align` resamples onto a stimulus grid for the
   TRIBE comparison and does not apply here; both arms are already
   on the acquisition grid.

4. **BBR initialization — and a measured negative.** The
   mask-centroid init measured *worse* than the header alignment
   on the smoke (cost 0.0021 vs 0.0102 at sign −1), and the LM
   then stuck in a local basin: native final cost 0.0300 against
   0.0534 at fMRIPrep's transform (placement 14.9 mm mean). A
   coarse translation grid finds a higher objective peak (0.082)
   — but it is a spurious pose: two further full smokes (grid-init
   and header-init) both converge ≈9–11 mm from fMRIPrep's
   placement with surface metrics at chance (tSNR spatial r
   0.02–0.03). A five-subject probe on the aligned field shows
   this is general: in 10/10 hemispheres the global maximum of
   the δ=1 mm boundary objective on the distortion-uncorrected
   EPI sits away from fMRIPrep's pose (which scores below the
   spurious peak everywhere, and below the header alignment in
   4/10). The surfaces, bridge and normals are exonerated by a
   T1-field control (cost 0.24 at identity, ≈0 when shifted).
   Reading: without susceptibility-distortion correction (no
   phase-B station covers SDC; fMRIPrep applied it), the BBR
   objective on this dataset does not attain its maximum at the
   anatomical alignment, so neither local refinement nor global
   search over this objective recovers it. The geometry
   falsifier fires as designed; whether the 30-run array still
   runs for the formal per-run verdict is a founder decision
   recorded in the station receipt.

5. **I_diff assembly.** Per subject, half A is the concatenation of
   runs 1–3 parcel series and half B of runs 4–6 (1230 samples
   each); FCs are A2 Fisher-z edge vectors over 200 parcels. The
   per-run FC tolerance is the Pearson correlation of those edge
   vectors between arms.

6. **FD quantifier.** The FD criterion reads on the **median** of
   the 30 per-run Pearson correlations (minimum also reported).

7. **External-transform cost.** The prep (`prep_ext_xfms.py`,
   stdlib-only) emits fMRIPrep's coregistration as a 4×4 RAS matrix
   per run; the driver converts it to house parameters about the
   aligned-grid centre and scores `bbr_cost` on its own mean
   volume, recording it in the meta dump. The matrix is a scoring
   anchor only, never a chain input.

8. **Defects found and fixed on the way** (same-change rule):
   hot-loop array scratch in motion/bbr/surface_sample exhausted
   the runtime handle table at real-data scale (exit 182,
   4,194,304 objects, fixed by hoisting — B3/B5/B6 twin gates
   pass unchanged). Recorded as a follow-up, not fixed here:
   B3's estimator samples the field 7× per voxel for central-
   difference gradients (~5 s per GN iteration at 788k voxels,
   measured by isolated microbenchmark); an analytic trilinear
   gradient would cut this ~4× but changes the estimator path
   and its twin, so the run pays the cost instead.

9. **Run predictions (measured, sub-001 run-01, 60 volumes,
   t560):** load+STC 12 s, grid resample 56 s, motion 1324 s,
   mean/surfaces 3 s, BBR LM 145 s, sampling+resampling 200 s
   per hemisphere; total 32 min 23 s, peak RSS 0.93 GB.
   Extrapolated to 410 volumes: ≈3 h per run (motion-dominated),
   RSS ≈7 GB. Submission is therefore a 30-task Slurm array
   (cpu-hpc, 8 h limit, 24 G per task) plus an aggregation job,
   both building the pinned commit recorded in the receipt.
   Pinned commit: `PINNED_SHA` (substituted at submission).

---

## Amendment 2 (2026-12-31, founder decision: build the missing geometry)

Amendment 1 item 4 left the formal verdict to a founder
decision; the decision was to design and implant the missing
piece (experiments/l11_b8/DESIGN.md) rather than run the array
against a known-firing falsifier. What changed, all measured
before this amendment was written:

1. **B8 volumetric coregistration does not reach the basin.**
   NMI/NCC scores, masks, smoothing and moments multi-start
   were implanted in `stdlib/fmri/coreg_vol.sio` and measured
   on the anchor bench (`experiments/l11_b8/BAKEOFF.md`):
   within-brain cross-modal signal on the uncorrected field
   is barely above independence (masked NMI 1.0086), and no
   volumetric estimator beat the header placement (4.53 mm).
   The rigid pose for the parity re-run therefore stays the
   chain's existing first-BBR result; B8's role is the
   measured negative that justifies estimating the field
   against the boundary objective instead.

2. **B9 synthetic SDC joins the chain** behind the trailing
   `sdc` driver argument, and the first-BBR initialization
   for the re-run is the header alignment (driver `header`
   argument): it is the best measured rigid anchor on this
   dataset (4.53 mm placement on sub-001 run-01, ≈4.6 mm
   mean in the five-subject probe, against 9–15 mm for
   grid/LM poses on the uncorrected objective). Constants
   are declared in
   `st_sdc` (native_chain.sio) and were fixed before any
   parity output existed: cubic B-spline displacement along
   the aligned-grid PE axis (y), control grid 5×7×5, |u| ≤
   8 mm, bending-energy prior λ = 0.01, estimation by
   coordinate pattern search (soft budget of 6000
   evaluations: on exhaustion the best field seen is used
   and the budget status recorded in the meta tail — the
   first smoke spent the full budget in ≈565 s) on
   every 37th white-surface vertex against `bbr_cost`
   (δ = 1 mm, sign −1) at the frozen first-BBR pose; the full
   series is then unwarped in place (no Jacobian modulation
   in v1), the mean refreshed, and BBR re-anchored from the
   same pose. Field coefficients and stage costs are
   recorded in the meta tail. No fMRIPrep fieldmap enters;
   agreement with `desc-preproc_fieldmap` is reported in the
   receipt only.

3. **Falsifiers unchanged.** The geometry falsifier now reads
   on the re-anchored pose and the unwarped mean; tolerances,
   I_diff assembly and FD quantifier are exactly as before.
   The `sdc` argument is part of the submission array command
   for every run; runs without it remain byte-compatible with
   Amendment 1.
