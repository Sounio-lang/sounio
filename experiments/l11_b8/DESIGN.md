# Design: L11 B8 + B9 — volumetric coregistration and synthetic SDC

Status: design for founder review, 2026-12-30. Scope chosen by the
founder ("THE BIG THING"): phased B8 (volumetric rigid) + B9
(phase-encoding-constrained synthetic field estimation and
unwarping), then the B7 parity re-run. Acceptance anchors are the
fMRIPrep transforms/fieldmaps (external oracles, never chain
inputs). This document freezes architecture and station shapes;
numerical tolerances are frozen in each station's own
pre-registration before its run, per house pattern.

## Why (measured, B7 smoke + design prototypes)

- The B1–B6 chain runs end to end on ds003720; motion is good
  (FD r = 0.83 at 60 volumes). The blocker is geometry only.
- ds003720 has **no acquired fieldmap**. fMRIPrep's SDC was the
  synthetic (fieldmap-less) estimator: `fmapid-auto0000N`,
  `desc-coeff_fieldmap`, `desc-preproc_fieldmap` per run.
- Distortion magnitude in the fMRIPrep field (sub-001 run-01,
  TRT = EffectiveEchoSpacing × 95 ≈ 0.0657 s): median |disp|
  ≈ 0.3 mm, p95 ≈ 1.5 mm, max ≈ 5 mm along PE (j−). Small, but
  the EPI boundary contrast is only 4–5%, and on the uncorrected
  field the δ = 1 mm BBR objective is **not** maximised at
  fMRIPrep's pose in 10/10 hemispheres (B7 receipt).
- Design prototypes (numpy, aligned field, sub-001/002) show the
  obvious replacements also fail as global objectives on this
  field: normalized mutual information (header 1.0149 ≥
  fMRIPrep 1.0105), brain-mask Dice (0.885 ≥ 0.864; EPI dropout
  biases overlap), correlation ratio, and robust per-vertex
  boundary aggregates (median/trimmed peaks remain spurious,
  and at inconsistent locations per hemisphere). Only smoothed
  global NCC preferentially ranked fMRIPrep, weakly
  (+0.17 vs +0.08 at smooth2, sub-001). Surfaces, normals and
  the tkRAS+cras bridge are exonerated by a T1-field control
  (boundary cost 0.24 at identity, ≈0 shifted).
- Conclusion the design is built on: no single rigid objective
  evaluated on the distorted field is trustworthy here. The
  estimator must (a) select its objective by measured anchor
  discrimination, (b) search coarse-to-fine inside a bounded
  trust region around physically motivated initializations, and
  (c) model the distortion field itself (B9) so the final
  boundary alignment is scored on an unwarped field, as
  fMRIPrep does.

## Architecture overview

```
aligned EPI mean (B7 driver grid) ----+
T1w (raw NIfTI) ----------------------+--> B8 volumetric rigid
FS surfaces + geometry trailer ------+    (metric bake-off winner,
                                           moments init, pyramid,
                                           bounded search)
                                                    | rigid (house params)
                                                    v
aligned EPI series (post-motion) ---> B9 PE-field estimation
rigid from B8 ----------------------->  (spline field along PE,
sidecar PE + EffectiveEchoSpacing -->   joint boundary+volumetric
                                           objective, smoothness prior)
                                                    | field (mm along PE)
                                                    v
unwarp apply (1D interpolation      -> corrected series/mean
  along PE + Jacobian modulation)          |
                                                    v
                              B5 BBR refine (trust region) -> B6 -> B7 metrics
```

New stdlib modules, house station pattern (module + closed test +
independent C++23 twin + CI gate + receipt each):

- `stdlib/fmri/coreg_vol.sio` (B8)
- `stdlib/fmri/sdc.sio` (B9)

Frames and units follow the house convention throughout: rigid
parameters `[tx ty tz rx ry rz]`, mm and rad, `R = Rz·Ry·Rx`
about the fixed-image centre in voxel-mm, the same
parameterization as B3/B5 so outputs compose without conversion.

---

## Station B8 — volumetric rigid coregistration EPI→T1

### Deliverable

`coreg_vol.sio`: rigid alignment of an EPI reference volume to a
T1 volume that does not depend on the B5 boundary objective,
robust enough to land inside B5's documented basin (a few mm)
from the header alignment alone.

### API sketch

```sounio
pub struct CoregInfo {
    pub status: i64,          // CVOL_OK / ERR_SHAPE / ERR_AFFINE / ERR_NUMERIC / ERR_BUFFER
    pub score_initial: f64,
    pub score_final: f64,
    pub used_voxels: i64,
    pub evaluations: i64
}

// Volumetric similarity of `moving` (T1) sampled into `fixed`
// (EPI) under house rigid params acting on anatomical points.
// One function per candidate metric so the bake-off compares
// exactly the shipped code paths.
pub fn coreg_score_nmi(fixed, moving, params, bins, stride) -> (f64, i64, i64)
pub fn coreg_score_lncc(fixed, moving, params, radius_vox, stride) -> (f64, i64, i64)
pub fn coreg_score_tissue_cr(fixed, moving_labels, params, stride) -> (f64, i64, i64)

pub fn coreg_estimate_rigid(
    fixed: &NiftiVolume, moving: &NiftiVolume,
    metric: i64, p_init: &NumericBuffer,
    max_evals: i64, params_out: &!NumericBuffer
) -> CoregInfo
```

Sampling reuses the B3/B5 trilinear pattern (duplicated small
helpers, per station convention). Both volumes must be on
axis-aligned grids in the same scanner-RAS-derived house frame:
the driver resamples the T1 onto the aligned EPI grid's RAS
extent once (declared interpolation, as in B7) — estimation then
never deals with general affines.

### Algorithm (frozen structure; constants in the station PREREG)

1. **Masks.** Fixed mask: EPI mean above a robust threshold,
   largest connected component, eroded by one voxel (dropout
   and edge exclusion). Moving mask: rasterized from the FS
   surfaces already in the chain (declared shared input) or a
   threshold largest-component mask on the T1; the choice is a
   station-PREREG constant. All metrics sample a *fixed* point
   set (fixed-mask voxels at the level stride) so scores are
   comparable across poses; moving samples outside the moving
   mask are excluded symmetrically and the kept fraction is
   reported (`used_voxels`), with a refusal below a floor.
2. **Pyramid.** Box-mean downsampling ×4, ×2, ×1 of both
   volumes; Gaussian-equivalent smoothing by repeated box
   passes (the prototypes show smoothing changes rankings).
3. **Initialization candidates.** (a) header identity;
   (b) mask moments: centroid translation + principal-axes
   rotations with the four sign disambiguations scored and the
   best kept. Both enter the coarse level; the better final
   score wins. No candidate may start outside the trust region
   (±15 mm, ±0.15 rad around identity — sized from the B7 pilot
   placement distances across subjects).
4. **Search.** Compass pattern search per level (translation
   and rotation steps halving from 4 mm/0.04 rad), evaluations
   counted and capped by `max_evals` (refusal, not silent
   truncation, on exhaustion). Deterministic order, no RNG.
5. **Output.** House rigid params (anatomical → EPI sense, the
   B5 convention), scores, evaluation count.

### Metric bake-off (B8.0, before the estimator freezes)

The prototypes prove metric choice cannot be made by taste.
B8.0 is a measured selection experiment, shipped as a Sounio
bench under `experiments/l11_b8/`:

- Candidates: NMI (32×32), LNCC (local windows), masked global
  NCC on smoothed pyramid levels, tissue-conditional
  correlation ratio (labels from FS probseg-equivalent classes
  rasterized from the surfaces: WM ribbon / GM ribbon / CSF
  exterior shell).
- Anchors per run (30 runs, aligned mean fields): score at
  header pose, at fMRIPrep's pose, and at the best of a fixed
  coarse translation grid. Selection rule, frozen in the B8
  PREREG before looking at aggregate placement error: the
  metric whose coarse search (same pattern search) lands
  within the B5 basin (≤3 mm mean placement vs fMRIPrep) on
  the most runs; ties broken by anchor margin
  (score_fMRIPrep − score_best_spurious).
- The losing metrics still ship as scored functions if the
  station test covers them; the estimator uses the winner.

### Acceptance (station gate)

- Closed synthetic recovery: phantom pair with known rigid
  ground truth and EPI-like/T1-like contrasts (twin-generated),
  recovery inside a floor measured at implementation (target
  ≤0.25 voxel / ≤0.002 rad at the fine level, to be frozen from
  the twin, not from hope).
- Real-data anchor (smoke-grade, in the receipt): placement
  distance to fMRIPrep's transform ≤3 mm mean on sub-001
  run-01 (the B5 basin), better than header on every subject's
  run-01.
- Refusals: non-axis-aligned input, constant image, overlap
  below floor, evaluation budget exhausted.
- Sabotage leg in the gate, per house pattern.

---

## Station B9 — synthetic SDC: PE-constrained field estimation + unwarp

### Deliverable

`sdc.sio`: estimate a smooth displacement field along the
phase-encoding axis only, in mm, on the aligned EPI grid; apply
its inverse (unwarp) to a 4D series with optional Jacobian
intensity modulation. This is the fieldmap-less estimator in
the same family as fMRIPrep's synthetic SDC, deliberately
smaller: no diffeomorphic machinery, no full 3D warp — the
physics of EPI distortion is 1D along PE.

### API sketch

```sounio
pub struct SdcInfo {
    pub status: i64,          // SDC_OK / ERR_*
    pub cost_initial: f64,
    pub cost_final: f64,
    pub max_abs_disp_mm: f64,
    pub used_vertices: i64,
    pub iterations: i64
}

// Field representation: uniform cubic B-spline control grid over
// the volume, values in mm along `pe_axis` (0,1,2), sign in
// scanner coordinates of the aligned grid.
pub fn sdc_field_at(ctrl, nx_c, ny_c, nz_c, vol_dims..., x_mm, y_mm, z_mm) -> f64 /*mm*/

pub fn sdc_estimate_field(
    epi_mean: &NiftiVolume,            // distorted, aligned grid
    verts_mm, normals: &NumericBuffer, // white surfaces, house frame
    n_vertices: i64,
    rigid: &NumericBuffer,             // B8 output, held fixed in v1
    pe_axis: i64, pe_sign: f64,
    ctrl_spacing_mm: f64, lambda_smooth: f64,
    max_iter: i64, ctrl_out: &!NumericBuffer, ctrl_dims_out: &!IntegerBuffer
) -> SdcInfo

pub fn sdc_unwarp_volume(
    vol: &!NiftiVolume, ctrl, ctrl_dims..., pe_axis, jacobian: bool
) -> i64
```

### Objective and optimizer

Boundary objective, field-aware: sampling points are the
white-surface vertices under the B8 rigid; at each vertex the
pair ±δ·n is sampled from the EPI at positions displaced by
the current field along PE (equivalently: score the boundary
as the *unwarped* image would present it). Score is the B5
relative contrast with sign −1, aggregated as the plain mean
in v1 (robust aggregators were measured not to rescue the
rigid problem; with the field in the model the mean is the
honest starting point — revisiting aggregation is a stated
follow-up, not a silent tweak).

Gauss–Newton on the control coefficients: analytic Jacobian
through (i) the spline basis (local support, ≤64 coefficients
per vertex), (ii) the EPI image gradient along PE (central
differences on the mean volume, precomputed once), (iii) the
contrast quotient rule, mirroring the B3 estimator's structure.
Normal equations with Levenberg damping and a bending-energy
penalty ‖∇²u‖² weighted by `lambda_smooth`; step acceptance by
actual cost increase, as in B5. Coarse-to-fine in control
spacing (32 mm → 16 mm) with the coarse solution prolongated.

Hard bounds, refused not clipped: |u| ≤ 8 mm everywhere
(measured max ≈5 mm in the oracle field; bound frozen in the
PREREG), field finite, monotonicity along PE not enforced in
v1 but foldover fraction (voxels with 1+∂u/∂pe ≤ 0) reported
in `SdcInfo`-adjacent diagnostics — a foldover above the
registered floor fails the station smoke.

### Unwarp application

For each output voxel on the aligned grid, source coordinate
along PE is shifted by −u (inverse mapping by fixed-point
iteration, ≤3 rounds, since |∂u/∂pe| ≪ 1 at these magnitudes —
convergence checked, refusal on non-convergence). Trilinear
sampling; optional Jacobian modulation multiplies by
(1 + ∂u/∂pe) evaluated from the spline derivative. One
declared interpolation, same accounting as B7.

### Oracles and acceptance

- Closed synthetic: generate a distorted EPI-like volume from a
  known anatomical phantom + known spline field (twin),
  recover the field: displacement RMSE and max error inside
  floors measured at implementation; unwarp of the synthetic
  series recovers the undistorted intensities to trilinear
  accuracy.
- Real-data anchors (receipt-grade): correlation and RMSE
  between the estimated displacement and fMRIPrep's
  `desc-preproc_fieldmap` (converted Hz → mm by TRT) inside the
  brain mask; and — the decisive one — after unwarping, the
  plain B5 objective must rank fMRIPrep's pose at or above the
  best spurious grid peak on sub-001 run-01 (the exact test
  that fails today in 10/10 hemispheres).
- The fMRIPrep field is an anchor, not truth: agreement is
  reported, the B7 verdict remains the arbiter.

---

## B7 re-run integration

Driver changes are additive stages, preserving the straight-line
rc-cascade shape forced by the linearity checker:

1. `st_coreg`: B8 estimate on the post-motion mean vs the
   resampled T1. Output replaces the header/grid seeds.
2. `st_sdc`: B9 field estimate (rigid held), unwarp the series,
   rebuild the mean volume.
3. `st_bbr` unchanged, now seeded by the B8 rigid and scored on
   the unwarped mean; the external-transform falsifier scores
   fMRIPrep's pose on the same unwarped field.
4. Sampling/metrics unchanged. The B7 Amendment 2 registers the
   new chain constants before the array submission; tolerances
   from the original registration stand.

Runtime prediction to verify at B8/B9 receipts: B8 ≈ evaluations
× pyramid samples (budget-capped, target ≤10 min/run); B9
Gauss–Newton ≈ vertex count × control support × iterations
(target ≤30 min/run). Motion remains dominant (≈2.5 h/run);
its analytic-gradient optimization is a separate recorded
follow-up and must not ride along silently.

## Risks and honest limits

- The B8 bake-off may crown no metric that reaches the basin
  on this dataset; the fallback inside this design is moments
  init + B9 joint estimation with the rigid freed inside a
  tight prior — decided by the bake-off receipt, not here.
- Field/rigid ambiguity: a PE spline can absorb true rigid
  error along PE. Mitigations: rigid frozen during B9 v1,
  smoothness prior, displacement bound, and the fMRIPrep-field
  anchor reported per run.
- The synthetic-SDC family can hallucinate anatomy where EPI
  signal drops out; vertices whose ±δ samples fall in
  near-zero EPI signal are excluded from the objective
  (counted, reported), never silently fitted.
- Nothing here generalizes beyond single-echo EPI with a
  declared PE axis and an FS recon-all; multi-echo and
  reverse-PE acquisitions are out of scope and refused by
  sidecar shape, not misrouted.
