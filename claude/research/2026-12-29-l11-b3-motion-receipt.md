# L11 station B3 receipt — rigid 6-DOF motion correction + FD/DVARS

Date: 2026-12-29. Base: B2 commits 6553a36476 + 5830b3253b on branch
planejando-nossa-prxima-3162cc69. Station: line 11, B3 "Correção de
movimento rígida 6-DOF + FD/DVARS" — specified 2026-12-08, not started.
External corroboration named by the station (fMRIPrep/mcflirt parameters
on ds003720) is B7's job; anchors here are analytic ground truth and the
C++23 twin.

## What landed

`stdlib/fmri/motion.sio`, on the house motion convention
(`MotionParams6PR`: mm, radians; parameter buffers of 6·nt):

- `motion_estimate`: Gauss-Newton SSD estimation per volume against a
  reference (identity there, exactly), analytic Jacobian from
  central-difference gradients, Cholesky with a Levenberg fallback,
  sequential initialization from the previous volume. Convention:
  estimated parameters are the head motion — corrected(x) samples the
  moving volume at R(x−c)+c+t with R = Rz·Ry·Rx about the grid centre.
- `motion_apply`: one-pass trilinear resampling into reference space,
  identity volumes left bit-identical.
- `motion_fd_series`: Power FD by the existing
  `pipeline_real::framewise_displacement` (imported, not re-derived).
- `motion_dvars_series`: unscaled DVARS (RMS of the temporal difference).

Scope refusals: the affine must be axis-aligned (MOT_ERR_AFFINE), spacing
must be positive and finite; the estimator is local (few-mm, few-degree
regime) and reports mean pre/post cost so non-convergence is visible.

## Evidence

- `tests/stdlib/fmri/test_b3_motion.sio`: B3_MOTION_OK. Analytic blobs
  sampled at inverse-mapped points (no interpolation at generation);
  recovery within 0.05 mm / 0.005 rad of truth; FD and DVARS in closed
  form; identity and one-voxel-integer resampling exact.
- C++23 twin `b3_motion_twin.cpp`: TWIN_OK params (Sounio vs twin
  5e-4 mm / 5e-5 rad; the twin's rotation derivatives are finite
  differences, independent of the Sounio analytic ones), corrected and QC
  at 1e-12; recovery vs truth measured worst 0.015 mm / 0.0022 rad.
- Gate `scripts/ci/fmri_b3_motion_gate.sh` green
  (FMRI_B3_MOTION_GATE_PASS), registered in CI after the B2 gate.
- Accuracy floor, measured not hidden: trilinear resampling damps the
  σ=3 mm blob peak by 9.1 intensity units under a 0.7-voxel shift
  (interior RMS residual 0.88 on amplitudes to ~180). Parameter recovery
  is the station's accuracy claim; intensity fidelity beyond trilinear
  (B-spline, sinc) is a later refinement if B7 parity requires it.
- No regression: B1/B2 station tests and the legacy pipeline test
  (SCIENCE_FMRI_OK) re-run green. New module and test lint-clean; the
  driver keeps the repo-wide `[no_semicolons]` array-repeat false positive.

## Two bugs of mine the twin caught before any of this landed

1. Generation-convention inversion in my first prototype (forward instead
   of inverse map): recovery errors of exactly ~2× the truth. Fixed in
   the fixture design; the convention is now documented in both module
   headers.
2. Spacing read from the affine diagonal instead of the B1 pixdim: every
   translation came out at exactly half scale on synthetic volumes
   (affine starts as identity). `motion` now reads `vol.dx_mm` et al. and
   `nifti_volume_set_spacing` keeps the affine diagonal in sync.

## Compiler sighting carried over from B2

The imported `pi` constant from `math::pure` loads as 0.0 in argument
position on Madaros v0.80.0 (B2 receipt has details). Nothing in B3 needed
pi; noted here only because this receipt closes the day's trilogy — the
three reproducers (nested-array load, `str_len` on binary, imported f64
constant) look like one lowering family around cross-module f64 loads and
belong to the Madaros front.
