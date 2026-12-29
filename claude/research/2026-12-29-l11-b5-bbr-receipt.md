# L11 station B5 receipt — FreeSurfer surfaces + BBR coregistration

Date: 2026-12-29. Base: PR #4152 head (B4), stacked branch l11-b5-bbr.
Station: line 11, B5 "Corregistro BOLD→T1 (BBR) com as superfícies
FreeSurfer existentes" — marked the hardest of phase B. Parity against
fMRIPrep's BOLD→T1 transforms on ds003720 is B7's job; anchors here are
closed forms, the C++23 twin, nibabel, and numpy.

## What landed

- `stdlib/fmri/surface_geom.sio`: triangular FreeSurfer binary surface
  reader (magic 16777214, big-endian float32 coords in tkRAS mm,
  int32 triangles; quad files refused as out of scope) and
  area-weighted vertex normals (a vertex no non-degenerate face
  touches is refused, not zeroed). Coordinates pass through in their
  native tkRAS frame; the tkRAS→EPI bridge needs both volume
  geometries and belongs to B7's wiring.
- `stdlib/fmri/bbr.sio`: boundary-based registration in the house
  voxel-mm frame and motion parameter convention. Cost: mean relative
  contrast across the boundary at ±δ along vertex normals (sign picks
  the contrast direction); estimator: Levenberg Gauss-Newton ascent
  with analytic Jacobian, a 1 mm / 0.01 rad trust cap, and
  cost-acceptance by halving. `bbr_cost` scores an external transform
  for B7 comparisons. Refusals mirror motion's (nt must be 1, affine
  axis-aligned, δ > 0, sign exactly ±1, ≥16 usable vertices).

## Evidence

- `tests/stdlib/fmri/test_b5_bbr.sio`: B5_BBR_OK — committed fixture
  parses (10242×20480, centroid at centre, unit outward normals),
  tetrahedron normals exact to 1e-12, contrast on a linear field exact
  (2/9 at 1e-12, both signs), full-fixture recovery, refusals.
- C++23 twin on committed fixtures (`bbr_surface.fs`, `bbr_series.f64`):
  normals to 1e-12, params to 1e-6, meta to 1e-9. nibabel 5.x parses
  the same surface bytes; numpy normals agree with Sounio's to
  2.2e-16, and the numpy cost function reproduced the twin's cost
  values exactly during diagnosis.
- Gate `fmri_b5_bbr_gate.sh` green, registered in CI and pinned in
  the deep-science partition contract. B1–B4 gates re-run green after
  the nifti rename below; partition selftest passes.

## Accuracy floor, measured not hidden

The estimator recovers the planted rigid to 0.068 mm / 0.033 rad on
the gate fixture (10242-vertex bumpy ellipsoid, 3 mm voxels, voxel-
integrated field). Per-axis cost scans show the sampled cost's own
maximum sits about that far from the continuous truth: at EPI
resolution the trilinear boundary ramp is ~1 voxel wide, so this is
the floor of the discretized problem, not optimizer slack (the
cost-ordering check proves the estimator reaches the sampled
maximum; a 4-point profile-slope cost measured no better). Rotation
recovery claims beyond ~0.03 rad would be fixture-cooking; the real
accuracy question is B7's fMRIPrep parity on ds003720. Getting
translations from 1.03 mm to 0.07 mm was an optimizer fix, kept: the
raw GN step for a mean objective is systematically oversized, so
steps are trust-capped and halved on rejection before λ escalates.

## Compiler defect found and fixed on the way (Madaros v0.80.0)

`integer_buffer_at` trapped with SIGILL in any program whose closure
includes `fmri::nifti`. Minimal reproducer (fails before the fix,
prints 41 after): import `fmri::nifti::{nifti_volume_new,
nifti_volume_status}` (unused) plus `integer_buffer_new/set/at`;
`integer_buffer_at(&b, 0)` after a successful set. Cause:
nifti.sio's private 3-argument `fn read_i64(bytes, off, endian)`
collides in the backend's symbol handling with the 2-argument
`read_i64(ptr, index)` intrinsic that `integer_buffer_at/get` call,
so the intrinsic call dispatched into the wrong function. Fix (this
branch): all twenty private `read_*` helpers in nifti.sio renamed to
`nifti_read_*` — private names, no API change; B1 gate green after.
The backend hazard itself (a user fn named like an intrinsic wins
over it) remains a compiler issue worth its own fix upstream.

Same pass hardened the twin comparators in B4/B5: a NaN in a Sounio
dump previously satisfied `fabs(got-want) > tol` as false and would
have been accepted. Both now reject non-finite values explicitly.

## Next station interface

B6 (volume→surface ribbon sampling to fsaverage5) consumes exactly
this output: the estimated surface→EPI rigid places FreeSurfer
vertices into BOLD space for sampling, and `surface_geom` reads the
meshes. Remaining B7 wiring: tkRAS→EPI pre-alignment from the two
volume geometries (the FS volume-info trailer is currently ignored,
as in nibabel's default) and the ds003720 parity run.
