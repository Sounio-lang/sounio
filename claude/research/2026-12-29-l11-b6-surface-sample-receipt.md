# L11 station B6 receipt — ribbon sampling + spherical resampling

Date: 2026-12-29. Base: PR #4157 head (B5), stacked branch
l11-b6-surface-sample. Station: line 11, B6 "Amostragem
volume→superfície (ribbon) e reamostragem para fsaverage5". Parity of
the full native chain against fMRIPrep outputs on ds003720 is B7's
job; anchors here are closed forms and the C++23 twin.

## What landed

`stdlib/fmri/surface_sample.sio`, output in the surface_io house
layout (vertex-major, `data[v * nt + t]`) so A1/A2 consume it
natively — with B6 the chain B1→B5→B6→A1/A2 closes without fMRIPrep:

- `surf_sample_volume`: for each vertex, trilinear samples along the
  white→pial segment at fractions start, +step, ... ≤ stop (the
  mri_vol2surf --projfrac-avg scheme, endpoints included), placed by
  the B5 surface→EPI rigid (identity when the params buffer is
  empty), averaged over in-volume samples. A vertex with no
  in-volume sample writes 0.0 and is counted; a surface with no
  usable vertex at all is refused.
- `surf_resample_sphere`: barycentric interpolation on the source
  sphere (the mri_surf2surf operation). Weights are the planar
  barycentric coordinates of the target projected onto the
  triangle's plane (sum exactly 1); face search is face-order with
  a centroid dot-product rejection. Sphere coordinates are
  normalized internally (radius-100 FreeSurfer spheres work as-is).
  One hemisphere per call.

Refusals mirror B5's (axis-aligned affine, matching vertex/data
counts, fraction range inside [0, 1] with ≤1024 fractions,
zero-length sphere directions, out-of-range face indices).

## Evidence

- `tests/stdlib/fmri/test_b6_surface_sample.sio`: B6_SURFACE_SAMPLE_OK.
  Ribbon average on a linear field exact at 1e-12 for both
  timepoints; octahedron resampling exact at a source vertex (1, 11)
  and at a face centroid (3, 13), constant data preserved; committed
  fixture chain accounts for all 10242 targets; refusals.
- C++23 twin on committed fixtures (white/pial bumpy ellipsoids at
  2562 vertices, native sphere, rotated 10242-vertex target sphere,
  24³×6 series with the B5 field under the planted alignment):
  sampled and resampled dumps agree to 1e-9, meta exactly (used 2553,
  empty 9, matched 10232, clamped 10, unmatched 0). Sampled range
  [60.3, 92.7] sits inside the field envelope, as segment averages
  from the boundary outward must.
- Gate `fmri_b6_surface_sample_gate.sh` green
  (FMRI_B6_SURFACE_SAMPLE_GATE_PASS), registered in CI after the B5
  gate and pinned in the partition contract. Lint flags on the new
  files are the repo-wide `[no_semicolons]` array-syntax
  false-positive class.

## The prism-gap finding (measured before shipping)

The first twin run left 10 of 10242 targets unmatched in BOTH
implementations. Diagnosis (brute-force scan in numpy): planar
barycentric containment tests the target's projection onto each
chord-triangle plane, and the prism preimages of adjacent triangles
do not tile the sphere — they bulge past geodesic edges on one side
and leave micro-gaps along edges on the other, so (a) a 1×
angular-radius centroid rejection is not a safe cutoff (2 targets),
and (b) some targets are inside no prism at all (8 targets). The
fix: rejection at cos(2·α_max), and a deterministic fallback that
takes the least-outside face's clamped weights, counted separately
as `clamped` in SurfResampleInfo (10 on this fixture, 0.1% — the
gate asserts ≤1% and unmatched == 0). So "unmatched is impossible
on a closed mesh" was wrong for this containment test; the module
now says what it does instead.

## Next station interface

B7 (parity with fMRIPrep on ds003720) now has every native piece:
B1 volumes, B2 slice timing, B3 motion, B4 confounds, B5 alignment,
B6 surface sampling onto fsaverage5 — feeding the existing A1/A2
surface analysis. Remaining wiring for B7: the tkRAS→EPI
pre-alignment from the two volume geometries (B5's stated scope
boundary), running the chain per hemisphere, and the pre-registered
tSNR/FC/I_diff tolerances against the fMRIPrep derivatives.
