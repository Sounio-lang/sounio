# B7 Receipt — native-chain parity with fMRIPrep on ds003720 (L11)

Station: Line 11 phase-B B7. Branch `l11-b7-parity` (stacked on B6).
Pre-registration: [`experiments/l11_b7/PREREG.md`](../../experiments/l11_b7/PREREG.md),
registered `edf4b8ee2c` before any parity number; Amendment 1 after
the truncated smoke, before any full-run submission.

## Delivered

- `fs_surface_volume_geom` in `stdlib/fmri/surface_geom.sio`: the
  FreeSurfer volume-geometry trailer (head 20 or 2/0/20, then
  valid/filename/volume/voxelsize/xras/yras/zras/cras in fixed
  order), mirroring nibabel `_read_volume_info`. Absent or
  unrecognized trailer → `present=0`, status OK; recognized head
  with malformed lines → `SGEO_ERR_FORMAT`. Closed checks 40–48 in
  the B5 gate on twin-generated fixtures. On sub-001 `lh.white`
  the parser returns cras (−0.223281, 22.055908, 9.723510),
  matching nibabel.
- `experiments/l11_b7/native_chain.sio`: the whole phase-B chain on
  real data — B2 slice timing, one resampling onto an axis-aligned
  RAS grid, B3 motion (middle-volume reference), B5 BBR
  (δ=1 mm, sign=−1, grid- or header-seeded), B6 ribbon sampling and
  fsaverage5 resampling; optional scoring of an external transform
  under the same objective.
- `experiments/l11_b7/parity_run.sio` / `parity_score.sio`: per-run
  metrics (tSNR maps, Schaefer-200 parcels, Fisher-z edge FC) and
  the verdict aggregator (all registered tolerances/falsifiers,
  I_diff by run halves through the A2 kernels). Validated at both
  extremes: fMRIPrep against itself scores exactly 1.0; the
  misaligned smoke scores 0.34/0.47.
- `prep_ext_xfms.py`, `parity_array.sbatch`, `parity_score.sbatch`:
  run prep (RAS coregistration matrices + FD columns) and the
  30-task array plus aggregation at a pinned commit.
- Handle-table defect fixed in `motion.sio`, `bbr.sio`,
  `surface_sample.sio` (hot-loop array scratch hoisted; B3/B5/B6
  twin gates pass unchanged). It had exhausted the runtime's
  4,194,304 managed objects 23 minutes into the first real run.

## What the smoke measured (sub-001 run-01, 60 volumes, t560)

The chain runs end to end on real data (`CHAIN_OK`, 32 min for
60 volumes, 0.93 GB RSS; ≈3 h/run extrapolated to 410 volumes,
motion-dominated at ~22 s/volume). Component evidence:

- **Motion is good**: native FD correlates 0.825 with fMRIPrep's on
  the truncated window (means 0.186 vs 0.179 mm).
- **Bridge and surfaces are exact**: scannerRAS = tkRAS + cras
  puts `lh.white` on the T1 gray/white boundary (profile 350→258);
  on the T1 field the boundary cost is 0.24 at identity and ≈0
  when shifted ±(6,4,6) mm, both hemispheres.
- **The registration objective fails on this EPI**: with sign −1,
  the δ=1 mm BBR cost on the aligned, motion-corrected mean is
  maximized ≈9–15 mm away from fMRIPrep's placement. Three full
  smokes (centroid, grid, and header initializations) all converge
  to spurious poses (native cost 0.058–0.059 vs 0.044–0.053 at
  fMRIPrep's transform; tSNR spatial r 0.02–0.34, FC r 0.27–0.47).
  A five-subject probe on the aligned field generalizes this: in
  10/10 hemispheres the objective's global peak is spurious, and
  fMRIPrep's pose scores below even the header alignment in 4/10.
  Reading: fMRIPrep's BBR ran on the susceptibility-corrected
  field; no phase-B station corrects distortion, and on the
  uncorrected field the boundary objective's maximum is not the
  anatomical pose. Local refinement and global grid search over
  this objective both fail for the same reason; the geometry
  falsifier fires exactly as pre-registered.

## Status

The formal 30-run verdict has **not** been submitted: the founder
decision (close as a characterized negative / run the array
anyway / build the missing distortion-correction or volumetric
initialization first) is recorded as pending in Amendment 1 §4.
Everything needed to run is committed and pinned-SHA ready.

## Follow-ups recorded (not fixed here)

- B3 performance: central-difference gradients sample each voxel
  7× (~5 s/GN iteration at 788k voxels); an analytic trilinear
  gradient would cut most of it but changes the estimator path and
  its twin.
- The missing station for parity on this dataset is SDC (or a
  volumetric EPI↔T1 initialization substantially closer than the
  header alignment): the EPI boundary contrast is only ~4–5%, and
  distortion shifts it non-rigidly by several mm.
