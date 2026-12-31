# B8.0 bake-off — measured anchor table (running log)

Bench: `bakeoff.sio` in this directory. Field: aligned-grid
temporal mean of the raw BOLD (no STC, no motion — bench v1
constant), T1 resampled onto the same grid. Anchors: header
identity, fMRIPrep pose (prep matrix), coarse translation-grid
peak (±8 mm, 2 mm steps, stride 4), and the slice-1 estimator
from identity (placement vs fMRIPrep over the fixed cloud).

## sub-001 run-01 (60-volume smoke BOLD, 2026-12-30)

| metric | header | fMRIPrep | grid peak | est. placement |
|---|---|---|---|---|
| NMI (32 bins) | 1.1076 | 1.0942 | 1.1226 @ (0,0,2) | 9.55 mm |
| NCC | 0.6732 | 0.6814 | 0.7003 @ (0,−6,−2) | 7.81 mm |

Header placement to fMRIPrep: 4.53 mm. Both slice-1 estimators
(no masks, no smoothing pyramid, no moments candidates yet —
those are the next design elements) land **worse than the
header**, consistent with the numpy design prototypes. The
bake-off therefore continues with, in design order: brain
masks with erosion, smoothed pyramid levels, moments
candidates; selection rule as in DESIGN.md (most runs inside
the 3 mm basin, tie-broken by anchor margin). Numbers for the
remaining 29 runs and each design element land here as they
are measured; nothing is tuned on the aggregate placement
after the rule freezes in the B8 pre-registration.

## v2 arms, same run (2026-12-31)

Otsu+erosion masks (EPI 164,327 / T1 186,033 voxels), fields
smoothed 2 binomial passes, masked scores at stride 2,
multi-start masked estimator (`coreg_estimate_rigid_v2`):

| metric | header | fMRIPrep | est. placement |
|---|---|---|---|
| NMI masked | 1.0086 | 1.0089 | 4.82 mm |
| NCC masked | −0.0290 | 0.0428 | 13.90 mm |

Two findings. (1) Within-brain cross-modal signal is very
weak on this run: the unmasked NCC of 0.67 is brain-vs-
background contrast, and inside the masks NMI sits barely
above independence. The masked NMI estimator at least stays
at the header pose instead of wandering. (2) A real defect
was found and fixed while measuring: a principal-axis flip
candidate (~180°) won the stride-4 multi-start on the flat
masked landscape and froze the search outside its own trust
region (both metrics at 69.71 mm); candidates outside the
trust region about p_init are now skipped in
`coreg_estimate_rigid_v2`.

Reading: no volumetric intensity metric measured so far
reaches the 3 mm basin on the distortion-uncorrected field.
Per DESIGN.md the remaining lever is B9 — estimate the
PE-constrained field against the boundary objective with the
rigid pose frozen near the header, then re-anchor.
