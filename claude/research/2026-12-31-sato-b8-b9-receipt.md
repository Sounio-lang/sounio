# B8+B9 receipt — volumetric coregistration, synthetic SDC, chain integration

Date: 2026-12-31. Branch `l11-b8-coreg-sdc` (stacked on
`l11-b7-parity`), PR #4162. Design:
`experiments/l11_b8/DESIGN.md`; pre-registration:
`experiments/l11_b7/PREREG.md` Amendment 2.

## What was implanted

- `stdlib/fmri/coreg_vol.sio` — NMI/NCC volumetric scores,
  rigid pattern search (v1), masked scores, binomial
  smoothing, Jacobi principal-axis moments candidates and a
  trust-gated multi-start masked estimator (v2). C++23 twin
  + gate: `FMRI_B8_COREG_GATE_PASS` (recovery worst
  0.000000 mm / 0.002500 rad on the analytic fixture).
- `experiments/l11_b8/bakeoff.sio` + `BAKEOFF.md` — anchor
  bench on real data. Measured negative: within-brain
  masked NMI on sub-001 run-01 is 1.0086 (header) / 1.0089
  (fMRIPrep pose); no volumetric estimator beat the header
  placement (4.53 mm). One real defect found by measurement
  and fixed: an axis-flip moments candidate hijacked the
  multi-start (69.71 mm placement); candidates are now
  trust-gated.
- `stdlib/fmri/sdc.sio` — cubic B-spline PE displacement
  field, analytic PE derivative, in-place unwarp with
  optional Jacobian modulation, |u| ≤ 8 mm bound, foldover
  refusal; field estimation against the boundary objective
  (`sdc_estimate_field_bbr`, displaced-sampling objective,
  bending-energy prior, soft evaluation budget returning
  `SDC_ERR_BUDGET` with the best field seen). Gate:
  `FMRI_B9_SDC_GATE_PASS`; synthetic recovery RMS field
  error 0.244 mm vs 0.803 mm uncorrected.
- `native_chain.sio` — trailing `sdc` argument runs
  estimation (5×7×5 grid, PE = aligned y, λ = 0.01, stride-37
  vertices, 6000-eval soft budget) at the frozen first-BBR
  pose (header init), unwarps the series, refreshes the
  mean and re-anchors BBR. Meta tail records stage costs
  and the 175 coefficients.

## Smoke measurement (sub-001 run-01, 60 volumes, t560)

`CHAIN_OK`, 2877 s, RSS 0.94 GB. SDC estimator: status 5
(budget, 6000 evals), boundary cost 0.0625 → 0.0644 on the
estimation subset, bending 0.0420. After unwarp +
re-anchor, final native BBR cost 0.0603 against 0.0444 at
fMRIPrep's pose on the same unwarped mean — the Amendment-1
geometry falsifier (native < ext − 0.005) does **not** fire
on this run, reversing the Amendment-1 smoke picture
(0.0300 vs 0.0534).

Two sobering readbacks, recorded without varnish:

1. The estimated field does not resemble fMRIPrep's
   synthetic field: spatial correlation r = 0.011 over 968
   coarse samples (RMS difference 0.876 mm; median |u|
   0.27 mm native vs 0.25 mm fMRIPrep). The boundary
   objective admits contrast-raising fields far from the
   SyN solution on this data.
2. Surface parity at smoke scale is unchanged: tSNR
   spatial r = 0.018 (Amendment-1 smokes: 0.02–0.03), FC
   edge r = 0.264, median tSNR 122.2 native vs 101.7
   fMRIPrep. Whatever the objective gains, they do not yet
   move the sampled series toward fMRIPrep's.

## Formal step

The 30-run Slurm array (`parity_array.sbatch`, now passing
`header sdc`) plus the score job give the pre-registered
verdict under Amendment 2; falsifiers and tolerances are
unchanged from Amendment 1. Submission SHA and job ids are
appended below on submission.

## Submission

- Pinned commit: `ef70ee7a27b159cde6cec14726d0cf2f59604560`
- Array job: 64183 (30 tasks, `header sdc`) · Score job:
  64194 (`afterany:64183`). First attempt (64148) failed in
  2 s on every task: the Slinky sbatch client does not
  forward `--export=ALL` environment, so `SOUNIO_SHA`
  arrived empty; resubmitted with explicit
  `--export=SOUNIO_SHA=<sha>`, verified by probe jobs
  64181/64182 and by the array's own startup lines.
