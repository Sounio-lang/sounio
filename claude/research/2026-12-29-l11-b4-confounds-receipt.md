# L11 station B4 receipt — confounds: motion expansions, aCompCor, DCT, residualization

Date: 2026-12-29. Base: PR #4150 head 2a21d2a7ec (B1–B3), stacked branch
l11-b4-confounds. Station: line 11, B4 "Confounds: aCompCor, regresão de
ruído e high-pass". External parity against fMRIPrep outputs is B7's job;
anchors here are closed forms, the C++23 twin, and a numpy SVD
corroboration.

## What landed

`stdlib/fmri/confounds.sio`, confound matrices column-major
(`out[c*nt + t]`):

- `confounds_motion_regressors`: the 6 house parameters, optional
  backward-difference derivatives (first row 0), optional squares of all
  preceding columns — 6/12/24 columns, squares imply derivatives.
- `confounds_dct_basis`: the SPM12 orthonormal DCT set with the existing
  `connectivity::dct_highpass_k` count rule, emitted as regressors so
  high-pass filtering and confound removal happen in ONE projection
  (sequential filtering after regression reintroduces nuisance
  frequencies — Lindquist et al. 2019).
- `confounds_acompcor`: plain Behzadi aCompCor — per-voxel demeaning
  inside each tissue mask (selected when mask > 0.5), temporal
  covariance, top components by deterministic cyclic Jacobi
  eigendecomposition; WM components first, then CSF, n_each each. No
  variance normalization, no high-variance voxel pre-selection — stated
  plainly so B7 compares the right thing. Sign convention: the
  largest-|element| entry of each component is positive.
- `confounds_regress_volume`: demeans confound columns and voxel series,
  solves the normal equations by one shared Cholesky factorization,
  restores the voxel mean.

Refusals: `CONF_ERR_SHAPE` (lengths, p ≥ nt, n_each out of range),
`CONF_ERR_MASK` (empty tissue mask), `CONF_ERR_NUMERIC` (singular design,
non-finite values), `CONF_ERR_BUFFER` (allocation budget).

## Evidence

- `tests/stdlib/fmri/test_b4_confounds.sio`: B4_CONFOUNDS_OK. Expansion
  entries in closed form; DCT orthonormal to 1e-12 with K by hand;
  rank-1 aCompCor recovery to 1e-12 including the sign convention;
  residualization exact (in-span signal → pure mean, orthogonal DCT-7
  component survives untouched) to 1e-9; both singular refusals.
- C++23 twin `b4_confounds_twin.cpp` on the committed fixture
  (`tests/fixtures/fmri/confounds_series.f64`, 6×6×4, nt=40, planted
  tissue signals and a gray-matter confound coupling): motion/DCT
  columns agree to 1e-12, aCompCor columns and residuals to 1e-9.
- Independent numpy corroboration (SVD `lstsq`, different algorithm and
  summation order): max |numpy − Sounio| over all residuals 3.5e-12.
  The planted 0.7·g1 WM-signal coupling in gray matter: correlation of
  the gray-mean series with g1 drops 0.499 → −0.002 after
  residualization.
- Gate `scripts/ci/fmri_b4_confounds_gate.sh` green
  (FMRI_B4_CONFOUNDS_GATE_PASS), registered in CI after the B3 gate and
  pinned in the deep-science partition contract.
- No regression: no existing stdlib module was touched (confounds.sio is
  additive); partition-contract selftest passes with the new pin. Lint
  flags on the new files are the repo-wide `[no_semicolons]`
  array-repeat false-positive class.

## Two design findings the verification forced, before shipping

1. **The natural assembly is singular with the DCT DC column.**
   `confounds_regress_volume` demeans every column, so the constant DC
   basis vector becomes float noise (~1e-18 scale), and plain Cholesky
   "succeeded" on a design that is exactly rank-deficient in real
   arithmetic — station test check 45 caught the misclassification.
   Fix: the demeaning pass refuses any column whose demeaned energy is
   ≤ 1e-24 of its raw energy as `CONF_ERR_NUMERIC` (constant and
   all-zero columns included), mirrored in the twin. Callers assemble
   the DCT set minus column 0; the demeaning is the intercept handling.
2. **Pure-tone motion traces make Friston-24 rank-deficient.** The first
   twin fixture used single-frequency motion: a tone's derivative is the
   same tone phase-shifted and its square lives in a 2-D
   double-frequency space, so 32 columns spanned ≈24 dimensions
   (measured Cholesky pivots down to 1e-25, both implementations
   refusing). Real head motion is broadband; the fixture now mixes a
   second tone plus hash jitter at each parameter's own scale. Noted
   here because synthetic-motion benchmarks elsewhere in the tree can
   hit the same trap silently.

A related test-design note: the first CSF rank-1 signal had two exactly
equal |max| elements of opposite sign (measured margin 0.0%), making the
documented sign convention a coin flip under float noise. The test
signal now carries a third harmonic with 12% peak margin. The
convention itself is unchanged.

## Next station interface

B5 (smoothing/normalization pipeline assembly) can now chain
B2 → B3 → B4 natively: motions from `motion_estimate` feed
`confounds_motion_regressors` directly (same 6·nt buffer), tissue masks
come from B1 volumes, and `confounds_regress_volume` is the single
projection that applies DCT high-pass + nuisance removal together.
