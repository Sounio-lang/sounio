Native fMRI confound regression in `stdlib/fmri::confounds` (line 11,
station B4): Friston motion expansions (6/12/24 regressors), the SPM DCT
high-pass set emitted as regressors so filtering and nuisance removal
happen in one projection, Behzadi aCompCor (tissue-mask principal
components by cyclic Jacobi eigendecomposition), and Cholesky
residualization with the voxel mean restored. One behavior to know:
constant confound columns — the DCT basis's DC term included — are
refused as singular, because column demeaning already removes the
intercept; drop them when assembling the design.
