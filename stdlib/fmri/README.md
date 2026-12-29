# stdlib/fmri

fMRI analysis pipeline.

## Functions
- NIfTI loading and writing (`nifti.sio`): NIfTI-1/2 reader and writer with header units typed and converted to mm and s, integer scaling, qform/sform affines, plus the bounded uint8 fixture layer the S0 gates use. Bounds: single-file `.nii`; writer datatypes 2/4/16/64 up to an 8 MiB output buffer.
- Preprocessing: slice timing correction from the BIDS `SliceTiming` array (`slice_timing.sio`, cubic/linear, multiband by explicit onsets) and rigid 6-DOF motion correction (`motion.sio`, Gauss-Newton estimation, trilinear resampling, FD/DVARS).
- Atlas parcellation (AAL, Desikan-Killiany)
- Connectivity with epistemic uncertainty
- Surface time series (`surface_io.sio`): GIfTI `func.gii` and FreeSurfer `.annot` readers, TR typed in seconds and read from the BIDS sidecar, linear detrend, z-score (ddof = 1), uniform grid with haemodynamic offset. Bounds: one float32 array per volume, at most 65,536 bytes compressed and 65,536 vertices, which covers fsaverage5 and not fsaverage6.
- Fingerprinting (`fingerprint.sio`): repetition residual, FC with a standard error, I_diff with an exact label permutation, cross-fitted regression, encoding r with a noise ceiling, clip permutation and clip bootstrap.
