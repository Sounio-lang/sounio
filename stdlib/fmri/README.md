# stdlib/fmri

fMRI analysis pipeline.

## Functions
- NIfTI loading
- Preprocessing
- Atlas parcellation (AAL, Desikan-Killiany)
- Connectivity with epistemic uncertainty
- Surface time series (`surface_io.sio`): GIfTI `func.gii` and FreeSurfer `.annot` readers, TR typed in seconds and read from the BIDS sidecar, linear detrend, z-score (ddof = 1), uniform grid with haemodynamic offset. Bounds: one float32 array per volume, at most 65,536 bytes compressed and 65,536 vertices, which covers fsaverage5 and not fsaverage6.
