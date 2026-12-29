Native fMRI preprocessing in `stdlib/fmri` (line 11, phase B): a NIfTI-1/2
reader/writer with typed header units (mm, s) and qform/sform handling,
BIDS `SliceTiming` correction for sequential and multiband acquisitions,
and rigid 6-DOF motion correction with framewise-displacement and DVARS
quality series. Each stage ships a closed-form station test and an
independent C++23 twin gate in CI (`fmri_b1_nifti_gate.sh`,
`fmri_b2_slice_timing_gate.sh`, `fmri_b3_motion_gate.sh`).
