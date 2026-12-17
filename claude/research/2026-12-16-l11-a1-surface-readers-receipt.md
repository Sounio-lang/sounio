# L11/A1 surface readers: receipt

Date: 2026-12-16. Branch `feat/fmri-l11-a1-surface-readers`, from main `044d12d8c`.
Prediction: `2026-12-16-l11-a1-surface-readers-prediction.md`, commit `d69458cb0`, made before the data were read.

**Verdict: the gating predictions P1, P4, P6 and P7 hold. NOT on main.**

| | Prediction | Observed | |
|---|---|---|---|
| P1 | 60/60 decoded, SHA-256 equal in both lanes | 60/60, 10,242 vertices x 410 samples, equal | held |
| P2 | `TimeStep` zero everywhere | zero in 410/410 arrays of 60/60 files | held |
| P3 | TR 1.5 s, StartTime 0.709 s | 60/60 | held |
| P4 | max difference <= 1e-12 | 6.944e-13 over 120 runs (60 files, two grid starts) | held |
| P5 | 610 points from 0 s, 595 from 15 s | 610 and 595 in 60/60 | held |
| P6 | every annot read, labels equal, none has 10,242 vertices | 60/60 equal, 128,776 to 161,794 vertices | held |
| P7 | TR in Hz and band in cycles per TR refused | both `E041` | held |

## Runs

- Slurm array `39802` (`cpu-hpc`, `r740b` and `dl380p`), 61/61 COMPLETED, every `TASK_RC=0`. Sounio binary `b5ca805b...` built at `c194dedfd`; twin `d3dfdffd...`.
- Slurm array `39741`, same inputs, an earlier build that differs only in source layout: same 60 raw digests and same maximum differences.
- Logs: `/orangefs/training/claude-hpc/jobs/l11-a1/out`, manifest `out-39802.SHA256SUMS`, SHA-256 `5592539954263813...`.
- Sounio time per file, with hashing and the dump: median 44 s, maximum 49 s.
- Local gate: `scripts/ci/fmri_a1_surface_gate.sh`, `FMRI_A1_SURFACE_GATE_PASS`, sabotage refused.

## What A2 and A3 must know

1. **The run has 595 usable seconds after the lead-in clip, not 600.** Acquisition ends at 614.209 s and the +5 s offset needs 620 s. G0 simulated 600 s per run. Over six runs, A3 has 3,570 s, not 3,600 s, and the final clip keeps 10 of its 15 s. `surface_align` stops there; it does not extrapolate.
2. **The subject annots are in native space.** They cannot label an fsaverage5 series. A3 needs an fsaverage5 parcellation, which was not found among the I0 inputs searched.
3. **`str_len` stops at the first NUL byte.** `annot_parse` therefore takes the file size. `nifti_read_file_buffer_into` in `stdlib/fmri/nifti.sio` compares `str_len` with the file size and indexes the string directly, so it should refuse real NIfTI files. This was read in the source, not run. Nothing public calls it today; station B1 will meet it.

## Not established

- Linear interpolation between volumes is this lane's choice. The text of Spec v2 D2/D4 was not available, and TRIBE's own resampling was not compared.
- TRIBE's handling of `StartTime` was not checked. Ignoring it would shift the grid by 0.709 s.
- The GIfTI reader is bounded to fsaverage5 by `compress::inflate`; fsaverage6 is refused.
- CI has not run on this branch.
