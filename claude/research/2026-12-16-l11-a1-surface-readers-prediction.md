# L11/A1 surface readers: prediction

Written 2026-12-16, before either lane read any ds003720 derivative through the new code.
Only the header of one file (sub-004, run-01, hemi-L), its JSON sidecar and the BIDS events were inspected.

## Object

`stdlib/fmri/surface_io.sio` (Sounio) and `tests/stdlib/fmri/twins/a1_surface_io_twin.cpp` (C++23).
The twin has its own XML scan, base64, inflate, annot reader and arithmetic (`long double` accumulation, closed-form regression), so agreement is not shared code.

## Conventions, with their source

| Choice | Value | Source |
|---|---|---|
| Output grid | 1 Hz | TRIBE v2 `config.yaml`, `neuro.frequency: 1.0` |
| Haemodynamic offset | +5 s | same, `neuro.offset: 5.0` |
| Detrend | linear | same, `detrend: true` |
| Standardisation | z-score, ddof = 1 | same, `standardize: zscore_sample` |
| TR and first sample time | `RepetitionTime`, `StartTime` | fMRIPrep JSON sidecar |
| Interpolation between volumes | linear | chosen here; not stated in any source found |

The text of "Spec v2 amendment, D2/D4" was not available to this lane. The station title and the sources above were used instead.

## Inputs

60 files `sub-00{1..5}_task-Test_run-0{1..6}_hemi-{L,R}_space-fsaverage5_bold.func.gii` (fMRIPrep 25.2.8) and every `.annot` under `data/freesurfer/sub-00{1..5}/label/`.

## Predictions

- **P1 (decode).** 60/60 files accepted with 10,242 vertices and 410 samples. SHA-256 of the decoded matrix (float32 widened to float64) identical in both lanes, 60/60.
- **P2 (TimeStep).** `TimeStep` is 0.000000 in every array of every file. A reader that trusts it has no TR.
- **P3 (timing).** TR = 1.5 s and StartTime = 0.709 s in all 60 sidecars.
- **P4 (clean and align).** max |Sounio - C++| <= 1e-12 over every vertex and grid point, 60/60.
- **P5 (grid length).** With the grid starting at 0 s: 610 points. Starting at 15 s (the first clip is a lead-in copy of the last): 595 points, not 600. The last sample is at 0.709 + 409 x 1.5 = 614.209 s, so the +5 s offset leaves the last 5 s of the final clip without data.
- **P6 (annot).** Every annot accepted, labels identical in both lanes. No native-space annot has 10,242 vertices, so `annot_matches_surface` refuses all of them.
- **P7 (types).** A TR given in Hz, and a band given as a bare number (cycles per TR), are refused at compile time with E041.

P1, P4, P6 and P7 gate the station. A miss in P2, P3 or P5 is reported and changes the A3 plan, not the gate.
