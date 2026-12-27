# TRIBE v2 on music fMRI: does it predict the cortical response? (line 11, station A3, part Q1)

TRIBE v2 is an average-subject model of the cortical response to sound and film. Here it is applied
without training to the music runs of OpenNeuro ds003720 (5 subjects, 6 test runs) and compared with
each subject's measured response.

| File | What it does |
|---|---|
| `laneA/stim_gen.cpp`, `laneA/jobs/*_stimuli.sbatch` | rebuilds the stimulus audio from GTZAN; the audio stays in a restricted directory |
| `laneA/tribe_infer.py`, `laneA/jobs/*_infer_cpu.sbatch` | TRIBE inference, 18 runs and one repeat |
| `laneA/synth_gen.cpp`, `laneA/jobs/*_synthetic.sbatch` | synthetic data with known answers |
| `q1.sio`, `q1.sbatch` | the analysis in Sounio |
| `q1.cpp`, `q1_cpp.sbatch` | the same analysis in C++23, written without reading `q1.sio` |
| `compare.cpp` | compares the two result tables, key by key |
| `refusal_witness.sio` | a file with a non-finite value is refused |
| `q1_real.sbatch` | the one run on real data, both programs and the comparison |

`tribe_infer.py` is the only Python: TRIBE is released as PyTorch. The job files use the paths of the
DARWIN cluster. No audio, model weight, prediction or result table is stored here.

## What was checked
- Synthetic data: Slurm 42297 (Sounio) and 42364 (C++), 39,260 values each, largest difference 4.3e-15.
- Real data: Slurm 42450, 39,260 values each, largest difference 2.5e-14 (limit 1e-9).
- Inference: Slurm 42373; the repeated run was identical.

## Result
In Heschl's gyrus the prediction correlates with the response in 5 of 5 subjects (r 0.14 to 0.59).
Four of eight pre-registered predictions held.

## Limits
Five subjects and reconstructed audio. Loudness is the only acoustic baseline, so the result does not
show that the model represents anything specifically musical.

# Part Q4: are people more distinguishable once the music response is removed?

Connectivity of the music runs, before and after removing a predicted or estimated stimulus response.

| File | What it does |
|---|---|
| `q4.sio`, `q4.sbatch` | the analysis in Sounio |
| `q4.cpp`, `q4_cpp.sbatch` | the same analysis in C++23, written without reading `q4.sio` |
| `gen_q4.cpp`, `EXPECTED_SYNTHETIC.md` | synthetic data with known answers |
| `q4_compare.cpp` | compares the two tables. At the commits the jobs fetch it is called `compare.cpp` |
| `q4_refusals.cpp`, `q4_refusals.sh`, `q4_schema.awk`, `test_q4_refusals.cpp` | files that must be refused |
| `q4_real.sbatch` | the one run on real data |
| `g0low.sio`, `g0low.sbatch`, `g0low_medians.awk` | low-signal simulation in Sounio |
| `g0low.cpp`, `g0low_cpp.sbatch`, `g0low_calib2.sbatch`, `g0low_compare.cpp` | the same in C++23 |
| `calib_q4.cpp` | variance shares of the real series, used to set the simulation levels |
| `g0low_judge.cpp` | applies the pre-registered rules to the simulation table |
| `g0low_vc_real.sbatch` | common share of the repeatable response on the real data |

## What was checked
- Q4, real data: Slurm 43127, 2,188 values, largest difference 1.1e-13 (limit 1e-9).
- Simulation: Slurm 43557 (Sounio, 480 replicates) and 43565 (C++, 4,800). On the 480 common ones the
  largest difference is 3.3e-13. The other 4,320 exist in C++ only.

## Result
In auditory cortex, removing TRIBE's prediction for the right music raises I_diff from 0.390 to 0.417.
Predictions for the wrong music give 0.383 to 0.389. None of 4,800 simulated data sets reached that
gain. The simulation does not reproduce it when the prediction is right either, so its mechanism is
open. Five of seven predictions held for Q4, three of five for the simulation.

## Limits
Five subjects, no population claim. "Not chance" means not chance in this simulation, which is Gaussian
and has no common response outside five auditory parcels.

## Reusing these files
The job files and `g0low_judge.cpp` are kept as they ran. Two checks are not inside them:
- `q4_compare.cpp` compares two tables with each other, so it does not notice if both lack the same
  row. Run `q4_schema.awk` on each table first. The two synthetic and the two real tables of Slurm
  43127 pass it (2,188 rows each); this was checked on 2026-12-20, after the run.
- `g0low_judge.cpp` does not validate its input. Run `g0low_compare.cpp` first, which checks the
  columns and the expected cells and replicates. It passed before the judge was used.

## Q5: loudness and spread (2026-12-22)
Two rival explanations of the Q4 gain, tested on the real data after the Q4 results were known.

| File | What it does |
|---|---|
| `q5.sio`, `q5.sbatch`, `q5_validate.awk` | the 32 estimators and the contrasts H1 to H9 in Sounio, and a key check |
| `q5.cpp`, `q5_cpp.sbatch`, `q5_cpp_real.sbatch`, `q5_tests.cpp` | the same in C++23, and the hand-derived cases |
| `q5_compare.cpp` | checks the full key schema and 1e-9; `--q4` compares the shared values with a Q4 table |
| `q5_real.sbatch` | the one run on real data |

- Real data: Slurm 51222, 2,615 values, largest difference between the two programs 1.7e-15. Both
  reproduce the 124 shared Q4 values within 7.8e-16.
- Loudness removed instead of TRIBE leaves I_diff on auditory cortex unchanged (0.390 to 0.391). With
  loudness already removed, the right prediction still adds +0.035 over the wrong ones (3.0 SE).
- Removing the prediction only outside auditory cortex does not produce the gain (-0.005, -1.1 SE).
  This was predicted to be positive and failed. It is not proof that no spread exists.
- Five of seven predictions held.
