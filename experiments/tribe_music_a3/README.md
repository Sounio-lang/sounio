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
