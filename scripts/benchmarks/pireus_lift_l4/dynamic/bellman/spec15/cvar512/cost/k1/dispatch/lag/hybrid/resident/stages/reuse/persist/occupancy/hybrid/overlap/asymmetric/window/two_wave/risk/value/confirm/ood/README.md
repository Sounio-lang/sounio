# Out-of-distribution schedule replay on L4

Use the [frozen design](design.md) and [previous confirmation](../README.md).
Start with the parent build files listed in base.sha, including confirm.cpp,
the compiled predictor and all previous seed cohorts. Set p to this
source directory and export NVIDIA pointing to the toolkit. No training
or GPU assembly occurs. build.sh patches and rebuilds only the C++ host.
Use an isolated build directory, GNU patch, g++, slurm-live, Python,
NumPy and Matplotlib.

```bash
set -eo pipefail
bash "$p/build.sh"
bash "$p/panels.sh" 2>&1 | tee panels.log
bash "$p/run.sh"
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
python3 "$p/plot.py"
```

The last two commands also work from the receipt. The phase schedule
defines eligibility and grouping in basis points. Grouping controls
the fraction of the batch packed before shuffling the remainder and
permuting whole warps. It does not set the exact number of active warps.
The first batch at a target counts as the last ramp sample. No current
phase or schedule variable enters the predictor. History resets at each
sequence start. The only policy modes are Masked, Risk-W232 and
Value-W232 (0, 1, 5). Lagged runs without prediction. The predictor
is charged to its producing batch. Value-W232 can only enable W232.

Each batch log contains ramp span, dwell, phase, age, target density and
grouping, eligible count, active warps, confirmed route, votes, probe
warps, compacted tiles, previous hint, then seven timings each for
Masked, B, Serial, Lagged, D, Risk-W232 and Value-W232. Every timed arm
occupies each launch position once after two warmups. Median CUDA
times include history, prediction, waits, correction and routing. They
exclude restore, setup and separate correctness checks. Rate divides
total decisions by summed batch medians. Regret subtracts the faster
standalone B or D for each batch. It shares the same oracle across
arms, so a paired regret reduction equals the paired time saving.

Report.py independently checks the frozen schedule, probe history,
actions, queue cursors, rollback coverage and full partition of fresh
IDs. It resamples eight sequences per family with replacement using
identical draws for every policy. Counts differ across sequences, so
each draw recomputes its own batch denominator. Comparisons by family
and ramp span are exploratory. No multiple-comparison adjustment.
