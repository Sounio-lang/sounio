# Comparing six launch strategies for Flow

The [design](design.md) was frozen before the run. This benchmark derives
the host from [the placebo experiment](../README.md). All six schedules
use the existing 464-block Flow worker and four-warp probe. The worker
binaries are unchanged. The predictor output in the placebo is checked
against the CPU and discarded. Event and Sync use the same extra event
on the worker stream after the timer starts. Only Sync waits on that event
before the control record is initialized. Priority affects only the probe
stream. Reserved requests 12 KiB of unused shared memory per worker CTA
to reduce the occupancy limit while retaining the 464-block grid. No
physical SM is dedicated to this stream. The occupancy query is a capacity
check rather than a measurement of instantaneous occupancy.

## Reproduction

Set d to this directory and m to the job 47527 build with factor.cpp,
fixture sources, binaries and manifests. Set NVIDIA to the toolkit root
with include/cuda.h. Use a new directory and the same slurm-live access
as for the preceding benchmark. The frozen build pins the parent source.
The optional --reuse-generator flag lets the host build overlap the
independent fixture generation after compiling generate in this directory.

```bash
set -e
bash "$d/build.sh" "$m"
bash "$d/panels.sh"
bash "$d/freeze.sh"
bash "$d/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
# On successful completion
bash "$d/collect.sh"
```

To audit the archived data, run these commands from the six receipt
directory in a checkout containing the parent receipts.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$d/report.py"
python3 -B "$d/plot.py"
```

Each observation is a median over twelve timed rotations after two warmups.
The time includes the specific launch treatment, current probe and any D
recovery. Snapshot restoration, candidate selection, history building and
separate correctness replays are excluded. The six-arm order uses two
Williams cycles with a new label permutation per batch. Rates divide
65,536 lanes by the mean of the batch medians. Differences are paired by
batch and resampled by sequence ID. Marginal intervals condition on this
panel and worker configuration.

Three separate diagnostic replays per D batch use the same globaltimer
instrumentation as job 47527. Release is the pre-store marker relative
to the first worker CTA entry. Probe duration uses probe entry as origin.
For each batch use the median timing across the three repeats. Timing of
cancellation is conditional on at least one cancellation. Complete and
zero cancellation rates use all repeats. A 100% empirical rate does not
guarantee future success. The raw log field order in stamp records is
documented in the parent README. The first six times rows follow the arm
order in design.md. The last times row is the placebo predictor interval.
FlowBD and W232BD refer only to the frozen Adaptive tree's classification
of D cases. Every arm still uses Flow.
