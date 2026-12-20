# Corridor confirmation and recorded dispatch

[Protocol](design.md) · [Parent NI benchmark](../README.md)

Use a copy of the parent NI build in an isolated directory. Keep
ni.cpp, generator.cpp, stream.cpp, the headers and fixtures identified by
base.sha, the schedule, policy and cubins. The build replaces the host
executable and generator in this directory. Set s to the corridor source
directory, receipt to the parent NI receipt, and NVIDIA to the original
toolchain. Requires GNU patch, g++, Python, NumPy and slurm-live.

```bash
set -eo pipefail
bash "$s/build.sh" "$receipt"
bash "$s/panels.sh" >generation.log 2>&1
sha256sum -c "$receipt/corridor/tested.sha"
bash "$s/submit.sh"
slurm-live sacct -X -j "$(cat jobid)" -o state,elapsed,exitcode
```

After completion retrieve the log into the build directory and compare
its digest to the worker copy.

```bash
bash "$s/../remote.sh" cat "$(cat remote_dir)/ni.log" >ni.log
bash "$s/../remote.sh" sha256sum "$(cat remote_dir)/ni.log"
sha256sum ni.log
```

To audit the published run, execute the following in the corridor receipt
inside the checked-out tree. Parent files provide the Value tree, policy
and Q16 distance lookup. The report checks both prior cohorts for seed
overlap and reconstructs every decision from the completed probe.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 "$s/report.py"
```

## Timing and controls

The runner first reproduces the lane permutation and probe for each
batch of a sequence on CPU. It records the route, first wave width and
score available at the start of that batch, then uploads the sequence
and restores the lane RNG. Online kernels have their own zero-initialized
history and update it using only the current probe. All four replay arms
read the prerecorded entries and run the same probe and corrective work
without the next predictor launch. The runner verifies the full online
history against the tape and the replay fields against the recorded
decision. Online minus replay includes differences in memory access and
scheduling. The replay preparation is outside the CUDA event interval.

Each batch logs ten timings per arm, in order Value, B, Distance, D,
Corridor, Union, replay Value, replay Distance, replay Corridor, replay
Union. Union means Distance or Corridor. Controls force both routes
and exercise all widths in addition to normal dispatch. The 250-step
checks use the two full fixture pools. Timed batches use the 16-step
prefix with separate untimed verification passes.

In summary.csv the replay contrasts use replay Value as reference and
online contrasts use online Value. Equal and unequal contributions divide
by all ramp batches. Their sum is the corresponding excess. The matched
difference subtracts the replay equal contribution from the online
equal contribution. Positive excess favors Value. The two primary bounds
use unrounded online Union estimates. All other contrasts are descriptive.
