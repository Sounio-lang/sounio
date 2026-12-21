# Adaptive-22 replay

Sources extend the [continuous benchmark](../README.md). Use a fresh
directory, the previous continuous build (v), the corridor build (w),
the NI receipt directory (q) and this directory (d). Set NVIDIA to the
toolkit containing bin/ptxas and include/cuda.h. The original builds
provide continuous.cpp, generator, reference headers and GPU binaries.
The [protocol](design.md) defines the training boundary and metrics.

```bash
set -e
bash "$d/build.sh" "$v" "$w" "$q"
bash "$d/panels.sh"
bash "$d/freeze.sh"
bash "$d/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
# After COMPLETED
bash "$d/collect.sh"
```

To audit job 47330 independently, start in the adaptive receipt directory.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$d/report.py"
python3 -B "$d/plot.py"
```

The Python generator fits the prior-only tree and emits tree.hpp and
Adaptive.ptx. The C++ runner uses the original worker binaries. A GPU
thread reads the prior Value frame and the preceding probe from a
device tape. The output is a rounded integer probability in ppm.
The host waits on the forecast event and reads four bytes before
choosing the worker. A separate event marks completion of the branch.
All those operations lie between the common ready and end events.

All policies share the same inputs and selection. The trial estimates
the incremental dispatch decision after a candidate has already been
identified. It excludes constructing the replay history, the shared
Value and Distance selection, snapshot restoration, and CPU audits.
Timing includes the current probe and any D correction. For parity
the harness separately replays each prefix with poisoned buffers.
The full 250-step controls use a synthetic previous frame for Adaptive.
Natural and forced outcomes exercise every fixed schedule. A control
count is the number of distinct cases in the cohort per check.

The report validates historical seed disjointness and every selected
frame using a Python traversal of the refit frozen tree. It verifies
the full 192-way partition, protocol and raw log hashes, worker
identity, rollback checks and the 22016-batch schedule. The matched
fixed mix substitutes each chosen worker's fixed-arm median on that
batch. This diagnostic has no added prediction cost and is not a
separately timed policy. Adaptive minus each fixed arm in microseconds
is also the regret difference because the per-batch minimum cancels.
