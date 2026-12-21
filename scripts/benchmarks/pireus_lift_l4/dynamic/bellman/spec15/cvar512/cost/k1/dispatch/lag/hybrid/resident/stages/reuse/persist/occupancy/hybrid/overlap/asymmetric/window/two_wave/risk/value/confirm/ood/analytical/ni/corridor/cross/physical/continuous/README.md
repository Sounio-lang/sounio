# W232 queue replay on L4

The [design](design.md) freezes the two scheduling changes, target and
inference. This is a standalone PTX microbenchmark using a C++ CUDA
Driver API host. It leaves the compiler and default dispatch unchanged.
Python is used for code generation and offline analysis.

Use an empty build directory. Set NVIDIA to the toolchain containing
bin/ptxas and include/cuda.h. Set l to this source directory, z to the
original crossover build with run10.cpp and binaries, w to the Corridor
build with headers, q to the NI receipt above corridor, and r to the
build holding the original RiskB16.ptx and RiskB250.ptx. The build
checks the original inputs and reassembles the two baseline cubins
before checking their hashes again. Submission requires slurm-live
and the same worker scratch access as the previous experiment.

```bash
set -e
bash "$l/build.sh" "$z" "$w" "$q" "$r"
bash "$l/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
```

After successful completion run the collector from the same directory.
Keep the logged execution and build evidence together under the
historical receipts for the relative paths in the audit to resolve.
To reproduce just the published estimates, start at the cd command.

```bash
bash "$l/collect.sh"
h="$q/corridor/cross/physical/continuous"
# For a new run use a separate checkout so the published evidence stays intact.
cp *.gz logs.sha job.log assembly.txt protocol.sha tested.sha "$h/"
cd "$h"
OPENBLAS_NUM_THREADS=1 python3 "$l/report.py"
python3 "$l/plot.py"
```

The timed interval begins after restoring state. It includes record
initialization, reading the replay code, the parallel probe, queue
work, join and D recovery. It excludes CPU scoring, host-side audits
and data downloads. Each observation is the median of eight CUDA
event times per arm after two warmups. The runner rotates a shuffled
order. Separate audit replays poison output and queue buffers, verify
the prefix against the CPU and check route and queue invariants.
The final queue cursor includes unsuccessful ticket acquisitions.
Do not interpret it as the number of tiles computed.

The 250-sample controls use all four schedules on natural and forced
routes. The benchmark checks 17 state words per lane, 32 output
words, trajectory and rollback metadata for full controls. The timed
16-sample cases have separate prefix checks for state, output fields
28 through 31, trajectory slots 24 through 39 and two metadata words.
No device counters are sampled inside the timed kernels.
