# Probe priorities, queue order and CUDA Graph replay

The [protocol](design.md) defines the 24 arms, cohort and paired
screen. The digit in each arm name is the magnitude of the requested
probe priority. D0 is Flow and D5 is Priority −5. The worker and all
other kernels retain priority zero.

| Prefix | Launch | Width and score |
|---|---|---|
| D | direct | before fork |
| P | direct | after probe submission |
| G | graph | before fork |
| GP | graph | on worker branch after fork |

## Execution

Use a new build directory. Set d to this directory, m to the archived
48111 build and NVIDIA to a CUDA toolkit root with include/cuda.h.
The parent host is six.cpp. The fixture generator and reference sources
are pinned by build.sha. The previous binaries are checked against
tested.sha. The Slurm scripts require the existing slurm-live scratch
access. Generation may run concurrently with the host build if the
new generator has already been compiled and --reuse-generator is used.

```bash
set -e
bash "$d/build.sh" "$m"
bash "$d/panels.sh"
bash "$d/freeze.sh"
bash "$d/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
# After completion
bash "$d/collect.sh"
```

To reproduce the analysis without a GPU, run from the graph receipt
directory with the previous receipts in place.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$d/report.py"
python3 -B "$d/plot.py"
```

## Implementation and limits

The original worker stream already forks the probe before clearing
the work queues. All selected batches start with previous route B.
The zeroed control word at offset 8 therefore already has the correct
value. The early variant moves the decision copy after the fork and
copies only width and score (8 bytes instead of 12), avoiding a race
on the route read. The comparison includes this small change in copy
length. There is no barrier forcing the probe to run first.

runner.py transforms the previous driver host. The capture contains
the two streams, a fork and join, five kernel nodes and control-buffer
operations. The driver reads back each kernel priority before graph
instantiation with CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY.
The assertion checks requested node attributes, not scheduler behavior.
Separate instances cover prefix timing, prefix audit, diagnostic timing
and three full control routes. All are reused across batches with
constant buffer addresses. Per-process graph preparation in setup.csv
is the host time from capture start through upload submission. The ready
event follows upload on the same stream. The graph launch itself lies
inside the measured interval. Setup is not amortized into throughput.

The previous Value-only filter, history generation, input copies and
snapshot restoration precede the timer. Each selected batch has a
shuffled label permutation, two warmups and eight alternating rotations.
The truncated rotation schedule does not place every arm in every
position within a single batch. Reported intervals pair sequence IDs
across all arms within each schedule family. The 24 intervals are
marginal and the screen is exploratory across configurations.

The primary timings come from unchanged workers. The independent
16-step audits additionally poison and read back buffers. Each 250-step
control checks natural and both forced routes. The three diagnostic
replays per D batch follow the [timestamp protocol](../../README.md).
Release is relative to first active CTA entry, measured just before
the release store. Probe duration uses probe entry as its origin.
Intervals for event times aggregate per-batch medians and skip missing
cancellation timestamps. Full-cancellation counts include every replay.
A perfect observed count is not a future guarantee. Graph setup modes
0 through 5 are timing, prefix check, diagnostic, natural, forced B and
forced D respectively.
