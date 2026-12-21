# Causal dispatch and synchronization placebo

This extends the [Adaptive-22 host](../README.md). The [frozen design](design.md)
has two fixed references sharing the same adaptive arms. Arm numbers in
the raw log are zero-based, in the order below.

| Selection | No added synchronization | GPU predictor, wait and readback |
|---|---|---|
| Fixed Flow | 0 Flow | 1 FlowP |
| Fixed W232 | 2 W232 | 3 W232P |
| Adaptive | 4 Replay | 5 Online |

Both placebo arms execute the same single-thread GPU decision tree as
Online, read the same four bytes and discard the answer for dispatch.
The audit checks the answer against the host. Replay uses a CPU
decision prepared before timing from the same previous two frames.
The current probe still runs in all six arms. All arms start from
the same restored snapshot. The conditional candidate filter, history
generation and data upload precede the measured interval. Ready to
end CUDA events include the launch path, synchronization where present,
probe, B work and D recovery. Throughput refers to the selected batches.
Prediction cost includes the wait and readback. Per-arm totals include it.

## Reproduction

Use an empty build directory, set NVIDIA to the CUDA toolchain root,
j to this directory, b to the original Adaptive build, v to the continuous
build and r to the original build with Publish.ptx. The archived build
manifest identifies the exact generated parent source. Workers are
copied from the prior measured binaries and verified. Only diagnostic
workers are reassembled. The generation and submission wrappers use
slurm-live and the existing cluster scratch path.

```bash
set -e
bash "$j/build.sh" "$b" "$v" "$r"
bash "$j/panels.sh"
bash "$j/freeze.sh"
bash "$j/submit.sh"
slurm-live sacct -X -j"$(cat jobid)" -o State,Elapsed,ExitCode
# Once completed
bash "$j/collect.sh"
```

For the archived job, run from the receipt directory in a checkout
with the earlier receipts available. No Slurm allocation is needed.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$j/report.py"
python3 -B "$j/plot.py"
```

## Measurement boundaries

The main contrasts use the first two rows separately as fixed
references. Interaction is (Online − Replay) − (placebo − fixed).
The primary FlowBD subset has the same worker choice in all four
Flow factorial cells. It is defined retrospectively by the current
D outcome and the pre-batch Flow prediction. The subset tests the
launch path. It cannot identify the quality of worker selection
across all batches. Use the all-batch and ramp contrasts for that.

Diagnostic replays run after the primary rotations and independent
audit replays. GPU globaltimer readings use nanoseconds. Probe start
is thread zero near entry. Two readings bracket the release store.
Each active worker CTA samples entry before acquiring its first
ticket and saves that value after the first barrier. One leader
per cancelling CTA writes a timestamp before returning at the
ticket gate, sample index 7 or sample index 15. The logs contain
counts and extrema by stage. The three probe readings follow total
profile latency, then four triples of count, minimum and maximum
for entry, gate, index 7 and index 15. Zero count means no event.

In stages.csv, times are microseconds and the reference origin is
the earliest active worker entry. Release uses the pre-store
timestamp. Lag is last cancellation minus pre-store timestamp.
For each batch use the median of three diagnostic repeats, ignoring
missing times. No-cancel percentages use all repeats. Conditional
timing cells show the number of batches with at least one event.
Profiled totals use different binaries and are kept separate.
