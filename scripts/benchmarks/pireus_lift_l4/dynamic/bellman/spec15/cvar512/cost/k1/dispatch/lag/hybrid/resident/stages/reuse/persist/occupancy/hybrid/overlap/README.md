# Dual-stream hybrid dispatch

Start in a fresh copy of the [hybrid build](../README.md), with the
original Fused, GateSelect, GateGatherMax, Guard and T64 PTX files and
the fixtures, generator, headers and cubins in base.sha. Set NVIDIA
to the toolkit root and o to this directory. Use separate directories
for new runs so the frozen manifests are preserved.

```bash
set -eo pipefail
bash "$o/freeze.sh"
bash "$o/panels.sh" 2>&1 | tee panels.log
bash "$o/run.sh"
bash "$o/clocks.sh"
python3 "$o/report.py"
python3 "$o/clock-report.py"
python3 "$o/plot.py"
```

The last three commands can be run directly from the receipt. The
measurement protocol and code at 21f4dabf6e were committed before
creating panels 1970–1985. The timestamp replay is an additional
diagnostic. Fresh seeds must be disjoint from the 688, 673 and 689
prior crossing cohorts.

## Paths and correctness

Current repeats the serial probe and guarded paths of job 43408.
Concurrent starts persistent B while the second CUDA stream computes
the four-warp decision. Lagged predicts the previous batch's decision
using a device history word, starting each independent schedule in B.
Timed repetitions start with identical history. Each writes the next
history on the GPU. Only the last audit advances the double buffer.

The probe reads the immutable snapshot and writes a private trace.
An event orders control resets before the fork. The producer publishes
the route with release semantics. At observation 16 speculative workers
read it with acquire semantics. A known mismatch cancels the tile,
using a block vote for B. Pending work can finish speculatively.
After the join, a mismatch reruns the correct route from the snapshot,
overwriting all provisional results. B and D use separate queues.
D gather also reads the snapshot. A match reuses the speculative
work. The decision is never read back for host-side dispatch.

Record CUDA events around all resets, history operations, stream
dependencies, launches and corrections. Exclude fixture setup, initial
snapshot restore and verification. The batch log records the parent
12 fields, previous route and nine rotated measurements per arm after
two warmups. Arm order is GPU4, persistent B, Current, Supplied,
standalone D, Concurrent and Lagged. All latencies average per-batch
medians. Rates divide 65,536 decisions by mean microseconds.

An independent poisoned-buffer audit checks CPU/PTX output, final
state, forecasts, risk scores, actions, probe votes, queues and route
corrections. Full controls validate both 250-step cohorts. The CPU
compares the rolled-back suffix and state against Fixed16 excluding
the already paid prediction at observation 16. Forced paths exercise
both changes and both matches, independently of their frequency.

## Interpretation

Supplied receives the identical final decision before timing. Current
minus Supplied estimates the serial probe and reset cost in this job.
Current minus a candidate measures net savings including all added
work. A negative saving is a slowdown. Differences in implementation
and scheduling are included. Charge the selected standalone B or D
time minus their per-batch minimum as selection regret. Total regret
is elapsed time minus that same minimum. The 144 ramp batches cover
ages −3 through 0 of gradual changes. A prediction error changes
execution cost while final selection stays identical by construction.

The diagnostic uses globaltimer from probe thread zero to publication.
Each worker tile leader records its prefix interval up to the decision
check. Intersect their union with the probe interval, avoiding double
counting. Replay both variants on the first 250 batches with audit
checks. Marker costs can perturb scheduling. This interval overlap
is not equivalent to net latency saved.
