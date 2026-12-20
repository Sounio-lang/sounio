# Asymmetric speculation on L4

Extend the [overlap protocol](../README.md) with the same 65,536
lanes, seven-arm rotation, two warmups, nine timed trials per arm
and independent poisoned-buffer audits. The original serial hybrid
and standalone persistent B and packed D remain timing references.
The four speculative choices share the same final four-warp GPU
probe. All compare the same observed transition set defined by the
previous and current confirmed decisions. Each schedule starts in B.

* Lagged predicts the previous final decision in VRAM.
* DOnly starts packed selection unconditionally, then gathers on D
  or corrects with persistent B from the immutable snapshot.
* Veto predicts D after D. After B it waits if the nearest frozen
  table entry favors B by at most 42.08 µs (the prior serial probe
  cost). This is the original table margin, not an estimate of the
  current persistent kernel's advantage. A veto skips both speculative
  paths. The producer chooses the next hint on the device. For the
  first batch, the initial hint is B.
* Limited predicts the previous decision. A B prediction starts just
  58 of the 464 resident CTAs, each claiming one 64-lane tile. These
  cover 3,712 lanes, 5.66% of the batch. On confirmation, Resume
  continues from counter 58. On a D to B correction it starts at
  counter zero. A B to D correction discards the partial B result.

The counter is checked for Limited on both final routes. Wrong work
may be cancelled at the observation 16 boundary. Corrective work
reads the immutable original state and replaces provisional results.
All streams, waits, history copies, counter clears and launches are
inside the event interval. Restore, setup and readback are excluded.

## Reproduction

Use a clean copy of the parent build directory with the header files,
PTX, compiled cubins, four older seed cohorts and generator listed in
base.sha. Set x to this directory and NVIDIA to the toolkit root.
Run from that build directory with Slurm access.

```bash
set -eo pipefail
bash "$x/freeze.sh"
bash "$x/panels.sh" 2>&1 | tee panels.log
bash "$x/run.sh"
python3 "$x/report.py"
python3 "$x/plot.py"
```

The last two commands also work inside the receipt. The measurement
sources at 7fbb9fd1a5 and binary hashes precede panel generation.
The generator uses panels 2010 through 2025. Seed IDs are checked
against fresh, holdout, prospective and newpanel before GPU submission.

Each batch line records gradual mode, dwell, phase, age, four times
percentage and alignment, eligible count, active warps, final decision,
probe votes and hits, compacted B tiles, previous route and veto hint
(2 means wait). The next 63 fields are CUDA times in µs. Nine values
each are in Veto, standalone B, Serial, Limited, standalone D, DOnly
and Lagged order. Report the mean of per-batch medians. Throughput
divides the number of decisions by the sum of those medians.

The 144 ramps are gradual noninitial phases at ages −3 through 0.
Selection regret equals the chosen standalone time minus the better
standalone time in the same batch. Total regret replaces the chosen
time with the elapsed online time. Transition overhead uses the serial
hybrid on the identical batches. A wait counts separately from a wrong
prediction. Forced full-window replays cover both final routes and
all possible hints on both cohorts. Rollback checks the Fixed16 suffix
and final state, excluding the already paid prediction at observation 16.

A separate exploratory replay was added after seeing that 42.08 µs
did not trigger in early batches. Run bash "$x/sensitivity.sh" from
the same build directory, copy sensitivity/sensitivity.{log,sha}
into that directory and rerun the report. It uses the first 250
batches and a 59.76 µs cutoff from job 43408. The analysis checks
the cohort, schedule and shared workload fields and that only the
host executable and Veto.cubin changed. Compare arms within each job.
The short replay is not a new independent panel.
