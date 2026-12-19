# Frozen GPU4 hybrid dispatch

Use the [occupancy experiment](../README.md) build directory, including
the old fixtures fresh and holdout and the source PTX T64_16 and T64_250.
The latter are produced by the parent emit.py. Set NVIDIA to the CUDA
toolkit root and h to this source directory.

The policy and executable inputs were committed in 84e406d894 before
generating panels 1900 through 1915. The frozen probe is one CTA of
four warps. The same lookup as GPU4 writes the outer B/D decision.
On B, the 64-thread, 128-register kernel keeps the original cutoff
of one saved warp per two-warp tile. On D, the persistent CTA exits
before touching the work queue. GateSelect and GateGatherMax run the
original packed path. These kernels use complementary device guards
and share one reset counter. No host readback selects a live route.

## Replay

Run the following in an isolated build directory. freeze.sh creates
binary and source manifests. Rebuilding with a different toolchain
can change hashes. The measurement stage checks them before submission
and again on the GPU worker. panels.sh runs the CPU generator in four
jobs. run.sh checks seed disjointness against both prior cohorts.

```bash
set -eo pipefail
bash "$h/freeze.sh"
bash "$h/panels.sh" 2>&1 | tee panels.log
bash "$h/run.sh"
python3 "$h/report.py"
python3 "$h/plot.py"
```

The last two commands also reproduce the tables and figure in the
receipt directory using the committed measurement sources. Timings are
synthetic. The same held-out cases are repeated and permuted for load.
The benchmark specializes frozen PTX and uses the parent CPU oracle.

## Timing and verification

For each of 1,872 batches of 65,536 lanes, rotate five arms across
two warmups, nine CUDA-event trials and a separate audit pass.
The logged 12 fields describe schedule, workload, decision, sampled
counts and packed persistent tiles. The 45 timings that follow are
in Fused, Persistent, Hybrid, Precomputed and D order. Use the
median of each nine-trial set, then average over batches. Throughput
is the number of decisions divided by the sum of batch medians.
The 144 ramps include ages −3 to 0 of gradual noninitial phases.

Both live dispatchers pay the record and probe counter resets, fused
probe with lookup, queue reset and all three guarded launches. Snapshot
restore and audit readback are outside timing. The precomputed arm
receives the identical decision in VRAM before timing and includes
the same guarded kernels and queue reset. Standalone Persistent and D
include their queue clears and unguarded kernels.

* Probe cost equals Hybrid minus Precomputed.
* Remaining overhead equals Precomputed minus the standalone chosen
  arm, Persistent on B and D on D.
* Total dispatch cost sums the two paired differences. These are
  elapsed-time contrasts and can include caching and scheduling effects.
* Selection regret compares the chosen arm against the better of the
  standalone pair for the same batch. The oracle uses timing hindsight.

Verification poisons outputs and checks CPU state, forecasts, risk
maxima, budgets, decisions, B tile counts and D queue membership.
The 250-step controls compare all output words and the entire trace.
On rollback the CPU checks Fixed16 after the boundary and final state,
excluding the forecast already paid at observation 16. Two extra
untimed controls override only the hybrid's route after the real
probe, testing both branches on each cohort.
