# GPU4 checkpoint reuse

This is a synthetic PTX microbenchmark for configuration 5124, H16K1
and 65,536 lanes. It extends the [fused experiment](../README.md).
The CPU harness uses the same source records, frozen table, lane
permutations and fixed B (direct) and D (select and gather) kernels.

* Fused runs the original four-warp CTA and then the guarded paths.
* Sample saves the 128 prefix states in a structure of arrays. The
  continuation tests the logical warp **after** any queue remap. Sampled
  lanes resume at the validation of observation 16. Other lanes start
  at observation 1. The fused probe supplies the same votes and traces.
* Common executes that prefix once for every lane. A ballot per warp
  contributes the exact eligible and active-warp counts. The lookup
  uses the same table as Fused. Both paths consume saved states.
  CommonB and CommonD run the same pipeline including the lookup, then
  override the path for paired cost measurements.

The handoff contains 30 i64 words per saved lane, including sufficient
statistics, recent samples, controller state, losses, the provisional
action and shadow predictor. The checkpoint precedes validation and
the update for observation 16. The continuation reloads immutable
window inputs. In D, eligible saved lanes read the checkpoint again
in gather. The producer writes the prefix forecasts at the correct
stride for each window. These specializations require the frozen
workload and sampling geometry. No general compiler lowering is implied.

## Run

Start in the build directory of the parent stages experiment with the
original PTX, binaries, CPU headers and fixtures. Set NVIDIA to the
toolkit root, src to this directory and prior to the job 43201 receipt.
Use a clean New*.ptx and New*.cubin namespace.

```bash
bash "$src/run.sh"
python3 "$src/report.py" "$prior"
python3 "$src/plot.py"
```

The report can also be regenerated from the receipt directory alone.
The build checks freeze.sha256 before specializing and rechecks the
packaged files in a temporary Slurm directory. Each batch line records
the eleven parent fields, the exact-count choice and nine CUDA event
times in microseconds for each of B, D, Fused, Sample, Common, CommonB
and CommonD. Two warmups precede the nine rotated trials. A separate
audit poisons output and checkpoint buffers and verifies CPU state,
forecasts, actions, prefix costs, risk maxima and budgets, route counts
and packed queue membership. The full controls also verify the entire
250-step trace and output row. Rollback compares the suffix and state
against Fixed16, excluding the forecast already paid at sample 16.

Timing includes the guard launches, resets of vote and queue counters,
probe, lookup, handoff and downstream work. Fixture upload, state
restore, record initialization, verification and readback are outside
the event interval. Throughput divides 65,536 decisions by the mean of
per-batch medians. Ramps include ages -3 through 0 of noninitial
gradual phases. Selection regret uses the paired median of the chosen
fixed arm minus the smaller fixed median. Total regret replaces the
chosen fixed time with online elapsed time. The forced comparison
scores both choices on the CommonB and CommonD timing pair.

## Global memory model

report.py counts nominal PTX load/store widths with observed eligible
lanes, sampled votes, active warps and verified paths. The model counts
one read and one write for atomic adds. It includes guards, resets,
state, flags, observations, traces, output, queue, checkpoints and
H16K1 scenario reads. The first 16 samples have maximum absolute
value 1086 in the frozen fresh fixture, below the restore threshold
2048 with robust mode disabled. Restore reads are therefore absent.
Each saved visit replaces 32 observation bytes and 128 forecast bytes
with 240 checkpoint read bytes. The producer separately writes 240
bytes per saved lane. Physical DRAM bytes can differ due to compiler
optimization, coalescing and cache behavior. No hardware counter
data is inferred from these counts.
