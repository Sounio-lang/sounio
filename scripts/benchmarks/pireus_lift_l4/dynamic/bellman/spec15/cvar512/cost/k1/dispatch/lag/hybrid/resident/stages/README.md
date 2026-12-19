# GPU4 stage accounting

Keep job 43187's 1,872 paired batches and two 250-sample rollback
cohorts. Fix n=65536. Use B and D as unguarded references and compare
these four variants in the same job:

* GPU4 with separate four-warp sentinel and lookup.
* Precomputed with the identical S4 path supplied in VRAM before timing.
  This is an ablation, without live selection.
* Fused with four warps in one CTA, one block barrier and a leader
  applying the frozen lookup. Same probe positions and signed decisions.
* CUDA Graph replay of the original unfused GPU4 sequence, captured
  once per window length. Charge each replay, separate instantiation.

Use a single explicit stream, two warmups and nine uninstrumented
CUDA event timings per batch and arm with rotating order. On separate
replays record stage boundaries using GPU event timestamps (external
event nodes for the captured graph). Include resets, sample, lookup,
guarded direct execution, queue selection and gather. Report the fused
kernel as one stage. Measure B and D stage boundaries as well. Compare
the chosen fixed arm to isolate incremental execution cost. Report
instrumentation discrepancy rather than assigning it to a kernel.
The historical 47.15 us belongs to the parent run. Re-estimate the
residual here. Exclude snapshot restore, data preparation, graph build
and readback from replay timings. No intermediate host route decisions.

## Reproduction

From the [GPU4 build directory](../README.md) keep the source PTX, CPU
headers and the artifacts in freeze.sha256. Set NVIDIA to the toolkit root
and p to the absolute directory of this file. Set prior to the directory
of the job 43187 receipt. The analysis also runs directly in a clean copy
of the receipts with the same relative paths and no prior argument.

```bash
set -eo pipefail
bash "$p/run.sh"
python3 "$p/report.py" "$prior"
bash "$p/clock-run.sh"
python3 "$p/clock-report.py"
python3 "$p/plot.py"
```

The four-warp sentinel normally launches four single-warp CTAs. Fused
maps them to four logical warps in one 128-thread block, preserving the
stratum index and per-warp vote. All threads reach the barrier after
writing the counts. Thread zero runs the same integer lookup. One
captured graph per length replays the original separate operations.
A second graph with external event nodes profiles that sequence. Capture
and instantiation are measured together on the host. Warmups absorb
first-use costs. Each window has fixed addresses, with new input data
uploaded outside timing. The replay event excludes snapshot restore and
precomputed route staging. GPU4, Fused and Graph compute decisions live.
Precomputed is the CPU's four-warp vote on the same prefix, without any
future data or use of B/D timings.

Each batch log line records the eight parent workload fields, S4 path,
votes and active sampled warps, then nine times per arm in B, D, GPU4,
Precomputed, Fused, Graph order. The following stamp line records three
trials per arm and seven ordered event intervals per trial in microseconds.
Unused stages are zero. Consecutive event differences include scheduling,
launch and marker costs. The report retains the complete trial of median
duration. profiles.csv contains absolute stage averages. summary.csv
subtracts the chosen fixed arm in each stage, before averaging. The
reconciliation term is the clean residual minus that sum. Both the
original and instrumented paths are checked in separate audit passes.

The additional clock-only run isolates Sentinel and Route, without B/D
execution. The two builds read globaltimer at each probe lane's entry
and exit and around the leader's lookup. Probe span runs from earliest
entry to latest probe exit. Handoff includes storing the timestamps,
kernel boundary or block barrier and leader selection. Five repetitions
after one warmup alternate launch order. clocks.csv uses the complete
trial of median span for each batch and implementation. This diagnostic
does not measure graph replay. Do not add these durations to CUDA events.
