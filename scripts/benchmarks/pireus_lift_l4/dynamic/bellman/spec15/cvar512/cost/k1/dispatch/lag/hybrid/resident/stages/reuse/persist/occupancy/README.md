# L4 block size and register sweep

This is a specialization of the [persistent H16K1 experiment](../README.md).
Reuse the same holdout, permutations and original Fused, GateMax16,
GateSelect16 and GateGatherMax16 binaries. Build 64, 128 and 256 thread
variants with ptxas limits 96, 128, 160, 192 and 224. Scale shared
memory and in-block indexing with thread count. The input stride stays
fixed. Rebuilding the 256-thread PTX must reproduce the original text.

The original cutoff 6 cannot be reached by two or four warps. Use
floor(6 × threads / 256) or 1, 3, 6 saved warps, fixed before timing.
This tests practical configurations. Differences across block sizes
include the effects of granularity, rounding and routing. Within a
block size all five caps have identical decisions checked on the GPU.
A persistent grid launches the CUDA-reported number of resident CTAs
per SM times the number of SMs. A work counter distributes 65,536 lanes
in complete tiles. The original reference launches the one-CTA fused
probe and all three guarded kernels, including counter resets.

## Reproduce

Use a copy of the parent build directory and set NVIDIA to the toolkit
root and a to this source directory. The original four PTX files live
one level above the build directory. Set prior to the job 43310 receipt.
Use the existing sweep CPU reference and oracle headers. The baseline
script requires the reassembled cubins to match byte for byte.

```bash
set -eo pipefail
bash "$a/baseline.sh"
bash "$a/run.sh"
bash "$a/clocks.sh"
python3 "$a/report.py" "$prior"
python3 "$a/plot.py"
```

The last two commands also run from the receipt directory with the
prior argument omitted. The analysis checks the parent test hashes,
schedule, probe decisions and 256-thread packed counts. It checks
the CUDA resources against the compiler logs and matches diagnostic
traces to clean batches.

## Metrics

Each batch logs eleven fields from the parent run, three packed tile
counts and nine CUDA event times per arm, in microseconds. The order
is Fused then ascending thread count with ascending caps inside each
size. Two warmups precede timing. Rotate launch order. Use a separate
audit replay with poisoned buffers. Exclude snapshot restore, upload,
readback and verification from latency. Throughput is total lane
decisions divided by the sum of per-batch medians. The full controls
verify the CPU reference against Fixed16 after the rollback boundary,
excluding the forecast already delivered at sample 16. The forced-D
controls exercise shared exchange on every tile. These replays reuse
the same events and do not increase the number of independent cases.

resources.csv reports the actual registers and static local and shared
allocations from CUDA, plus the spill store and load byte counts emitted
by ptxas. The spill counts are compile-time statistics, not measured
DRAM bytes. Potential residency equals active CTAs per SM times threads
per CTA divided by the SM thread limit. The four reference stages
have different launch geometries, so no single potential occupancy
is reported for the Fused pipeline.

## Warp timing diagnostic

In a separate build, each warp leader stores globaltimer at entry and
exit. The first 250 scheduled batches (dwell 2, 4 and 8) are replayed
with output checks, once per configuration. For each kernel compute
sum of warp lifetimes divided by its span from earliest entry to last
exit times the device capacity of 58 × 48 warps. Aggregate by summing
numerators and denominators separately. For Fused, use all four stage
spans including early returns. Exclude gaps and resets. This describes
the fraction of warp capacity covered by instrumented lifetimes. It
includes stalls and excludes time outside the markers. It is neither
a measure of issue efficiency nor a hardware active-cycle counter.
The markers can alter scheduling. The analysis verifies that the
CUDA block residency limits are unchanged and keeps probe timings
out of the speed comparison.

The fused_B and fused_D slices in summary.csv are descriptive breakdowns
chosen after seeing interim timing differences. They group entire
batches by the original probe decision. The persistent kernels can mix
both paths within a batch. No configuration was tuned on these slices.
