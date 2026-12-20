# Prospective Distance versus Value-W232 replay

[Design and decision rule](design.md) · [Parent benchmark](../README.md)

## Reproduction

Start in a separate build directory produced by the parent reconstruction.
Set `p` to this source directory, `receipt` to the parent analytical receipt
and `NVIDIA` to the same toolchain. This requires GNU patch, g++, Python,
NumPy, the Slurm live client and access to the L4 node.

```bash
set -eo pipefail
bash "$p/build.sh" "$receipt"
bash "$p/panels.sh" >generation.log 2>&1
sha256sum -c "$receipt/ni/tested.sha"
bash "$p/submit.sh"
slurm-live sacct -X -j "$(cat jobid)" -o state,elapsed,exitcode
```

After completion, retrieve the output and check its digest against the
worker copy. The new timing log belongs in a separate receipt.

```bash
bash "$p/remote.sh" cat "$(cat remote_dir)/ni.log" >ni.log
bash "$p/remote.sh" sha256sum "$(cat remote_dir)/ni.log"
sha256sum ni.log
```

To audit the recorded run, change into the checked-out ni receipt.
The report reads the original model, policy and manifests one level up.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
```

The host patch keeps the previous arm index for B and uses the four
slots in order Value-W232, B, Distance, D. Each batch logs eight CUDA
event times in microseconds per slot. Prediction, probe synchronization
and correction are timed. Setup, input restoration and separate audits
are excluded. Both policies advance once per batch after the timed
replays. B and D supply a common per-batch oracle, so the paired ramp
excess equals the mean paired latency difference on ramp batches.

Schedule ids 0 through 191 map to the original 48 templates modulo 48.
Only the template repeats. Lane order, timing order and fixture pools
change. Bootstrap draws preserve the six families and pair all arms
within each selected sequence. Templates have unequal durations, so
mean costs weight batches equally. The abrupt-only family contributes
to throughput and has no ramp observations.
