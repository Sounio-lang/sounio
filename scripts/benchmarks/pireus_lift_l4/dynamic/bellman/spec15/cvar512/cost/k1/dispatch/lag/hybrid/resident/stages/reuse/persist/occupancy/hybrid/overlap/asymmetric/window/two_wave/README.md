# Two-wave speculation on NVIDIA L4

Apply waves.patch to the [parent harness](../window.cpp) in a separate
build directory. Keep the existing sm_89 Wave and Resume cubins from
the [asymmetric dispatch benchmark](../../README.md). The first grid
uses W = 32, 58, 116, 232 or 464 blocks of 64 threads. W58 reproduces
Limited. Only the grid dimension varies. On a B hint each CTA claims
one tile and exits. The observation-16 cancellation check remains live.
The probe reads an independent snapshot on another stream. After joining
the probe, Resume launches 464 CTAs, starting at W for B hits and zero
for missed B. On confirmed D, Resume exits without taking a tile and
the D path uses the original snapshot. Lagged keeps the persistent
first grid instead. All arms confirm the same current S4 decision.

On a separate poisoned-buffer audit, copy the queue cursor to reserved
control word 10 between waves. It must be W for a B hint or zero for D.
Confirmed B ends at 1,488 (1,024 data tiles plus 464 terminal tickets).
Confirmed D must leave the cursor unchanged. Check every B tile's
metadata or the D eligibility queue as well as the CPU state and trace.
A waves line records W, hint, decision, intermediate and final cursor,
then a 250-step control flag. The batch format matches the parent with
timing order W32, standalone B, Serial, W464, standalone D, W58, Lagged,
W116, W232. Nine times per arm follow two warmups.

## Replay

Set p to this source directory and export NVIDIA with include/cuda.h.
Use a separate directory containing the inputs in base.sha from the
parent build, including the earlier windowpanel. The setup requires
GNU patch, g++, Python, slurm-live and the cluster L4. The benchmark
runs generated PTX via the C++ CUDA Driver harness.

```bash
set -eo pipefail
bash "$p/freeze.sh"
bash "$p/panels.sh" 2>&1 | tee panels.log
bash "$p/run.sh"
python3 "$p/report.py"
python3 "$p/plot.py"
```

The last two commands also work in the receipt directory. Throughput
divides total decisions by summed per-batch medians. Event timing covers
the probe, history, launch, join and corrections. It excludes initial
state restore, setup, cursor instrumentation and host readback.
BD and BB include startup hints for comparison with prior receipts.
The corresponding _real groups exclude twelve initial hints. Ramps
span ages −3 through 0 in six gradual transitions at each dwell.
Selection regret subtracts the faster of standalone B and D from
the selected standalone time. Total regret uses actual online time.
