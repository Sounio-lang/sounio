# GP2 W0 stage profile on NVIDIA L4

Use the [frozen W0 harness](../README.md) environment and original
Slurm job directories. From a fresh scratch directory set x to this
directory, bridge to remote.sh, out to a new sibling of the stages
receipt and original to the five W0 worker directories in panel order.

```bash
set -euo pipefail
mkdir build "$out"
(cd build && bash "$x/build.sh")
cp build/stages.sha "$out/"
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

For offline analysis run the final two commands in the receipt.
The worker uses symlinks to the original data and verifies the frozen
manifests. The six policy graphs use unmodified worker cubins. Arms
0, 1, 2 are natural, forced B and forced D. Arms 3 through 5 add ten
single-thread PTX markers to those graphs. Each sequence starts with B
as the prior. Every policy feeds its own published route into the next
batch. Audit uses the three unmarked variants and the full-length
rollback fixtures. The untimed warmup checks every batch in all six
timing graphs. Timed passes check endpoints after the chain fence.

Each stage row holds pass, group index (starts at 2), arm, four CUDA
event times bracketing the map copy and graph, then in marked arms
ten globaltimer offsets in ns and prior, route, retry code and width.
The marker buffer is reset outside the timer and downloaded after the
chain. Markers 0/1 bracket setup, 1/2 span the parallel probe through
its completion marker, 1/3 cover queue clears, 3/4 persistent B,
4/5 StartD, 5/6 the join, 6/7 Retry B, 7/8 Retry D, and 8/9 FinishD.
The event graph time minus marker span is the boundary residual.
The probe branch overlaps the work stream and its completion marker
can wait for GPU resources. Its span is not exclusive kernel time.

Time rows hold sequence ID, batch count, pass, arm, device ns and wall ns.
Passes 0 and 1 use per-batch events and run in reverse orders. Pass 2
has no per-batch events. Only the original graph on pass 2 has neither
markers nor per-batch events. Individual kernel intervals include
scheduling and marker costs. Use plain graph differences for net effects.
