# W0 two-wave dispatch on L4

Use the [J build](../README.md) as j_build and the indirect material
build as material. Set x to this directory, bridge to remote.sh, out to
a new child of the J receipt and original to the five original W0 Slurm
paths in panel order. From an empty scratch directory with absolute
paths run

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$j_build" "$material" && python3 "$x/check.py")
cp clean/{sources.sha,assembly.txt,waves.sha} "$out/"
for name in Tail672_16 Merged16; do
    "$NVIDIA/bin/nvdisasm" -c "clean/$name.cubin" 2>"$out/$name.stderr" |
        gzip -cn >"$out/$name.sass.gz"
done
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

Use the last two commands alone for offline analysis. The host uses
eight slots for N, I, L232, L464, L580, K672, L696 and M672 in that
order. The first two are full grids. For the other six, the number is
a hard cap on speculative blocks launched before the probe event join.
It does not specify instantaneous residency. Each block owns 32 chains.

The speculative launch uses frozen StartD with its sample 16 check.
K and L append a suffix kernel after the join, before retries. It
runs the RetryD body on the remaining indices only on D to D. On
B to D, frozen RetryD handles the whole grid. M folds both paths
into a full-grid RetryD after the join. On D to D it skips the first
672 blocks. In both implementations current B skips the suffix.
The static graphs still dispatch their guarded nodes. Only the
arithmetic is conditional. No host decision is needed.

The host checks node counts, priorities, audit outputs and timed
chain endpoints. check.py checks generated guard placement and
models index ownership on all routes for both lengths. It complements
the on-device checks. In contrasts.csv X_Y denotes microseconds saved
or rate gained by X relative to Y. Relative transition savings use
100 × (N − X)/(N − I) on D to B, and steady D recovery uses
100 × (I − X)/(I − N). The latter is reported only if I costs more
than N in every bootstrap draw.
