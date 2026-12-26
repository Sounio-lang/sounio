# Cooperative StartD on L4

Use the [poll experiment](../README.md) build as polls_build, x as
this script directory, bridge as remote.sh and original as the same
five W0 remote input paths in order. Choose out as a new child of the
poll receipt. Use absolute paths from an empty scratch directory.

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$polls_build")
cp clean/{sources.sha,assembly.txt,coop.sha} "$out/"
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

For offline analysis run the last two commands in the receipt. The
report checks all six arms in order C E G W X T. The launch width
changes only for StartD in X and T. Every launch covers 65,536 chains.
The prior-route guard is uniform and all cooperative reads precede
per-chain exits. Only the route code is shared. If it is pending,
each thread follows G's normal polling at 4, 8 and 16. A confirmed D
suppresses further reads and B exits. The same rules apply to the
250-step controls.

W and X broadcast the elected lane's first acquire using shfl.sync.
T shares thread zero's acquire with both warps via a shared word and
bar.sync. Comparing T with X holds the block width fixed. Comparing
X with W measures the effect of doubling threads per block under
warp sharing. Comparing W with G holds the original geometry fixed.

In contrasts.csv X_Y denotes time saved by X versus Y or throughput
gained by X over Y. DB_retained_pct is 100 × (C − candidate)/(C − G)
on transition latency. DD_recovered_pct is 100 × (G − candidate)/(G − C)
on steady D latency. Ratios are recomputed per paired bootstrap draw.
