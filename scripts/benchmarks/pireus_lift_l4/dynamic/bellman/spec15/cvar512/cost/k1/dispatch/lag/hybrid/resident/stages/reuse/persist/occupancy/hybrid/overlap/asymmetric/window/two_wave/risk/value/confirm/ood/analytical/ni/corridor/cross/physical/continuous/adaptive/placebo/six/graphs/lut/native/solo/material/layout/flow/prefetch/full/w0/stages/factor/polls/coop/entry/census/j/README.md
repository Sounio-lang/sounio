# W32-J final poll on L4

Use the [census build](../README.md) as census_build and the
[factor build](../../../../../README.md) as factor_build. Set x to
this directory, bridge to remote.sh, original to the five W0 job
directories in panel order and out to a fresh child of the census
receipt. From an empty scratch directory with absolute paths run

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$census_build" "$factor_build")
cp clean/{sources.sha,assembly.txt,finalj.sha} "$out/"
for name in Final16 Final250; do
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

For offline analysis use the last two commands in the receipt.
The host patch starts with the four-arm factor harness. Each arm
uses Fast for initial and retry B. N uses frozen IndirectStartD,
A uses CoopW, I uses Initial and J uses Final. The original publisher
and graph topology stay fixed. A separate event-free pair measures
wall throughput including map copy, reset, graph and sequence fence.

J copies I's entry election, acquire and shuffle to the last read.
Only the route code is shared. Lane zero observes the release and
the other lanes use the broadcast for control flow. The prior guard
is uniform. The launch has 65,536 chains in full blocks of 32.
Entry uniformly exits, confirms D or leaves the warp pending.
There are no intermediate polls. The first per-lane queue exit
comes after sample 16's check. These properties are required for
the full-mask shuffle and the use of lane zero as source.

In contrasts.csv X_Y is time saved by X or throughput gained by X
relative to Y. DD_recovered_pct is 100 × (Y − J)/(Y − N) on steady
D latency. DB_retained_pct is 100 × (N − J)/(N − Y) on transition
latency. The report recomputes both ratios per paired draw.
