# W32 poll census and ablations

Use the [entry build](../README.md) as entry_build, the indirect
material build as material, x as this directory and bridge as remote.sh.
Use the original W0 remote job directories in panel order and a fresh
child of the entry receipt for out. From a clean scratch directory
with absolute paths run

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$entry_build" "$material")
cp clean/{sources.sha,assembly.txt,census.sha} "$out/"
for name in TimedPublish TimedW; do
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

Run the last two commands for offline analysis. The native Sounio host
uses the previous worker ABI except for a final buffer argument on the
two diagnostic kernels. Timings and controls retain the frozen probe.
Mode 5 runs the diagnostic graph separately with one trailing cursor
marker. The cursor advances after the join. Each batch stores two
publisher timestamps and one packed result per lane. A lane that sees
B exits and one that sees D skips later polls. A pending result at 16
has no observation time. Only prior D executes StartD past its guard.

After the chain fence the host checks codes against the oracle and
aggregates on CPU. Each poll row contains group index, final route,
publisher span, earliest and latest confirmed lane offsets relative to
the pre-release stamp, five warp counts, five lane counts, four sums
of earliest lane offsets per warp by poll, mixed warp count and total
warp polling rounds. Times are ns. Counts follow entry, 4, 8, 16 and
unconfirmed. Warp counts use first confirmation, rounds use last
active lane. Entry contributes one acquire per warp. Subsequent
polls contribute one per remaining lane each. The lane acquire total
is a logical PTX count, independent of coalescing and replay.

Stage tags 0 through 3 are N A I R. Tag 4 is diagnostic. In contrasts.csv
X_Y means time saved or rate gained by X over Y. Rows labeled cost
instead use positive time for a penalty. Entry first is I minus N,
extra after entry is A minus I, extra first is R minus N and entry
after extra is A minus R. Interaction is A minus I minus R plus N.
