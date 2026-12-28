# Prospective S confirmation with physical slot controls

Start with the [entry reuse build](../README.md). Set x to this directory,
j to the J build, parent to the entry reuse receipt, ref to the original
W0 receipt and out to a new directory under parent. Use the same NVIDIA,
bridge and lut paths as the parent. From an empty scratch root with a
copy of the parent build directory named build, run

```bash
set -euo pipefail
mkdir "$out"
(cd build && bash "$x/build.sh" "$j" "$parent")
cp build/{sources.sha,confirm.sha,frozen.sha} "$out/"
cp build/{spec.cpp,features.inc,*.hpp} .
bash "$x/generate.sh" "$lut" 2>gen.log
sha256sum -c "$parent/generation.sha"
for c in {0..4}; do
    bash "$x/panel.sh" "$c" "$ref/.." "$parent"
    mkdir "$out/$c"
    cp "$c"/{panel.sha,data.sha,seeds.csv} "$out/$c/"
    for f in groups oracle.log; do gzip -cn "$c/$f" >"$out/$c/$f.gz"; done
    bash "$x/submit.sh" "$c" "$bridge"
done
bash "$x/../../collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

The original run pipelined generation and submission, starting collection
concurrently to retain Slurm records. The last two commands reproduce the
analysis offline in the committed receipt with its ancestor inventories.
The host binary embeds its build path. The GPU modules are reused verbatim.

The four capture indices are physical graph slots in the benchmark.
Each sequence reuses the same lane map across all four layouts. Time rows
hold sequence, batches, pass, arm (0 I, 1 S), layout (0 ISSI, 1 SIIS,
2 IIII, 3 SSSS), capture index, GPU ns and host ns. Stage rows belong to
the preceding time row. Graph time is the last interval between events.
Only pass 0 uses events. Pass 1 supplies wall time. Both arms run the
separate audit under ISSI, including forced rollback checks. Timed layouts
also check sequence endpoints outside timing.

The primary contrast compares S against I in mixed layouts. In identical
layouts the candidate is the inner pair of slots and the reference is
the outer pair. In both cases positive gain_pct means faster throughput,
positive DD_saved_us means lower latency, and positive DB_added_us means
higher latency. The bootstrap applies strict gates before display rounding.
