# Paired width replay on the 52355 panel

For receipt-only analysis, run the last command below inside the counter
receipt. Python assertions must be enabled. The script checks the parent
record metadata, CPU oracle, kernel hashes, all measurement cells,
sequence lengths, balanced order and audit markers.

Start a fresh run in an empty build directory on Linux x86-64 with the
pinned Madaros. Set x to this script directory, staged to the absolute
path of a retained [52355 build](../README.md) on the L4 worker and
parent to its local full receipt. Use a new output directory adjacent to
the counter receipt. The staging directory must contain the files named
in the parent frozen.sha and data.sha manifests.

```bash
bash "$x/build.sh"
bash "$x/submit.sh" "$staged" "$parent"
# After successful Slurm completion
bash "$x/collect.sh"
cp jobid accounting.txt counter.sha logs.sha job.*gz "$out/"
cd "$out"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

The patch applies to benchmarks/gpu/gp2_full_l4.sio. Each arm starts
from an independent zeroed history and the same immutable state bank
and ID maps. No physical lane output feeds the next snapshot. The
six-field history is recomputed and checked per tick for all three
arms. All graphs perform the same extra four-byte device copy. Its
source is the fixed 0, fixed 232 or natural width. That override only
affects the current dispatch record. The persistent worker ignores
the width when the prior route is D. The retry uses a separate control
view and its original width behavior. The initial tick defaults to B.

Audits poison the output and verify every batch. The warmup verifies
each batch and timed chains verify the endpoint after the fence.
Each sequence runs all six arm permutations in uninstrumented rounds
0 to 5 and repeats them with CUDA events around the graph in rounds
6 to 11. All arms include prediction even when overriding the width.
