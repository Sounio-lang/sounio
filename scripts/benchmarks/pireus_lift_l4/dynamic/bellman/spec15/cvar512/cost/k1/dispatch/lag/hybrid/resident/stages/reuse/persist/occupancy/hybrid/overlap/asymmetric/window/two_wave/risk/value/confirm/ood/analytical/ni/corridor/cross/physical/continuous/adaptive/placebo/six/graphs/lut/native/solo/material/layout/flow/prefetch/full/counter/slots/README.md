# Physical CUDA Graph crossover

For analysis alone run the final command from the committed slots
receipt with NumPy available. Build in an empty directory with the
pinned x86-64 Madaros. Set x to this script directory, staged to the
absolute path on the L4 node containing the complete 52355 fixture
(or its 52416 symlinks), parent to the full receipt containing frozen.sha
and data.sha, and out to a fresh sibling of the slots receipt.

```bash
bash "$x/build.sh"
bash "$x/submit.sh" "$staged" "$parent"
# After successful Slurm completion
bash "$x/collect.sh"
cp jobid accounting.txt slots.sha logs.sha job.*gz "$out/"
cd "$out"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

The build applies the [counterfactual patch](../README.md) and then
slots.patch. A slot is a physical graph exec plus its fixed 24-byte
history address, indexed in creation order. The three graphs persist
throughout the timed mode. Keep the original graph objects alive to
identify the width copy by destination, width and original source.
Every replay rebinds srcDevice on that same node via
cuGraphExecMemcpyNodeSetParams and uploads the updated exec before
timing. CUDA_MEMCPY3D offsets assume Linux LP64. No worker changes.

The separate audit runs three cyclic assignments and two identical-action
triples per sequence, then verifies each prior route, applied width,
next policy state, CPU result and probe counts. Full controls have the
same five assignments on both cohorts and the natural and forced routes.
Measured replay includes one warmup per slot, twelve uninstrumented
rounds and twelve profiled rounds per sequence. The checker validates
the emitted schedule, both blocks and all per-batch event cells. The
profiled graph interval excludes map copy and timing setup. The wall
interval includes map copy, prediction, history reset and final fence.
Controls retain prediction costs even when applying fixed widths.
Run plot.py in the receipt directory with Matplotlib to rebuild the figure.
