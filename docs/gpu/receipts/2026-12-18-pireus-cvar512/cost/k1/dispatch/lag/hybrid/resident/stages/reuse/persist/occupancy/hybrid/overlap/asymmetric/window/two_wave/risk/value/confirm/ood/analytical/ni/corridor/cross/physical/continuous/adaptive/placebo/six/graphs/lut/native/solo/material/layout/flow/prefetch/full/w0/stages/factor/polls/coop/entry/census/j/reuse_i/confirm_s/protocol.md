# Frozen S versus I on five prospective L4 panels

Require all three strict gates for S. The paired 95% lower limit
for 100 times (wall rate S / wall rate I − 1) must exceed zero.
The lower limit for D → D graph µs saved (I − S) must exceed 0.5.
The upper limit for D → B graph µs added (S − I) must be below 2.
Require CPU/PTX parity on defined fields and 250-step rollback under
natural and both forced routes. No tuning, replacement or interim selection.

Use the I and S cubins from b027a29e6d in the same six-node graph.
Use panels 1500 through 1819 with offset 1026048 + 4096 c, partition
475253000 + c, lane 625253000 + 1024 c + sequence and order
34926107 + 1024 c + sequence. Keep the shared reference controls,
192 templates and 22016 batches per job.

Recapture four slots per layout per sequence in slot order. Rotate
ISSI, SIIS, IIII, SSSS by sequence and cohort using offsets 0,1,3,2.
After warmup, time one event pass and one plain pass in reverse slot
directions, swapping directions by group of four sequences and panel.
Average time over the four mixed-layout observations per arm per batch
or sequence. Use pooled decisions divided by pooled plain wall time.
Exclude map from graph latency and include map, reset, dispatch and
fence in wall time. Use outer versus inner slots in IIII and SSSS to
diagnose slot bias. Do not adjust primary estimates using controls.

Use 50000 paired percentile bootstrap draws (seed 59273) over five
job-panel pairs and sequences within six families independently for
each drawn panel. Keep all layouts, routes and slots together per
sequence. Report both mixed layouts separately as diagnostics.
