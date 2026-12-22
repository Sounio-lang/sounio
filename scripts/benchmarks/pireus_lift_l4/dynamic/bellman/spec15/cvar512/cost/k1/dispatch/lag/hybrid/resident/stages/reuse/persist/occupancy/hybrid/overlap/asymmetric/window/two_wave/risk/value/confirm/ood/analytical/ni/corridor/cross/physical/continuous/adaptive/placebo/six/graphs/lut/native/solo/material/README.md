# GP2 input preparation on L4

Use an empty directory and the same NVIDIA toolkit as the [resident
experiment](../README.md). Set x to this directory. The four build
inputs are the resident build (49840), directory with the frozen D
worker PTX, directory with Flow PTX and directory with NativePublish
PTX. Run the following from that empty directory.

```bash
bash "$x/build.sh" "$resident" "$dworkers" "$flow" "$warp"
bash "$x/submit.sh"
# After both jobs complete
bash "$x/collect.sh"
```

All nine unmodified kernels must assemble to the previous cubins.
The Sounio entry is benchmarks/gpu/gp2_material_l4.sio. It retains
all four graph handles, including a second graph for slot 1 of the
double buffer. A and B share the graph for slot 0. A fills its slot
on the work stream. B prepares the next slot on a second stream,
joining at ready events and waiting for a consumed event before reuse.
Each batch starts from the same frozen lane map in every arm.

C and D copy the current ID vector into a stable device buffer so
the same graph can replay. State and probe loads use the immutable
bank. In C, each admitted Flow lane and each D retry lane copies its
samples into the original transposed layout inside the consumer.
FinishD reuses that layout. In D all consumers follow the bank directly.
Both paths retain separate state destinations. All variants share the
same allocation pool. Staging byte savings do not imply a smaller
allocated footprint in this experiment.

The driver runs 250-step natural and forced controls, full prefix
audits, a chained warmup with per-batch audits, one diagnostic replay
with four events per batch, then twelve timed rotations per sequence.
Timed rotations check the last output after the fence. The order
rotates a balanced four-treatment square three times. Stage events
measure preparation and the complete GP2 replay. Fused work is inside
the latter. Diagnostic and timed runs are distinct.

The counter executable adds one atomic per admitted Flow CTA to
control word 11. GP2 resets it before each launch. It rechecks the
same CPU oracle. The count includes lanes that later cancel.
Logical bytes are counted only for explicit packing and map copies.
No claim is made about L2 hits, DRAM transactions, spills, consumption
loads, audit traffic or output traffic.

Copy job.log.gz, count.log.gz, sensors.gz, extra.sha and count.sha to
a child of the previous receipt. Run report.py there to reproduce the
paired whole-sequence bootstrap and per-batch stage summaries.
