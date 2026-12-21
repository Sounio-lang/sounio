# Six Flow launches on a prospective L4 panel

Freeze before submission. Keep the 47527 candidate filter, common worker,
probe and timing cubins, 192 schedule templates, 464 CTAs of 64 threads,
original forced controls and full CPU prefix checks. Generate 320 panels
1160 through 1479 with fresh offset 786432, new partition and shuffle seeds.
No refitting. Compare the following arms in order of raw arm index.

0. Flow as launched previously.
1. Placebo runs the frozen GPU tree, waits and reads four bytes, ignoring
   the answer for dispatch.
2. Event records a timing-enabled event in the worker stream after ready.
3. Sync records that event and waits for it on the host. No tree or copy.
4. Priority uses the device's highest available priority for the probe.
5. Reserved adds 12288 dynamic shared bytes per worker block, targeting
   five resident worker blocks per SM instead of eight. Keep 464 blocks.
   This limits occupancy without dedicating any physical SM.

Primary targets are mean additional latency below 5 us relative to Flow
on all B to B, and early probe publication near 41 us with all 464
cancellations in every diagnostic B to D replay. Report both the point
estimate and whether the upper paired 95% endpoint is below 5 us.
Treat 41 us as the historical reference and report the difference,
with no post hoc equivalence margin. Check the original Flow-selected
B to D subset separately. Report throughput on all eligible batches,
latency on ramps and B to D, including preparation inside the dispatch.
Report the effects of Sync versus Event and Sync versus Placebo.

Two warmups then twelve timed Williams rotations, six arms per batch.
Mean of per-batch medians, throughput 65536 divided by mean us. Resample
whole sequence IDs jointly in all arms, 32 per family for six families,
20000 draws with default_rng(47527), marginal percentile 95% intervals.
For each D case take three separate diagnostic replays per arm. Average
the per-batch median pre-release timestamp relative to the earliest
active CTA. Report the raw fraction of complete cancellations, including
runs with zero cancellations. Verify uninstrumented state and rollback
on independent audit launches. Keep diagnostic times separate.
