# Probe scheduling and CUDA Graph replay on a fresh L4 cohort

Freeze before submission. Reuse the exact job 48111 workers, timing
cubins, 192 schedules, previous Value-only filter, CPU reference and
full natural and forced controls. Generate panels 1160 through 1479
with offset 917504 and new partition, lane and rotation seeds.
No training. Cross probe priority 0 to -5, original versus Probe-first,
and direct versus cached CUDA Graph execution. Arm index is the absolute
priority plus 6 for early and 12 for graph. Direct original 0 is Flow.
Direct original -5 is the throughput reference. All arms launch 464 CTAs.

The prior launch already submits Publish before clearing the two work
queues. Probe-first moves the width/score copy after the fork. The prior
route is B from zero initialization, so the copy skips the four bytes
read by the probe. Graphs capture the same fork and join. Explicitly
set and read back the probe priority and zero for every other kernel,
then instantiate with USE_NODE_PRIORITY. Exclude one-time capture,
instantiation and upload from steady-state events. Measure setup on the
host through upload submission, without charging upload completion.

Primary criteria on all selected batches, per arm:
* Mean of per-batch median probe publication times at most 41 us relative
  to earliest active worker CTA in separate B to D timing replays.
* All 464 CTAs cancelled in every B to D diagnostic replay.
* Upper endpoint of paired 95% interval for additional B to B latency
  versus Flow strictly below 5 us.
Also report the publication upper endpoint, throughput versus Priority
-5 and the joint screen with a positive paired throughput difference.
These are marginal intervals for a sweep, not simultaneous certification.

Two warmups, eight timed rotations of a shuffled 24-arm alternating
order per batch. Use per-batch median and 65536 divided by mean us for
M decisions/s. Three separate diagnostic replays on D outcomes.
Pair by sequence, draw 32 IDs in each of six families, 20000 bootstrap
replicates with default_rng(48111), percentile intervals. Check all
24 arms on uninstrumented prefix replays and 250-step controls.
