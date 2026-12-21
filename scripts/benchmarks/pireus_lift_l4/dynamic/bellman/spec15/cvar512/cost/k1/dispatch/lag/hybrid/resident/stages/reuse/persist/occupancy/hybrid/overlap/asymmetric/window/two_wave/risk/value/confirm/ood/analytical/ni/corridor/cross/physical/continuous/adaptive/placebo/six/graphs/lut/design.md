# GP2 probe factorial on L4

Freeze before submission. Four graph arms keep the previous Probe-first
order with probe priority −2 and zero for other nodes. Measure original,
LUT only, warp only and both. Add direct Flow (priority 0) for the B → B
cost baseline and direct priority −5 as the historical throughput control.
Reuse the original worker binaries, schedules and previous Value-only
candidate rule. Generate 320 panels starting at 1160 with offset 983040
and new partition, lane and rotation seeds. No training.

Before timing require CPU agreement over the 645 vote and hit cells
and GPU agreement on all 33^4 ordered count tuples including the four
individual counts, total, hits and route. The synthetic test generates
prefix masks for each count. The real audits cover natural lane layouts.
The LUT uses the first minimum in the frozen 38-point policy at 65536
lanes and zero band. The warp treatment replaces per-voter atomics
with ballot and popcount, writes one global count per warp for audit
and reduces four shared counts at the leader.

Use two warmups, twelve timed rotations of the shuffled six-arm order,
independent prefix audits, natural and forced 250-step controls, and
three diagnostic replays per D event. Average per-batch medians.
Target diagnostic pre-release at most 41 us relative to earliest active
worker CTA, 464 cancellations in every diagnostic D replay and upper
paired 95% endpoint below 5 us extra versus Flow on B → B. Report also
the upper publication endpoint and conditional throughput (65536 divided
by mean us). Compare with GP2 and direct −5 in the same job. Use paired
sequence bootstrap within six families, 32 draws each, default_rng(48722),
20000 draws and marginal percentile intervals. For each factorial metric
average the two simple effects per factor. Interaction is both minus
LUT minus warp plus original. Keep primary and diagnostic timing separate.
