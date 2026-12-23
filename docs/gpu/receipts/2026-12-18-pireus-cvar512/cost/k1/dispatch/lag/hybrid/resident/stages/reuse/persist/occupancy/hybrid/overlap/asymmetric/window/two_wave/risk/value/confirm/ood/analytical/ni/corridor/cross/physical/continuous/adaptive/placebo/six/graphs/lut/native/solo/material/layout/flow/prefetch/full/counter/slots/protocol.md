# RP graph crossover on the 52355 panel

Use all 192 original sequences and 22,016 immutable ID maps. In one
allocation, retain the same three instantiated graphs within each mode.
Slots are indexed by creation order and retain their own history
addresses. Rebind only the width copy using the CUDA Driver API.
Rebinding, graph upload, input staging and audits are outside timing.
The repeated width copy, actual prediction even on controls, history
reset, map copy, replay and chain fence are charged.

Use twelve rounds each for uninstrumented chain timing and CUDA event
profiling. Six mixed rounds cover all action-to-slot bijections. Each
slot sees each policy twice and runs twice in each launch position.
Each policy runs twice in each position. Alternate with three W0-only
and three W232-only rounds. In each uniform condition every slot runs
once in each position. Rotate the phase by sequence. Exclude warmups.

Primary comparison: median of six uninstrumented chain times per
sequence and action in mixed rounds, then pooled throughput. Also give
mean-time and within-slot checks. Use paired two-sided 95% percentile
intervals from 50,000 whole-sequence draws within six families (seed
52416). Intervals describe one allocation and are marginal.

Primary negative control: average per-batch CUDA graph duration on all
10,761 prior-D events, contrasting physical slots 1 minus 0 at each
identical width. Compare with the historical -2.653549 microseconds
and with the mixed-round contrasts of slot 1 minus 0 averaging actions,
and W232 minus W0 averaging slots. Report matched Value minus W0,
the B to D cost and action-by-slot diagnostics. Keep history and
physical instance together, so the slot factor includes history
address effects. Never interpret a cross-job difference alone as causal.
