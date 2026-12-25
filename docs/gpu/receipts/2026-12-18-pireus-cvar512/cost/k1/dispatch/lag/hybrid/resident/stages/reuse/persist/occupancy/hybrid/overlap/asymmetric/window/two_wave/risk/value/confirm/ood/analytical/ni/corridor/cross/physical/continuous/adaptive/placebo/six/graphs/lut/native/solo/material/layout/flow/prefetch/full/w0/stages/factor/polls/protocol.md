# StartD poll schedules on the five frozen W0 panels

All arms use the same fused persistent worker. C checks at 16, D at
entry/4/8/16, E at entry/16, F at entry/8/16. G uses D's schedule
until a load observes the final D code, then skips all remaining polls.
Retain the B code check for cancellation. Reproduce each schedule
in the long controls. Include C as the concurrent no-early-poll anchor.

Use all 192 sequences per panel with capture and execution rotations
by sequence and cohort. Reverse order within each pair of passes.
Profile graph latency excluding map with CUDA events and use separate
event-free (per batch) whole chains for wall throughput. Average two
passes of each kind, pool time per batch. No tuning on these timings.

Primary contrasts are D-to-D savings versus D, remaining D-to-D cost
relative to C, D-to-B cost versus D and savings retained versus C,
plus wall rate changes. Positive savings mean a faster candidate.
Report the fraction of the C to D transition gain retained and the
fraction of the C to D steady-D penalty recovered. Do not infer
equivalence from intervals including zero. No tolerance was specified.
Use 50,000 paired percentile bootstrap draws (seed 55447) sampling
five job-panel pairs and then sequences within six families per copy.
Keep every arm together. Intervals are pointwise on one L4.
