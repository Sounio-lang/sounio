# W32-J on the five frozen W0 panels

Compare N (sample 16), A (W32-A), I (warp entry and conditional
per-lane final read) and J (I with a warp-wide final read). Keep
the frozen publisher, I and A cubins, fused B and all graph geometry.
Primary estimates are J versus I and A on steady D and transitions,
residual steady D cost relative to N, transition gain retained relative
to I, and throughput. No equivalence margin was specified.

Rotate capture by sequence plus panel, execute offsets 0 1 3 2
rotated by floor(sequence/4) plus panel, reverse every second pass.
Average two event passes for graph latency excluding map copy and
two separate plain chain passes for wall throughput. Pool per batch.
Use pointwise paired percentile intervals over 50,000 bootstrap draws
(seed 56800), sampling five job-panel pairs then sequences within
six families independently per copy. Require prefix audit and 250-step
rollback checks under natural and forced routes in every arm.
