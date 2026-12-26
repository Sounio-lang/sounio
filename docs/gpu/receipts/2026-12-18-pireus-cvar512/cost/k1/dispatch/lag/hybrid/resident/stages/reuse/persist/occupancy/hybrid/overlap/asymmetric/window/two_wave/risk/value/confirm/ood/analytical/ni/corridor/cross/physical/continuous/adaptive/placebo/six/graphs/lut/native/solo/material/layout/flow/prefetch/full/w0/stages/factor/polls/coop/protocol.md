# Cooperative StartD entry on the five frozen W0 panels

Reuse C (16 only), E (entry and 16), G (adaptive) and the fused B worker.
Change only the entry acquire of G to one per warp at 32 threads (W)
and 64 threads (X), or one per block at 64 threads (T). Contrast W with
G for warp sharing, X with W for geometry and T with X for block sharing.
Measure residual steady D cost and transition gain relative to C using
the concurrent G baseline. Compare all candidates against E and G.
No equivalence margin was specified.

Capture rotates by (sequence + panel) modulo 6. Execute offsets
0 1 5 2 4 3 from (floor(sequence / 6) + panel) modulo 6 and reverse
each second pass. Average two graph profiles excluding map and two
separate plain chains for wall rate per arm. Pool by batch count.
Use 50,000 paired bootstrap draws with seed 55574, resampling five
job-panel pairs then sequences independently within each of six
families per copy. Pointwise percentile 95% intervals. Require full
validation including forced and natural 250-step checks in every arm.
