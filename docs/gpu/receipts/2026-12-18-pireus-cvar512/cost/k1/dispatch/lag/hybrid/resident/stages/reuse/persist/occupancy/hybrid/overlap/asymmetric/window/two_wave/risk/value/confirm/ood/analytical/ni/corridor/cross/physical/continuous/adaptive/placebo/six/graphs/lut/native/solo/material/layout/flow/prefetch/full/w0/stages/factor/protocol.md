# Prospective 2 by 2 W0 comparison on one L4

Use all five frozen W0 panels. A is native, B adds StartD B-route
checks at entry and after 4 and 8 samples, C fuses persistent admission
with tile assignment for both initial and retry B, D combines them.
Keep the late guards, W0 policy, launch shapes and 128-register B limit.
Use the same transformations in the 250-step controls.

Recapture per sequence rotating the four capture indices by seq modulo
four. Rotate execution independently by floor(seq/4) modulo four,
using 0 1 3 2 and reverse. Warm all graphs on all inputs. Average two
event-profiled passes for B-to-B and D-to-B (graph time excluding map).
Report B-to-D and D-to-D too. Use two reversed, uninstrumented passes
for overall wall throughput including maps, reset, correction and fence.
No setup or validation in timing.

Pool time per batch. Report paired changes vs A, factorial main effects
averaging the two simple effects and interaction D-C-B+A. Positive
latency savings or throughput gains favor a change. For the interaction
use the same sign convention. Use 50000 paired hierarchical bootstrap
draws (seed 55291), resampling five job-panel pairs and then sequences
within six families independently per copy. All variants stay together.
Report pointwise percentile 95% intervals. No selection by timings.
