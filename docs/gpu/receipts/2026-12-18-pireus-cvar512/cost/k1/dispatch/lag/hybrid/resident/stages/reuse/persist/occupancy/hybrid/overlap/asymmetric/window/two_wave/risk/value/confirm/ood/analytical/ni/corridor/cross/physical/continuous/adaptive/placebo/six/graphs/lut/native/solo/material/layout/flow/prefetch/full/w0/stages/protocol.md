# W0 stage timing on the five frozen L4 panels

Match every batch of the natural schedule to always-B and always-D
using the frozen lane maps and snapshots. Force the entire sequence,
including history, resetting the prior to B on each sequence start.
Group all three by the natural transition, with starts separate.

Each policy gets an original graph and a graph with ten globaltimer
markers. Warm up, then profile two passes in opposite orders with
CUDA events around map and graph. Finally time a whole chain without
per-batch events. Compare the original graphs for total effects.
Measure probe in parallel, never add its entire duration to the work
stream. Compare Retry B against its guarded call in forced B and
against the forced-B first persistent call on natural D to B inputs.
Compare the latter with the total D to B excess over forced B.

Average the two measurements per batch. Report paired percentile
intervals with 50000 draws (seed 54536), resampling five job-panel
pairs then sequences within each of six families independently for
each copy, retaining all policies and graph variants. Weight by batch
count within transition. Intervals are pointwise on one L4.
