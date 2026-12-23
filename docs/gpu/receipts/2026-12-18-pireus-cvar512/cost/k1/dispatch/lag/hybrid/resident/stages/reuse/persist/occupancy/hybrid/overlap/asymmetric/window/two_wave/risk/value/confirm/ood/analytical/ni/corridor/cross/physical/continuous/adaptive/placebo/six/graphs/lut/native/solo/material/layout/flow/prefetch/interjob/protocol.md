# Frozen RP confirmation protocol

Use the five new L4 allocations (51466–51470), each with a fresh process,
CUDA context and uploads. Preserve the complete 51082 executable, data,
other arms and balanced schedule. Only arm zero (the frozen RP cubin)
enters inference. No historical timings, exclusions for speed or reselection.
Require the original audit gates, 1,935 batches, 16 rounds per populated
sequence, and telemetry for every job.

Primary outcome is wall M decisions/s including map copy, dispatch and
per-chain fence. Within each job take the median of the 16 chain times by
sequence. Pool decisions divided by total time, weighting jobs equally.
Use a two-level paired bootstrap with 50,000 draws (seed 51466). Sample
five jobs with replacement. Sample whole sequences with replacement within
each of six families (32 each including empty sequences), sharing the draw
across the sampled jobs because the same panel is repeated. Report the
2.5th and 97.5th percentiles. Pass only if the unrounded lower endpoint
exceeds 70. Report GPU event throughput separately, and job-only and
sequence-only bootstrap intervals as sensitivity checks. Summarize telemetry
over each complete invocation, including controls and the other arms.
