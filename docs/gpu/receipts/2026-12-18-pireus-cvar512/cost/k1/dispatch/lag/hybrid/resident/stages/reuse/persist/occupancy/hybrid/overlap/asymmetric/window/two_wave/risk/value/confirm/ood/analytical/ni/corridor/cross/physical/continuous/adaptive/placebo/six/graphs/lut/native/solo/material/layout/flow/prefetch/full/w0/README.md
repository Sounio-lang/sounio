# Native W0 without the Value predictor on NVIDIA L4

**85.138 M decisions/s** including host overhead, with a hierarchical
95% interval of **[84.311, 85.924]**. The lower bound clears the
prospective target by 1.311 M/s. Mean time per batch was 769.758 µs
on the host and 769.661 µs on the device after sequence aggregation.

| Job | Fresh seeds | Wall M/s | Fresh rollbacks | Median MHz | Median W | Median °C |
|---|---:|---:|---:|---:|---:|---:|
| 52937 | 13,377 | 84.120 | 229 | 1530 | 72.05 | 75 |
| 52964 | 13,628 | 85.541 | 224 | 1560 | 72.045 | 71 |
| 52977 | 13,554 | 85.344 | 225 | 1560 | 72.00 | 71 |
| 52983 | 13,529 | 85.466 | 231 | 1560 | 71.97 | 71 |
| 52996 | 13,513 | 85.238 | 241 | 1560 | 71.94 | 71 |

The same native Sounio executable captured six kernels per graph.
Only the prior route persists. Each sequence starts on B with width
and score zero. The timed path includes the reset, device map copies,
dispatch, corrections and one sequence fence. Uploads, setup, the CPU
oracle and separate audits are outside timing. The benchmark replays
synthetic snapshots from the input bank. Production dispatch is unchanged.

## Checks

All five jobs reproduced the CPU manifests and passed all five modes.
The separate 16-step audit covered 110,080 batches, each with 65,536
lanes. CPU and PTX agreed on all 17 state words, defined outputs and
traces, four warp counts, current and previous route, width, score and
retry code. The five undefined prefix diagnostics remain excluded.
The 250-step controls passed with bit-exact rollback under natural,
forced B and forced D routing for 1,150 new cases and the same 357
reference cases in each job. Timed replays checked chain endpoints
outside timing. The eight measured passes total 57,713,623,040 decisions.

The 67,601 fresh seeds are disjoint across jobs and from ten predecessor
seed inventories. The same-path native rebuild matched byte for byte.
A second build in a different directory matched after normalizing only
the embedded source path in diagnostic strings.

## Uncertainty and scope

The [protocol](protocol.md) fixes the primary bootstrap. Take each
sequence's median over eight replays, then divide total decisions by
summed time. Each of 50,000 draws resamples job-panel pairs and then
sequences within six families independently per sampled pair. Sharing
template indices across jobs widens the interval to [83.619, 86.686]
M/s. Resampling jobs alone gives [84.608, 85.471] M/s. All three lower
bounds exceed 83. The five allocations share one L4 and 192 schedule
templates. Job and seed effects vary together. The earlier crossover
used different inputs and graphs, so these runs cannot isolate the
speedup from dropping the predictor.

[Rates](rates.csv) · [Intervals](intervals.csv) · [Slurm](accounting.txt) ·
[Build](frozen.sha) · [Log checksums](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/README.md)
