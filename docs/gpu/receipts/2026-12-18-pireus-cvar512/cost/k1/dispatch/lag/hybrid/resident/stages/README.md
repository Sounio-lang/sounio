# GPU4 stage timing, NVIDIA L4

[Replay and definitions](../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/README.md)
frozen in 0f35c1fe48. [Parent job 43187](../README.md).
[Raw CUDA timings](stages.log), [hashes](stages.sha),
[batch results](batches.csv), [aggregate differences](summary.csv),
[absolute stage times](profiles.csv). [Clock samples](clock.log),
[clock hashes](clock.sha), [per-batch internal spans](clocks.csv).
[Assembly reports for fusion](fused-assembly.txt) and
[diagnostic kernels](clock-assembly.txt).

The 1,872 synthetic batches reproduce the parent workload with 65,536
lanes, 2–64 batch plateaus, abrupt changes and four-step ramps. The
scientific population remains 688 held-out crossings including 14 eligible
cases. Timing repetitions and permutations add no independent cases.
GPU4 and Graph use the two separate kernels. Fused combines four logical
warps in one CTA and performs the same frozen lookup after a barrier.
Precomputed supplies exactly the four-warp path without charging for
its computation. It is a diagnostic lower-cost comparison, not an online
controller. Graph capture and instantiation are separate from replay.

![Clean residuals and isolated clocks](stages.png)

## Results

Main job 43201 completed in 381 seconds. Clock job 43207 completed
in 13 seconds. Both exited 0. All four variants matched the parent
S4 votes and paths for every batch (1,055 B, 817 D). Clean and
instrumented verification passed with the same CPU/PTX states,
forecasts, actions, signed maxima and budgets. Each reproduced all
357 original and 11 held-out rollbacks in the 250-step controls.
The CPU compares against Fixed16 from the rollback boundary through
the suffix and final state, excluding the already paid forecast.

| Variant | M decisions/s | Mean batch us | Residual us | Mean saved vs GPU4 us |
|---|---:|---:|---:|---:|
| GPU4 | 98.79 | 663.40 | 41.92 | 0 |
| Precomputed | 104.73 | 625.76 | 4.27 | 37.65 |
| Fused | 99.09 | 661.40 | 39.92 | 2.00 |
| Graph | 98.58 | 664.78 | 43.29 | -1.38 |

The 47.15 us in the parent was measured on another run. Here the paired
residual is 41.92 us above the same chosen fixed route. Its exact
counterfactual split is 37.65 us saved by supplying the decision and
4.27 us remaining with the path already supplied. These are net timing
differences. The latter includes scheduling and cache variation and is
not a physical lower bound. Choosing a slower route added 0.384 us
per batch for all variants. Rates divide total lanes by the sum of
batch medians. Fused was faster in 1,511 of 1,872 paired batches.
Graph saved 3.69 us on D but lost 5.30 us on B on average. Capture
plus instantiation for the clean 16-step graph took 91.07 us on the
host. This excludes first replay and is not charged to each launch.

### Stage clocks

The isolated globaltimer pass took the following mean spans in us.
It includes endpoint reads and diagnostic writes. Handoff includes
the barrier or kernel boundary and timing bookkeeping.

| Variant | Prefix | Handoff | Lookup | Span |
|---|---:|---:|---:|---:|
| GPU4 | 26.058 | 1.410 | 0.616 | 28.085 |
| Fused | 25.078 | 0.045 | 0.610 | 25.733 |

The prefix dominates the internal span. The fused CTA used 168
registers per thread, one barrier and zero spills. The graph replays
the same unfused probe and lookup. Its external event nodes are only
in the profiling graph.

Separate CUDA event intervals for GPU4 averaged 3.96 us for clearing
probe counts, 31.19 us for the probe and 4.45 us for the lookup.
The fused interval was 31.66 us after 3.92 us for clearing counts.
For GPU4 the other instrumented intervals minus the same fixed stages
contributed 2.19 us for queue reset, 8.41 us for direct execution,
5.39 us for selection and 2.92 us for gather. The instrumented
difference sums to 58.51 us vs 41.92 us clean, a reconciliation of
-16.59 us. Event overhead and separate replay variability prevent a
unique allocation of that difference. Use the clean paired contrast
for net cost and internal clocks for the two kernels. The independent
measurements must not be added together.
