# Full Value-W232 schedule on NVIDIA L4 · job 52355

The frozen RP worker with online Value-W232 achieved **84.020 M
decisions/s [82.551, 85.513]** across all 22,016 batches, or 780.01 µs
[766.38, 793.88] per batch. GPU events gave 84.031 M/s. This is
118.56% [116.49, 120.67] of the fixed [70.866 M/s reference](../interjob/README.md).
The intervals resample this job's sequences only. The historical run
covered a different mix of batches and used five allocations.

The exploratory [composition check](composition.csv) applies the old
filter (prior B, Value width 232 and Distance width zero) to the new
panel. In a separate instrumented pass, map plus graph averaged
70.057 M/s [69.343, 70.781] for those 1,953 batches and 85.430 M/s
[84.070, 86.848] for the remaining 20,063. The aggregate reflects
the broader mix. It cannot establish a speedup of the frozen worker.

## Routing and interventions

| Transition | Batches | W232 applied | Mean graph µs [95% CI] |
|---|---:|---:|---:|
| B → B | 8,790 | 2,297 | 781.92 [770.53, 793.50] |
| B → D | 2,273 | 1,032 | 897.55 [870.85, 926.62] |
| D → B | 2,232 | 0 | 938.16 [923.51, 953.16] |
| D → D | 8,529 | 0 | 695.77 [676.47, 713.93] |

The 192 initial batches (123 B, 69 D) count toward throughput. Of
3,362 W232 predictions, 33 were terminal and 3,329 applied. On B → D
the W232 subset averaged 1,084.75 µs versus 741.88 µs at width zero.
These are different cases selected by the policy. Estimating a causal
cost would require both actions on each input. Transition timings are
CUDA events around the graph in one diagnostic pass, excluding map copy.

## Scope and validation

The [protocol](protocol.md) fixes 50,000 stratified sequence resamples.
Eight timed passes covered 11,542,724,608 lane decisions. The synthetic
records and lane permutations are new. The 192 schedule templates are
shared with the previous panel. The GPU carries dispatcher history
between batches. Each batch's lane states come from the input bank.
The native Sounio host includes prediction, map copy, dispatch,
correction and the sequence fence in timing, with sequence data staged
before timing. The two extra graph nodes implement D → B retry and
policy advancement. The CPU oracle runs outside the timed region.
Production dispatch and the frozen RP cubin are unchanged.

A separate audit checked all 17 state words, defined outputs and traces,
routes, four warp counts and six policy fields on each batch with zero
differences. The same five undefined prefix diagnostics remain outside
scope. Full 250-step controls passed natural and both forced routes with
357 legacy and 232 fresh bit-exact rollback cases. Warmups and timed chain
endpoints passed. A clean build matched the ELF, generator, CPU oracle
and policy cubin. The worker reproduced the CPU data hashes.

[Rates](rates.csv) · [Transitions](transitions.csv) · [Seeds](seeds.csv) ·
[GPU log](job.log.gz) · [CPU log](oracle.log.gz) · [Telemetry](job.sensors.gz) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/README.md)
