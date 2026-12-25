# W0 StartD polling on NVIDIA L4

G recovered **48.61% [42.08, 56.20]** of the steady D penalty and
retained **99.22% [98.34, 100.18]** of the transition gain. All three
candidates improved throughput over D. All retained a measurable cost
on D to D versus C. Production dispatch and the frozen workers are unchanged.

| Arm | Poll samples (0 means entry) | D to D µs | D to B µs | Wall M decisions/s [95% CI] |
|---|---|---:|---:|---:|
| C | 16 | 697.89 | 927.91 | 84.021 [83.345, 84.703] |
| D | 0, 4, 8, 16 | 709.95 | 820.26 | 84.726 [84.071, 85.393] |
| E | 0, 16 | 705.38 | 820.31 | 84.956 [84.293, 85.630] |
| F | 0, 8, 16 | 704.70 | 820.93 | 84.975 [84.314, 85.649] |
| G | D until confirmed | 704.09 | 821.10 | 84.974 [84.300, 85.665] |

## Paired effects

The same fused B worker handles both initial and retry paths.
The concurrent D arm cost 12.05 µs [11.37, 12.78] over C on 42,516
D to D batches and saved 107.65 µs [106.50, 108.81] on 11,201 D to B batches.

| Candidate | D to D saved vs D µs | D to D cost vs C µs | D to B cost vs D µs | Wall gain vs D % |
|---|---:|---:|---:|---:|
| E | 4.56 [3.93, 5.21] | 7.49 [6.74, 8.23] | 0.04 [−0.96, 0.97] | 0.272 [0.203, 0.339] |
| F | 5.25 [4.53, 5.97] | 6.81 [6.09, 7.56] | 0.67 [−0.16, 1.48] | 0.295 [0.229, 0.362] |
| G | 5.86 [5.05, 6.78] | 6.20 [5.18, 7.14] | 0.84 [−0.19, 1.80] | 0.293 [0.212, 0.382] |

E differs from C only by an entry guard in PTX. This alone retains
99.96% [99.10, 100.90] of D's transition gain. These are whole-graph
effects including changes in generated code and scheduling. G skips
further polls only after observing the single final D publication.
It saves 1.30 µs [0.66, 1.94] on steady D versus E. G versus F gives
0.61 µs [−0.10, 1.37] and −0.001 M/s [−0.063, 0.064]. The data leave
their ranking uncertain. No equivalence margin was set for D to B.

## Validation and scope

Jobs 55561, 55564, 55568, 55571 and 55574 replayed the same five
[W0 panels](../../../README.md) on one L4. Each arm passed CPU/PTX
comparison on 110,080 synthetic batches including defined state, output,
trace, probe and routing checks. The five undefined prefix diagnostics
remain excluded. Full 250-step rollback was bit exact under natural,
forced B and forced D routing for 1,150 panel cases plus the same
357 reference cases per job. Each new StartD kernel used 164 registers
with zero spills. The B worker retained 128 registers and eight resident
blocks per SM in the timed path.

The [protocol](protocol.md) uses two reversed profile passes for graph
latency excluding map copy and two plain passes for wall throughput
including map, reset, graph and sequence fence. Uploads and validation
are outside the timed chains. Pointwise paired 95% intervals use 50,000
hierarchical bootstrap draws over job-panel pairs and sequences within
six families. The five panels share 192 templates. Job and panel effects
are confounded. The same data informed earlier designs.

[Rates](rates.csv) · [Contrasts](contrasts.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/README.md)
