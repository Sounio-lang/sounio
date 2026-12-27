# Full-grid StartD reuse on NVIDIA L4

I passed both prospective gates against N. Across five new panels I gained
1.305% [1.208, 1.402] in wall throughput and saved 108.21 µs
[107.23, 109.17] on D → B. All five panel rates improved. I cost
3.62 µs [2.47, 4.69] on D → D. Its lower wall bound exceeds 83 M/s.
Keep I as the validated reference. S merits independent confirmation.

| Entry | D → D µs | D → B µs | Wall M decisions/s [95% CI] |
|---|---:|---:|---:|
| N control | 695.57 | 925.94 | 84.312 [83.656, 84.981] |
| I warp | 699.18 | 817.73 | 85.412 [84.765, 86.075] |
| R early warp | 699.11 | 819.20 | 85.441 [84.788, 86.109] |
| S per lane | 697.77 | 818.38 | 85.518 [84.867, 86.183] |

## Exploratory paired comparisons

| Relative to I | D → D µs saved | D → B µs saved | Wall gain % |
|---|---:|---:|---:|
| R | 0.08 [−0.86, 1.17] | −1.46 [−2.31, −0.58] | 0.034 [−0.072, 0.135] |
| S | 1.42 [0.47, 2.47] | −0.65 [−1.40, 0.10] | 0.124 [0.012, 0.231] |

S recovered 39.24% [13.26, 67.13] of I's D → D penalty and retained
99.40% [98.71, 100.09] of its D → B savings. The latter interval allows
a small loss. No equivalence margin was set. S gained 0.106 M/s
[0.010, 0.198] over I. These are pointwise intervals across multiple
exploratory contrasts. The small difference warrants another panel
series before changing defaults.

## Scope and validation

The frozen J host used slots N, R, I, S. R and S replace the CoopW and
Final files. The grid, six graph nodes, dependencies and sample-16
fallback stayed fixed. SASS shows R's strong GPU load before the first
exit and no entry shuffle in S. The two ptxas versions emitted different
ELF formats. For each of the six I/R/S cubins the 23,040 executable bytes
matched across versions, including scheduling bits. The I disassembly
used the old ELF fallback with dataflow analysis disabled.

Jobs 58729, 58749, 58761, 58777 and 58780 ran 960 synthetic sequences
and 110,080 batches per arm, including 42,379 D → D and 11,136 D → B.
The 68,060 fresh seeds are disjoint across panels and from the original
67,601 W0 seeds. The 192 templates and reference bank are shared.
All five audits passed on all arms. CPU and PTX agreed on defined state,
outputs, traces and routing, excluding five undefined prefix diagnostics.
The 250-step natural and forced B/D checks verified bitwise rollback on
1,166 fresh cases and 357 reference cases repeated in each job.

Two CUDA event passes measure graph latency excluding map. Two plain
passes measure wall throughput including reset, map, dispatch and fence.
Setup, CPU oracle, uploads and separate checks are outside timing.
The paired percentile bootstrap resamples job-panel pairs and then
sequences within six families (50,000 draws). Job and seed effects vary
together on one L4. Production dispatch remains unchanged.

[Protocol](protocol.md) · [Freeze](freeze.txt) · [Rates](rates.csv) ·
[Paired contrasts](contrasts.csv) · [Jobs](jobs.csv) · [Slurm](accounting.txt) ·
[Code comparison](code.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/j/reuse_i/README.md)
