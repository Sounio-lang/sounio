# W32 StartD entry on L4

Keep the frozen W32-A as the benchmark reference. Neither alternative
recovered the measured steady D penalty. A cost 5.83 µs [4.81, 6.86]
versus N on D to D and saved 105.51 µs [104.50, 106.49] on D to B.
The earlier 5.58 µs came from [separate jobs](../README.md).
Production dispatch remains unchanged.

| Arm | Entry | D to D µs | D to B µs | Wall M decisions/s [95% CI] |
|---|---|---:|---:|---:|
| N | No early polls | 693.31 | 921.65 | 84.534 [83.857, 85.207] |
| A | Frozen CoopW | 699.14 | 816.14 | 85.602 [84.946, 86.257] |
| B | Relaxed hint with acquire confirmation | 699.24 | 815.22 | 85.593 [84.930, 86.249] |
| C | Address work before shuffle | 700.08 | 816.65 | 85.485 [84.826, 86.144] |

| Versus A | D to D cost µs | D to B cost µs | Wall gain M/s |
|---|---:|---:|---:|
| B | 0.10 [−1.10, 1.40] | −0.91 [−2.18, 0.28] | −0.009 [−0.126, 0.115] |
| C | 0.93 [0.09, 1.79] | 0.51 [−0.35, 1.40] | −0.117 [−0.195, −0.042] |

B retained 100.87% [99.74, 102.07] and C retained 99.51%
[98.67, 100.34] of A's transition savings. No formal equivalence
margin was specified. Positive time contrasts in the CSV are savings.

## Where the difference appears

| Marked interval in µs | N | A | B | C |
|---|---:|---:|---:|---:|
| Steady D StartD | 358.75 | 364.81 | 364.83 | 365.74 |
| Steady D join | 2.64 | 2.61 | 2.63 | 2.61 |
| Steady D FinishD | 313.41 | 313.16 | 312.87 | 313.10 |
| Transition StartD | 177.16 | 72.46 | 71.94 | 72.56 |
| Transition Retry B | 719.81 | 719.56 | 719.72 | 719.71 |

On steady D the A minus N StartD interval was 6.05 µs [5.13, 6.92].
The marked graph difference was 5.73 µs [4.10, 7.27]. Marking added
4.02 µs for A and 4.12 µs for N. On transitions A saved 104.70 µs
[103.81, 105.47] in StartD. B saved a further 0.52 µs [0.41, 0.62]
in that marked interval with uncertain net graph savings. The parallel
probe interval overlaps work and includes scheduling of its end marker.
Do not add it to serial times. All stages and boundaries are in rates.csv.

## Machine code and limits

The [sm_89 entry listings](sass/entry.txt) show A's strong load at
0x100, CCTL.IVALL at 0x110 and shuffle at 0x130. B's hint at 0x110
also uses LDG.E.STRONG.GPU. The branch at 0x160 bypasses confirmation
at 0x190 and CCTL.IVALL at 0x1a0 unless the hint indicates B. Otherwise
the warp continues pending and polls again after sample 4, even for
a D hint. This changes the number of later checks. C places two S2R
instructions and an IMAD between its predicated load and shuffle,
with CCTL.IVALL after the shuffle. The results localize the cost to
StartD but cannot assign it to an individual instruction. The new
kernels used 164 registers without spills. nvdisasm 13.1 switched to
old ELF format and disabled dataflow analysis for ptxas 12.9 cubins.
The archived evidence uses instruction listings only.

## Validation

Jobs 56647, 56650, 56653, 56658 and 56662 passed on one L4. All four
arms matched the CPU oracle on defined state, output, trace and route
checks across 110,080 frozen synthetic batches including 42,516 steady
D and 11,201 D to B. The five undefined prefix diagnostics remain
excluded as in [W0](../../../../../README.md). Natural and forced B
and D controls passed bit-exact 250-step rollback over 1,150 panel
cases plus the same 357 reference cases per job.

The [protocol](protocol.md) separates graph events, plain wall chains
and ten-marker passes. Wall time includes map, reset, graph and fence,
excluding uploads and validation. Pointwise paired percentile intervals
use 50,000 hierarchical draws across five job-panel pairs and sequences
within six families. Jobs share 192 templates and panel and job effects
vary together.

[Rates](rates.csv) · [Contrasts](contrasts.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/README.md)
