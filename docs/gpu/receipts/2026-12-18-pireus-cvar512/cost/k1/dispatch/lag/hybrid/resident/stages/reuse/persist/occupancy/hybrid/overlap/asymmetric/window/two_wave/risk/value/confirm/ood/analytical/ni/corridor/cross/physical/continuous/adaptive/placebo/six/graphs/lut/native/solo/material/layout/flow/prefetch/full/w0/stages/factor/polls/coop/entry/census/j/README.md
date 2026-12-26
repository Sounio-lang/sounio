# W32-J cooperative final poll on NVIDIA L4

The cooperative read at sample 16 did not measurably reduce I's steady
D penalty. The [earlier 3.63 µs](../README.md) reproduced at 3.87 µs
[3.06, 4.70] versus N. J cost 3.89 µs [2.82, 4.89] versus N.
J retained 99.38% [98.08, 100.61] of I's transition savings. No
equivalence margin was specified. Production dispatch is unchanged.

| Arm | Pending poll schedule | D to D µs | D to B µs | Wall M decisions/s [95% CI] |
|---|---|---:|---:|---:|
| N | Individual at 16 | 695.34 | 924.53 | 84.286 [83.618, 84.956] |
| W32-A | Warp entry, individual 4, 8, 16 | 701.51 | 818.58 | 85.309 [84.660, 85.962] |
| I | Warp entry, individual 16 | 699.22 | 817.13 | 85.370 [84.716, 86.027] |
| J | Warp entry and warp 16 | 699.23 | 817.79 | 85.402 [84.744, 86.063] |

## Paired savings

Positive entries favor J. Each difference and ratio uses the same
draws for all arms.

| Reference | D to D saved µs | D to B saved µs | Wall gain M/s |
|---|---:|---:|---:|
| I | −0.014 [−1.154, 1.095] | −0.665 [−2.065, 0.650] | 0.032 [−0.083, 0.149] |
| W32-A | 2.275 [1.334, 3.221] | 0.787 [−0.319, 1.897] | 0.093 [0.009, 0.183] |
| N | −3.888 [−4.893, −2.818] | 106.742 [104.833, 108.291] | 1.116 [0.967, 1.250] |

J improves steady D over W32-A, but I already saved 2.29 µs
[0.77, 3.45] against that baseline. Only J versus I isolates changing
the final read. Their throughput ranking remains uncertain.

## Implementation and checks

J copies the pinned I entry guard into the pending path at sample 16.
The 32-thread block is one full warp. The prior route and entry
broadcast are uniform and no per-lane queue exit precedes the final
check. The sm_89 listings for both lengths show the lane-zero strong
load at 0x11a0, CCTL.IVALL and SHFL.IDX at 0x11e0. The compiler also
emitted a divergence path with WARPSYNC. Listings alone cannot show
how often it executed. Both new kernels used 164 registers and no spills.
nvdisasm fell back to old ELF format with dataflow analysis disabled.

The previous census distribution would imply 1.328125 logical
acquires per warp for J versus 11.5 for I. This run did not remeasure
those frequencies or count physical memory transactions.

Jobs 56992, 56995, 56998, 57002 and 57006 passed. Each arm passed
defined CPU/PTX state, output, trace and route checks over 110,080
frozen synthetic batches including 42,516 steady D and 11,201 D to B.
The five undefined prefix diagnostics remain excluded. All passed
bit-exact rollback over 250 steps on natural and forced B and D paths
for 1,150 panel cases and the same 357 reference cases per job.

The [protocol](protocol.md) uses two event passes for graph latency
and two plain passes for wall throughput including map, reset, graph
and fence. Uploads and validation are outside timing. Paired 95%
intervals are pointwise percentiles from 50,000 hierarchical draws
over five job-panel pairs then sequences within six families. The
panels share 192 templates and one L4. Job and panel effects vary
together.

[Rates](rates.csv) · [Contrasts](contrasts.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/j/README.md)
