# Selective prefetch on frozen RP · L4 job 51082

The original RP worker had the highest wall rate. Its individual
95% interval clears 70 M decisions/s by 0.036 M/s. Its simultaneous
lower endpoint across the eight arms is 69.952 M/s. None of the
new arms clears 70 by either criterion. Every paired change from RP
was negative. Retain RP.

| Arm | Wall µs/batch | Wall M/s [95% CI] | Paired change vs RP in M/s [95% CI] |
|---|---:|---:|---:|
| RP | 928.24 | 70.602 [70.036, 71.293] | — |
| A | 942.23 | 69.554 [68.999, 70.235] | −1.048 [−1.157, −0.937] |
| W | 938.64 | 69.820 [69.254, 70.520] | −0.782 [−0.859, −0.699] |
| AW | 940.54 | 69.679 [69.140, 70.348] | −0.923 [−1.019, −0.818] |
| F | 955.89 | 68.560 [68.046, 69.197] | −2.042 [−2.169, −1.922] |
| AF | 965.12 | 67.905 [67.371, 68.566] | −2.698 [−2.818, −2.574] |
| WF | 958.53 | 68.371 [67.854, 69.011] | −2.231 [−2.350, −2.120] |
| AWF | 961.35 | 68.171 [67.653, 68.811] | −2.432 [−2.555, −2.308] |

A pipelines sample loads one iteration ahead. W packs two signed
samples per aligned load and serves as a width control alone. F
pipelines the next historical sample in each risk rotation. F alone
cost 27.65 µs [26.12, 29.16] per batch. Separate diagnostic worker
means moved from 850.40 to 887.92 µs on B → B and from 1084.51 to
1082.39 µs on B → D. These are one-rotation diagnostics. Static load
sites confirm code generation but cannot identify a hardware cause.

## Protocol and checks

The host ELF, CPU bank, maps, other workers and baseline RP cubin match
[50996](../README.md) byte for byte. Its RP rate was 69.972 M/s
[69.436, 70.614]. This run reuses the same inputs. Sequence intervals
do not capture between-job variability. The change across jobs cannot
be attributed to prefetch. GPU events in 51082 gave RP 70.658 M/s
[70.085, 71.361]. Production defaults remain unchanged.

Each arm ran 1,935 conditional snapshots of 65,536 lanes (1,428 B → B
and 507 B → D). Wall timing includes the device map copy, dispatch and
one fence per sequence, excluding setup and verification. Sixteen
balanced rounds on 134 contributing sequences yielded 17,152 timings.
The report sums median times per sequence and resamples 192 whole
sequences within six families 20,000 times with shared weights.
The table gives marginal percentile intervals. The simultaneous band
uses the 95th percentile of the maximum absolute centered deviation
across eight wall rates. Each worker has 128 registers per thread and
a capacity of eight 64-thread blocks per SM. A clean rebuild matched
all eight binaries.

All eight prefixes passed bitwise CPU comparisons on every snapshot for
17 state words and defined outputs and traces, including checks of routes
and warp counts. Five undefined long-window fields remain outside the
prefix contract. The shared original Flow250 reproduced 357 and 221
rollback cases on natural and both forced routes. All warmups and timed
chain endpoints passed. Slurm completed in 4m46s with exit 0 and PASS.

[Thresholds](threshold.csv) · [Paired intervals](paired.csv) ·
[Diagnostics](stages.csv) · [SASS loads](loads.txt) ·
[Resources](resources.csv) · [Log](job.log.gz) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/README.md)
