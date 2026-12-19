# H16K1 factorial on L4, Slurm 42824

COMPLETED 0:0 on L4 sm_89, driver 595.71.05. See
[protocol and code](../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/README.md),
[event samples](l4.log), [assembly](assembly.txt) and [hashes](manifest).
Run the linked directory's check.py here to recompute medians.

The four arms reproduced all 357 rollbacks among 21,835 unique synthetic
C crossings. All CPU/PTX checks passed at 16 and 250. The mixed batch of
65,536 contains 1,459 eligible lanes, packed into 46 consumer warps.
The full grid still launches and surplus lanes exit after reading the count.

| Arm | Mixed M decisions/s | Batch us | ns/lane | Mixed M windows/s at 250 | Dense M decisions/s |
|---|---:|---:|---:|---:|---:|
| Rank | 94.8456 | 690.976 | 10.5435 | 31.7882 | 66.4073 |
| Max | 95.6428 | 685.216 | 10.4556 | 32.3948 | 68.1225 |
| PackedRank | 122.9956 | 532.832 | 8.1304 | 33.3217 | 55.7469 |
| PackedMax | 124.8704 | 524.832 | 8.0083 | 33.4813 | 56.2761 |

At 16 samples PackedMax improved mixed throughput by 31.66% over Rank.
Most of the increase already appears with PackedRank (+29.68%). The
full 250-sample gain was 5.33%. Direct Max was fastest for the dense
grid, one eligible lane (102.080 us) and 256 mixed lanes (103.872 us).
These timings do not locate the crossover or establish a general threshold.

| Stage | Registers | Driver warps/48 | Mixed warp lifetime estimate at 16 |
|---|---:|---:|---:|
| Rank | 222 | 8 | 11.73% |
| Max | 194 | 8 | 11.63% |
| Select | 164 | 12 | 20.15% |
| GatherRank | 222 | 8 | 1.60% |
| GatherMax | 188 | 8 | 1.61% |

No stack or spills. Separate instrumented kernels have the same occupancy
ceilings. Estimates are medians of five runs, not achieved occupancy
counters. The sparse consumer includes early exits. Stage percentages
cannot be summed. This is an offline PTX benchmark with resident inputs
and precomputed host veto flags. No production dispatch was changed.
