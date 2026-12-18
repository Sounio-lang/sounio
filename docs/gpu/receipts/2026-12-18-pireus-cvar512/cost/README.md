# Resident L4 cost of the two-veto and CVaR paths

[Protocol and reproduction](../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/README.md).
Freeze 2225f5733f. CPU job 42309 reconstructed 21,835 synthetic C
crossings from the [parent receipt](../README.md). L4 pilot 42317
checked the first 1,000 and contributes no measurements below.

Guard applies the spectral and forced-response vetoes together. H16K1
and H16K8 add a challenge on the 486 surviving acceptances. Both use
the same Stress cubin. The kernel computes and ranks all 16 scenario
losses, then uses runtime k to select the terms in the sum.

The Driver API harness uses the frozen PTX compiled offline for sm_89.
Host fits and flags, allocation, transfers, device reset and readback
are outside kernel timing. Every replay starts from the same resident
snapshot. This measures independent decisions with tracing and window
finalization, not a continuous stream or host end-to-end latency.
The single lane uses one fixed example per stratum. Larger grids cycle
through the original cases and do not increase the statistical sample.

Check the receipt from this directory with
`python3 ../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/check.py`.
See [raw timings](l4.log), [assembler output](assembly.txt) and
[run hashes](manifest). GPU outputs were checked after the last timed
replay per configuration and in each instrumented launch. At 16 samples
the checks cover working state, forecasts, decision fields and CVaR sums
and budgets. At 250 they cover all 32 row words, 17 state words and
the complete forecast and boundary trace. CPU rollback comparisons with
Fixed16 exclude the already delivered sample-16 forecast. They cover
the boundary, forecasts 17 through 250 and final state. The archived
scores and independent replay also agree.

## L4 job 42320

Slurm COMPLETED, exit 0. All GPU comparisons passed. Unique rollbacks
were 181, 357 and 277 respectively. Setup took 95.265 ms. The mixed
grid upload including host packing of policy fields took 16.393 ms.
The median resident reset for the 16-sample large grid took 41.024 us.

| Cohort, 65536 lanes | Arm | M decisions/s at 16 | ns amortized | M windows/s at 250 | Estimated warp occupancy at 16 |
|---|---|---:|---:|---:|---:|
| Mixed | Guard | 184.954 | 5.41 | 41.377 | 20.73% |
| Mixed | H16K1 | 93.833 | 10.66 | 30.991 | 11.65% |
| Mixed | H16K8 | 92.834 | 10.77 | 30.970 | 11.59% |
| Eligible | Guard | 182.499 | 5.48 | 42.470 | 21.46% |
| Eligible | H16K1 | 67.005 | 14.92 | 27.077 | 14.26% |
| Eligible | H16K8 | 66.571 | 15.02 | 27.155 | 14.28% |

In mixed order 1,459 lanes triggered CVaR across 1,033 of 2,048 warps.
Even the first 256 lanes had five triggers in five distinct warps.
That batch took 45.184, 106.048 and 106.048 us at 16 samples. One
eligible lane took 35.936, 104.288 and 104.320 us respectively.
These medians are from 51 replays per cell. The small runtime-k
differences do not establish a speed advantage for either variant.

Guard uses 162 registers per thread and Stress uses 222. Both have
zero spill stores, spill loads and stack bytes. The driver reports a
maximum 12/48 and 8/48 warps per SM respectively. Hardware profiling
was restricted. The last column uses median warp lifetime estimates
from five separate clock runs. StressClock uses 224 registers with
the same occupancy ceiling. Neither metric is a hardware counter of
achieved occupancy.
