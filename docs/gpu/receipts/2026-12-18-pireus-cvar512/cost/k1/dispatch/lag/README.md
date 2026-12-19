# H16K1 batch dispatch under abrupt transitions

Frozen protocol 57ff1c9566. [Implementation and replay](../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/README.md).
NVIDIA L4, Slurm 42926. [Event log](lag.log), [hashes](lag.sha),
[per-batch results](batches.csv), [summary](summary.csv) and
[unchanged calibration](../policy).

The two lagged controllers start on direct maximum B. With D denoting
device compaction, each predicts B minus D time from the previous
batch. Hysteresis switches to D above +20 us and to B below -20 us.
Lag alone switches on the sign. The current controller probes 128
warps before dispatch. Lag counts all eligible lanes and nonempty
warps after each launch via a separate PTX reduction. It still waits
for an eight-byte counter readback. The measured times include the
reduction, readback and next decision. Host fixture construction and
device snapshot reset are outside the events.

The 616 synthetic batches comprise 80 first batches after a change
(48 density and 32 grouping), 528 later batches and eight cold starts.
The transition schedule reuses the held-out 688 C crossings, including
14 eligible cases. Repeated lanes change the workload, not the amount
of independent scientific evidence. Each arm is checked against the CPU
in a separate verification pass. Full-window controls replay both lagged
routes on the original and held-out cohorts, with 357 and 11 rollbacks
respectively. The Fixed16 comparison excludes the paid prediction at 16.
Only dispatch history carries across timed batches.

![Transition trajectories](transitions.png)

## L4 results

Slurm COMPLETED 0:0. The independent readback of the paths reproduced
all lagged decisions. The checks found no mismatches in CPU/PTX state,
rollback, forecasts, counters or queue membership.

| Policy | M decisions/s | Mean batch us | Total excess vs oracle | Switches |
|---|---:|---:|---:|---:|
| Fixed B | 79.75 | 1540.73 | 22.14% | 0 |
| Fixed D | 86.35 | 1423.07 | 12.82% | 0 |
| Current | 93.76 | 1310.54 | 3.89% | 68 |
| Previous batch | 91.56 | 1342.09 | 6.40% | 56 |
| Previous batch with hysteresis | 91.54 | 1342.31 | 6.41% | 44 |

The oracle takes the smaller of paired median B and D times per batch.
Rates use total lanes over summed batch medians. The chart instead
weights percentage differences equally across sizes and changes.

| First batch | Current excess us | Lag excess us | Hysteresis excess us |
|---|---:|---:|---:|
| Density | 48.42 | 431.48 | 442.89 |
| Grouping | 50.94 | 105.70 | 98.81 |
| All switches | 49.43 | 301.17 | 305.26 |

For hysteresis, 272.43 us of the mean transition penalty came from
choosing the slower fixed path. The rest includes control overhead and
measurement variation. On later batches hysteresis recovered to 37.38 us
excess vs 49.14 us for the current probe. Across full 2- and 12-batch
plateaus hysteresis throughput fell 9.71% and 1.03% respectively relative
to current. The lag-only comparison isolates the effect of the deadband:
all 12 avoided switches were at 32,768 lanes. The calibration assigns
about -14.46 us to scattered 90% at that size, inside the deadband.
These results describe this workload and do not establish a general
switch threshold. No production runtime was changed.
