# W32-A poll census on NVIDIA L4

Removing both intermediate polls saved **2.15 µs [1.18, 3.03]**
per steady D batch. This recovered 37.21% [23.47, 48.20] of the
concurrent penalty. Transition savings retained were 100.53%
[99.60, 101.66]. No equivalence threshold was specified. Production
dispatch remains unchanged.

## Uninstrumented comparisons

| Arm | Polls when pending | D to D µs | D to B µs | Wall M decisions/s |
|---|---|---:|---:|---:|
| N | 16 | 693.68 | 921.88 | 84.548 |
| A | Entry, 4, 8, 16 | 699.46 | 815.56 | 85.547 |
| I | Entry, 16 | 697.31 | 814.99 | 85.624 |
| R | 4, 8, 16 | 699.74 | 821.04 | 85.434 |

The earlier [5.83 µs](../README.md) reproduced at 5.78 µs
[4.71, 6.90]. In the N to I to A comparison, entry and adaptive
suppression of the final read cost 3.63 µs [2.87, 4.39] and adding
4 and 8 cost 2.15 µs. The reverse order gives 6.06 µs [4.79, 7.39]
for N to R and −0.28 µs [−0.95, 0.42] for R to A. The interaction
was −3.91 µs [−4.98, −2.80]. These are schedule effects, including
code generation and which later polls are suppressed. They cannot
be interpreted as fixed prices per acquire.

I saved 0.57 µs [−0.42, 1.75] on transitions versus A and gained
0.077 M/s [−0.006, 0.165] overall. Neither difference excludes zero.
Removing entry alone from A cost 5.49 µs [4.47, 6.40] on transitions.

## Separate diagnostic replay

All 53,717 batches with prior D had 1,376 of 2,048 warps observe the
final code at entry and 672 pending. No lane disagreed within its warp
about the first successful poll. No lane remained pending at 16.

| Route | Entry B | Entry D | Pending | First at 4 | First at 8 | First at 16 |
|---|---:|---:|---:|---:|---:|---:|
| D to D | 0 | 58,502,016 | 28,570,752 | 0 | 0 | 28,570,752 |
| D to B | 15,412,576 | 0 | 7,527,072 | 0 | 193 | 7,526,879 |

D to D took 1.984375 warp polling rounds and 32.5 logical lane acquires
per warp. Entry uses one lane. Every pending warp used 32 lanes at each
of three subsequent polls. D to B took 1.984367 rounds and 32.499731
acquires. The two routes together used 3,575,397,344 logical acquires.
This does not count memory transactions.

| Route | First per batch p50 µs | p95 µs | Mean per warp µs | Last lane per batch p50 µs |
|---|---:|---:|---:|---:|
| D to D | 0.896 | 0.992 | 105.457 | 231.232 |
| D to B | 0.896 | 0.992 | 20.533 | 38.432 |

Offsets use the timestamp after issuing the release store. Relative
to the pre-release timestamp the first medians were 1.152 and 1.184 µs.
The median publisher span was 0.256 µs. The SASS places timer reads
at 0x7200 and 0x7240 around MEMBAR and the 0x7230 store. Consumers
timestamp after testing the result. Offsets include warp scheduling
and time to the next poll. Entry confirmations can happen late as
new blocks start. Global visibility itself has no timestamp here.
nvdisasm used old ELF format and disabled dataflow analysis.

The diagnostic replay was 8.52 µs faster on steady D and 10.52 µs
faster on transitions than A. It ran separately after the main passes,
used a different build (166 registers for traced StartD), wrote one
record per lane and advanced a cursor after the join. Timing drift and
instrumentation are confounded. The counts describe that replay only.
The four uninstrumented arms supply the performance estimates.

## Validation

Jobs 56787, 56790, 56793, 56796 and 56800 passed. Each main arm passed
the frozen CPU/PTX checks on 110,080 synthetic batches with the original
five undefined prefix exclusions. All four passed 250-step rollback
on natural and forced B and D paths, using 1,150 panel cases and the
same 357 reference cases per job. The diagnostic used prefix warmup
checks, timed endpoints and route validation. The [protocol](protocol.md)
pairs five job-panel draws and within-family sequence draws over
50,000 resamples. Intervals are pointwise. All jobs used one L4.

[Observations](observations.csv) · [Rates](rates.csv) ·
[Contrasts](contrasts.csv) · [Jobs](jobs.csv) · [Slurm](accounting.txt) ·
[Assembly](assembly.txt) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/README.md)
