# Flow16 lifetime factorial on NVIDIA L4 · job 50996

Recomputing cheap values near their uses (R) and specializing the
16-sample prefix (P) together gave the highest observed wall throughput.
RP gained 2.601 M decisions/s [2.470, 2.721] or 3.86% over the concurrent
baseline, saving 36.166 µs [34.170, 37.875] per batch. It reached 96.61%
of the historical fixture rate. Both its wall rate of 69.972 [69.436,
70.614] and GPU-event rate of 70.026 [69.485, 70.679] have 95% intervals
crossing 70 M/s. This run does not establish sustained throughput above 70.

| Arm | Static spill bytes (store/load) | Wall µs/batch | Wall M/s | Paired Δ M/s vs base [95% CI] |
|---|---:|---:|---:|---:|
| Base | 704/756 | 972.77 | 67.370 | — |
| L | 508/588 | 960.85 | 68.206 | +0.836 [0.760, 0.923] |
| R | 688/744 | 970.42 | 67.534 | +0.163 [0.075, 0.266] |
| LR | 488/572 | 957.20 | 68.467 | +1.096 [1.013, 1.199] |
| P | 388/408 | 942.15 | 69.560 | +2.190 [2.044, 2.310] |
| LP | 308/332 | 953.02 | 68.766 | +1.396 [1.201, 1.555] |
| RP | 396/416 | 936.61 | 69.972 | +2.601 [2.470, 2.721] |
| LRP | 304/316 | 945.57 | 69.308 | +1.938 [1.739, 2.096] |

Delaying six loads (L) saved 11.92 µs on its own. Adding L to RP
cost 8.97 µs [6.94, 11.21] even as the total static spill estimate fell
from 812 to 620 bytes. The L × P difference of differences averaged
over R was +22.49 µs [20.58, 24.80]. The smallest spill count did
not identify the fastest kernel. The experiment does not isolate a
hardware cause for this interaction.

![Static spill bytes and paired gains](flow.png)

## Measurement and integrity

Job 50996 used the original indirect D layout, 464 Flow CTAs of 64
threads, 128 registers per thread and a driver-reported capacity of
eight blocks per SM throughout. The [parent layout](../README.md)
control and the reassembled baseline have identical cubins. A clean
build reproduced the native ELF and all eight Flow cubins. The three
changes are build-time PTX experiments. Production defaults are unchanged.

The [resident CPU panel](../../../README.md) supplies 1,935 snapshots
of 65,536 lanes each, with 1,428 B → B and 507 B → D. Each arm processes
126,812,160 decisions per sweep. Wall time includes the device map copy,
graph launch and one fence per sequence. It excludes setup, bank upload
and audits. This measures conditional replay of frozen inputs. Each batch
starts from its own state. The historical 72.427 M/s fixture used a
different timing boundary and serves only as a scale reference.

Two balanced eight-round Williams squares yielded 17,152 sequence
timings. We sum per-sequence median times and divide by the batch count.
The paired percentile intervals use 20,000 draws of whole sequences
within six families, including the zero-count sequences in the original
192 (134 contributed batches). Intervals are marginal, without correction
for selecting the best of eight. Separate per-batch CUDA event diagnostics
are means from one extra rotation. They do not decompose the main median.

All eight prefixes passed CPU checks of the 17 state words, defined
output and trace fields, route and four warp counts on every batch.
P zeroes five unused long-window diagnostics outside this contract.
All warmups and timed chain endpoints were checked separately. The
shared, unmodified Flow250 control passed both cohorts (357 and 221
rollbacks) on natural, forced B and forced D routes. These are shared
full-window checks, not eight independent 250-step specializations.
No cancellation timestamps or hardware memory counters were collected.

[Paired results](paired.csv) · [Static resources](resources.csv) ·
[Stage means](stages.csv) · [Per-batch events](detail.csv) ·
[Slurm log](job.log.gz) · [Sensors](job.sensors.gz) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/README.md)
