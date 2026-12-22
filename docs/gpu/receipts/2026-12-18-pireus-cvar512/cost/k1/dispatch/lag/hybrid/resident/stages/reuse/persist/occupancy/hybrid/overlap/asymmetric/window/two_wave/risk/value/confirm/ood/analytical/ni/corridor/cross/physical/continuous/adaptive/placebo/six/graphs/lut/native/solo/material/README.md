# GP2 resident input preparation on NVIDIA L4

Job 50238 measured four paths in the standalone Sounio ELF. Job 50264
counted admissions separately. Both completed on driver 595.71.05.
Indirect bank reads increased conditional throughput by 20.37% over
the concurrent current path. They also beat fused sample staging by
0.856 M decisions/s [0.781, 0.926].

| Path | GPU µs/batch | Wall µs/batch | Wall M decisions/s | Paired wall saving vs current µs |
|---|---:|---:|---:|---:|
| Current | 1191.65 | 1192.33 | 54.964 | — |
| Double buffer | 1168.82 | 1169.52 | 56.037 | 22.82 [19.47, 26.92] |
| Fused | 1002.84 | 1003.53 | 65.305 | 188.80 [185.91, 192.08] |
| Indirect | 989.84 | 990.54 | 66.162 | 201.80 [199.05, 205.00] |

The paired throughput increase for indirect over current was 11.198 M/s
[10.962, 11.486]. The bracketed values are marginal 95% percentile
intervals from 20000 whole-sequence bootstrap samples stratified by
six families. Each arm uses the median of twelve timed rotations per
sequence. The rates divide total decisions by summed sequence medians.
The wall clock includes queue submission, resident input preparation,
event calls and final synchronization per sequence. Startup, uploads,
setup and validation fall outside this window.

## Separate diagnostic replays

| Path | Preparation µs | GP2 µs | Overlap µs | Logical staging MiB/batch |
|---|---:|---:|---:|---:|
| Current | 170.19 | 1011.78 | 0 | 30.125 |
| Double buffer | 179.55 | 1143.51 | 165.46 | 30.125 |
| Fused | 5.67 | 994.72 | 0 | 5.266 |
| Indirect | 5.68 | 973.89 | 0 | 0.250 |

These are batch means on one timestamped rotation. Preparation overlaps
the previous GP2 interval for 92.15% of double-buffer preparation time.
The longer GP2 interval offsets much of this overlap. The data alone
cannot attribute the slowdown to a specific hardware resource.
For fused and indirect, preparation measures the ID map copy. GP2
includes fused staging or direct bank reads respectively.

Logical staging counts payload reads plus writes. The full gather
moves 482 bytes/lane (2 ID, 136 state and 36 sample bytes read, two
136-byte states and 36 sample bytes written). Both specialized paths
copy 2-byte IDs for 65536 lanes. Fused adds 72 bytes per staged lane,
including admitted speculative work and the full D retry on B → D.
The instrumented fused worker admitted 448 tiles on average on B → D.
Its staging averaged 4.750 MiB on B → B and 6.719 MiB on B → D.
Consumption, spills, caches and output writes are outside this count.
The driver restricts hardware profiling to administrators. Memory
utilization samples cannot determine physical DRAM bytes. Each arm
shares the benchmark allocation pool.

## Validation

The same [resident input hashes](../data.sha) cover 1935 batches
in 134 of the 192 sequences, 1428 B → B and 507 B → D. These are
selected independent 65536-lane snapshots. The experiment does not
measure all 22016 policy batches or continuous learning. The earlier
72.427 M/s fixture excluded materialization and uses a different scope.

All paths passed the separate CPU state, output, trace, route and
four warp count audits, including full 250-step controls on natural
and both forced routes with 357 and 221 rollback cases. The chained
warmup checked every output against the CPU bank. Timed chains checked
their last batch outside the timed window. The admission counter
counts tiles that reached the first consumer. It does not measure the
464 cancellation outcomes. A clean build reproduced both executables
and the cubins. No production dispatch default changed.

[Paired intervals](paired.csv) · [Diagnostic summaries](stages.csv) ·
[Per-batch timings and counts](detail.csv) · [Timing log](job.log.gz) ·
[Counter log](count.log.gz) · [Assembly](assembly.txt)
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/README.md)
