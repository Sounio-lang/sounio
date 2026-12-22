# Resident GP2 standalone ELF on NVIDIA L4

Job 49840 completed on the L4. Chaining saved 3.356 µs per batch
[2.520, 4.181] against graph replay with intermediate synchronization.
The paired wall throughput gain was 0.160 M/s [0.120, 0.200].
Against queued direct launches it was 0.006 M/s [−0.032, 0.042].
The pilot 49835 also showed a saving against synchronization of
2.992 µs [1.777, 4.199]. The two jobs use the same panel.

| Mode | GPU µs/batch | Wall µs/batch | Wall M decisions/s |
|---|---:|---:|---:|
| Sync | 1173.105 | 1173.781 | 55.833 |
| Chain | 1169.747 | 1170.425 | 55.993 |
| Direct | 1169.873 | 1170.554 | 55.987 |

Five separate invocations of --once gave median wall times of 2.241 s
for all 1935 batches with one final fence and 2.533 s from main entry
through that fence (56.580 and 50.057 M decisions/s respectively).
The latter includes CUDA setup, reading the local prepacked input,
upload and graph preparation. It excludes CPU oracle generation, staging,
process teardown and final verification. Flipping a bit of CPU record
zero produced exactly four mismatching lanes and exit code 25.

## Scope and correctness

The build runs C++ as an external CPU oracle. The Madaros ELF loads
libcuda through libdl and uses the same nine production cubins as
[49331](../README.md) plus a separate panel kernel for input preparation
and audits. Rebuilding in an empty directory reproduced the ELF, bank,
ID maps, group metadata, cubins and CPU log byte for byte.

The 1935 selected batches match the sequence, tick and route of the
previous experiment. They represent 134 of the original 192 sequences,
with 1428 B → B and 507 B → D cases. All input maps, CPU records and
working buffers stay on device across replays. Every batch starts from
its own frozen snapshot. This is neither a continuous learning trajectory
nor timing of the complete 22016-batch selection policy.

Both graph and direct paths were audited separately against the CPU
bank for all selected batches. Checks cover all 17 state words, defined
output and trace fields, the route and four warp counts. Full controls
on the two cohorts cover 357 and 221 rollback cases respectively,
on natural and both forced routes. The timed runs check the last batch
of each chain outside timing. No timestamps for cancellation were added.

The paired comparison includes the GPU gather, snapshot materialization,
submission and final wait. The previous fixture excluded materialization.
A cross-job throughput difference therefore cannot measure the cost of
removing the C++ library. CUDA event intervals can include queue gaps.
Wall time includes overlapping host and device work. Confidence intervals
resample whole sequences within each family 20000 times.

[Paired estimates](job.csv) · [Pilot](pilot.csv) · [Raw log](job.log.gz) ·
[Data hashes](data.sha) · [ELF dependencies](needed.txt)
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/README.md)
