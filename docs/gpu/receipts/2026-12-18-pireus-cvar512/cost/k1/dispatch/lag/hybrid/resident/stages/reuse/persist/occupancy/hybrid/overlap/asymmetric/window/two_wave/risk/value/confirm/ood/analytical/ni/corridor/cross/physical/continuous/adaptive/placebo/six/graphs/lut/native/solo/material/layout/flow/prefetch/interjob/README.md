# Frozen RP on one NVIDIA L4 across five Slurm allocations

The prespecified lower endpoint exceeded 70 M decisions/s. Wall rate
was **70.866 M/s [70.304, 71.544]** with 924.78 µs/batch [916.03, 932.18].
GPU events gave 70.922 M/s [70.352, 71.609]. These are two-sided
95% percentile intervals. The [protocol](protocol.md) uses 50,000
paired draws over jobs and sequences. Resampling only allocations
gave [70.681, 70.979] and only sequences gave [70.337, 71.528] M/s.

| Job | Wall M/s | Wall µs/batch | SM MHz | Power W | °C median / max |
|---|---:|---:|---:|---:|---:|
| 51466 | 70.503 | 929.55 | 1545 | 71.990 | 73 / 77 |
| 51467 | 70.996 | 923.10 | 1545 | 72.020 | 71 / 71 |
| 51468 | 70.985 | 923.24 | 1545 | 72.070 | 71 / 71 |
| 51469 | 70.935 | 923.88 | 1545 | 72.025 | 71 / 71 |
| 51470 | 70.915 | 924.15 | 1545 | 72.000 | 71 / 72 |

The clock and power columns are medians over each full invocation,
including controls and all arms, sampled at about 200 ms. The first
job was warmest and slowest. These observations cannot establish cause.

Each job reused the [51082](../README.md) hashes, native executable,
audit gates and balanced order. Only RP (arm zero) entered the endpoint.
The 1,935 resident snapshots include 1,428 B → B and 507 B → D,
each with 65,536 lanes. Wall timing includes the map copy, graph
dispatch and sequence fence. Setup, upload and verification are excluded.
Five separate processes on the same GPU repeat the same inputs. The
interval describes this conditional replay workload. It does not cover
hardware variation, unseen workloads or long-term environment changes.

All five jobs passed every prefix audit against the CPU bank for
the 17 state words, defined outputs and traces, routes and warp counts.
The five undefined long-window diagnostics remain excluded. Each job
passed the shared original Flow250 controls for the same 357 and 221
rollback cases on natural and forced routes. These cases repeat across
jobs. The [Slurm accounting](accounting.txt) shows five clean exits.

[Rates](rates.csv) · [Intervals](intervals.csv) · [Telemetry](telemetry.csv) ·
[Log hashes](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/interjob/README.md)
