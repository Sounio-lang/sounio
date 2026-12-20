# Two-wave dispatch on L4 · Slurm 43552

[Implementation and reproduction](../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/README.md) · [Parent](../README.md) ·
[Protocol](protocol.sha) · [Tested hashes](tested.sha) · [Seeds](wavespanel.csv) ·
[Raw log](waves.log) · [Paired batches](batches.csv) · [Summary](summary.csv)

Commit b36211df0e froze five first-grid widths before jobs 43548–43551
generated panels 1850–1865. All 668 crossing IDs were distinct and
disjoint from the six preceding cohorts. There were 17 eligible cases
and 10 new rollback cases. Lanes reuse these synthetic cases to generate
load. The 1,872 batches of 65,536 lanes are paired workloads, not
independent samples. All kernels used the same sm_89 binaries across
widths, including W58 (the prior Limited policy). The nine arms rotate
over two warmups and nine timed replays plus a separate audit.

![Two-wave measurements](waves.png)

Transition columns are mean excess time over Serial in µs per batch,
excluding the 12 first hints. Throughput includes all batches and
dispatch costs. Ramp regret includes dispatch relative to the faster
standalone path in each of the 144 ramp batches.

| Arm | B → D (27) | B → B (1,031) | M decisions/s | Ramp regret (µs) |
|---|---:|---:|---:|---:|
| Serial | 0 | 0 | 91.45 | 84.96 |
| Lagged | 404.33 | −40.15 | 94.69 | 103.37 |
| W32 | 11.06 | 98.79 | 86.18 | 129.44 |
| W58 | 47.07 | 94.89 | 86.33 | 128.86 |
| W116 | 50.03 | 83.11 | 87.07 | 125.97 |
| W232 | 72.05 | 50.41 | 89.17 | 116.30 |
| W464 | 201.22 | 49.74 | 88.72 | 130.42 |

W32 won 27/27 B misses against Lagged and 0/1,031 B hits. Including
startup, the B miss penalty was 18.38 µs vs 406.41 µs for Lagged.
W232 won 27/27 B misses, 1/1,031 B hits and 49/144 ramp batches.
Its ramp regret rose by 12.93 µs vs Lagged. All arms used the same
confirmed decision with 29.95 µs mean ramp selection regret.
No arm cleared 100 M decisions/s in this run.

All 9,360 paired wave audits checked both cursors. The first grid
claimed exactly W tiles on a B hint and zero on D. The final counter
was 1,488 on B and unchanged on D. CPU/PTX checks passed across all
nine arms for 17 state words, decision fields, risk and trace.
All 70 full 250-step controls passed including forced route combinations
and 357 original plus 10 fresh rollbacks. Restored state and the Fixed16
suffix match bit for bit. Observation 16 remains charged. The checks
apply to separate audits with poisoned buffers, not every timed replay.
