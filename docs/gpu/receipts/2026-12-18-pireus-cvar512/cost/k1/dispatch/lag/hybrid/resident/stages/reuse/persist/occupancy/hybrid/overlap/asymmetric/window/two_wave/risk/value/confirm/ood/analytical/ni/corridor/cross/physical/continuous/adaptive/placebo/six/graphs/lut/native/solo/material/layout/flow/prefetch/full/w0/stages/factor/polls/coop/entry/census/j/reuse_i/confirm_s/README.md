# Frozen I versus S on L4 — interrupted confirmation

The [prospective protocol](protocol.md) requires five panels. At this
checkpoint only 59298, 59314 and 59405 have complete logs. Jobs 59409
and 59412 were submitted before connectivity to the L4 node was lost.
There is no five-panel decision at this checkpoint.

| Three panels only | Wall M decisions/s | D → D µs | D → B µs |
|---|---:|---:|---:|
| I | 85.318 | 703.199 | 823.026 |
| S | 85.417 | 698.853 | 823.246 |

These descriptive values cover 66,048 batches (25,525 D → D, 6,746
D → B). They use only the two mixed layouts with equal weight on
capture slots. All four layouts passed replay-order and endpoint checks.
The three complete jobs passed CPU/PTX parity on defined fields and
bitwise rollback on 679 fresh cases plus 357 shared reference cases
per job under natural and both forced routes. The five undefined prefix
diagnostics remain excluded. No interim arm selection or margin tests.

All five panels were frozen with 67,977 fresh seeds. Following a local
scratch outage the input generator was replayed at low CPU priority
with the original seeds. The first three panels matched their pre-outage
manifests. The native binary was rebuilt with its original diagnostic
path and matched the frozen SHA-256. The Slurm worker independently
regenerates the oracle and checks input and executable hashes before
running. Job 59298 was requeued after a node outage. Only the completed
run is included. The first completed job requested 16 GiB, and the four
remaining requests were reduced to 7,936 MiB based on its measured RSS.

[Freeze](freeze.txt) · [Completed allocations](partial-accounting.txt) ·
[Checkpoint hashes](partial-logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/j/reuse_i/confirm_s/README.md)
