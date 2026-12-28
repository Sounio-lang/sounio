# S passes the three frozen L4 margins against I

S improved pooled wall throughput by 0.132% across the five independent
synthetic panels and was faster in every panel. The advantage is small
relative to slot effects. Prefer S for this workload. The experiment
leaves production dispatch unchanged.

| Primary paired contrast | Estimate | 95% interval | Strict criterion | Result |
|---|---:|---:|---|---|
| S wall gain | +0.1318% | +0.0619 to +0.2159% | lower > 0% | PASS |
| D → D time saved | 3.413 µs | 1.378 to 8.545 | lower > 0.5 µs | PASS |
| D → B time added | 0.138 µs | −1.431 to 1.112 | upper < 2 µs | PASS |

| Entry | Wall M decisions/s [95% CI] | D → D µs | D → B µs |
|---|---:|---:|---:|
| I | 85.352 [84.690, 86.016] | 702.289 | 821.848 |
| S | 85.465 [84.798, 86.127] | 698.876 | 821.986 |

The D → B interval allows small costs and savings. The result establishes
the specified cost margin for this sample. Job and seed effects vary
together on one L4. The [protocol](protocol.md) and [freeze](freeze.txt)
precede submission. The paired percentile bootstrap uses 50,000 draws
over job-panel pairs and sequences within six families. Each sequence
keeps both directions and all four layouts together. The primary estimate
pools elapsed times with equal slot weighting in ISSI and SIIS. Wall time
includes map, reset, dispatch and fence. Event latency excludes map.

## Physical slots

S relative to I lost 0.269% in ISSI and gained 0.535% in SIIS. Inner
slots relative to outer slots lost 0.384% in IIII and 0.384% in SSSS.
The controls demonstrate a slot effect larger than the pooled gain.
Neither control was subtracted from the primary estimates. See the
[contrasts](results.csv), [slots](slots.csv) and [panel rates](jobs.csv).

## Validation and recovery

The five panels contain 67,977 fresh seeds, 960 sequences and 110,080
batches, including 42,505 D → D and 11,144 D → B. All complete jobs
passed CPU/PTX parity on defined state, outputs, traces and routing.
Five undefined prefix diagnostics remain excluded. The 250-step natural
and forced B/D tests passed bitwise rollback for 1,151 new cases plus
357 fixed reference cases repeated per job. Audit uses ISSI, and all
timed layouts check endpoints outside timing. The parser verified the
expected capture-slot and replay assignments in every timing row.

The first three panels were checkpointed in 127cebde80. After the
original scratch outage their regenerated inputs matched the manifests.
The host was reproduced with the original diagnostic path and matched
the frozen executable hash. Job 59298 was requeued. The first completed
job requested 16 GiB. Remaining jobs requested 7,936 MiB.

Job 59409 timed out during a node outage. Jobs 59412 and 59667 exited
with code 11 during device initialization with 372 MiB initially free.
A co-resident inference service was paused before timed measurement in
59668 and remained paused through 59677. Those two complete jobs used
the same inputs, schedule and binaries as their respective original
submissions. No incomplete run contributed any timing data.

[Slurm](accounting.txt) · [Retry history](attempts.psv) · [Logs](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/j/reuse_i/confirm_s/README.md)
