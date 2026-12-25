# W0 stage profile and paired forced-route controls on L4

On 11,201 natural D to B transitions, W0 took 925.121 µs per graph.
Forcing B on the same snapshots took 769.962 µs and forcing D took
795.679 µs. The paired excess was **155.159 µs [153.228, 157.131]**
over B and **129.442 µs [124.519, 134.225]** over D. These CUDA event
contrasts exclude the map copy and use the original graph without
internal markers. The D to B excess over B contributes 15.788 µs
[15.088, 16.502] per batch across the full schedule. This is a
counterfactual comparison, not an achieved speedup.

## Where time goes on natural D to B inputs

| Marker span in µs | W0 | Always B | Always D |
|---|---:|---:|---:|
| Persistent B | 2.628 | 741.000 | 2.536 |
| StartD | 177.091 | 3.662 | 322.438 |
| Join | 2.733 | 3.121 | 2.738 |
| Retry B | 724.636 | 2.540 | 2.455 |
| Retry D | 3.708 | 3.661 | 3.542 |
| FinishD | 3.803 | 3.836 | 455.330 |

The persistent kernel exits early on a D prior. Retry B runs the same
worker after the join. It takes 724.636 µs [717.841, 731.515], or
722.096 µs [715.300, 728.975] beyond the guarded retry in always B.
The active retry is 16.364 µs faster [15.107, 17.641] than the active
first call in always B. Combining both B calls gives −16.276 µs
[−17.557, −15.014]. The largest positive difference is StartD at
+173.429 µs [172.487, 174.308]. The marked graph contrast is +156.208 µs.
Its difference from the original graph contrast is +1.049 µs
[−0.863, 2.814].

The 168.713 µs probe branch includes scheduling of its trailing marker
and overlaps the work stream. Only the join span enters the serial
breakdown. Marker spans include instrumentation and scheduling. They
do not measure exclusive device instructions. Always B and always D
carry their own prior routes. Changing that prior and the executed path
together cannot identify the gain from removing StartD alone.

## Full schedule and checks

Uninstrumented chain throughput was 84.855 M/s [84.154, 85.555] for W0,
81.552 M/s for always B and 81.702 M/s for always D. Internal markers
added 5.218 µs [4.131, 6.294] per W0 batch on average. The paired
[protocol](protocol.md) uses 50,000 hierarchical draws over five
job-panel pairs and six sequence families on one L4.

Jobs 55278, 55281, 55284, 55288 and 55291 passed. Each used the original
CPU snapshots, lane maps and frozen workers. All three routes passed
the defined state, output, trace and probe checks on 110,080 batches
per route with the [parent exclusions](../README.md). All six graphs
passed warmup and endpoint checks. All recorded prior, current, retry
and width fields matched. Full 250-step controls passed bit for bit
for the 1,150 fresh rollbacks and 357 reference cases repeated per panel
under each route.

Pilot 55255 exhausted host memory. We cancelled the remaining pilot
submissions and cached the elapsed-time symbol and result buffer after
the chain fence. No pilot data enter these estimates.

[Stage intervals](stages.csv) · [Paired contrasts](contrasts.csv) ·
[Chain rates](chain.csv) · [Jobs](jobs.csv) · [Slurm](accounting.txt) ·
[Log checksums](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/README.md)
