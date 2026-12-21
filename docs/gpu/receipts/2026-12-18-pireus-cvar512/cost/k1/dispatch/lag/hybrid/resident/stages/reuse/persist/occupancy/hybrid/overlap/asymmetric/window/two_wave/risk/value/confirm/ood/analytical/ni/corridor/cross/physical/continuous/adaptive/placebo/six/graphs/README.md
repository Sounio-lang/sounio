# Probe priority sweep · L4 job 48722

No configuration reached the 41 µs publication target. GP2 (CUDA
Graphs with Probe-first at −2) had the earliest mean release at
41.897 µs [41.613, 42.148]. It saved 1.68 µs [1.05, 2.21] on B → B
versus direct priority 0 and completed all 464 cancellations on
1587/1587 B → D diagnostic replays. Throughput exceeded direct −5
by 0.621 M decisions/s [0.389, 0.919].

![Sweep results](graphs.png)

## Selected comparisons

D is direct, P is direct Probe-first, G is a graph with the original
order and GP is a graph with Probe-first. The digit is the absolute
priority of the probe. Other kernels run at zero.

| Arm | B → B delta µs vs D0 | Release µs | All 464 / 1587 | M decisions/s |
|---|---:|---:|---:|---:|
| D0 | 0 | 287.01 | 837 | 62.43 |
| D5 | +3.43 [2.36, 4.60] | 75.04 | 1587 | 67.00 |
| P5 | +1.46 [0.93, 2.06] | 43.57 | 1587 | 67.46 |
| G3 | −3.35 [−3.87, −2.77] | 44.21 | 1587 | 67.73 |
| GP2 | −1.68 [−2.21, −1.05] | 41.90 | 1587 | 67.62 |
| GP5 | −1.91 [−2.49, −1.26] | 41.98 | 1587 | 67.64 |

G3 had the highest point throughput, 0.731 M/s [0.500, 1.030] above D5.
The 12 graph rates ranged from 67.59 to 67.73 M/s. The sweep does
not establish a unique best priority. All graph and direct Probe-first
arms had a positive lower paired throughput endpoint versus D5 and a
B → B upper cost endpoint below 5 µs. All arms except D0 had perfect
observed cancellation. D4 also missed the B → B cost limit (upper
endpoint 5.38 µs).

At −2, adding Probe-first to graph replay moved publication earlier
by 2.37 µs [2.11, 2.62] but added 1.64 µs [1.19, 2.12] to B → B
relative to G2. The GP2 probe began 6.03 µs before the earliest
worker CTA and took 47.91 µs to reach the pre-release marker. The
copy is shortened from 12 to 8 bytes to avoid a race, which is part
of the measured treatment. Median primary graph capture through
upload submission cost 47.28 µs per instance (48 instances). Actual
device upload completion is excluded from both host setup and
steady-state replay time.

## Scope and validation

Protocol d2083ead24, 13460 new fixtures disjoint from the five
previous panels. Of 22016 batches in 192 schedule templates, 2001
met the previous Value-only criterion in 131 sequences, including
1472 B → B, 529 B → D and 565 ramp batches. Timing includes dispatch
and replay, excluding candidate selection and restoration. Intervals
are marginal percentile 95% estimates from 20000 paired bootstrap
draws of sequence IDs stratified by family. Reporting the fastest
observed cells does not adjust for selection over 24 arms.

All four blocks passed. Verified 288 graph instances including kernel
node priorities, 48024 separate uninstrumented prefix audits and
38088 instrumented D replays. All 24 arms matched CPU state and
reproduced 357 legacy and 234 new rollbacks bit for bit on 250-step
natural and both forced routes. The diagnostic binaries measure
publication and cancellation separately from primary latency.
Complete cancellation in those replays does not guarantee future
behavior. A clean rebuild reproduced all frozen build hashes.

[All 24 configurations](screen.csv) · [Paired effects](effects.csv) ·
[Stages](stages.csv) · [Cancellations](cancellations.csv) ·
[Graph setup](setup.csv) · [Batches](observations.csv) ·
[Raw timing summaries](stamps.csv) · [Job](job.log) · [Hashes](logs.sha)

[Protocol](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/README.md)
