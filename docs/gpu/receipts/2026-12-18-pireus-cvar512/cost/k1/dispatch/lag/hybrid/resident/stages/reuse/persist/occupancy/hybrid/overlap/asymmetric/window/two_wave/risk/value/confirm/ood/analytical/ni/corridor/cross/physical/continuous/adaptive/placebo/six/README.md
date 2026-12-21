# Six Flow launches · NVIDIA L4 job 48111

No treatment achieved all three targets together. Sync released within
41 µs and all 464 blocks cancelled on every B → D diagnostic replay.
Its B → B excess was 12.53 µs. Priority had the best measured throughput
and complete cancellations, but released at 71.33 µs. Its B → B excess
was 5.27 µs with a paired 95% interval spanning the 5 µs target.

![Launch tradeoffs](six.png)

| Arm | Extra B → B µs vs Flow | B → D release µs | All 464 cancelled / 1440 | M decisions/s | Δ M/s vs Flow |
|---|---:|---:|---:|---:|---:|
| Flow | 0 | 267.76 | 795 | 67.59 | 0 |
| Placebo | 26.37 [25.52, 27.24] | 38.99 | 1440 | 70.21 | +2.62 [2.01, 3.33] |
| Event | 1.37 [0.48, 2.22] | 273.76 | 793 | 67.46 | −0.13 [−0.61, 0.45] |
| Sync | 12.53 [11.68, 13.47] | 39.54 | 1440 | 71.25 | +3.66 [3.06, 4.36] |
| Priority | 5.27 [4.46, 6.07] | 71.33 | 1440 | 71.45 | +3.86 [3.26, 4.55] |
| Reserved | 90.28 [89.11, 91.46] | 295.87 | 809 | 62.92 | −4.67 [−5.27, −4.02] |

## What changed with the host wait

With the same extra event, waiting moved publication earlier by
234.22 µs [215.95, 253.03] versus Event and saved 244.77 µs
[223.78, 263.04] in primary B → D latency. The wait cost 11.16 µs
[10.31, 12.13] on B → B. Sync saved 13.84 µs [12.88, 14.72] on
B → B versus the full placebo. The GPU tree and four-byte copy were
unnecessary for complete cancellation in this panel.

In an exploratory paired comparison, Priority gained 0.20 M/s
[0.07, 0.32] versus Sync. It saved 7.26 µs [6.28, 8.39] on B → B
and cost 11.83 µs [7.10, 17.71] on B → D. Their ramp difference
was −0.43 µs [−2.74, 2.23]. The highest priority available was −5.
Reserved requested 12288 dynamic bytes per worker block. The device
reported occupancy limits of eight blocks per SM normally and five
with the reservation for each of the three Flow worker binaries.

Reported publication is relative to the first active worker CTA and
uses the pre-release marker. On the historical Flow-selected subset
of 152 new D cases, Sync and Placebo published at 39.69 and 39.32 µs.
Across all 480 D cases, Sync's release interval was [39.30, 39.77] µs.
The 41 µs reference has no fitted equivalence tolerance. Timestamped
runs use separate diagnostic cubins and change absolute timing.
For example, Sync took 942.82 µs in those runs versus 1102.76 µs
in primary D cases. Complete cancellation is an observed count,
not a guarantee for uninstrumented or future runs.

## Audit

Protocol frozen at 6c4588a0d9. All four blocks passed. The 13591
fixture seeds were disjoint from both training cohorts and the two
preceding holdouts. The original 192 templates generated 22016 batches.
The previous Value-only filter selected 1953 batches in 131 sequences,
including 1473 B → B, 480 B → D and 561 ramp cases. Throughput
includes the launch treatment on that subset. Intervals resample whole
sequence IDs jointly in six families, 20000 draws, marginal 95%.

The runner passed 11718 separate uninstrumented prefix audits.
Natural and forced 250-step controls reproduced all 357 legacy and
207 fresh rollbacks bit for bit for each arm. The 8640 diagnostic
replays checked the D route and recorded counts and globaltimer
extrema. A clean rebuild matched the frozen build hashes.

[Effects](effects.csv) · [Stage contrasts](stages.csv) ·
[Counts](cancellations.csv) · [Timestamps](stamps.csv) ·
[Batch medians](observations.csv) · [Job](job.log) · [Hashes](logs.sha)

[Protocol](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/README.md)
