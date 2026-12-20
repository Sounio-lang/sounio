# Prospective Distance+Corridor confirmation · L4 job 44507

**Distance+Corridor met both frozen noninferiority criteria against
Value-W232.** Union denotes the combined rule throughout the data files.

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/README.md) ·
[Paired intervals](summary.csv) · [Interventions](actions.csv) ·
[Batch medians](batches.csv) · [Case partition](members.csv) · [Raw log](ni.log)

| Primary online contrast | Estimate | Paired 95% CI | Required bound | Result |
|---|---:|---:|---:|---|
| Relative throughput | +0.13515% | [+0.00263%, +0.26495%] | lower > −0.5% | pass |
| Ramp regret difference | −1.3135 µs | [−3.9042, +1.3242] | upper < +5 µs | pass |

The reference is Value-W232 within the same run. Positive throughput
changes and negative regret differences favor the candidate. The
percentile intervals use 20,000 paired resamples of whole sequences,
32 draws per family. Only the two online Union bounds were primary.

| Policy | Interventions | Online M/s | Online ramp regret µs | Replay M/s | Replay ramp regret µs |
|---|---:|---:|---:|---:|---:|
| Value-W232 | 3338 | 82.052 | 125.092 | 82.319 | 122.631 |
| Distance | 1424 | 82.169 | 123.979 | 82.370 | 122.802 |
| Corridor | 1393 | 81.897 | 130.424 | 82.024 | 128.707 |
| Distance+Corridor | 2817 | 82.163 | 123.779 | 82.347 | 122.193 |

The prerecording pass generated four CPU decision sequences and placed
them in VRAM before each timing sequence. It was outside the event
intervals. Replayed Union versus replayed Value gave +0.0345% throughput
[−0.1058%, +0.1755%] and −0.438 µs ramp excess [−2.978, +2.153].
For the 4598 of 4800 ramp batches with matching widths, the contribution
to total ramp excess was −0.908 µs online and +0.172 µs in replay.
The paired difference was −1.080 [−4.481, +2.330]. These controls do
not isolate a systematic timing penalty from predictor arithmetic.

Distance alone had a smaller gap against Value than in job 44277.
The new experiment changed seeds and timing layout together, from four
arms and eight rotations to ten arms and ten rotations. It cannot identify
the source of that shift. An exploratory within-run comparison of Union
versus Distance gave −0.00675% throughput [−0.1398%, +0.1267%] and
−0.200 µs ramp excess [−2.959, +2.626]. The incremental benefit of
the corridor remains unresolved.

Commit 008c9aadeb froze the policies and protocol before generation.
The 320 panels used seed offset 131072. All 13,574 records, including
322 eligible cases, were partitioned into 192 disjoint sequences.
Synthetic lanes reuse records within sequences. All 22,016 batches of
65,536 lanes passed separate CPU/PTX audits. The 88,064 online decisions
matched the recorded controls. All 244 full-length checks passed with
357 legacy and 246 new rollback cases. State and the Fixed16 suffix
matched bit for bit with the already charged observation retained.

Job 44507 completed in 01:21:00 on NVIDIA L4. The raw log matched
the worker SHA-256 digest
`0eae89404afa2db5f0c57b8dcbf249a7e9688918006923c43b35254dbb805784`.
