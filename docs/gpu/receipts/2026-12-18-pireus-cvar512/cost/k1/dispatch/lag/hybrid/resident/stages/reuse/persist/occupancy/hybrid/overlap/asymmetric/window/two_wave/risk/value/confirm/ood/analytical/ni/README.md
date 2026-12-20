# Distance versus frozen Value-W232 on L4 · Slurm 44277

**Distance did not meet either noninferiority criterion.** The throughput
estimate was inside the margin, but its interval extended below −0.5%.
The entire ramp excess interval exceeded 5 µs per batch.

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/README.md) ·
[Raw log](ni.log) · [Paired intervals](summary.csv) · [Sequences](sequences.csv) ·
[Batch medians](batches.csv) · [Partition](members.csv) · [Tested hashes](tested.sha)

| Endpoint | Value-W232 | Distance | Distance relative to Value, paired 95% CI | Required bound |
|---|---:|---:|---:|---:|
| Global M decisions/s | 93.2745 | 92.9634 | −0.3335% [−0.5366%, −0.1374%] | lower > −0.5% |
| Ramp regret µs/batch | 114.887 | 122.932 | +8.045 [5.042, 11.031] | upper < 5 |

Distance cost an extra 2.351 µs per batch overall [0.961, 3.802].
It intervened 1,400 times versus 3,356 for Value (58.3% fewer).
Descriptive ramp excess by family was 12.81 µs for density, 9.26 for
grouping, 4.36 for sparse, 3.13 for reversal and 10.66 for boundary
oscillations. Each family contributed 960 ramp batches. The abrupt-only
family contributed to global throughput.

Commit fcc5b58933 fixed both rules, the generator and both gates before
[panel generation](generation.txt). The seed offset of 65,536 separates
all 13,640 records from the original seed range within each of 320
panels. The 330 eligible records were distributed among 192 disjoint
sequences. Each of 48 workload templates was used four times with fresh
streams and randomization. Synthetic GPU lanes reuse records within
sequences. Intervals use 20,000 paired whole-sequence resamples stratified
by family, with batch weighting. This inference is conditional on the
synthetic workload and device. The four-arm protocol used eight balanced
timings and two warmups. Compare policies within this run.

Job 44277 completed in 30 min 20 s on NVIDIA L4. All 22,016 batches of
65,536 lanes passed CPU/PTX audits of state, decision fields, traces,
queue and predictor history. Offline replay verified 44,032 predictions.
All 64 full-length controls passed, covering 357 legacy and 216 new
rollback cases. Restored state and Fixed16 suffix matched bit for bit
with the already charged observation retained. The raw log matched the
worker SHA-256 digest
`81528dd78fe3b5b0bc61746864be4f39db156eae40ba63faa53bbf8b89dfc237`.
