# W0 bounded StartD waves on NVIDIA L4

Keep I for this mix. Against N its warp entry check costs 3.71 µs
[2.80, 4.60] on D → D and saves 106.98 µs [105.63, 108.31] on D → B.
Wall throughput rises 1.261% [1.145, 1.373]. All six bounded grids
reduce throughput relative to I under paired comparisons.

| Arm | D → D µs | D → B µs | Wall M decisions/s [95% CI] |
|---|---:|---:|---:|
| N | 690.15 | 918.31 | 84.889 [84.192, 85.582] |
| I | 693.86 | 811.33 | 85.960 [85.283, 86.636] |
| L232 | 721.51 | 799.55 | 85.038 [84.403, 85.673] |
| L464 | 743.75 | 808.10 | 84.076 [83.454, 84.695] |
| L580 | 734.93 | 810.07 | 84.344 [83.714, 84.974] |
| K672 | 721.48 | 812.15 | 84.847 [84.212, 85.481] |
| L696 | 735.98 | 835.59 | 84.072 [83.454, 84.689] |
| M672 | 719.10 | 809.18 | 85.060 [84.420, 85.700] |

K is the 672-block point in L. These graphs schedule a separate
suffix after joining the probe. M folds that work into RetryD.
The cap counts speculative blocks launched. Residency was not measured.
Guarded launches contribute to elapsed time even when their bodies exit.

| Relative to I | Extra D → D µs | Saved D → B µs | Wall rate change % |
|---|---:|---:|---:|
| L232 | 27.65 [26.37, 29.04] | 11.78 [10.55, 12.87] | −1.072 [−1.195, −0.955] |
| K672 | 27.62 [26.71, 28.61] | −0.82 [−1.63, −0.04] | −1.294 [−1.417, −1.182] |
| M672 | 25.24 [24.21, 26.29] | 2.15 [0.87, 3.47] | −1.047 [−1.153, −0.945] |

M gains 0.212 M/s [0.151, 0.275] over K. Against I it saves
3.05 µs on B → B and 5.31 µs on B → D. D → D alone contributes
9.75 µs of extra time per mixed batch (42,516 of 110,080 batches).
After savings on the other three routes, mean graph time increases
7.74 µs [6.81, 8.68]. Wall time increases 8.07 µs [7.29, 8.87].

## Measurement and checks

Jobs 57727, 57730, 57733, 57736 and 57739 replayed the five frozen
synthetic panels (960 sequences). Two CUDA event passes measure graph
latency excluding map. Two separate wall passes include map, reset,
dispatch and fence. Capture, uploads and validation are outside timing.
See the [protocol](protocol.md) for order balancing and the 50,000
paired hierarchical bootstrap draws. Intervals are pointwise. The sweep
is exploratory and job and panel vary together on a single GPU.

All eight arms passed the CPU/PTX checks on defined outputs and
timed endpoints. Five undefined diagnostics are excluded. The 250-step
bitwise rollback checks passed on natural and forced B and D routes
with 1,150 panel cases across jobs and the same 357 reference cases
repeated per job. All 12 new sm_89 kernels used 164 registers with
zero spills. The production dispatch remains unchanged.

[Rates](rates.csv) · [Paired differences](contrasts.csv) · [Jobs](jobs.csv) ·
[Slurm](accounting.txt) · [Assembly](assembly.txt) · [Log hashes](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/stages/factor/polls/coop/entry/census/j/waves/README.md)
