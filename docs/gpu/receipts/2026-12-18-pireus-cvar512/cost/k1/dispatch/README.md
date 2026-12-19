# H16K1 dispatch on L4

[Protocol and reproduction](../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/README.md).
Development [log](dev.log), [medians](dev.csv), [hashes](dev.sha).
Prospective [log](test.log), [medians](test.csv), [hashes](test.sha).
B uses direct maximum. D adds a device queue. All timings are CUDA
event microseconds on L4, sm_89. The timed adaptive path includes its
probe and synchronous readback, with the host decision between events.

Job 42828 exhausted available VRAM before measurement. Job 42831
used shorter trace storage for 16 steps, reproducing 357 rollbacks on
21,835 unique C crossings. Commit 600b09aa8d froze the [policy](policy)
and executable before generation. The first generator read lane zero
instead of lane i during extraction. Job 42836 failed the population
assertion before timing. Only the generator offsets changed. Jobs
42837–42840 regenerated panels 1532–1547 with the corrected offsets.
Job 42841 used identical sweep and kernel hashes to 42831. Both
measurement jobs completed with exit code zero.

Of 16,192 new synthetic streams, 688 matched C crossings, including
14 eligible cases and 11 rollbacks. Each arm matched the CPU for
each checked lane. The 250-step verification matched all 11 rollback
identities and final states, with adaptive pinned to B for this control.
The CPU checked Fixed16 boundary, suffix forecasts and state after
rollback, excluding the forecast already served at step 16. The 16-step
grid checks prefix state, decisions, forecasts, maximum and budget,
sampled probe counts and queue membership. Repeated cases increase
batch size but do not add independent evidence.

## Crossover

![Development throughput gain of D over B](dispatch.png)

Development used 418 cells. In the shuffled 2.2% column D first beat B
at 32,768, between the 16,384 and 32,768 measurements. Grouping the
same density by warp delayed the first observed win to 262,144.
The new natural-order replay also switched from B to D at 32,768.
At that size B, D and adaptive took 334.336, 315.104 and 364.672 us.
At 65,536 they took 595.008, 475.328 and 523.328 us. Thus adaptive
first materially beat B at 65,536. These are sampled brackets. Timing
noise and nonmonotone density effects preclude a universal threshold.

## Prospective validation at 16 steps

| Schedule | Correct fastest path | B M/s | D M/s | Adaptive M/s | Best per cell M/s |
|---|---:|---:|---:|---:|---:|
| Grid | 228/242 | 86.468 | 87.771 | 94.070 | 97.867 |
| Shuffled | 113/121 | 76.471 | 85.294 | 90.567 | 94.135 |
| Grouped | 115/121 | 99.472 | 90.395 | 97.856 | 101.907 |
| Natural order | 11/11 | 88.518 | 116.785 | 121.054 | 127.246 |

Rates divide total decisions by summed per-cell medians. Correctness
of path selection compares B and D alone. The adaptive grid time was
4.04% above the sum of the faster fixed-path medians, of which 0.28
percentage points came from choosing slower paths. Median adaptive
minus selected fixed latency was 47.44 us in 88 probed grid cells.
This difference includes timing variation. The grouped grid favored
always B over adaptive by 1.62% in adaptive throughput relative to B.
No production dispatch, compiler changes or host feature timing here.
