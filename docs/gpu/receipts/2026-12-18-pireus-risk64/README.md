# Frozen risk-sensitive and late-only Bellman policies on L4

Neither new policy established a joint improvement in mean and tail
feasible regret over either reference. Late15 reduced the downside of
deviating from Fixed16 relative to 8RB. Fixed16 remains the operational
reference on this synthetic distribution.

## Design

Commit 16b002eb7 locked the [protocol, weights and kernel hashes](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/risk64/)
before evaluation. Risk uses the 32 development panels from the
[original ablation](../2026-12-17-pireus-bellman/). It adds a penalty
equal to one quarter of the difference in excess RMSE above Fixed16
plus 16, comparing stopping now with following the later policy. The
ordinary one-step contrast against that continuation is clipped at ±16
before adding this penalty. The penalty is a risk surrogate. Late15
defers through 14, then applies exactly the original 8RB age-15 tree.
Neither policy receives future information at inference.

The 64 new panels 124–187 include 64,768 synthetic ABABC streams.
Their noise blocks are disjoint from panels 0–123. The matched test
replays identical Fixed16 histories and inputs at B return and novel C
for four policies and seven forced ages. Feasible regret subtracts the
best first-250 RMSE available from the first error crossing through
age 16. Pooled RMSE combines SSE before taking the square root.
ES95 integrates the highest 5% of the empirical distribution, including
fractional boundary mass. Each policy contributes its own worst tail.

## Novel C crossings

| Policy | Mean feasible regret | ES95 regret | Pooled RMSE | All C pooled RMSE |
|---|---:|---:|---:|---:|
| Fixed16 | 2.491 | 31.112 | 212.301 | 387.098 |
| 8RB | 2.765 | 36.359 | 212.594 | 387.105 |
| Late15 | 2.602 | 33.351 | 212.575 | 387.105 |
| Risk | 2.746 | 35.955 | 212.888 | 387.112 |

There were 2,749 crossings. The table below uses candidate minus
reference, so negative differences favor the candidate. Intervals
are simultaneous 95% intervals across the eight primary contrasts.

| Pair | Δ mean regret | Δ ES95 regret |
|---|---:|---:|
| Late15 − Fixed16 | +0.112 [−0.084, 0.308] | +2.239 [−1.495, 5.973] |
| Late15 − 8RB | −0.163 [−0.476, 0.150] | −3.009 [−8.540, 2.523] |
| Risk − Fixed16 | +0.255 [−0.046, 0.557] | +4.843 [−0.535, 10.221] |
| Risk − 8RB | −0.019 [−0.326, 0.287] | −0.404 [−5.889, 5.080] |

Each of 10,000 bootstrap draws resamples paired streams (seed 41811).
Simultaneous intervals use the maximum absolute centered deviation
standardized by each contrast's bootstrap SD. Pointwise percentile
intervals and paired panel resampling are in [contrasts.csv](contrasts.csv).
Risk versus Fixed16 has pointwise intervals above zero for both
primary metrics. Both simultaneous intervals include zero. All
intervals condition on the frozen policies.

### Secondary downside relative to Fixed16

Harm is max(0, policy RMSE − Fixed16 RMSE). Ties and wins enter
as zero. This metric measures extra loss from intervention. Feasible
regret also charges the cost of missed opportunities to intervene.

| Policy | ES95 harm | P99 harm | Maximum harm | Harm >16 | Early decisions |
|---|---:|---:|---:|---:|---:|
| Fixed16 | 0 | 0 | 0 | 0 | 0 |
| 8RB | 12.801 | 12.006 | 114.893 | 22 | 830 |
| Late15 | 3.149 | 0.126 | 177.252 | 5 | 95 |
| Risk | 11.501 | 9.844 | 177.252 | 14 | 1,018 |

Late15 reduced ES95 harm by 75.4% versus 8RB. The paired difference
was −9.652 [−14.090, −5.185] and the panel interval was
[−14.079, −5.190]. Its 57 wins saved 125.88 summed RMSE units while
38 losses cost 432.85. The worst individual loss increased. Risk
stopped 689 times at 14 and 329 at 15. Its ES95 harm difference
versus 8RB was −1.300 [−5.536, 3.094]. There is no guarantee of
safety for individual streams.

Only 20 B returns crossed. Late15 always waited to 16 there. Risk
and 8RB took two early actions each. Evidence on B is sparse.
See [metrics](metrics.csv), [age counts](stops.csv), [paired counts](counts.csv)
and [simultaneous intervals](simultaneous.csv).

## Continuous L4 throughput

Billions of attempted samples per second. Median of four panel rates
(124, 145, 166, 187), each based on 42 resident groups after warmup.
Order rotates across panels. Uploads, setup and checks are excluded.
Short windows repeat 256 distinct inputs across 4,000 lanes.
The [panel rates](throughput.csv) share one allocation.

| Lanes × length | Launch | Fixed16 | 8RB | Late15 | Risk |
|---|---|---:|---:|---:|---:|
| 4,000 × 250 | Async | 8.5577 | 8.6207 | 8.5115 | 8.5873 |
| 4,000 × 250 | Replay | 8.6202 | 8.6636 | 8.5662 | 8.6484 |
| 250 × 4,000 | Async | 0.6903 | 0.6959 | 0.6874 | 0.6959 |
| 250 × 4,000 | Replay | 0.6908 | 0.6963 | 0.6878 | 0.6961 |

## Provenance and recovery

The transport dropped during job 41472. That job timed out and
was excluded. Snapshot blocks were saved on the node, including
regeneration of the first two blocks with the same CPU generator.
Job 41476 replayed all 88 matched batch launches on the L4. The
complete archive was recovered from the node and verified against
its SHA-256. Job 41473 completed all 64 continuous timing cases on
the L4. Its timing logs and hashes arrived intact. The transfer of
the compressed CPU scores was truncated, so CPU job 41484 reproduced
the panel 187 score rows. All four table hashes and 16 score hashes
matched the original timing log, as did the overlapping bytes.
No timing values were reconstructed. See [Slurm accounting](jobs.txt).

The two completed L4 jobs checked 3,261,724,672 i64 audit fields
plus the separate live states against the CPU with no mismatches.
Continuous scores showed only the two expected rollbacks at windows
95 and 245. Offline replay reproduced all six tables byte for byte.

## Offline audit

From the repository root with NumPy installed, run the following.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/risk64
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-risk64
d=$(mktemp -d)
tar xJf "$r/evidence.tar.xz" -C "$d"
cd "$d"
OPENBLAS_NUM_THREADS=1 python3 "$p/analyze.py"
python3 "$p/test_tail.py"
for f in metrics contrasts simultaneous throughput counts stops; do
    cmp "$f.csv" "$r/$f.csv"
done
```
