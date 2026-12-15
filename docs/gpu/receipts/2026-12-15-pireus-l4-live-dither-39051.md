<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-l4-live-dither-39051
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: slurm-39051
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-15-pireus-l4-live-dither-39051
-->

# PIREUS L4 live cross-shear and reversible dither (Slurm 39051)

D with symmetric rounding had the smallest final 4D spread on this panel.
Stochastic rounding reduced the accumulated rounding contribution in both
variants, yet D's total spread increased by 20.85% and throughput fell.

## Protocol

Slurm recorded job 39051 on gpuorangefs-r770-proxmox, NVIDIA L4 (sm_89),
COMPLETED, exit 0:0, elapsed 49 s, with the sentinel `FACTORIAL_PASS`.
The run used standalone PTX via the CUDA Driver API and a C CPU reference.
The elapsed time covers the GPU job only. This receipt records a synthetic
experiment outside the native compiler test suite.

The four cells share the [38473 centered input protocol](2026-12-13-pireus-l4-gain2-10m-38473.md)
with seeds 0 through 31, disjoint million-step blocks, and gain 2/32.
The cross-shear runs before both planes and is recomputed from the live
state in each direction. D flips the second plane's chirality on even steps.
Only the six plane shears change rounding rule. Symmetric rounding uses
nearest with ties away from zero. The stochastic rule for signed product p
uses twice the signed magnitude quotient of abs(p) by 131072, incrementing
the quotient before doubling when a uniform 17-bit draw is below the remainder.
The draw is the top 17 bits of the next SplitMix64 output from state
`0xb384736b2bed321e + 6 * (10000000 * seed + t) + slot` modulo 2^64.
Slots 0 through 5 refer to forward order, including during inversion.
Neither increments nor random draws require a reverse tape.

## Endpoint spread and local slopes

Spread is the square root of the sum of population variances over the
32 final four-vectors at each horizon. It differs from trajectory RMS.
Columns use consecutive log-log slopes. Intervals use 10,000 paired
bootstrap resamples of streams (NumPy default_rng seed 39051).

| Variant | Active shear | Spread at 10M | 0.1M–1M | 1M–3M | 3M–10M | Final 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| B symmetric | 15.109% | 518157 | 0.930 | 0.954 | 0.994 | 0.954–1.034 |
| B stochastic | 15.111% | 540870 | 0.924 | 0.952 | 0.990 | 0.959–1.023 |
| D symmetric | 14.916% | 26556 | 0.470 | 0.527 | 0.376 | 0.236–0.526 |
| D stochastic | 14.895% | 32093 | 0.445 | 0.510 | 0.634 | 0.458–0.828 |

Both D intervals include 0.5. The paired final slope difference
(stochastic minus symmetric) in D was +0.258 [0.051, 0.467].
These finite-window estimates do not establish asymptotic growth.

## Decomposition at ten million steps

The CPU analysis propagated the actual stimulus and each run's live shear
through its own unrounded Q16 backbone in double precision. The difference
from the integer state gives the accumulated rounding contribution.
The cosine uses the centered contributions across all streams and coordinates.
Their spreads combine through covariance.

| Variant | Linear spread | Rounding spread | Centered cosine |
|---|---:|---:|---:|
| B symmetric | 411261 | 327444 | −0.029 |
| B stochastic | 539810 | 5638 | +0.183 |
| D symmetric | 32810 | 40373 | −0.755 |
| D stochastic | 32179 | 6167 | −0.110 |

In D, stochastic rounding weakened cancellation. In B, the live shear
sequence changed with rounding. In the orthogonal complement of B's ideal
stationary plane, B's linear spread rose from 38630 to 314884 while its
rounding spread fell from 327434 to 4037. This decomposition is conditional
on each realized trajectory. It does not isolate the effect of changing
rounding with a fixed sequence of increments.

## Kernel rates and checks

Each cell used one warmup and 15 timed pairs in rotating order.
Rates use one million steps divided by the median CUDA event time per
direction. Batch lanes repeat the same 32 streams.

| Variant | 250 × 4000 forward M/s | Reverse M/s | 4000 × 250 forward G/s | Reverse G/s |
|---|---:|---:|---:|---:|
| B symmetric | 699.39 | 668.13 | 10.113 | 10.032 |
| B stochastic | 525.57 | 474.28 | 7.760 | 7.262 |
| D symmetric | 690.29 | 667.75 | 9.971 | 10.058 |
| D stochastic | 525.83 | 475.68 | 7.758 | 7.279 |

- CPU and L4 agreed bit for bit at 512/512 checkpoints (four modes,
  four horizons, 32 seeds). L4 reversed all 512 compressed states exactly.
- All 128 full CPU trajectories returned to their initial 16 words.
  CPU parity and protected-channel checks passed at every forward and
  reverse step, accounting for the prescribed base drive.
- The 256 symmetric checkpoints reproduced the archived B and D controls
  from job 39037. GPU comparisons cover endpoints, not every intermediate word.

## Evidence fingerprints

SHA-256 of the original run artifacts, stored separately from this receipt.

| Artifact | Digest |
|---|---|
| run.log | `f56936a247cb240de3f7f4e1893c1e0af9b06016da3ab97715ad1cdf5e123066` |
| cpu.json | `f759611c510f6fa647c1af85e1bff6b2eba96d8bf8105bf997def5b8281d2a7f` |
| results.json | `366654932896545c12533339be8628fb3f4ff6cf343434368116acd85a675cb8` |
