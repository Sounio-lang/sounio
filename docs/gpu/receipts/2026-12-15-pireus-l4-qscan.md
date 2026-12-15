<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-l4-qscan
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: prospective-model
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-15-pireus-l4-qscan
-->

# D phase coherence across Q12 through Q20

## Prospective protocol

Frozen before simulation. Use 256 fresh [39105](2026-12-15-pireus-l4-d-256-39105.md)
streams 768–1023, paired across all arms, live shear 2/32 with fixed quantizer.
Round the D lift coefficients (−1/2, 4/5, ±2/3, ∓12/13) to Q fractional bits.
Keep the state lattice and the even increments fixed. S uses symmetric
rounding throughout. R uses counter-based stochastic rounding only for
the two −1/2 applications, which changes only exact ties.

Primary coherence is the signed cosine of centered integer X and linear L
four-vectors stacked across streams. L follows the corresponding quantized
coefficients in double precision with the same realized forcing.
Loss horizon is the first of two consecutive sampled values ≤0.5.
No such pair by ten million means censored. The sampling grid is
2 × round(2^(k/8)/2), k=32..186, plus 100, 1k, 10k, 100k, 1M, 3M, 10M,
sorted and deduplicated. Report ratios and paired stream bootstrap
uncertainty. Score a forecast within a factor of two or both censored.
This is a first crossing, not a claim of irreversible loss.

| Q | S predicted steps | R predicted steps |
|---|---:|---:|
| 12 | 1000 | censored |
| 14 | 1000 | 220436 |
| 16 | 1000 | 7053950 |
| 18 | 1000 | 4573920 |
| 20 | 1000 | censored |

The [residue approximation](2026-12-15-pireus-d-q16-residues.md) now applies
the Gaussian threshold sum to all three non-half magnitudes with signed
quantization offsets, local input scales and adaptive time blocks.
It propagates joint second moments without explicit rounding noise or
cross-shear forcing. Q16 has prior exploratory data on other streams.

SHA-256 fingerprints of the pre-run files

    90185edc40c49cedbcf78db8ea40f38112522ef6afac48970309f694da3294e2  predict.py
    1f7f37fe4b78f4ec8eded63a474817a992279eb46346e9f29ebc472749cd4dc2  forecasts.json
