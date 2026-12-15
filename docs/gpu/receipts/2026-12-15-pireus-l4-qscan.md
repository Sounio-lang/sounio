<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-l4-qscan
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: slurm-39116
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

## Results from Slurm 39116

Forecasts were committed and pushed at fc150af3003f65e92868ae4d9c44e52bc0b30b58
before CPU or L4 simulation. The standalone PTX run completed on NVIDIA
L4 sm_89, exit 0:0, elapsed GPU job time 82 seconds, QSCAN_PASS.
Across 161 checkpoints, all 412,160 compressed states matched the C
reference exactly. All 2,560 reverse runs from 10M recovered the initial
compressed state. Coherence uses GPU integer states and the CPU f64
reference conditional on the realized drive and shear.

| Q | S observed | R observed | R observed 95% interval | R final cosine |
|---|---:|---:|---:|---:|
| 12 | 1116 | 262144 | 220436–311744 | 0.739 |
| 14 | 1116 | 220436 | 220436–240388 | 0.095 |
| 16 | 1116 | 5931642 | 5439340–6468502 | −0.031 |
| 18 | 1116 | 4194304 | 4194304–4194304 | −0.125 |
| 20 | 1116 | censored | censored | 0.943 |

S intervals were 940–1328 for every Q. Intervals are grid percentiles
from 10,000 common bootstrap draws of 256 streams with replacement
(NumPy default_rng 39116, multinomial weights). A one-point interval
reflects the grid resolution. All S crossings fell between samples
1024 and 1116. The model scored 5/5 on S and 4/5 on R under the
predeclared factor-of-two or matched-censoring rule. The R16 and R18
point predictions exceeded the respective bootstrap upper limits.

R12 was the failed prediction. Coherence reached 0.345 at 404282 steps
and returned above 0.5 at 1143480. The predicted minimum was 0.790.
The first-crossing statistic alone misses this recovery.

Within each arm, Q18 and Q20 had identical GPU integer checkpoint hashes.
A separate CPU check compared the rounded increments at every step
for the three non-half magnitudes. The half coefficient is exact and
uses the same tie decisions in the pair. Thus the R18 versus R20 split
arises from the precision-specific linear references. This measures
agreement with each reference, not a difference in integer trajectories
or evidence of instability. Conclusions are limited to the measured
streams, input scale and horizon.

Separately stored evidence (SHA-256)

    ef7fb3798ac5aa6f043f74ea5d4920f7bbad5eac2a089ac1b86d01d2dc7b19e5  results.json
    37ba92b21827597581b10daa4138ec5c8dfc5d152b02c909ce342ec59c0d3006  run.log
