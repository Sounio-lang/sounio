<!-- docs:meta
topic_id: repo.docs.gpu.receipts.2026-12-15-pireus-d-q16-residues
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: cpu-residue-panels
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.gpu.receipts.2026-12-15-pireus-d-q16-residues
-->

# Predicting D's centered cosine from rounding and phase

This CPU follow-up to [L4 job 39105](2026-12-15-pireus-l4-d-256-39105.md)
uses its disjoint counter formula and live shear at gain 2/32. The C reference
matched integer states and f64 rounding contributions on the first eight
archived streams in both modes at all four archived horizons. The new
streams ran on CPU only. No native compiler or GPU certification is implied.

## What is exact

Center integer states X and the linear propagation L of each realized input
and shear across streams. Set E = X − L, c = cos(X,L), r = ||X||/||L||,
using the flattened four-vectors. Direct expansion gives

`cos(L,E) = (r c − 1) / sqrt(1 + r² − 2 r c)`.

If X and L decorrelate and retain similar spread, this approaches
−1/√2. The shared L in the definition of E induces a negative term.
A negative cosine alone cannot establish beneficial error correction.

The six plane shears quantize kx/65536 to even increments. For parity b,
the residue k(2j+b) mod 131072 repeats after 131072/gcd(2k,131072)
values of j. Increments preserve each input's parity.

| Magnitude | Source parity | Period | Halfway classes per period |
|---|---|---:|---:|
| 32768 | even | 2 | 1 |
| 52429 | odd | 65536 | 0 |
| 43691 | odd | 65536 | 0 |
| 60495 | even | 65536 | 1 |

Class counts do not specify occupancy, signs or temporal correlations.

## First panel

Predictions written locally before streams 256–511 used the geometry
above, informed by 39105. At ten million steps the symmetric cosine was
−0.7011 (95% interval [−0.7355, −0.6633]), near the prediction −0.7071.
Measured c was −0.0529 and r was 1.0763. The cosine was −0.7008 with
cross-shear disabled and −0.0488 with fully stochastic rounding.

The hypothesis that randomizing only −32768 would give an absolute
cosine below 0.25 failed. It gave −0.006 at 100k but −0.736 at 10M.
Reversing its tie bias gave −0.702, and ties to even gave −0.729.
Keeping just one coefficient magnitude symmetric and randomizing all
others yielded the following results at 10M.

| Symmetric magnitude | Observed cosine |
|---|---:|
| 32768 | −0.702 |
| 52429 | −0.711 |
| 43691 | −0.692 |
| 60495 | −0.348 |

## Approximate phase model and separate validation

The magnitudes 52429, 43691 and 60495 divided by 65536 differ from
4/5, 2/3 and 12/13 by 1/327680, 1/196608 and 3/851968 respectively.
Approximate the first two deterministic gains by those rationals.
The last gain crosses rounding boundaries at odd multiples of 65536/3
in the continuous envelope. Averaging uniformly over 13 even input
classes and assuming Gaussian inputs gives an effective regression gain

`12/13 + 4/(13 σ) Σ φ((2j+1)65536/(3σ))`,

where φ is the standard normal density, j runs from 0 to 11 and
σ² = (86 t/4)(1 + (2/3)²). This uses the drive variance, approximate
isotropy and the preceding shear. Stochastic gains retain Q16 values.
For symmetric −32768 a sign-dependent half-tie approximation uses
−1/2 − 1/sqrt(2π·86 t/4). This last approximation is exploratory.

Propagate the joint second moment of the Q16 and effective D systems
under the same unit-variance drive in both phases. Update coefficients
at 10k-step block midpoints and sum the covariance by matrix doubling.
The predictor ignores live shear forcing and explicit noise variance.
It needs no simulated state trajectories. Using constant 12/13 alone
predicted −0.719 for 60495 alone, missing the first-panel result.

After refining the model on the first panel, two forecasts were written
before running streams 512–767. Both met the stated absolute tolerance
of 0.08 at 10M. All unlisted coefficients used stochastic rounding.

| Symmetric magnitudes | Forecast | Observed | 95% interval |
|---|---:|---:|---:|
| 60495 | −0.3733 | −0.3914 | [−0.4375, −0.3430] |
| 52429, 43691, 60495 | −0.7378 | −0.7395 | [−0.7704, −0.7061] |

Intervals use 10,000 stream bootstrap draws (NumPy default_rng 39105).
These are finite-horizon checks at one drive scale. They do not prove
a coefficient-only law, asymptotic behavior or a clinical effect.

## Separately stored evidence

- First panel results.json SHA-256 `1c547be0f95b1bb1de032e5a66d85c5d9d741a32bc7f0fd563e6ecd59c0d83b5`
- Holdout validation.json SHA-256 `519d3438d5c0f62a69bc09082ce75511e8256edcf0573f7f37b4af328e38ab8c`
- Predictor refined.py SHA-256 `9b3d3af72ee62b9099b01ae457b4fffd0ee14e18c5d7ada6096195ca9ef6f350`
