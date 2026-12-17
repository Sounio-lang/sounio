# PIREUS sequential selection on NVIDIA L4

Synthetic experiment. [Protocol, rule and frozen seeds](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/probes/README.md)
at 40fd1ed68. The selected policy affects all 368 windows, including
learning. The fork at the second B (window 224) gives the two arms
identical state at that point. V3 refits on a known switch and V4
retrieves the stored fit. The score includes the probe, with no
retrospective correction of its errors.

## Return to B, first 250 observations

| Probe | Fork V3 | V4 | Relative reduction | Paired 95% interval |
|---|---:|---:|---:|---:|
| 2 | 515.275 | 509.357 | 1.15% | 0.51–1.94% |
| 4 | 328.729 | 305.016 | 7.21% | 4.95–9.78% |
| 8 | 179.242 | 122.531 | 31.64% | 26.83–36.18% |
| 16 | 157.485 | 147.284 | 6.48% | 5.73–7.23% |
| 32 | 203.173 | 201.639 | 0.76% | 0.65–0.87% |
| Sequential | 332.660 | 314.306 | 5.52% | 3.41–7.99% |

We kept the same 1012 new streams for each comparison, pooling SSE
before taking square roots. The percentile bootstrap resampled within
20 shape, amplitude and noise strata (10000 replicates, seed 39574).
Intervals are pointwise. The three timing allocations use those same
streams. Their replicas do not increase the statistical sample size.
See [paired estimates](paired.csv) for both fork and online results,
including absolute differences, and [per-seed data](B.csv).

The lowest V4 error was at 8 samples. Its absolute paired RMSE reduction
against fork V3 was 56.711 (95% interval 46.286–67.746). Of 1012 seeds,
755 improved, 237 tied, and 20 worsened. V3 alone had its lowest error
at 16. The best observed V4 setting reduced error 61.02% relative to
sequential V4 (57.03–64.42%) and 39.23% relative to fixed 32. Those
cross-policy comparisons include changes in training history. The choice
of 8 as winner is exploratory, without a multiplicity correction.

### Where sequential lost accuracy

The sequential rule observed 19.70 samples on average. Its median was
32. It reached the cap in 567 streams. In the 247 streams stopping at
2, the sequential V4 RMSE was 548.52, compared with 133.93 on the same
streams at fixed 8. This subgroup contributed 74.34% of sequential V4
SSE. Only 59 of the 247 stops selected an already learned alternative.
The threshold compares two stored models before the common novelty
test. A large relative difference need not imply that either model
fits the current regime. The first two predictions also use lag history
from the preceding segment. These are possible explanations and the
stop-time subgroups are selected by observations, not randomized.

The result is specific to B. On new C, continuous V4 at fixed 8
increased RMSE from 385.75 to 402.81 relative to continuous V3
(+4.42%). This run does not establish an optimal probe for unseen
regimes or change the existing default. No threshold was changed
after opening the results.

## Validation

CPU job 40254 rebuilt Madaros, passed the focused CMS example and
E344/E354 negatives. The default dynamic PTX and the host executable
remained byte-identical to the preceding trial. On a retained short
panel, V3 and V4 with fixed 32 reproduced the original CPU audit words
apart from word 18, which now carries the decision age. CPU tests
perturbed every observation after selection in 1200 fixtures and checked
the selected coefficients, prefix SSE, age and both frozen losses.
The L4 nonzero-state canary and 13 targeted one-bit faults passed in
40255. The DIFF records in controls.log are intentional. Full CI was
outside this focused experiment.

Each of jobs 40256, 40260 and 40262 ran the six policies with both arms,
noise scales, batch shapes and launch methods. Each rejected 408000
lane-windows across repetitions, preserving the 16 learning words while
advancing the cursor. Each policy and arm experienced two spikes per
unique stream (2024 rejections) and zero off-spike rejections. All
audit comparisons include the decision age and both frozen losses.
Separate final resident readback checks cover every lane.

[Profile](profile.csv) gives job medians of 42 post-warmup measurements
per configuration (21 groups per noise scale). [Throughput](throughput.csv)
uses the median of those three job medians in billions of steps per
second. Each group covers 16 million steps. The host interval includes
completion, device input reads and audit writes. Upload, compilation,
graph capture, audit readback and cloned forks are outside that interval.
The steps column is samples per window. 250 means 4000 lanes and 4000
means 250 lanes.

The three timed jobs matched on all 7216704000 audited i64 words.
All 1224000 replicated rollbacks passed. V4 replay throughput at fixed 8
was 0.76227 and 9.41216 Gsteps/s for 250 × 4000 and 4000 × 250.
Sequential V4 reached 0.74750 and 6.98853 respectively. V3 at fixed 8
reached 0.76224 and 9.41720. This experiment did not profile the
microarchitectural cause of the difference.

## Reproduce the tables

From the repository root, with NumPy available, run

```bash
set -eu
d=$PWD/docs/gpu/receipts/2026-12-16-pireus-probes
script=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/probes/report.py
cd "$(mktemp -d)"
tar -xf "$d/evidence.tar.xz"
python3 "$script"
for t in audit profile setup throughput paired sequential decisions stops B by_stop strata fixed8; do
    cmp "$t.csv" "$d/$t.csv"
done
```

The archive contains all three job logs plus a single copy of the
per-seed score records. The verifier checks each job's SHA-256 per
configuration in its own launch order. The live run additionally checked
those records against the uncompressed CSVs from all three allocations.
