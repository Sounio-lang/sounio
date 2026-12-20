# Analytic boundary rules for S4 dispatch

See the [frozen protocol](design.md) and [previous workload](../README.md).
The compiled Value-W232, Risk-W232, Masked and worker kernels are unchanged.
Only the three analytic arms use Geometric.cubin. CPU and PTX use identical
integer comparisons on a frozen table. No future sample, current phase
or dwell is used to decide whether to intervene.

## Geometry

S4 uses the nearest site in the plane of eligible lane fraction and active
warp fraction. geometry.py clips each opposite-label bisector to the
normalized square and every nearest-site half-plane. It takes the Euclidean
distance to the closest retained segment at each of the 129 × 5 possible
probe coordinates. This includes corners and endpoints. check_geometry.py
independently builds the full Voronoi cells by polygon clipping and checks
the 645 entries against distance to the nearest opposite cell to within
half a Q16 unit. The GPU uses a constant array of 645 32-bit words.

For a completed B batch let d denote that distance rounded to Q16.
Only the B side can trigger. D and initial history store zero and thus
prevent an immediate velocity or crossing trigger. For consecutive B
observations, v is previous d minus current d, a discrete approach speed.
Distance uses d ≤ 2048. Speed uses v ≥ 2048. Crossing uses v > 0 and
v ≥ d, the integer form of d/v ≤ 1. The first two thresholds correspond
to four vote increments in one coordinate. This is a fixed heuristic.
Near a change of nearest segment, v measures the change of distance
and need not equal projection onto a single fixed normal. A trigger
selects a 232-tile speculative first wave for the next batch.

## Reproduction

Use an isolated directory populated from the previous OOD build with
all files listed in base.sha, including ood.cpp, schedule.txt, score.hpp,
oodpanel, model files and frozen cubins. Set a to this directory of
sources and export NVIDIA pointing to the toolkit. Requires GNU patch,
g++, ptxas, slurm-live, Python, NumPy and Matplotlib.

```bash
set -eo pipefail
bash "$a/build.sh"
bash "$a/panels.sh" 2>&1 | tee panels.log
bash "$a/run.sh"
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 "$a/report.py"
python3 "$a/plot.py"
```

The last two commands work inside the receipt. The batch schema extends
the parent to ten arms, ten timings per arm. The order in the log is
Masked, B, Serial, Lagged, D, Risk232, ValueW232, Distance, Speed,
Crossing. Mode IDs in risk lines are 0, 1, 5, 2, 3 and 4 for the six
predicting arms. In the three geometric modes the score is d on B and
zero on D. Diagnostic counters are checked on separate audit passes.

Time includes prediction, history, synchronization, routing and corrections.
It excludes setup, initial state restore and audit readback. Two warmups
precede the timed rotations. Throughput divides total decisions by summed
batch medians. Total regret subtracts the faster standalone path per batch.
That common oracle cancels in paired regret differences. Positive paired
savings favor the candidate. Confidence intervals resample whole matched
sequences within each family. The exploratory breakdown by span, family,
action and omission should not be interpreted as independent replications.

### Rebuild without an OOD build directory

In an empty directory, set `fixtures` to the cost build containing
inputs, expected, spec.cpp, Guard.ptx and Stress.ptx. Set `receipt` to
the analytical receipt and `a` to the analytical source directory.
The following path verifies the exact panel digest from the first run
before submission. It requires the original toolchain for byte identity.

```bash
set -eo pipefail
bash "$a/reconstruct.sh" "$fixtures" "$receipt"
bash "$a/panels.sh" 2>&1 | tee panels.log
sha256sum -c tested.sha
sed -n '/^tar czf/,$p' "$a/run.sh" | bash -eo pipefail
```

Run the reporting scripts in the checked-out receipt tree. They compare
model files and worker hashes against the previous receipt and check
the new seeds against the published ancestor cohorts.
