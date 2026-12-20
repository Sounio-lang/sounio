# Paired action disagreements · L4 job 44277

Offline analysis of the [frozen run](../README.md). The original timing
and policy files are unchanged. The script checks the log digest,
schedule, action widths, routes, paired medians and both aggregate
intervals. A positive number favors Value-W232. Subtracting the same
B/D oracle from each time leaves the paired difference unchanged.

[Contributions and paired intervals](contributions.csv) · [Ramp cells](ramp.csv) ·
[All cells](all.csv) · [Individual disagreements](exclusive.csv)

Across 22,016 batches the two arms disagreed 2,040 times. Value alone
intervened 1,998 times, contributing 2.163 µs of the 2.351 µs overall gap.
On the 4,800 ramp batches the four disjoint contributions in µs were
5.234 from Value alone, −0.086 from Distance alone, 0.176 from both and
2.721 from neither. These sum to 8.045. Value-only B→D contributed
11.957 and B→B offset 6.723. Of the 2.897 when actions matched, 2.559
came from 342 B→D batches where neither intervened. Timing differences
on matching actions cannot be credited to different intervention choices.
This accounting does not isolate predictor cost, scheduling or noise.

![Value-only contributions](breakdown.png)

In the cell tables, contribution_us sums paired differences over the
specified subset and divides by all batches in that scope. within_cell_us
uses the number of batches in the cell across all actions. mean_us uses
only the subset. Each dimensions block is a separate partition. Empty
cells are omitted. Density and grouping are target percentages, binned
by lower edge in steps of 10 and 25, respectively, including 100 in the
last bin. Grouping controls the fraction kept aligned before scattering.
Current-batch labels and realized routes are retrospective.

For the previous batch the probe is available at prediction time.
All 411 ramp observations with four active probe warps and 91–97 votes
had Value-only intervention. Their contribution was 4.550 µs. This is
a post hoc candidate for a future test, not an independently validated
rule. The published intervals are marginal paired bootstrap percentiles
using the original 20,000 within-family draws of whole sequences.
Subgroup choices were exploratory and overlap.

Run from the parent receipt with p set to the [NI source directory](../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni).
Requires NumPy, pandas and Matplotlib.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 "$p/decompose.py"
cd disagreements
python3 "$p/plot_disagreements.py"
```
