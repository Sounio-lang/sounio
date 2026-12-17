# Three-way causal recall on a held-out synthetic panel

Freeze before measurement. Use panel 3 (1,012 streams, seed offset
3,145,728) with the original ABABC schedule, both noise levels and shapes,
five amplitudes and spikes at windows 95 and 245. Use the range gate.
For all windows, policy = config >> 6, arm = config & 7.

* 63 F8 reproduces the fixed eight-sample probe with relative novelty.
* 64 G8 excludes the first two targets in each window from all AR(2)
  statistics, including the prefix fit, full fit and relative novelty
  sample count. Their predictors contain lags from the previous window.
  Keep both targets in delivered error and fast adaptation.
* 65 N8 also replaces relative novelty with an absolute gate. Each valid
  slot passes if its unrounded prefix MSE is at most four times its
  stored integer residual variance (floor 1). Pick the lower-loss passing
  slot (ties to H0). With neither passing, choose H-empty and fit the
  98-candidate bank on this prefix in both arms. This is an abstention
  from recall, with the existing fresh-slot update on window acceptance.
* 66 NS uses N8 at 8, 16 and 32 samples. Wait only when both pass and
  the larger loss is at most twice the smaller, stopping by sample 32.
  Selection affects the next sample. Thresholds are heuristics.

Primary comparison N8 vs F8. Measure pooled RMSE on samples 1–250 at
windows 224 (return B) and 288 (new C), including the probe. V4 recalls
on known switches and V3 refits. Clone V4 into V3 before the window to
isolate recall. Compare continuous runs separately. Positive paired gain
means 100 × (1 − V4 RMSE / V3 RMSE). Check for positive B gain and report
its change from F8 and the direct V4 vs F8 contrast. For C report strict
harm and test practical noninferiority (lower endpoint above −1%).
Use 10,000 paired seed draws stratified by length, noise and amplitude,
RNG 39574, pointwise percentile 95% intervals. Timing replicas and tiled
lanes are not independent seeds. No retuning on this panel.

Use the dynamic benchmark build with --emit-pireus-rejector, oracle.cpp
and fixtures.py --panel 3. Stage the resulting host, dyn.ptx and oracle
with this directory's run.sh, controls.sh and ../submit.sh. Run bash
submit.sh controls then bash submit.sh for each of 1, 2 and 3. Audit word
25 codes proposed H0, H1, H-empty as 0, 1, 2. The score suffix adds C fork
SSE and B/C choices. Run python3 report.py from the results directory.
## Commands

From the repository root with a Madaros binary rebuilt from this revision
using the Linux seed on CPU Slurm (same procedure as the [prior run](../README.md)).

```bash
set -euo pipefail
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
"$MADAROS" --emit-pireus-rejector >"$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/{submit.sh,fixtures.py} "$b"/rejector/{controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=16 python3 fixtures.py --panel 3 >fixtures.txt
for job in controls 1 2 3; do ./submit.sh "$job"; done
python3 report.py
```

The frozen manifest contains the hashes actually measured. If rebuilding
with a different compiler changes binary hashes, retain the original
manifest and log the new executable hashes separately in the scratch
manifest. Do not replace unexpected input or score hashes. The report
accepts the archived first CSV plus all three logs, verifying later score
hashes in their respective run orders. During the live run all three
CSVs are also compared directly by seed group. To check F8 separately,
run the original oracle from d24505ca6 on panel 3 for all four tables
with configs 515 and 516, concatenate the eight score files into
baseline.csv and run check_fixed.py alongside 1.csv. This checks the
matching numerical outcomes, excluding hashes and action logs affected
by the changed fresh decision tag.
