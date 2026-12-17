# Causal AR(2) timing and retrospective regret

Freeze panels 8–15, 8,096 new streams with disjoint seeds and noise
blocks, before measurement. Development panels 8–11 select one
threshold from 0, .125, .25, .375, .5, .625, .75, .875, 1 by lowest
pooled first-250 SSE in new C (ties prefer .5). Panels 12–15 test the
selection and the prespecified .5 against fixed 16 and Dense. Use
all panels for descriptive timing, association and regret. Analyze B
return separately. No threshold changes after observing outcomes.

Use the fixed-16 A history on device. Before each event (224, 288)
restore the same 17 state words and reuse the immutable input for all
branches. A runs on the live state. Compare B progressive, C 12/16,
D persistence, Gram and Dense plus seven forced refits after 10..16
on retrieved switches only. Forced arms ignore the crossing for
diagnosis. None of their state feeds back into history. The GPU
audit checks 32 words against the CPU for each fork, including SSE
through t, SSE through 16, trace and determinant in words 21–24 for
forced arms. All seven ages use the same 250 observations. Decisions
apply to the following prediction. D is a separate predictor.

Primary population is switches with an actual error crossing by 16
under Dense. Report all retrieved switches separately. Assess rho
vs RMSE on t+1..250 and on the common future 17..250. Use within-stream
Spearman ranks averaged over streams (exclude constant ranks, report
count), and correlation after removing stream and age means from rho
and log RMSE. Higher rho predicting less error implies negative
association. These are diagnostic associations, not a validation of
a causal mechanism. Use 10,000 paired bootstrap draws resampling whole
streams, RNG 41807, pointwise 95% percentile intervals. No treating
seven ages as independent observations.

Regret is mean per-stream first-250 RMSE minus best per-stream RMSE
over forced 10..16. Also report the comparator restricted to ages at
or after the Dense crossing. This avoids charging for acting before
the error budget was crossed. Both minima use hindsight. D can beat
a forced-only comparator because it uses a different predictor.
Threshold sweeps always require the original crossing and energy floor
and retain the age-16 fallback. Report pooled RMSE separately.

## Commands

Use Madaros rebuilt from the same revision on CPU Slurm as in
../gram/README.md. From the repository root:

```bash
set -eu
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$PWD/stdlib
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
for k in progressive late bridge gram dense counterfactual; do
    "$MADAROS" "--emit-pireus-$k" >"$d/$k.ptx"
done
"$MADAROS" --emit-pireus-veto >"$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/counterfactual/{run.sh,submit.sh,manifest.txt,report.py} "$d"
cd "$d"
bash submit.sh smoke 0
bash submit.sh dev 8 9 10 11
OPENBLAS_NUM_THREADS=1 python3 report.py --dev
bash submit.sh test 12 13 14 15
OPENBLAS_NUM_THREADS=1 python3 report.py
```

The archived binary hashes live in manifest.txt. Document different
local toolchain hashes separately before a new run. Python with NumPy
and SciPy performs offline analysis. Native Sounio executes the PTX.
The file protocol reserves order flag 2 with configuration 4292 for
the extra 12 forks per event. Diagnostic configurations 73 through
79 are never used to continue live state.

Raw CSV layout in order (all integers, no header):

* panel, seed, window length, noise level, amplitude, window index,
  alternate variance.
* Six (decision, SSE250) pairs in policy order A, B, C, D, Gram, Dense.
* Seven (decision, SSE250, SSE through t, SSE through 16, trace,
  determinant) tuples in increasing refit age. Only retrieved switches
  have all seven forced tags 10 through 16.
* A's two prefix slot losses. Tag 3 for A indicates a late rejection.
  Gram uses 116 for a forced age-16 fallback. All other tags below 3
  are initial slot choices or immediate abstention.
