# One cumulative error budget for early recall rejection

Frozen for panel 5, with 1,012 new paired synthetic streams. Compare
policy 67 (original fixed 16 kernel) against 68 (progressive). The N8
selector on each window uses protected AR(2) statistics. On a recognized
switch, accumulate the same frozen slot's unrounded squared error from
sample 9. Reject at the first of 10, 12, 16 where this exceeds 32 times
the slot variance. Equality passes. This is a single full budget, never
prorated or restarted. Since the terms are nonnegative, given the same
starting state, a crossing is equivalent to eventual rejection at 16.
Check this by running fixed from the progressive state in the CPU oracle
at B and C. Earlier decisions can change subsequent state.

On rejection clear fast adaptation and refit targets 3 through the
current sample for use on the following sample. Keep the 250 delivered
predictions in RMSE. Word 25 tags veto age directly for policy 68 and
uses 3 at 16 for policy 67. Initial decision time stays 8 in word 18.

Primary contrast is pooled RMSE reduction of progressive V4 against
fixed V4 at windows 224 and 288 (B and C). Within each policy compare
V4 retrieval with V3 refit cloned on device from V4 before each event.
Report continuous V3 separately. Use paired percentile 95% intervals
from 10,000 common seed draws within 20 shape/noise/amplitude strata,
RNG 39574. Intervals are pointwise. Same ABABC schedule, spikes at 95
and 245, asynchronous and graph replay, three timing allocations with
alternating order. Do not count timing replicas or tiled lanes as seeds.
## Reproduction

Use Madaros rebuilt from this tree per ../README.md on CPU Slurm. From
the repository root with MADAROS set to the absolute executable path:

```bash
set -eu
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
"$MADAROS" --emit-pireus-veto >"$d/fixed.ptx"
"$MADAROS" --emit-pireus-progressive >"$d/progressive.ptx"
cp "$d/progressive.ptx" "$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/fixtures.py "$b"/progressive/{submit.sh,controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=12 python3 fixtures.py --panel 5 >fixtures.txt
for job in controls 1 2 3; do bash submit.sh "$job"; done
python3 report.py
```

Keep the recorded manifest unchanged. If the local toolchain changes
binary hashes, document those separately in the scratch copy. The
report checks each kernel hash against its policy and all score hashes
against the first set of scores. Timings exclude transfers and audits.
