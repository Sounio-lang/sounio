# Conditioning of a guarded AR(2) prefix after recall

Freeze panel 7 before confirmation. Use 1,012 new paired synthetic
streams and the same ABABC schedule, two spikes and twenty strata as
../lag12. A (67) checks at 16 and B (68) at 10/12/16. Dense (72)
checks every sample from 10 through 16. Gram (71) uses that same
schedule. Initial N8 selection and immediate abstention are unchanged.
This experiment concerns recognized switches only.

On all arms require cumulative frozen-slot SSE since sample 9 strictly
above 32 times the slot variance. Gram also requires trace >= 32 times
that variance and 8 det(G) >= trace squared on targets 3 through t.
This gives rho >= 1/2. Both thresholds are heuristics. If a test fails,
keep predicting as before. At 16 use the fixed veto regardless of Gram,
recording 116 instead of 16 if forced. For i64 safety reject traces
above 2^30 from the early test. Fixtures imply trace <= 28 * 5184^2.
The fitted bank, reset and rollback rules are unchanged.

Compare V4 first-250 delivered RMSE at B return and new C. Primary
contrasts Gram vs A and Gram vs Dense. Include B as the previous
progressive baseline and per-policy cloned V3 and continuous V3.
Report pointwise paired 95% percentile intervals, 10,000 common draws
stratified by shape, noise and amplitude (RNG 39574). Timing repeats
are not extra samples. Three allocations with alternating order.
## Reproduction

Use Madaros rebuilt from this tree per ../README.md on CPU Slurm. From
the repository root with MADAROS set to the absolute executable path:

```bash
set -eu
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
"$MADAROS" --emit-pireus-veto >"$d/veto.ptx"
"$MADAROS" --emit-pireus-progressive >"$d/progressive.ptx"
"$MADAROS" --emit-pireus-dense >"$d/dense.ptx"
"$MADAROS" --emit-pireus-gram >"$d/gram.ptx"
cp "$d/gram.ptx" "$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/fixtures.py "$b"/gram/{submit.sh,controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=12 python3 fixtures.py --panel 7 >fixtures.txt
for job in controls 1 2 3; do bash submit.sh "$job"; done
python3 report.py
```

Keep the recorded manifest unchanged. If the local toolchain changes
binary hashes, document those separately in the scratch copy. The
report checks each kernel hash against its policy and all score hashes
against the first set of scores. Timings exclude transfers and audits.
