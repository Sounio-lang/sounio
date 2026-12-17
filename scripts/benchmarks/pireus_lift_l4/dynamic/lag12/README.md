# Decoupling rejection from AR(2) refitting

Freeze before opening synthetic panel 6, 1,012 fresh paired streams in
20 strata. Same ABABC windows, spikes, protected lags, N8 slot test,
and cumulative 32-variance error budget as ../progressive. Compare
four distinct PTX binaries on identical inputs. A (67) reviews at 16,
B (68) at 10/12/16 and C (69) at 12/16. Each refits immediately. D (70)
uses B's schedule. After a rejection at 10 only, D predicts the last
observation at 11 and 12 with no fast correction, then fits targets
3..12 for sample 13. The dispersion estimator still sees all errors.
Audit word 25 tags detection age, including 10 for this delayed fit.

Report pooled first-250 delivered RMSE at B return and novel C.
Primary contrasts D vs B (delayed fit) and D vs C (two provisional
predictions vs retaining recall), also B vs A and C vs B. Compare
each policy with device-cloned V3 and continuous V3. Use pointwise
95% percentile intervals over 10,000 common paired seed resamples
stratified by shape, noise and amplitude, RNG 39574. No multiplicity
adjustment. Grouping by observed B-policy stopping time is exploratory.
Three allocations repeat the same seeds for timing, with alternated
order, 42 timed groups per method per shape after warmup.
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
"$MADAROS" --emit-pireus-late >"$d/late.ptx"
"$MADAROS" --emit-pireus-bridge >"$d/bridge.ptx"
cp "$d/bridge.ptx" "$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/fixtures.py "$b"/lag12/{submit.sh,controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=12 python3 fixtures.py --panel 6 >fixtures.txt
for job in controls 1 2 3; do bash submit.sh "$job"; done
python3 report.py
```

Keep the recorded manifest unchanged. If the local toolchain changes
binary hashes, document those separately in the scratch copy. The
report checks each kernel hash against its policy and all score hashes
against the first set of scores. Timings exclude transfers and audits.
