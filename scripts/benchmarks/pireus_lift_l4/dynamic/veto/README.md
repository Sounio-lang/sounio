# Prospective contradiction check after N8 recall

Freeze panel 4 before measurement. Same synthetic ABABC design as
../rejector, 1,012 fresh streams, 20 shape/noise/amplitude strata, two
spikes at windows 95 and 245. Policy 65 is the original N8 PTX. Policy
67 checks only switches to a stored slot. At 16, compare that frozen
slot's unrounded SSE on 9..16 against 8 times four times its stored
variance. Strict exceedance triggers H-empty, clears fast and velocity,
and refits the guarded prefix (targets 3..16) for predictions starting
at 17. No retroactive scoring. Keep the normal fresh-slot acceptance
and rollback paths. Audit word 25 tags late veto with 3 and initial
abstention with 2. Word 18 remains the initial decision time.

Apply the same slot test to both arms. V3 refits at switches, V4 recalls.
Clone V4 into V3 before windows 224 and 288 to measure the effect of
recall at B and C, keeping all first 250 delivered predictions. Also
compare continuous V4 trajectories directly against N8. Use pooled
percent RMSE reduction and pointwise paired 95% percentile intervals
from the same 10,000 stratified draws (39574). Report change in gain in
percentage points. For B check positive gain, and noninferiority to N8
V4 at −1%. For C distinguish zero observed harm, inconclusive sign and
noninferiority at −1% vs the matched refit. No tuning on this panel.
Three timing allocations with alternating order, identical seeds across
arms, asynchronous and graph replay, 42 timed groups per job and shape.

## Reproduction

Use Madaros rebuilt from this tree per ../README.md on CPU Slurm. From
the repository root with MADAROS set to the absolute executable path:

```bash
set -eu
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
"$MADAROS" --emit-pireus-rejector >"$d/n8.ptx"
"$MADAROS" --emit-pireus-veto >"$d/veto.ptx"
cp "$d/veto.ptx" "$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/fixtures.py "$b"/veto/{submit.sh,controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=12 python3 fixtures.py --panel 4 >fixtures.txt
for job in controls 1 2 3; do bash submit.sh "$job"; done
python3 report.py
```

Keep the recorded manifest unchanged. If the local toolchain changes
binary hashes, document those separately in the scratch copy. The
report checks each kernel hash against its policy and all score hashes
against the first set of scores. Timings exclude transfers and audits.
