# Sequential and fixed temporal probes

Frozen before confirmation. Use dynamic panel 2 (1012 streams with seed
offset 2097152), unchanged clean ABABC schedule, spikes at 95 and 245,
range gate and the two original shapes. Primary metric is delivered
pooled RMSE on samples 1–250 of the second B, including all samples before
selection. For each probe, fork V3 from V4 on the device before window
224. Report continuous V3 separately. Reuse the previous stratified
bootstrap of 10000 paired seed resamples with RNG seed 39574, taking
percentile intervals for 100 × (1 − RMSE(V4)/RMSE(forked V3)). Compare
sequential V4 with each fixed V4 on those same resamples. Intervals are
pointwise. No tuning against the confirmation panel.

The fixed policies decide once at 2, 4, 8, 16 or 32 samples. The sequential
policy starts at 2, accumulating the two frozen unrounded AR losses from
sample 1. At each sample through 31 it stops if both slots are valid,
the larger SSE is at least twice the smaller and their difference exceeds
eight times the previously active residual variance. This heuristic has
no calibrated false-alarm guarantee. Otherwise use 32. Decisions take
effect on the following sample. Use the same novelty test, scaled by the
actual prefix length, for every arm. The policy runs on every window
including training. Slots, fast state and evidence can therefore differ
between policies. The fork within a policy holds those histories fixed.

Opt-in PTX mode --emit-pireus-probes uses the existing dynamic host and
configuration (policy << 6) + arm, with 1 for sequential and arms 3/4.
Audit words 17 and 18 now hold the delivered prefix SSE and decision
sample. The first two SSE columns per phase in the score file have the
same new meanings. Without the new mode, the original dynamic ABI applies.
The timing protocol uses three Slurm allocations with one pass per
shape and noise panel per allocation. Alternate order across panels,
reverse the second allocation and permute the third. Each arm has 42
post-warmup groups per launch method and shape per allocation.

## Commands

From the repository root with a Madaros binary rebuilt from this revision
using the Linux seed on CPU Slurm (same procedure as the [prior run](../README.md)).

```bash
set -euo pipefail
export SOUNIO_STDLIB_PATH=$PWD/stdlib
ulimit -s unlimited
d=$(mktemp -d)
b=scripts/benchmarks/pireus_lift_l4/dynamic
"$MADAROS" --emit-pireus-probes >"$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/{submit.sh,fixtures.py} "$b"/probes/{controls.sh,run.sh,manifest.txt,report.py} "$d"
cd "$d"
./oracle probe-tests
OMP_NUM_THREADS=16 python3 fixtures.py --panel 2 >fixtures.txt
for job in controls 1 2 3; do ./submit.sh "$job"; done
python3 report.py
```

The frozen manifest contains the hashes actually measured. If rebuilding
with a different compiler changes binary hashes, retain the original
manifest and log the new executable hashes separately in the scratch
manifest. Do not replace unexpected input or score hashes. The report
accepts the archived first CSV plus all three logs, verifying later score
hashes in their respective run orders. During the live run all three
CSVs were also compared directly by seed group. CSV B contains per-stream
SSE for the first 250 samples. The numeric 1 in the configuration high
bits means sequential, labelled seq in the output tables.

Sequential versus fixed comparisons use continuous trajectories. Only
the V3 versus V4 fork at a given probe holds the pre-return state fixed.
Subgroups selected by stop age, amplitude and comparisons against the
observed best policy are exploratory. The selection rule is benchmark
specific. It makes no decision about how long a regime will last.
