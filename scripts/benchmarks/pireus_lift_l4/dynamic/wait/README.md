# One-step value of waiting for an AR(2) refit

Freeze before panels 16–23. Use only dev.csv from the counterfactual
receipt, panels 8–11, with an enforced SHA-256. Each training label is
first-250 RMSE after refitting at t minus RMSE after refitting at t+1
on identical data and history. Include all eligible ages 10..15 at or
after the error crossing. Positive means wait. This is a one-step
contrast, not a multi-step optimal value function. Future outcomes
are labels only. Features use age, prefix Gram conditioning and energy,
and stored variance. No future samples or regime labels enter inference.

The 166 crossing events include 20 with first crossing at 16 and no
choice. Fit 567 decision rows. Leave one entire panel out in each fold,
selecting among 24 depth/minimum leaf/target clipping configurations by
mean per-event regret. Refit on the four development panels. The winning
tree has depth 3, minimum 30 rows and symmetric clipping at 16 RMSE units.
Its estimates are quantized in units of 1/256. PTX policy 80 folds
same-sign leaves, waiting through 14 and stopping at 15 if rho >= 1/4
and the original budget has crossed. Otherwise use fixed 16. The CPU
evaluates all five leaves. Replay checks the compiled decisions against
model.json. The i64 trace guard is inactive for the bounded fixtures.

Primary evaluation uses novel C crossings with identical fixed-16 states
and future observations on the L4. Score the same first 250 predictions
for every arm and report all-stream results separately. Regret is mean
per-stream RMSE above the best forced refit from 10..16, and separately
above the best at or after the Dense crossing. Use 10,000 paired stream
bootstrap resamples, RNG 41808, pointwise 95% intervals for differences
and pooled RMSE reductions against Gram and fixed 16. B is secondary.
No tuning on panels 12–15 or 16–23. Report raw one-step prediction
quality as well as policy outcomes.

Time continuous V4 runs separately on panel 16 using all three policies
in three rotated orders per table. Report medians of three per-repeat
rates from 42 resident groups per shape and launch method per repeat
after warmup. Exclude uploads, audits and setup. These timing repeats
share an allocation and inputs, and do not add independent streams.

## Reproduce

From the repository root, use a current rebuilt Madaros in MADAROS.
The archived evidence replays offline with NumPy. Keep the original
manifest when auditing archived runs. For a new build record fresh
binary hashes in the temporary working directory.

```bash
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic
d=$(mktemp -d)
tar -xJf docs/gpu/receipts/2026-12-17-pireus-counterfactual/evidence.tar.xz -C "$d" dev.csv
python3 "$b/wait/train.py" "$d/dev.csv" | cmp - "$b/wait/model.json"
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$PWD/stdlib
for k in progressive late bridge gram dense counterfactual wait; do
    "$MADAROS" "--emit-pireus-$k" >"$d/$k.ptx"
done
"$MADAROS" --emit-pireus-veto >"$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/counterfactual/submit.sh "$b"/wait/{train.py,model.json,run.sh,report.py} "$d"
cd "$d"
sha256sum host oracle *.ptx >manifest.txt
bash submit.sh smoke 0
bash submit.sh first 16 17 18 19
bash submit.sh second 20 21 22 23
bash submit.sh speed timing
OPENBLAS_NUM_THREADS=1 python3 report.py
```

The matched event file extends the [counterfactual layout](../counterfactual/README.md)
with Wait's decision and SSE250 immediately before the two slot losses.
The native host selects this protocol with order 3 and configuration 4292.
The original protocol stays available as order 2. A change in the model
requires regenerating both the CPU tree and its PTX decision manually.
