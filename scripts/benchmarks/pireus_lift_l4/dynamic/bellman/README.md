# Matched waiting policies for PIREUS

The nested training sets contain 4, 8, 16 and 32 panels, in order
8–11 then 24–51. All held-out evaluation uses 52–59. Panel 52 also
provides the timing tables. Each panel contains 1,012 synthetic ABABC
streams. Both return B and novel C contribute training events when
the frozen slot budget crosses. No regime identity enters a decision.
The hash in train.py pins the exact training data, including the raw
prefix statistics. Only CPU preparation and offline analysis use
historical labels. All policy decisions execute inside the PTX.

## Factorial design

Names concatenate size (1/2/4/8), features (G/R) and backup (M/B).
G uses trace relative to slot variance, slot variance and
rho = 4 det / trace². R adds cumulative frozen-slot residual energy since
sample 8, latest squared innovation from that slot, and the L1 norm
of the two normal equation residuals relative to trace. The last feature
measures lack of stationarity of the stored coefficients for prefix
least squares. It is a proxy for fit changes, with no second fit required.
The first two lags remain protected. Both V3 and V4 score the same
retrieved slot, even when V3 predicts with a fresh fit.

Each policy uses one depth-3 regression tree per age t = 10..15 with
minimum child size 30 and Q8 leaves. Each tree sees only events already
eligible at t. Let L(t) be first-250 RMSE from a forced refit at t on
the same state and observations. M regresses L(t) − L(t+1).
B starts with J(16) = L(16), regresses L(t) − J(t+1) backwards,
and sets J(t) to J(t+1) if its estimated difference is positive,
otherwise L(t). This is fitted policy evaluation with realized returns
under the later learned stops, using in-sample continuation targets.
Differences are clipped at ±16 for regression. All decisions wait until
the common error budget crosses and use age 16 as the last resort.
The separate pooled Wait control from the previous experiment uses one
tree across ages. It is excluded from the factorial averages.

## Reproduction

Use a current rebuilt Madaros as MADAROS. Start from the repository
root. The CPU nodes below can be replaced by other CPU workers.
To reuse the receipt, extract dev.csv instead of generating it.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman
d=$(mktemp -d)
g++ -O3 -fopenmp -static "$p/panel.cpp" -o "$d/panel"
(
    cd "$d"
    bash "$p/prepare.sh" r740b-r740b-proxmox dev 8 11 >a.csv
    bash "$p/prepare.sh" gpuorangefs-multi-r740-proxmox dev 28 39 >b.csv
    bash "$p/prepare.sh" dl380-dl380-proxmox dev 40 51 >c.csv
    cat a.csv b.csv c.csv >dev.csv
)
bash "$p/rebuild.sh" "$d"
cd "$d"
bash submit.sh speed
(cd final && bash submit.sh held)
cp final/held.{log,csv} .
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
```

The report verifies the archived manifests. For different toolchains
record new manifests alongside a separate copy of report.py before
analysis. The PTX specializer targets the exact Madaros Wait emission
and writes each tree as branch instructions. It also builds a separate
temporary CPU oracle from oracle.cpp. The original compiler, legacy
benchmark and runtime are unchanged. matched.sio replaces main in a
temporary copy of the dynamic host. The matched evaluator compares the
entire 32-word audit row and final 17-word state for every launch.

Development CSV columns are panel, seed, length, noise, amplitude,
window, slot variance, first crossing, Fixed16 SSE, Gram decision and
SSE, then seven tuples of forced SSE, trace, determinant, accumulated
slot loss since sample 8 in Q8, innovation squared and gradient L1.
held.csv starts with this layout for the test crossings followed by
one block per arm of seed, window, decision and SSE for all events.
The log records arm order and SHA-256 hashes. Timing CSV follows the
existing native dynamic oracle format.

The original build ran in /tmp/bell9. Madaros embeds the absolute
source path for overflow diagnostics in the matched ELF. Changing
the build path may change that hash. The numeric checks include
the final native state and all audit fields, including the decision
age and SSE250. To repeat the suffix perturbation checks for each
tree policy from the build directory, run the following.

```bash
for i in {1..16}; do MODEL=$i ./oracle probe-tests; done
```
