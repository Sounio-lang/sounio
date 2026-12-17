# PIREUS dynamic return experiment

See the [plan](../../../../docs/gpu/PIREUS_DYNAMIC_MEMORY_PLAN.md). This is an
opt-in Linux x86-64 native Sounio host and Madaros PTX path. The companion
CPU oracle generates test inputs and streams expected results. Python is
only used for fixture checks and offline statistics.

## Reproduce

Use a current Madaros rebuilt from this tree with the Linux seed. The
cluster run built it on CPU Slurm with unlimited stack, SOUNIO_STDLIB_PATH
set to the checkout's stdlib and the compiler entry self-hosted/compiler/main.sio.
From the repo root, with an absolute MADAROS path, run

```bash
set -euo pipefail
ulimit -s unlimited
export SOUNIO_STDLIB_PATH=$PWD/stdlib
b=scripts/benchmarks/pireus_lift_l4/dynamic
d=$(mktemp -d)
"$MADAROS" --emit-pireus-dynamic >"$d/dyn.ptx"
"$MADAROS" --native-v2-compile benchmarks/gpu/pireus_d_dynamic_l4.sio "$d/host"
chmod +x "$d/host"
g++ -std=c++17 -O3 -fopenmp -static "$b/oracle.cpp" -o "$d/oracle"
cp "$b"/*.sh "$b"/*.py "$b"/confirmation.txt "$d"
cd "$d"
OMP_NUM_THREADS=16 python3 fixtures.py >local-fixtures.txt
./submit.sh dev
./submit.sh controls
for suite in time1 time2 time3 extra stress twins checks; do
    ./submit.sh "$suite"
done
python3 report.py
```

The archived confirmation manifest identifies the exact tested artifacts.
The report verifies those hashes. For a deliberate rebuild with different
binary hashes, preserve the original manifest and record the new four
hashes in the scratch copy before running. Never override an unexpected
input hash or score mismatch. Use `report.py --primary` after time1 for a
single allocation summary. The second and third timed CSV files must be
byte-identical to time1. Keep the entire CSV row order to verify SHA-256.

## Protocol

A process consumes four little-endian i64 values (configuration, sample
count, timing flag, order), then 23 blocks of 16 windows. Each block has
a signed i16 table [16, samples + 2, 256]. Rows 0 and 1 contain earlier
occurrence coefficients for the offline reference only. Remaining rows
contain observations after subtracting the known fixed core of 5. Slots
250–255 are unused for long windows. For 4000 lanes, lane i uses stream
i mod 256. For V4 blocks 9 and 14 an extra [256,32] i64 fork audit
precedes the ordinary [16,256,32] reference. The host clones actual
device state via host memory outside timing. It runs V3 for one window
and compares every word. The uninterrupted V4 consumes the original.
At jittered onsets, only the CPU scorer computes the additional fork at
the shifted boundary. GPU forks stay at nominal boundaries.

The same kernel handles all arms. V0 stores the provisional level as an
absolute alternative, algebraically equivalent to the displacement for
the zero prior. V1 is scalar dual. V2 fits a single slot. V3 uses a fresh
fit on a switch. V4 recalls the stored fit. V5 is a labelled diagnostic
using the fit of the final window of the previous occurrence, zero lags
at the start of that training window and neutral coefficients for an
unseen regime. It keeps the shared fast correction. No causal arm reads
the label rows. Variants 0 and 1 retain their scalar update rules. Flag
8 disables fast correction, 16 prevents session writes after first fit
for dual dynamic arms, and 32 enables the inherited robust gate.
The common range gate is specific to the synthetic bounds.

The exact Q12 grid is stored divided by 256. Both CPU and PTX scan 98
pairs, ties favoring the earliest j then k. The CPU uses expanded
quadratic moments and verifies those against explicit residuals on all
15625 six-sample sequences drawn from {-5184,-1,0,1,5184}. PTX uses
factored moments. The 32-sample probe is included in delivered SSE.
A switch resets the fast filter. After acceptance the selected slot is
refit from the full window, even in V4. A novel candidate overwrites
the alternative immediately. A promotion exchanges both complete slots
after 32 accepted suffix wins. This policy does not permanently archive
old models. A rejected candidate restores every state word except cursor.

## Layout v1

All offsets below are in 8-byte words. A live lane is 136 bytes. The
audit contains 256 bytes per lane per window. The input, audit and fork
buffers are recycled only after consumption. The async and graph states
are separate.

| Words | Meaning |
|---|---|
| 0–3, 4–7 | k, j, fit count (zero means invalid), variance of slots 0 and 1 |
| 8–9 | active slot and consecutive wins or scalar streak |
| 10–11 | previous two accepted samples |
| 12–14 | fast velocity, correction, Q8 error scale |
| 15–16 | next window cursor and loss difference or scalar evidence |
| 17–20 | cumulative delivered SSE at 32, 64, 250 and window end |
| 21–24 | two full frozen losses and two probe losses, dynamic scale 256 |
| 25–27 | selected slot before swap, promoted, rejected |
| 28–31 | delivered coefficient pair, candidate last sample and fast correction |

The gate never sees the generator flags. Scene 0 is clean except for the
two injected outliers. Scenes 1/2 shuffle cycles for 16/64 windows, 3/4
substitute B for 16/64, 5 jitters onsets, 6 shuffles the whole history,
7 removes spikes, 8 uses plain AR(1) for C. Scenes 9–11 are causal prefix
twins for the first substitution and the two second substitutions. Compare
rolling hashes of complete audit records through windows 23,71,167,215.
Filenames and metrics use zero-based variant and scene IDs.

## Score CSV (headerless)

Columns 1–7 contain panel, scene, mode, seed, samples, noise flag and
amplitude. Columns 8–37 contain six delivered SSE sums per phase (32,
64, 250, first window, first four windows, remaining windows). Columns
38–41 are fork SSE at A and B then known-switch indicators. Columns
42–48 contain rollbacks, off-spike rejections, promotions, promotions
inside substitutions, active-slot-1 exposure, latent SSE and observed
SSE during substitutions. Columns 49–54 are the full trace hash, event
string (r rejection, p promotion, s switch) and four prefix hashes.
Columns 55–60 record wrong-session windows, three first matching ages
and two restoration ages. For dynamic models only, use the nearest
clean lag-one correlation as a descriptive class (A above 0.710,
B otherwise), with -1 for missing crossings. The classifier never
controls the predictor. A slot index is not a regime label.

Only the time1, time2 and time3 suites feed the throughput summary. They
run one host at a time in both orders. Untimed supplemental validation
uses two isolated processes at once and discards all timings. Profile
uses medians within jobs and throughput takes the median of those three
medians. Setup includes CUDA context, loading and allocation. Upload and
audit download totals cover 23 blocks per case, excluding fork checks
and final live verification. No scalar throughput from prior generated
input experiments is used as a denominator.
