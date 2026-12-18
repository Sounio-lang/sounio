# Resident timing freeze

Pin Guard (the two existing vetoes) and Stress (H16K1 and H16K8) from
ea76a694b. Use the original runtime k parameter. Keep the same posterior
state inputs and scenario code. Replay the C crossings from the parent
receipt in matched order and separately exercise only the 486 prefixes
that made it past the existing two vetoes. Include a single active lane.
Time the 16-sample decision and the first 250 samples. Keep snapshots,
inputs, working state and output resident across replays. Restore the
same starting state by device copy outside kernel timing. Check outputs
against the independent integer oracle and verify rollbacks vs Fixed16.
Measure the original launch geometry and a larger tiled grid changing
addressing only. Separate preparation, report device timing, resource
limits and the scope of any occupancy estimate.

## Replay

Use a fresh copy of the parent [CVaR build](../REPLAY.md) after its build.sh
step. Set NVIDIA to a CUDA toolkit containing bin/ptxas and include/cuda.h.
Run from the repository root with the build directory in CVAR_BUILD.

```bash
set -eo pipefail
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost
receipt=$PWD/docs/gpu/receipts/2026-12-18-pireus-cvar512
cd "$CVAR_BUILD"
bash "$p/fixtures.sh" "$receipt"
bash "$p/build.sh"
./bench cpu
bash "$p/submit.sh"
```

fixtures.sh regenerates the state before window 288 from each original
history. Only the first 250 samples of that window are retained. The
host oracle uses the parent CPU replay and checks its scores against
held.gz. As in the original experiment, the spectral and forced flags
and fitted coefficient are supplied by the host. The CUDA Driver API
harness times the frozen device paths with CUDA events. It does not
time the Madaros host. No CPU scenario result is supplied to the GPU.

The 1 and 256 lane launches take the first entries in cohort order.
The 65536 lane launch cycles over the entire cohort. Each warp owns
one block. Grid kernels use a separate 256-lane tile per group and a
larger log buffer. Clock builds also record globaltimer at entry and
exit. All runs start at the same window, with the working state reset
from a resident snapshot before the start event. Six warmups precede
51 measurements per arm in rotating order. Readback follows timing.

Each timing row contains lanes, dense flag, samples, arm, p10/median/p90
microseconds per launch, million decisions/s, amortized ns/decision and
pooled median reset microseconds. raw_us gives the 51 measurements.
lifetime rows report percent of hardware warp slots estimated from
summed warp durations divided by the launch span and total device warp
capacity. Five separate instrumented replays include the register cost
of timestamps. This proxy includes stalled warps and excludes time
outside the timer reads. It is sensitive to scheduling and clock resolution.
