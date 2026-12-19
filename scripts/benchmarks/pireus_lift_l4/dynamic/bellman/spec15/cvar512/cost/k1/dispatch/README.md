# H16K1 resident dispatch freeze

Use the previous K1 cohort for development and panels 1532 through 1547
for prospective testing. Keep all Fixed16 C crossings at window 288
from 250 and 4000 sample streams at both noise levels. Rebuild the same
history, retaining the first 250 samples. No adaptive threshold updates.

Use batch powers 8 through 18. For each target per mille in sweep.cpp,
round to the nearest lane with a minimum of one. Draw by cycling within
the two prefix strata from random offsets, then shuffle lanes or whole
warps. Measure three warmups and 15 timed runs per arm with rotating
order, then one verification replay. Use medians. Give each synthetic
grid cell equal weight for policy hit rate and sum median launch times
for aggregate cost. Report natural-order replay separately. The 250-step
run is a correctness control with the adaptive path pinned to B.

For each size, if no calibration cell saved over 70 us, use B without
probing. Otherwise sample one warp in each of 128 strata with the
16-sample device probe. Read back 512 bytes of counts. Choose the nearest
calibration point at this size by squared Euclidean distance in eligible
lane fraction and affected warp fraction. Use D if its measured time
was smaller. Charge the probe, readback and host decision to adaptive
timing. No oracle results, density labels or timings from test enter the
policy. Compare against B, D and the lower envelope of their medians.

The parent PTX is unchanged for 250 steps. For 16 steps reduce trace
stride to 48 words, retaining the 16 forecasts and both diagnostic
words. Host feature preparation and device snapshot restore are outside
timing for all arms. State and samples remain resident during repeats.

## Replay

Start in the [parent build](../README.md) after its build.sh step with
NVIDIA set as there. Set z to the absolute directory of this file.

```bash
set -eo pipefail
bash "$z/build.sh"
bash "$z/run.sh" dev
python3 "$z/fit.py"
bash "$z/fresh.sh"
bash "$z/run.sh" test
python3 "$z/report.py"
```

To replay the archived policy instead, use the published policy file
instead of fitting from a new development run. The analysis also runs
in a copy of the receipt with both logs and manifests. The synthetic
inputs are regenerated from panel numbers. The 16-step signature from
the parent is preserved, with diagnostic words 274 and 275 stored in
positions 40 and 41. The probe reads full warps and exits by sample 16,
before state commit. Its trace is overwritten by the selected arm.
