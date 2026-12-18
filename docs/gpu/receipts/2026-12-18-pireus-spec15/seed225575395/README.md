# A marginal fit at the speculative decision

Synthetic C, panel 208, seed 225575395, window 288, length 250.
Jobs 41787 and 41789 replayed the same case on an NVIDIA L4.
The [final run](l4.log) followed a clean rebuild. An earlier attempt
41786 failed to load the veto PTX. The final version loads the flag
from the first padding word at entry. No production kernel changed.

| Quantity | Fixed16 | Accepted Spec15 |
|---|---:|---:|
| (k, j) divided by 16 | (13, 0) | (28, −16) |
| Spectral radius | 0.8125 | 1 |
| Peak gain and horizon | 1.28847 at 1 | 3.87297 at 115 |
| Gain at 234 | 1.26e−21 | 3.54537 |
| Peak forecast change for ±1 fast or velocity just after 16 | 5 | 23 |
| SSE 17–250 | 5,126,797 | 11,257,835 |
| SSE 17–250 with swapped controller state | 5,173,055 | 11,219,085 |
| SSE 17–250 from rounded AR alone | 4,310,104 | 10,475,761 |
| RMSE 1–250 | 151.93684 | 217.90014 |

Peak gain is the largest singular value of A^h maximized over h=1..234
for A with rows (k/16, j/16) and (1, 0). The speculative roots form
a distinct conjugate pair on the unit circle. Its finite peak is
consistent with bounded oscillation. These are free AR dynamics.
The actual integer predictor consumes observed lags. Its correction
depends on the error, velocity and clipped EMA. Spectra and the AR-only
ablation were computed offline from CPU traces verified on the GPU.

Swapping (fast, velocity) between (0, 0) and (−44, −44) with identical
EMA 2925 barely moved the tail SSE. Coefficients alone generated a
6,165,657 gap. A unit perturbation immediately after 16 had a larger
effect in Spec. Across all 234 injection times, peak absolute responses
to +1 fast were 26 in Fixed16 and 23 in Spec. Median response L2 norms
were 18.34 and 15.68. Sensitivity depends on timing. See [metrics](metrics.txt).

## Causal diagnostic, retrospective selection

A native Madaros host predicate receives only the two fits from observations
through 15 and 16. For this bank, j=−16 or |k|=16 implies unit radius,
and the remaining fits are strictly stable. Veto if only the earlier
fit has unit radius. C++ computes both pairs before launch. The PTX
consults the host flag at the accept branch after observing y16.
The veto retains the delivered advantage of 32,121 SSE at 16, restores
Fixed16 state and predictions from 17 onward and removes 6,131,038
SSE of propagation. RMSE becomes 151.51343. This is a runtime prototype.
The compiler cannot infer the realized coefficients from types alone.

The rule was chosen after inspecting the worst event. The [host audit](audit.csv)
reconstructed both fits for all 74 accepted C events from the parent
receipt. Only this seed fired, catching 1 of 21 losses and sacrificing
0 of 53 improvements. The cohort uses prior paired scores and the
rollback identity. Only the focal seed was replayed here on GPU.
Prospective performance remains unknown.

## Reproduction

From the repository root, set MADAROS to the rebuilt compiler and SPEC_BUILD
to the frozen spec15 build directory described in the parent benchmark.
Use an empty output directory.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/diagnostic
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-spec15
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
bash "$p/submit.sh"
python3 "$p/report.py" "$r/held.gz" >metrics.txt
diff -u "$r/seed225575395/audit.csv" audit.csv
```

The native trace host checks 32 result words, 17 final state words
and 274 trace words per lane across 256 lanes per arm. Lane 0 is
untouched. Lanes 1–234 inject +1 fast before predictions 17–250.
Lanes 235–239 inject −1 fast, ±1 velocity and ±1 EMA at the boundary.
Lane 240 exchanges the observed controller states of the original pair.
Lane 241 zeroes the suffix to check prefix invariance. Remaining lanes
repeat the baseline. Host ELF hashes can depend on absolute build paths.
