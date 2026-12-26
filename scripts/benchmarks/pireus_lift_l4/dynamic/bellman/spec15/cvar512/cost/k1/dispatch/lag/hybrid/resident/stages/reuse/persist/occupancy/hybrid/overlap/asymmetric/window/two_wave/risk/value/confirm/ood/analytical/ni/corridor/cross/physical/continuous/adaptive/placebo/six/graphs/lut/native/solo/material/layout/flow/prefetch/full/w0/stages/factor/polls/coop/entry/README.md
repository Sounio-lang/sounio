# W32 entry and stage times

Use the [cooperative build](../README.md) as coop_build and the
[factor build](../../../README.md) as factor_build. Set x to this
script directory, bridge to remote.sh, original to the five original
W0 job paths in panel order and out to a new child of the cooperative
receipt. Run from a fresh scratch directory with absolute paths.

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$coop_build")
cp clean/{sources.sha,assembly.txt,entry.sha} "$out/"
(cd clean && bash "$x/sass.sh" "$factor_build" "$out")
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
(cd sass && sha256sum -c sass.sha)
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

For offline analysis use the last three commands in the archived receipt.
N is the original StartD with the fused B worker. A is the frozen CoopW
cubin. B broadcasts a relaxed hint. Only a B hint triggers an immediate
acquire and second broadcast. Otherwise the warp stays pending until
the ordinary poll after sample 4, even on a D hint. C moves independent
address calculations before the shuffle and puts the bounds exit after
the shuffle, before the map load. The prior-route guard is uniform.
All widths are 32. Each candidate also has a 250-step specialization.

Modes 0 to 2 audit natural, forced B and forced D rollback. Mode 3 audits
the entire prefix schedule. Mode 4 uses arms 0 to 3 in NABC order and
mode 5 uses the same variants tagged 4 to 7 with ten markers. Each
sequence includes a warmup with output checks. Mode 4 passes 0 and 1
measure graph latency and passes 2 and 3 measure plain chain throughput.
Mode 5 passes 0 and 1 measure stages. The [marker definitions](../../../../README.md)
apply. The probe overlaps work. The boundary is the event interval
minus the marker span. Instrumentation overhead includes pass drift.
The report verifies timing coverage, arm order, marker order, routing
and reconstruction of marked graph time. X_Y in contrasts.csv reports
time saved or rate gained by X relative to Y. Fractions use paired
concurrent N and A for the denominator.
