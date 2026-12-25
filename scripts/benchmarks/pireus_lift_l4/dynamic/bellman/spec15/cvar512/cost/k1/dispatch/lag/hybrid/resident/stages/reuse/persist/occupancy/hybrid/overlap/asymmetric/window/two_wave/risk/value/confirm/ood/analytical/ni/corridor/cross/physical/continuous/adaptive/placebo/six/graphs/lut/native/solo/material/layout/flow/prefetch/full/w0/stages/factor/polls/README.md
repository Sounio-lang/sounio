# W0 StartD poll schedules on L4

Use the [factorial environment](../README.md). Set x to this directory,
factor_build to its parent experiment's clean build output, bridge to
remote.sh and original to the five frozen W0 job paths in panel order.
Use absolute paths and set out to a fresh subdirectory of the factor
receipt. Run in an empty scratch directory.

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$factor_build")
cp clean/{sources.sha,assembly.txt,polls.sha} "$out/"
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

For offline analysis run just the last two commands in the archived
receipt. The report verifies cohort, GPU, successful manifest checks,
route metadata, all five validation phases, order and timing coverage.

The native host captures the same graph for C D E F G in a rotation
starting at (sequence + cohort) mod 5. Each template visits every
capture position across panels. Execution uses offsets 0 1 4 2 3 from
(floor(sequence / 5) + 2 × cohort) mod 5, reversing each second pass.
Passes 0 and 1 measure per-batch CUDA event times. Passes 2 and 3
measure complete chains without per-batch events. Log fields follow
the parent factorial with zero-based arm IDs in C D E F G order.

All arms use Fast for both B paths. C uses the frozen StartD, D uses
Cancel. E removes the intermediate checks and F checks once at 8.
Both keep the entry guard and sample 16 check. G retains D's checks
until observing code 2. This relies on a single final route publication
per graph. Code 0 means pending and code 1 cancels immediately.

In contrasts.csv X_Y means savings in time (Y minus X), throughput
gain (X minus Y), or relative throughput gain over Y. DB_retained_pct
is 100 × (C − X)/(C − D) on D to B latencies. DD_recovered_pct is
100 × (D − X)/(D − C) on D to D latencies. Ratios use paired resamples.
