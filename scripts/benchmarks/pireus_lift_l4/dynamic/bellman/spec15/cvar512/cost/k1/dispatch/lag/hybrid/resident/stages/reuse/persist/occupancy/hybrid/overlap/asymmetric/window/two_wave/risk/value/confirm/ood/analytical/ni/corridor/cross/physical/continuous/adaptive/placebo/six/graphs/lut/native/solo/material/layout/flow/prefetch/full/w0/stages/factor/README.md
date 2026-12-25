# W0 factorial on L4

Use the [stage profile environment](../README.md) and five original
job directories. Set x to this script directory, out to a fresh sibling
of the factor receipt, prefetch and material to the build directories
containing Flow0.ptx and the indirect kernels, bridge to remote.sh,
and original to the five W0 job paths in panel order.

```bash
set -euo pipefail
mkdir clean "$out"
(cd clean && bash "$x/build.sh" "$prefetch" "$material")
cp clean/{sources.sha,assembly.txt,factor.sha} "$out/"
bash "$x/collect.sh" "$bridge" "$out" &
collector=$!
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
wait "$collector"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

Use the last two commands alone for offline analysis. All original
workers are hash checked, including the four rebuilt PTX inputs against
the frozen cubins. The new ELF drives the original six-node kernel
sequence, swapping only two function pointers. The same persistent
worker runs on initial B and Retry B. The 16-step prefix and full
250-step rollback use the corresponding specialized workers.

The first two passes have events around map and graph, followed by
two plain passes. Within each pair the order reverses. The capture
index for arm i is (i - sequence ID) modulo 4. The independent execution
rotation uses floor(sequence ID / 4) modulo 4. Stage fields are pass,
group index, arm, then four timestamps in ns. Time fields are sequence,
batches, pass, arm, device ns and wall ns.

In effects.csv, positive microseconds denote time saved. Positive M/s
or percent denotes a throughput gain. For arms A, B, C, D, the cancellation
effect averages B−A and D−C, the persistent effect averages C−A and D−B,
and the interaction is D−C−B+A. Negate the time differences for savings.
