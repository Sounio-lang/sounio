# H16K1 resident factorial

Start in a fresh directory containing the frozen parent Guard.ptx,
Stress.ptx, Fixed16.ptx and spec.cpp plus the same inputs and expected
files from [the resident cost experiment](../README.md). Set NVIDIA as
in that experiment and q to the absolute directory containing this file.

```bash
set -eo pipefail
bash "$q/build.sh"
bash "$q/submit.sh"
python3 "$q/check.py"
```

The full rank baseline uses the parent tiled Stress PTX with runtime k=1.
The maximum path keeps one signed maximum over the same 16 scenarios,
using the same initial sentinel and strict veto comparison. No scenario
or simulated sample is removed. Only use these specializations with K1.

Select runs the two-veto path up to acceptance. Other lanes finish normally.
An eligible lane atomically appends its original index and exits before
writing the state. The second grid reads the count directly in VRAM,
exits out-of-range threads and uses queued indices to replay the prefix
and write the final output at the original address. The queue fits all
lanes. A kernel boundary orders writes. The consumer grid covers the
worst case to avoid a host count read. Compaction packs work, not data.

factor.cpp reuses the parent CPU oracle and fixtures. It checks queue
cardinality, membership and uniqueness, compares state, trace, decision,
scenario maximum and budget and verifies the original 357 rollback IDs
via per-lane action equality. The oracle compares rejected trajectories
against Fixed16 excluding the paid prediction at 16. The mixed grid cycles
through all 21,835 cases. Only the first copy counts toward 357. The dense
grid cycles through the 486 survivors. Small launches take the first
one or 256 entries of each cohort.

CUDA events cover the entire policy including queue reset and both
kernels for compact arms. State restoration is device-to-device before
the start event. Inputs, snapshots and outputs stay resident. Host flags,
fits, transfers and readbacks are excluded. Each arm gets eight warmups
and 52 measurements in rotating order. Readback checks the final timed
result per cell and each of five separate timestamp runs on large grids.
Timing rows list lane count, dense flag, samples, arm, eligible count,
p10/median/p90 us, million decisions or windows per second and ns per lane.
Clock runs measure warp lifetime as in the parent, by physical thread
before queue lookup, including early exits. The two columns are separate
stage estimates with zero as the unused second column for direct arms.
