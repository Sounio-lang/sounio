# Resident S4 comparison

Replay the exact 65,536-lane schedule of job 43046. Preserve the
frozen table and the 128-warp and four-warp probe index calculations.
Fixed B and D serve as paired timing references. Compare:

* Host128, the existing current-batch decision.
* Host4, a direct decision on four current warps with zero deadband.
* GPU4, the identical direct decision in device memory.
* Hybrid, the parent S4 controller with four current warps, escalation
  to 128 on disagreement, full eligibility feedback and a 20 us deadband,
  with every intermediate decision retained on the device.

Use ordered CUDA launches and device guards. Charge inactive launches,
reductions, queue clearing, host synchronization within decisions and
all feedback. Exclude fixture preparation, snapshot restore and verification.
Keep the previous two warmups, nine timed passes and independent audit
pass. Verify exact agreement with CPU forecasts, state, decisions, sums
and budgets and both 250-step rollback controls. Compare host and GPU
four-warp paths and compare hybrid routing to the recorded parent run.

Compute total regret vs the better paired fixed median, selection regret
from the chosen fixed path, and the remaining elapsed time by subtraction.
The residual also reflects any change in register allocation, cache,
ordering and timing noise. Use all dwell lengths and both change modes.

## Reproduction

Run in the [parent build directory](../README.md) after its run.sh
compilation, with the same PTX files, cubins, reference headers, fixtures,
policy, Sentinel and count. Set v to this source directory, NVIDIA to the
toolkit root and parent to the absolute job 43046 receipt directory.

```bash
set -eo pipefail
bash "$v/run.sh"
python3 "$v/report.py" "$parent"
python3 "$v/plot.py"
```

From a clean copy of the receipt hierarchy, the last two commands also
work without the parent argument. The report checks the old workload,
votes, escalation, paths and hashes, then reconstructs the four-warp
lookup and hybrid history. The log records each batch in parent order,
with six path bits (B, D, Host128, Host4, GPU4, Hybrid), then S4 eligible
lanes, active warps and the hybrid escalation bit. Six groups of nine
microsecond samples follow. The medians are paired by batch.

emit.py adds a control parameter to the execution kernels and guards
each path before reading state. The router specializes the 38 frozen
points for 65,536 lanes. Both features have power-of-two denominators.
Scaling by 65,536 converts the distance comparison into exact integer
arithmetic with signed 32-bit differences and 64-bit squared distances.
Strict less-than preserves the first point on ties. Each 32-byte control
record holds path, escalation, prior, eligible lanes, eligible warps,
sampled lanes, sampled warps and the small-probe path. The full probe
and full lookup exit immediately if escalation is clear. The hybrid
updates its prior from the actual path and positive-budget counts.
Direct GPU4 has no history or escalation.

Stream ordering publishes every decision before the next launch. No
intermediate path, count or history is read back by either resident
controller. CUDA event synchronization remains at the end of each timed
replay. A separate verification pass copies state, trace and counters to
the CPU. Fixed snapshots are restored on device before each start event.
This measures a resident controller inside a host-submitted launch
sequence. It does not measure a persistent kernel or production runtime.
