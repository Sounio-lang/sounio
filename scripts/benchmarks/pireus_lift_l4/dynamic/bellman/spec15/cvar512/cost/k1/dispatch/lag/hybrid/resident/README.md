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
