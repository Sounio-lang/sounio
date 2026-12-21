# Synchronization placebo on L4

Freeze before submission. Use the 47330 predictor, threshold 217200
ppm, worker cubins, original 192 templates and prior-only candidate
selection. Hold out 320 panels with offset 589824 and new partition,
lane and ordering seeds. Use the 2 by 2 design twice with a shared
adaptive pair. The fixed reference is Flow or W232. Cross fixed
versus adaptive selection with no synchronization versus predictor
plus synchronization. In the fixed synchronized arm execute the
actual predictor, wait and read the output but ignore it for dispatch.
In the adaptive no-sync arm replay the CPU forecast from the same
prior frames, fixed before the timed interval. The online arm uses
the GPU forecast. No current route informs any choice.

Primary subset is the B to D batches where the frozen Adaptive
chooses Flow. Compare Flow placebo minus Flow and online minus
Flow, with online minus placebo and prerecorded minus Flow as
controls. Interaction equals online minus prerecorded minus the
fixed synchronization effect. Also report all eligible batches,
ramp subset, all B to D and all B to B. The previous -250.83 us
is a historical contrast, not a null or target for fitting.

Use two warmups and twelve repetitions in two Williams cycles with
randomized labels per batch. Compute mean per-batch median CUDA
event latency and 65536 divided by that mean in M decisions/s.
Pair all arms and resample whole sequence IDs within six families,
32 IDs each, 20000 replicates with default_rng(47330), marginal
percentile 95% intervals. Verify each arm separately with 16-step
prefix audits and full 250-step forced and natural controls.

Only on D outcomes, run three separate instrumented replays per arm.
Use globaltimer at probe entry, immediately before and after release,
at CTA entry and cancellation by ticket gate, sample index 7 or 15.
Retain extrema and counts per stage. Cancellations can be absent.
Report publication and cancellation relative to earliest worker CTA
and delay from pre-release to last cancellation. Keep these diagnostic
cubins out of primary timing. Compare profiled total against primary
before interpreting stage timing. No claim of unchanged scheduling.
