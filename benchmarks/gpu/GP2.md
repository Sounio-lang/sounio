# GP2 performance reference on NVIDIA L4

Use [native W0](gp2_w0_l4.sio) as the frozen reference for full-schedule
comparisons. The six-kernel graph carries the previous route, uses width
zero and omits Value prediction. Keep candidate changes in a separate
variant. [Value-W232](gp2_full_l4.sio) remains the historical comparator.
This designation leaves production dispatch unchanged.

The primary result is **85.138417 M decisions/s** including host overhead
with a hierarchical 95% interval of **[84.311047, 85.923656]**.
The lower bound exceeded 83 M/s. Jobs 52937, 52964, 52977, 52983 and
52996 used one L4, five disjoint seed panels and the same 192 schedule
templates. The reference covers synthetic snapshot replay with resident
maps. It excludes uploads and initialization.

Run this offline check from the repository root with Python, NumPy and
sha256sum. It verifies the native source and archived logs, reruns the
analysis in a temporary directory and compares both result tables.

GP2 W0 PASS 85.138417 M/s  95% CI 84.311047 85.923656

[Receipt and validation scope](../../docs/gpu/receipts/2026-12-18-pireus-cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/README.md) ·
[Protocol](../../docs/gpu/receipts/2026-12-18-pireus-cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/protocol.md) ·
[L4 reproduction](../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/README.md)

For a speedup claim, rerun W0 alongside the candidate on matched
inputs with balanced order and paired uncertainty. Check CPU/PTX parity
and both rollback cohorts. The archived interval describes the original
five allocations and cannot establish a candidate's speedup by itself.
