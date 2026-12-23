# L5 ordinary-family prediction — 2026-12-23

Status: PREDICTION, written before the ordinary-family Slurm measurement.
The new C++23 harness generates 2,100 fixed cases (700 each for n=2, 3, 4),
with values spanning 1e0–1e12, uncertainty ratios spanning 1–1e8,
independent and partly shared sources, shuffled observation IDs, all operand
orders, and exact GMP rational GLS references. It records the 16 value-ulp
mean effect, output bits, refusals, and order differences for base,
f7d35f05f7, and the final head.

Prediction: the base and f7d35f05f7 reports have nonzero ordinary-family
failures (the generator is therefore discriminating); the final head has zero
refusals, zero mean failures, zero fused-u relative failures, and zero
order-dependent bit differences.
