# Replay cost of Value-only B to B interventions

Use every 44277 and 44507 batch with a preceding B, current B, Value
width 232 and Distance width zero. Preserve fixture, lane and partition
seeds. Generate all probes and causal decisions before timing, then
reconstruct only selected inputs. Compare first waves 232 and 0 using
the identical frozen worker kernels, route and zero score. Both decisions
are resident in VRAM. No online prediction is timed.

Cross 4/10 arms, 8/10 timed rotations and shuffled control/real replay.
The two focal arms remain fixed. Other slots repeat the prerecorded
Corridor and Union decisions, which coincide on this subset. Controls
use exactly the same kernels and width frequencies with a fixed permutation
of the background decisions within panel. This isolates alignment of the
additional workload with the input, not presence versus absence of work.
Use two warmups. Balance eight cell orders by a cyclic Williams schedule
indexed by selected case, and shuffle the arm order within each batch
using the same permutation across equal arm counts. Rotate once per
repetition. Unequal counts need not visit each position equally.

Primary outcome is median total CUDA event time for 232 minus median for
0, paired by batch and averaged over selected observations. Positive
means intervention cost. Include all 2939 selected batches. Also report
the 803 ramp subset. Use high minus low effects averaged over other
factors, two-factor differences of differences and the three-way difference
of those interactions. Pair all cells and panels by sequence index.
Bootstrap 20000 resamples of 32 whole sequences within each of six
families using NumPy default_rng(44733). Report marginal percentile 95%
intervals. Conditional on two panels, this synthetic subset and one run.

Measure stages on two extra instrumented rotations per cell. The probe
runs concurrently and is excluded from additive stages. Log SM clock,
memory clock, board power, temperature and utilization continuously.
Sensors describe the shared device during a cell and cannot resolve
individual kernels. Verify both focal widths on every selected batch
and repeat the original full 250-step checks for each panel block.
