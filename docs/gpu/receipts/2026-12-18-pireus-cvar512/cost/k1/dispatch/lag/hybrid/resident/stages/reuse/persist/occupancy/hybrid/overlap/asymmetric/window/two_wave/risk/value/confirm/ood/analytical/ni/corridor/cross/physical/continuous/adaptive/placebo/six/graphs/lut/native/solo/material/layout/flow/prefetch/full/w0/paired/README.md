# Paired W0 predictor ablation on NVIDIA L4

Removing the shadow Value predictor **did not increase throughput**.
The balanced native change was −0.0899% [−0.1371%, −0.0429%] or
−0.0755 M decisions/s. Native required an additional 0.702 µs per
batch [0.335, 1.072]. CUDA event timing gave +0.695 µs [0.328, 1.068].

| Job | Original panel | Native M/s | With Value M/s | Native change |
|---|---|---:|---:|---:|
| 53810 | 52937 | 83.930 | 83.957 | −0.032% |
| 53825 | 52964 | 84.104 | 84.189 | −0.100% |
| 53829 | 52977 | 84.002 | 84.062 | −0.071% |
| 53833 | 52983 | 83.966 | 84.052 | −0.102% |
| 53837 | 52996 | 83.703 | 83.823 | −0.143% |
| Pooled | All five | 83.941 | 84.016 | −0.090% |

The [protocol](protocol.md) specifies sequence medians and 50,000
paired hierarchical bootstrap draws. Each of 960 sequences contributed
eight pairs, crossing execution order and capture order twice each.
The 95% intervals for the absolute rates were [83.271, 84.615] and
[83.353, 84.688] M/s. Shared template resampling gave a paired change
of −0.090% [−0.148%, −0.031%]. All timings use this run's controls.

## Capture order matters

With native captured first in the pair, removing Value cost 2.562 µs
[2.032, 3.113]. With Value captured first, removal saved 1.218 µs
[0.752, 1.669]. Splitting by which arm ran first gave costs of 0.592
and 0.812 µs, respectively. The four graph handles were instantiated
in native, Value, Value, native order. Native always occupied the
outer two positions. The interval measures this configuration on one
card. It cannot separate a nonlinear position effect from predictor
cost. A mirrored capture order would exchange inner and outer positions.

## Correctness

The worker checked the archived hashes of the CPU oracle outputs,
lane maps, inputs and kernels. The same W0 path ran at width zero on
both arms. The seventh kernel used the frozen Value cubin and wrote
six shadow words, checked against the CPU decision tree on every batch.
It proposed nonzero width 16,924 times. None reached dispatch.

Both arms passed the defined CPU/PTX state and output checks across
110,080 batches per arm, with the same exclusions as the [parent](../README.md).
The 250-step natural and forced B/D controls passed bit-exact rollback
for 1,150 fresh cases and the same 357 legacy cases repeated per panel.
Warmups checked each batch and timed chains checked endpoints outside
timing. Slurm completion records came from scontrol during an accounting
database outage.

[Rates](rates.csv) · [Intervals](intervals.csv) · [Slurm](accounting.txt) ·
[Checksums](logs.sha) ·
[Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/adaptive/placebo/six/graphs/lut/native/solo/material/layout/flow/prefetch/full/w0/paired/README.md)
