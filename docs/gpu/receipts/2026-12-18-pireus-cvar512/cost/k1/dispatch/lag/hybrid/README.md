# H16K1 hybrid sentinel sweep on L4

[Protocol and source](../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/README.md)
frozen in 575822d7d8. [CUDA event samples](hybrid.log),
[artifact hashes](hybrid.sha), [batch medians](batches.csv),
[aggregates](summary.csv) and [calibration](../../policy).

Slurm 43046 on L4, sm_89. Each batch contains 65,536 synthetic decision
prefixes sampled by cycling through the same 688 held-out crossings,
14 of which are eligible. Samples and workloads are paired across all
nine arms. More batches do not create independent scientific cases.
The two fixed arms are direct maximum B and compacted maximum D.
Current probes 128 warps. Lag uses the previous batch with a 20 us
deadband. Each hybrid runs a small probe, escalates on disagreement
and retains lag's post-execution counter pass. Device timings include
all these operations and host decisions. Input preparation and snapshot
restore are excluded. GPU state is restored between matching replays,
while each controller's history advances through the sequence.

There are 882 abrupt and 990 gradual batches across six plateau lengths.
The transition strata contain 36 abrupt batches and 144 ramp batches.
They cover four changes in density and two changes in grouping per
sequence. Each ramp includes three intermediate values plus the first
batch at target. The two modes have different workload mixtures.
Compare controllers within each mode.

![Transition regret and throughput](hybrid.png)

## Results

Slurm COMPLETED 0:0 in 313 seconds. The audit reconstructed each hybrid
choice from previous counters, sampled votes and the current controller
decision. CPU/PTX checks passed on all verification batches. The
250-sample controls reproduced the 357 original and 11 held-out rollbacks
for every arm, including the Fixed16 state and suffix comparison. The two
incoming predictions were forced separately. Escalation could override
either prediction. Both fixed kernels were also verified independently.

| Arm | M decisions/s | Mean batch us | Abrupt regret us | Ramp regret us | Escalations |
|---|---:|---:|---:|---:|---:|
| Current | 93.56 | 700.49 | 47.89 | 53.06 | — |
| Lag | 96.72 | 677.60 | 152.56 | 35.02 | — |
| S1 | 90.92 | 720.83 | 99.34 | 82.48 | 208 |
| S2 | 91.26 | 718.09 | 90.94 | 79.85 | 92 |
| S4 | 92.26 | 710.37 | 83.84 | 71.18 | 64 |
| S8 | 92.24 | 710.47 | 84.81 | 70.65 | 69 |
| S16 | 92.03 | 712.12 | 85.29 | 73.05 | 78 |

The first two columns pool 1,872 batches, giving more weight to longer
plateaus. Regret is mean extra time per transition batch above the
smaller of the two fixed-path medians. No sentinel beat the current
probe on full-sequence throughput for any tested length in either mode.
For abrupt changes the lagged controller overtook current between four
and eight batches per plateau. For ramps lag was faster at all lengths.
This crossover applies to the fixed 65,536-lane workload here.

On abrupt changes S4 and current both incurred 0.085 us mean path
selection penalty vs 130.10 us for lag. The residual includes all
control operations and timing variation. Even without escalation S4
had a mean residual of 56.89 us, compared with 99.97 us on escalations
and 48.36 us for current overall. See [conditional residuals](conditional.csv).
These groups differ in workload. The tiny S4/S8 throughput difference
does not establish a reliable ranking. No production runtime changed.
