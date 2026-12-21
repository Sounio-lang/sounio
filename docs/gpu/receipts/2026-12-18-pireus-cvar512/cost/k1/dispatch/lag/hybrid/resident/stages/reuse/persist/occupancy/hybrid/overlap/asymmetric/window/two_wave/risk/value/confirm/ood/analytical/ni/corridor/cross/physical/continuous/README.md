# W232 scheduling on NVIDIA L4 · job 47145

Keep the two-wave W232 for this mix. Flow met the B → B target
of less than 30 µs above W0 but lost the B → D savings. Resident
missed the B → B target and also lost the savings. On average
W232 beat Flow by 15.45 µs [7.79, 23.73] per selected batch.
The advantage was 17.91 µs on panel 44277 and 12.96 µs on panel 44507.

![Paired scheduling costs](cost.png)

| Schedule | B → B Δ µs vs W0 | B → D Δ µs vs W0 | Mix µs | Mix M decisions/s |
|---|---:|---:|---:|---:|
| W0 | 0 | 0 | 880.92 | 74.40 |
| W232 | +88.86 [87.79, 90.18] | −294.19 [−309.26, −277.96] | 870.81 | 75.26 |
| Resident | +46.10 [43.37, 48.79] | −4.64 [−27.88, 19.87] | 913.91 | 71.71 |
| Flow | +7.27 [6.73, 7.72] | −0.19 [−20.63, 21.84] | 886.26 | 73.95 |

The 1,162 ramp cases included 803 B → B and 359 B → D.
Flow cost 6.07 µs [5.51, 6.62] over W0 on ramp B → B, yet
cost 32.87 µs [20.60, 45.46] over W232 across the ramp mix.
The observed switch fraction was 25.84% overall and 30.90% on ramps.
Holding conditional costs fixed, the exploratory W232 versus Flow
break-even switch share was 21.72% [21.03%, 22.48%] overall and
22.25% [20.88%, 23.78%] on ramps. This is the B → B saving divided
by that saving plus the B → D penalty. It is a retrospective
sensitivity calculation. Future route probabilities were unavailable.

## Scope and validation

The frozen replay selects 2,939 B → B and 1,024 B → D cases with
Value width 232 and Distance width zero. Each arm has 65,536 lanes
per batch. Estimates average the eight-repeat median of each batch
and divide lane count by mean latency for throughput. Marginal paired
95% intervals use 20,000 bootstrap draws of whole sequence IDs within
six families, keeping both panels together. This four-arm run uses
its own W0 and W232 controls. Its costs are conditional on these
interventions and timing protocol. There is no stage attribution
or full-policy throughput claim.

All eight blocks passed. The audit matched panel membership, votes,
hits, routes and tick IDs, with 15,852 separate CPU/GPU prefix checks.
The full 250-sample tests matched CPU state, output, trace and rollback
metadata on natural and both forced routes for all four arms. Each
control reproduced 357 rollbacks on the common cohort and 216 or 246
on the respective historical panel. Repeated checks reuse those cases.

The worker kernels used 128 registers and eight resident blocks per SM.
Static ptxas spill store/load bytes were 692/752 for RiskB, 700/760
for Resident and 696/752 for Flow. The 3,921 job-wide telemetry
samples had medians of 1,875 MHz SM, 6,251 MHz memory, 61.97 W
and 69 °C. Sensors were sampled about every 100 ms and cannot
resolve individual arms. GPU clocks varied from 1,530 to 2,040 MHz.

[Effects](effects.csv) · [Mix sensitivity](crossover.csv) ·
[Paired batches](observations.csv) · [Assembly statistics](assembly.txt) ·
[Raw hashes](logs.sha) · [Telemetry](sensors.csv.gz) · [Job](job.log)

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/design.md) · [Reproduction](../../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/continuous/README.md)
